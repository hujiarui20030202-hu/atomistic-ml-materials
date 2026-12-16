"""
Chapter 3: Stoichiometric Reference Energies, Multi-Task PES Loss & Delta-Learning
==================================================================================
Covers the numerical and statistical foundations of fitting neural interatomic
potentials to first-principles Density Functional Theory (DFT) calculations:

1. Isolated Atomic Reference Energy Regression (`estimate_isolated_atomic_energies_lstsq`):
   Raw Kohn-Sham DFT energies include deep core/valence pseudopotential offsets (often
   -5 to -1500 eV per atom). Solving the ridge-regularized stoichiometric linear system
   N * E_0 ≈ E_DFT removes 99% of the variance before gradient descent begins, leaving
   the neural network to learn only chemical bonding and cohesive energy (~0.1-5 eV/atom).

2. Multi-Task Energy-Force-Stress Loss (`EnergyForceStressLoss`):
   Simultaneously matches per-atom energy E/N, 3N Cartesian force components F_{i,alpha},
   and 9 virial stress components sigma_{alpha,beta}, reporting metrics in physical units
   (meV/atom, meV/Angstrom, and meV/Angstrom^3).

3. Delta-Machine Learning (`compute_delta_dataset`):
   Trains a compact correction potential E_Delta(r) = E_high_level(r) - E_baseline(r)
   on top of a fast coarse physical model or pretrained universal foundation potential
   (e.g., PBE -> HSE06/r2SCAN or empirical baseline -> DFT).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.crystal_graph import CrystalGraphData, collate_crystal_graphs


def estimate_isolated_atomic_energies_lstsq(
    dataset: Sequence[CrystalGraphData],
    ridge_lambda: float = 1e-6,
) -> Dict[int, float]:
    """
    Estimate per-element reference energies E_0(Z) strictly from a training dataset
    by solving the stoichiometric linear least-squares problem:
        min_{E_0} || A E_0 - E_total ||_2^2 + lambda || E_0 ||_2^2
    where A_{m, Z} counts how many atoms of atomic number Z appear in crystal m.
    """
    unique_z = sorted({int(z_val) for g in dataset for z_val in g.z.cpu().tolist()})
    z_to_col = {z_val: idx for idx, z_val in enumerate(unique_z)}

    a_rows: List[List[float]] = []
    b_vals: List[float] = []

    for g in dataset:
        if g.y_energy is None:
            continue
        row = [0.0] * len(unique_z)
        for z_val in g.z.cpu().tolist():
            row[z_to_col[int(z_val)]] += 1.0
        a_rows.append(row)
        b_vals.append(float(g.y_energy.view(-1)[0].item()))

    if not a_rows:
        return {}

    a_mat = torch.tensor(a_rows, dtype=torch.float64)
    b_vec = torch.tensor(b_vals, dtype=torch.float64).unsqueeze(-1)

    ata = a_mat.T @ a_mat + ridge_lambda * torch.eye(len(unique_z), dtype=torch.float64)
    atb = a_mat.T @ b_vec
    sol = torch.linalg.solve(ata, atb).squeeze(-1)

    return {z_val: float(sol[idx].item()) for idx, z_val in enumerate(unique_z)}


def build_delta_learning_dataset(
    target_dataset: Sequence[CrystalGraphData],
    baseline_model: nn.Module,
) -> List[CrystalGraphData]:
    """
    Construct a residual (Delta-ML) dataset whose target labels are the exact difference
    between high-level reference DFT labels and a baseline potential's predictions:
        Delta E = E_target - E_baseline
        Delta F = F_target - F_baseline
    Because differentiation is linear, training a conservative model on (Delta E, Delta F)
    guarantees E_total = E_baseline + E_delta has exact conservative forces
    F_total = F_baseline + F_delta = -nabla (E_baseline + E_delta)!
    """
    baseline_model.eval()
    delta_graphs: List[CrystalGraphData] = []
    for g in target_dataset:
        pred_base = baseline_model(g)
        e_base = pred_base["energy"].detach()
        f_base = pred_base["forces"].detach() if "forces" in pred_base else None

        y_e_delta = (g.y_energy - e_base) if g.y_energy is not None else None
        y_f_delta = (
            (g.y_forces - f_base)
            if (g.y_forces is not None and f_base is not None)
            else None
        )
        delta_graphs.append(
            CrystalGraphData(
                z=g.z.clone(),
                pos=g.pos.detach().clone(),
                cell=g.cell.detach().clone(),
                edge_index=g.edge_index.clone(),
                cell_shifts=g.cell_shifts.clone(),
                batch=g.batch.clone() if g.batch is not None else None,
                num_atoms=g.num_atoms.clone() if g.num_atoms is not None else None,
                y_energy=y_e_delta,
                y_forces=y_f_delta,
                y_stress=None,
            )
        )
    return delta_graphs


class EnergyForceStressLoss(nn.Module):
    """
    Weighted Multi-Task Potential Energy Surface Objective:
        L = w_E * ell(E_pred / N, E_true / N)
          + w_F * ell(F_pred, F_true)
          + w_S * ell(sigma_pred, sigma_true)

    Supports `"mse"` (L2 squared error) or `"huber"` (quadratic near 0, linear in tails
    to prevent rare high-force non-equilibrium configurations from destabilizing gradients).
    """

    def __init__(
        self,
        w_energy: float = 1.0,
        w_force: float = 25.0,
        w_stress: float = 0.0,
        loss_type: str = "mse",
        huber_delta: float = 0.05,
    ) -> None:
        super().__init__()
        self.w_energy = float(w_energy)
        self.w_force = float(w_force)
        self.w_stress = float(w_stress)
        self.loss_type = loss_type.lower()
        self.huber_delta = float(huber_delta)

    def _base_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.loss_type == "huber":
            return F.huber_loss(pred, target, delta=self.huber_delta)
        return F.mse_loss(pred, target)

    def forward(
        self,
        pred: Dict[str, torch.Tensor],
        batch: CrystalGraphData,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        assert batch.y_energy is not None, "batch.y_energy is required for loss calculation"
        assert batch.num_atoms is not None

        num_atoms = batch.num_atoms.to(pred["energy"].dtype)
        pred_e_per_atom = pred["energy"] / num_atoms
        true_e_per_atom = batch.y_energy.view(-1) / num_atoms

        loss_e = self._base_loss(pred_e_per_atom, true_e_per_atom)
        total_loss = self.w_energy * loss_e

        with torch.no_grad():
            e_mae_mev = torch.mean(torch.abs(pred_e_per_atom - true_e_per_atom)).item() * 1000.0
            e_rmse_mev = torch.sqrt(F.mse_loss(pred_e_per_atom, true_e_per_atom)).item() * 1000.0

        metrics: Dict[str, float] = {
            "loss_energy": float(loss_e.detach().item()),
            "energy_mae_meV_per_atom": e_mae_mev,
            "energy_rmse_meV_per_atom": e_rmse_mev,
        }

        if self.w_force > 0.0 and "forces" in pred and batch.y_forces is not None:
            loss_f = self._base_loss(pred["forces"], batch.y_forces)
            total_loss = total_loss + self.w_force * loss_f
            with torch.no_grad():
                f_mae_mev = torch.mean(torch.abs(pred["forces"] - batch.y_forces)).item() * 1000.0
                f_rmse_mev = torch.sqrt(F.mse_loss(pred["forces"], batch.y_forces)).item() * 1000.0
            metrics["loss_force"] = float(loss_f.detach().item())
            metrics["force_mae_meV_per_A"] = f_mae_mev
            metrics["force_rmse_meV_per_A"] = f_rmse_mev

        if self.w_stress > 0.0 and "stress" in pred and batch.y_stress is not None:
            loss_s = self._base_loss(pred["stress"], batch.y_stress)
            total_loss = total_loss + self.w_stress * loss_s
            with torch.no_grad():
                s_mae_mev = torch.mean(torch.abs(pred["stress"] - batch.y_stress)).item() * 1000.0
            metrics["loss_stress"] = float(loss_s.detach().item())
            metrics["stress_mae_meV_per_A3"] = s_mae_mev

        metrics["loss_total"] = float(total_loss.detach().item())
        return total_loss, metrics


class MLIPTrainer:
    """
    Training and evaluation loop for differentiable interatomic potentials.
    Automatically preserves first-order coordinate gradients `dE/dr` during validation
    while disabling second-order parameter graphs (`create_graph=False` in `eval()` mode).
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: EnergyForceStressLoss,
        lr: float = 3e-3,
        weight_decay: float = 1e-5,
        max_grad_norm: float = 10.0,
        epochs: int = 50,
        device: torch.device | str = "cpu",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.loss_fn = loss_fn
        self.max_grad_norm = max_grad_norm

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(), lr=lr, weight_decay=weight_decay
        )
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optimizer, T_max=max(epochs, 1), eta_min=lr * 0.05
        )

    def _iter_batches(
        self,
        dataset: Sequence[CrystalGraphData],
        batch_size: int,
        shuffle: bool = True,
    ) -> List[CrystalGraphData]:
        indices = torch.randperm(len(dataset)).tolist() if shuffle else list(range(len(dataset)))
        batches: List[CrystalGraphData] = []
        for start in range(0, len(indices), batch_size):
            chunk = [dataset[i].to(self.device) for i in indices[start : start + batch_size]]
            batches.append(collate_crystal_graphs(chunk))
        return batches

    def train_epoch(
        self,
        train_data: Sequence[CrystalGraphData],
        batch_size: int = 8,
    ) -> Dict[str, float]:
        self.model.train()
        batches = self._iter_batches(train_data, batch_size=batch_size, shuffle=True)

        agg_metrics: Dict[str, float] = {}
        for batch in batches:
            self.optimizer.zero_grad()
            pred = self.model(batch)
            loss, metrics = self.loss_fn(pred, batch)
            loss.backward()
            if self.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optimizer.step()

            for k, v in metrics.items():
                agg_metrics[k] = agg_metrics.get(k, 0.0) + v / len(batches)

        self.scheduler.step()
        return agg_metrics

    def evaluate(
        self,
        eval_data: Sequence[CrystalGraphData],
        batch_size: int = 8,
    ) -> Dict[str, float]:
        self.model.eval()
        batches = self._iter_batches(eval_data, batch_size=batch_size, shuffle=False)

        agg_metrics: Dict[str, float] = {}
        for batch in batches:
            pred = self.model(batch)
            _, metrics = self.loss_fn(pred, batch)
            for k, v in metrics.items():
                agg_metrics[k] = agg_metrics.get(k, 0.0) + v / len(batches)

        return agg_metrics
