"""
Chapter 5: Epistemic Uncertainty Quantification (Query-by-Committee) & Active Learning
======================================================================================
Neural interatomic potentials are extraordinarily accurate inside the thermodynamic
domain covered by their training data, yet they fail silently when Molecular Dynamics
wanders into unexplored regions of configuration space (high temperatures, bond
breaking, defects, or strong lattice shear).

Core Concepts Implemented Here:
1. Conservative Committee Potential (`MLIPCommittee`):
   An ensemble of M independently initialized and trained EquivariantCrystalMPNN models
   {E^(1), ..., E^(M)}.
   - Ensemble potential energy:  E_bar(r) = (1/M) sum_{m=1}^M E^(m)(r)
   - Ensemble conservative force: F_bar_i(r) = (1/M) sum_{m=1}^M F_i^(m)(r) = -nabla_{r_i} E_bar(r)
   - Per-atom epistemic force uncertainty (committee disagreement):
         sigma_{F, i}(r) = sqrt( (1/M) sum_{m=1}^M || F_i^(m)(r) - F_bar_i(r) ||_2^2 )
   Crucially, computing sigma_{F, i}(r) requires ZERO ground-truth DFT calls, making it
   an inexpensive on-the-fly reliability sensor during million-step MD simulations!

2. Three-Regime Uncertainty Gate (`classify_frame_uncertainty`):
   Following standard on-the-fly active-learning protocols (e.g., DP-GEN / FLARE / MACE-AL):
   - `sigma_max < sigma_low` ("Trust"): Continue MD without DFT evaluation.
   - `sigma_low <= sigma_max <= sigma_high` ("Candidate"): Informative Out-of-Distribution
     configuration — send to first-principles DFT oracle and add to training set!
   - `sigma_max > sigma_high` ("Unphysical"): Severely collapsed or unphysical geometry;
     discard trajectory before DFT SCF fails to converge.
"""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.data.crystal_graph import (
    CrystalGraphData,
    build_periodic_crystal_graph,
    compute_analytical_morse_energy_and_forces,
)
from src.models.crystal_gnn import EquivariantCrystalMPNN
from src.training.loss_and_trainer import (
    EnergyForceStressLoss,
    MLIPTrainer,
    estimate_isolated_atomic_energies_lstsq,
)


class MLIPCommittee(nn.Module):
    """
    Ensemble committee of M equivariant interatomic potentials providing both
    conservative mean predictions and per-atom epistemic force uncertainty.
    """

    def __init__(
        self,
        num_members: int = 3,
        hidden_dim: int = 48,
        num_radial: int = 24,
        num_interactions: int = 2,
        r_cut: float = 5.0,
        use_repulsive_core: bool = True,
        base_seed: int = 100,
    ) -> None:
        super().__init__()
        self.num_members = num_members
        self.r_cut = float(r_cut)
        members: List[EquivariantCrystalMPNN] = []
        for idx in range(num_members):
            torch.manual_seed(base_seed + 37 * idx)
            members.append(
                EquivariantCrystalMPNN(
                    hidden_dim=hidden_dim,
                    num_radial=num_radial,
                    num_interactions=num_interactions,
                    r_cut=r_cut,
                    compute_forces=True,
                    use_repulsive_core=use_repulsive_core,
                )
            )
        self.members = nn.ModuleList(members)

    def set_isolated_atomic_energies(self, e0_dict: Dict[int, float]) -> None:
        for member in self.members:
            member.set_isolated_atomic_energies(e0_dict)

    def forward(self, data: CrystalGraphData) -> Dict[str, torch.Tensor]:
        """
        Evaluate all M committee members on `data` and return:
          - `energy`: ensemble mean energy [eV], shape (B,)
          - `energy_std`: ensemble std of total energy [eV], shape (B,)
          - `forces`: conservative ensemble mean forces [eV/A], shape (N, 3)
          - `force_sigma_per_atom`: root-mean-square vector force disagreement per atom [eV/A], shape (N,)
          - `max_force_sigma`: maximum atomic force uncertainty across the structure [eV/A], scalar
        """
        energies = []
        forces_list = []
        for member in self.members:
            out = member(data, compute_forces=True)
            energies.append(out["energy"])
            forces_list.append(out["forces"])

        e_stack = torch.stack(energies, dim=0)  # (M, B)
        f_stack = torch.stack(forces_list, dim=0)  # (M, N, 3)

        e_mean = e_stack.mean(dim=0)
        e_std = e_stack.std(dim=0, unbiased=False)
        f_mean = f_stack.mean(dim=0)

        # Epistemic force spread per atom: sqrt( (1/M) sum_m ||F_i^(m) - F_bar_i||_2^2 )
        sq_dev = torch.sum((f_stack - f_mean.unsqueeze(0)) ** 2, dim=-1)  # (M, N)
        sigma_per_atom = torch.sqrt(torch.mean(sq_dev, dim=0) + 1e-12)  # (N,)

        return {
            "energy": e_mean,
            "energy_std": e_std,
            "forces": f_mean,
            "force_sigma_per_atom": sigma_per_atom,
            "max_force_sigma": sigma_per_atom.max(),
        }


def train_committee(
    committee: MLIPCommittee,
    train_data: Sequence[CrystalGraphData],
    epochs: int = 20,
    batch_size: int = 4,
    lr: float = 3e-3,
    w_energy: float = 1.0,
    w_force: float = 25.0,
) -> None:
    """
    Train each committee member on bootstrapped / independently shuffled mini-batches
    of `train_data` so parameter diversity + data diversity capture epistemic uncertainty.
    """
    e0_dict = estimate_isolated_atomic_energies_lstsq(train_data)
    committee.set_isolated_atomic_energies(e0_dict)

    for idx, member in enumerate(committee.members):
        torch.manual_seed(500 + 97 * idx)
        loss_fn = EnergyForceStressLoss(w_energy=w_energy, w_force=w_force, loss_type="huber")
        trainer = MLIPTrainer(model=member, loss_fn=loss_fn, lr=lr, epochs=epochs)
        for _ in range(epochs):
            trainer.train_epoch(train_data, batch_size=batch_size)


def evaluate_committee_metrics(
    committee: MLIPCommittee,
    dataset: Sequence[CrystalGraphData],
) -> Dict[str, float]:
    """
    Evaluate ensemble-mean Energy MAE [meV/atom], Force MAE [meV/A], and mean
    committee force uncertainty `mean_max_sigma_meV_per_A` across `dataset`.
    """
    committee.eval()
    e_errs, f_errs, sigmas, true_max_f_errs = [], [], [], []

    for g in dataset:
        out = committee(g)
        n_at = g.z.numel()
        if g.y_energy is not None:
            pred_epa = float(out["energy"].view(-1)[0].item()) / n_at
            true_epa = float(g.y_energy.view(-1)[0].item()) / n_at
            e_errs.append(abs(pred_epa - true_epa) * 1000.0)
        if g.y_forces is not None:
            diff_f = (out["forces"].detach() - g.y_forces).cpu()
            f_errs.append(float(torch.mean(torch.abs(diff_f)).item()) * 1000.0)
            atom_err = torch.linalg.norm(diff_f, dim=-1).max().item() * 1000.0
            true_max_f_errs.append(atom_err)
        sigmas.append(float(out["max_force_sigma"].detach().item()) * 1000.0)

    corr = 0.0
    if len(sigmas) >= 3 and len(true_max_f_errs) == len(sigmas):
        s_arr = np.array(sigmas)
        e_arr = np.array(true_max_f_errs)
        if np.std(s_arr) > 1e-9 and np.std(e_arr) > 1e-9:
            corr = float(np.corrcoef(s_arr, e_arr)[0, 1])

    return {
        "energy_mae_meV_per_atom": float(np.mean(e_errs)) if e_errs else 0.0,
        "force_mae_meV_per_A": float(np.mean(f_errs)) if f_errs else 0.0,
        "mean_max_sigma_meV_per_A": float(np.mean(sigmas)) if sigmas else 0.0,
        "uncertainty_error_pearson_r": corr,
    }


def classify_frame_uncertainty(
    max_sigma_ev_per_a: float,
    sigma_low: float = 0.05,
    sigma_high: float = 0.80,
) -> str:
    """
    DP-GEN / MACE-style 3-regime active-learning gate:
      - `"trust"`:      max_sigma < sigma_low (accurate interpolation, skip DFT)
      - `"acquire"`:    sigma_low <= max_sigma <= sigma_high (informative OOD, query DFT!)
      - `"unphysical"`: max_sigma > sigma_high (collapsed geometry, reject)
    """
    if max_sigma_ev_per_a < sigma_low:
        return "trust"
    if max_sigma_ev_per_a <= sigma_high:
        return "acquire"
    return "unphysical"


def default_dft_oracle(graph: CrystalGraphData, r_cut: float = 5.0) -> CrystalGraphData:
    """Query the analytical reference PES oracle for ground-truth (E, F, stress) labels."""
    y_e, y_f, y_s = compute_analytical_morse_energy_and_forces(
        z=graph.z,
        pos=graph.pos.detach(),
        cell=graph.cell.squeeze(0).detach(),
        r_cut=r_cut,
    )
    return build_periodic_crystal_graph(
        z=graph.z.clone(),
        pos=graph.pos.detach().clone(),
        cell=graph.cell.squeeze(0).detach().clone(),
        r_cut=r_cut,
        y_energy=y_e,
        y_forces=y_f,
        y_stress=y_s,
    )


def run_active_learning_iteration(
    committee: MLIPCommittee,
    train_pool: List[CrystalGraphData],
    candidate_unlabeled_frames: Sequence[CrystalGraphData],
    max_acquisitions: int = 6,
    sigma_low: float = 0.03,
    sigma_high: float = 2.00,
    retrain_epochs: int = 20,
    oracle_fn: Callable[[CrystalGraphData, float], CrystalGraphData] = default_dft_oracle,
) -> Tuple[List[CrystalGraphData], Dict[str, object]]:
    """
    Execute one full Query-by-Committee Active Learning cycle:
      1. Score every unlabeled candidate structure by committee `max_force_sigma`.
      2. Partition into `trust`, `acquire`, and `unphysical` regimes.
      3. Select the top-`max_acquisitions` highest-uncertainty frames in `acquire`,
         query `oracle_fn` (simulating a single-point DFT VASP calculation), append
         them to `train_pool`, and retrain the committee.
    """
    committee.eval()
    scored_candidates: List[Tuple[float, int, str]] = []

    counts = {"trust": 0, "acquire": 0, "unphysical": 0}
    for idx, frame in enumerate(candidate_unlabeled_frames):
        out = committee(frame)
        max_sig = float(out["max_force_sigma"].detach().item())
        regime = classify_frame_uncertainty(max_sig, sigma_low=sigma_low, sigma_high=sigma_high)
        counts[regime] += 1
        if regime == "acquire":
            scored_candidates.append((max_sig, idx, regime))

    # Rank informative OOD frames in descending order of epistemic uncertainty
    scored_candidates.sort(key=lambda item: item[0], reverse=True)
    selected = scored_candidates[:max_acquisitions]

    updated_pool = list(train_pool)
    acquired_sigmas_mev: List[float] = []
    for max_sig, idx, _ in selected:
        labeled_graph = oracle_fn(candidate_unlabeled_frames[idx], committee.r_cut)
        updated_pool.append(labeled_graph)
        acquired_sigmas_mev.append(max_sig * 1000.0)

    if selected:
        train_committee(committee, updated_pool, epochs=retrain_epochs)

    summary: Dict[str, object] = {
        "regime_counts": counts,
        "num_acquired": len(selected),
        "acquired_sigmas_meV_per_A": acquired_sigmas_mev,
        "new_train_pool_size": len(updated_pool),
    }
    return updated_pool, summary
