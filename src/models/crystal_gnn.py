"""
Chapter 2 & Chapter 5: Invariant vs. Equivariant Message-Passing Interatomic Potentials
=======================================================================================
Implements two contrasting geometric deep learning architectures for atomistic Potential
Energy Surfaces (PES), plus an optional physical short-range repulsive prior:

1. `InvariantCrystalGNN` (SchNet-style Distance-Only Baseline):
   Propagates purely O(3)-invariant scalar node embeddings h_i in R^F using interatomic
   distances d_ij = ||r_ij||_2. Serves as a pedagogical baseline in Chapter 2 to
   demonstrate angular geometric degeneracies (why 2-body distance sums cannot resolve
   bond angles theta_ijk in a single neighborhood hop).

2. `EquivariantCrystalMPNN` (PaiNN / MACE-style Scalar + Vector Potential):
   Propagates coupled L=0 invariant scalars h_i in R^F and L=1 SO(3)-equivariant vectors
   v_i in R^{3 x F}. Contracting equivariant vector channels via inner products
   <U v_i, V v_i> injects many-body angular (cos theta_ijk) physics in O(N * k) cost,
   while preserving exact E(3) energy invariance and SO(3) force/stress equivariance.

3. `ShortRangeRepulsiveCore` (ZBL-inspired Pauli Repulsion Prior, Chapter 5):
   Neural networks unconstrained at r -> 0 frequently hallucinate deep attractive "holes"
   when Molecular Dynamics explores compressed bond lengths absent from equilibrium DFT
   training data. Adding a smooth inverse-power core V_rep(d) ~ (r_core / d)^p guarantees
   diverging repulsive forces as nuclei approach each other.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from src.data.crystal_graph import CrystalGraphData, compute_differentiable_edge_vectors


class CosineCutoffEnvelope(nn.Module):
    """
    Smooth C^1 cosine cutoff envelope:
        f_cut(d) = 0.5 * [cos(pi * d / r_cut) + 1]   for d <= r_cut, else 0.
    Guarantees f_cut(r_cut) = 0 and df_cut/dd(r_cut) = 0 so forces vanish continuously
    as neighbor pairs enter or leave the cutoff sphere.
    """

    def __init__(self, r_cut: float = 5.0) -> None:
        super().__init__()
        self.r_cut = float(r_cut)

    def forward(self, distances: torch.Tensor) -> torch.Tensor:
        envelope = 0.5 * (torch.cos(math.pi * distances / self.r_cut) + 1.0)
        return torch.where(distances <= self.r_cut, envelope, torch.zeros_like(envelope))


class GaussianSmearingRBF(nn.Module):
    """
    Expand scalar bond lengths d_ij into K envelope-modulated Gaussian Radial Basis
    Functions:
        phi_k(d_ij) = exp(-gamma * (d_ij - mu_k)^2) * f_cut(d_ij).
    """

    def __init__(
        self,
        r_cut: float = 5.0,
        num_radial: int = 32,
        trainable: bool = False,
    ) -> None:
        super().__init__()
        self.r_cut = float(r_cut)
        self.num_radial = int(num_radial)
        self.cutoff_fn = CosineCutoffEnvelope(r_cut=r_cut)

        centers = torch.linspace(0.5, r_cut, num_radial)
        delta = centers[1] - centers[0] if num_radial > 1 else 1.0
        gamma = torch.full((num_radial,), 0.5 / (delta**2))

        if trainable:
            self.centers = nn.Parameter(centers)
            self.gamma = nn.Parameter(gamma)
        else:
            self.register_buffer("centers", centers)
            self.register_buffer("gamma", gamma)

    def forward(self, distances: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        diff = distances.unsqueeze(-1) - self.centers.unsqueeze(0)
        envelope = self.cutoff_fn(distances)
        rbf = torch.exp(-self.gamma.unsqueeze(0) * (diff**2)) * envelope.unsqueeze(-1)
        return rbf, envelope


class ShortRangeRepulsiveCore(nn.Module):
    """
    Analytical short-range Pauli / screened nuclear repulsion prior (Chapter 5):
        V_rep(d_ij) = epsilon_rep * ((r_0 / d_ij)^4) * f_short(d_ij)   for d_ij < r_short
    where f_short(d) = (1 - (d / r_short)^2)^2 smoothly tapers both energy and force to
    zero at d = r_short (typically 1.15 A), leaving the equilibrium bonding regime
    untouched while preventing unphysical atomic collapse at d -> 0.
    """

    def __init__(self, r_short: float = 1.15, epsilon_rep: float = 2.0) -> None:
        super().__init__()
        self.r_short = float(r_short)
        self.epsilon_rep = float(epsilon_rep)

    def forward(
        self,
        d_ij: torch.Tensor,
        edge_index: torch.Tensor,
        num_nodes: int,
    ) -> torch.Tensor:
        src = edge_index[0]
        safe_d = d_ij.clamp(min=0.15)
        active = d_ij < self.r_short
        ratio = d_ij / self.r_short
        taper = torch.where(active, (1.0 - ratio**2) ** 2, torch.zeros_like(d_ij))
        pair_rep = 0.5 * self.epsilon_rep * ((0.85 / safe_d) ** 4) * taper

        atom_rep = torch.zeros(num_nodes, dtype=d_ij.dtype, device=d_ij.device)
        atom_rep.index_add_(0, src, pair_rep)
        return atom_rep


class InvariantInteractionBlock(nn.Module):
    """Continuous-filter distance-only convolution block (SchNet baseline)."""

    def __init__(self, hidden_dim: int, num_radial: int) -> None:
        super().__init__()
        self.filter_net = nn.Sequential(
            nn.Linear(num_radial, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.atom_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(
        self,
        h: torch.Tensor,
        edge_index: torch.Tensor,
        rbf: torch.Tensor,
    ) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        msg = self.atom_proj(h)[dst] * self.filter_net(rbf)
        agg = torch.zeros_like(h)
        agg.index_add_(0, src, msg)
        return h + self.out_net(agg)


class InvariantCrystalGNN(nn.Module):
    """
    Purely distance-based E(3)-invariant message-passing potential (SchNet baseline).
    Used in Chapter 2 to contrast scalar-only message passing with equivariant
    directional message passing on angularly distinct atomic environments.
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_radial: int = 32,
        num_interactions: int = 3,
        r_cut: float = 5.0,
        max_z: int = 95,
        compute_forces: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.r_cut = float(r_cut)
        self.compute_forces = compute_forces

        self.atom_embedding = nn.Embedding(max_z, hidden_dim)
        self.atomic_energy_shift = nn.Embedding(max_z, 1)
        nn.init.zeros_(self.atomic_energy_shift.weight)

        self.rbf_layer = GaussianSmearingRBF(r_cut=r_cut, num_radial=num_radial)
        self.interactions = nn.ModuleList(
            [
                InvariantInteractionBlock(hidden_dim=hidden_dim, num_radial=num_radial)
                for _ in range(num_interactions)
            ]
        )
        self.energy_readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

    def forward(
        self,
        data: CrystalGraphData,
        compute_forces: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        do_forces = self.compute_forces if compute_forces is None else compute_forces
        pos = data.pos
        cell = data.cell.unsqueeze(0) if data.cell.dim() == 2 else data.cell
        batch = data.batch if data.batch is not None else torch.zeros_like(data.z)
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1

        if do_forces and not pos.requires_grad:
            pos = pos.clone().detach().requires_grad_(True)

        _, d_ij, _ = compute_differentiable_edge_vectors(
            pos=pos,
            cell=cell,
            edge_index=data.edge_index,
            cell_shifts=data.cell_shifts,
            batch=batch,
        )
        rbf, _ = self.rbf_layer(d_ij)
        h = self.atom_embedding(data.z)
        for block in self.interactions:
            h = block(h=h, edge_index=data.edge_index, rbf=rbf)

        e_atomic = self.atomic_energy_shift(data.z).squeeze(-1) + self.energy_readout(h).squeeze(-1)
        total_energy = torch.zeros(num_graphs, dtype=pos.dtype, device=pos.device)
        total_energy.index_add_(0, batch, e_atomic)

        output: Dict[str, torch.Tensor] = {
            "energy": total_energy,
            "atomic_energies": e_atomic,
            "scalar_embeddings": h,
        }
        if do_forces:
            grad_pos = torch.autograd.grad(
                outputs=total_energy.sum(),
                inputs=pos,
                create_graph=self.training,
                retain_graph=self.training,
            )[0]
            output["forces"] = -grad_pos
        return output


class EquivariantInteractionBlock(nn.Module):
    """
    SO(3)-Equivariant Message Passing and Scalar-Vector Mixing Block.

    Symmetry Rules Enforced by Construction:
    ----------------------------------------
    1. Scalar features `h` (shape N x F, L=0) transform as h -> h under rotation R.
       They may pass through arbitrary nonlinearities (SiLU) and bias terms.
    2. Vector features `v` (shape N x 3 x F, L=1) transform as v -> R @ v under R.
       They are ONLY combined via bias-free linear channel projections `nn.Linear(..., bias=False)`
       and multiplied elementwise by invariant scalar gates. Adding a bias or applying
       an elementwise activation like ReLU/SiLU directly to `v` would break rotational
       equivariance!
    3. Contracting two equivariant vectors via the Cartesian dot product
       `<u_{i,c}, v_{i,c}> = sum_{alpha=1}^3 u_{i,alpha,c} * v_{i,alpha,c}`
       is strictly O(3)-invariant and encodes 3-body bond-angle cosines `cos(theta_ijk)`
       because `<sum_j r_hat_ij, sum_k r_hat_ik> = sum_{j,k} cos(theta_ijk)`.
    """

    def __init__(self, hidden_dim: int, num_radial: int) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim

        self.radial_net = nn.Sequential(
            nn.Linear(num_radial, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )

        self.scalar_msg_net = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )

        # Bias-free linear mixing across feature channels commutes with 3D spatial rotations
        self.vec_proj_u = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.vec_proj_v = nn.Linear(hidden_dim, hidden_dim, bias=False)

        self.update_net = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3 * hidden_dim),
        )

    def forward(
        self,
        h: torch.Tensor,
        v: torch.Tensor,
        edge_index: torch.Tensor,
        rbf: torch.Tensor,
        r_hat_ij: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        src, dst = edge_index[0], edge_index[1]

        # 1. Edge message generation
        w_radial = self.radial_net(rbf)
        phi_j = self.scalar_msg_net(h)[dst] * w_radial
        m_scalar, m_vec_gate, m_dir_gate = torch.split(phi_j, self.hidden_dim, dim=-1)

        v_j = v[dst]
        m_vec = v_j * m_vec_gate.unsqueeze(1) + r_hat_ij.unsqueeze(-1) * m_dir_gate.unsqueeze(1)

        # 2. Permutation-invariant scatter sum onto central atom i
        dh_msg = torch.zeros_like(h)
        dv_msg = torch.zeros_like(v)
        dh_msg.index_add_(0, src, m_scalar)
        dv_msg.index_add_(0, src, m_vec)

        h = h + dh_msg
        v = v + dv_msg

        # 3. Intra-atomic many-body angular contraction <U v_i, V v_i>
        u_vec = self.vec_proj_u(v)
        v_vec = self.vec_proj_v(v)

        v_norm = torch.sqrt(torch.sum(v_vec * v_vec, dim=1) + 1e-8)
        update_features = self.update_net(torch.cat([h, v_norm], dim=-1))
        a_ss, a_sv, a_vv = torch.split(update_features, self.hidden_dim, dim=-1)

        inner_uv = torch.sum(u_vec * v_vec, dim=1)
        dh_update = a_ss + a_sv * inner_uv
        dv_update = u_vec * a_vv.unsqueeze(1)

        return h + dh_update, v + dv_update


class EquivariantCrystalMPNN(nn.Module):
    """
    E(3)-Invariant / SO(3)-Equivariant Message-Passing Interatomic Potential.

    Outputs
    -------
    - `energy`: Total crystal potential energy E in eV, shape (B,)
    - `atomic_energies`: Local atomic energy contributions E_i in eV, shape (N,)
    - `forces`: Exact conservative forces F_i = -dE/dr_i in eV/A, shape (N, 3)
    - `stress`: Cauchy / virial stress tensor sigma = (1/Omega) dE/d(epsilon) in eV/A^3, shape (B, 3, 3)
    - `scalar_embeddings`: Final L=0 invariant atomic descriptors h_i^(L), shape (N, F)
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_radial: int = 32,
        num_interactions: int = 3,
        r_cut: float = 5.0,
        max_z: int = 95,
        compute_forces: bool = True,
        compute_stress: bool = False,
        use_repulsive_core: bool = False,
        r_short: float = 1.15,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_radial = num_radial
        self.num_interactions = num_interactions
        self.r_cut = float(r_cut)
        self.compute_forces = compute_forces
        self.compute_stress = compute_stress
        self.use_repulsive_core = use_repulsive_core

        self.atom_embedding = nn.Embedding(max_z, hidden_dim)
        self.atomic_energy_shift = nn.Embedding(max_z, 1)
        nn.init.zeros_(self.atomic_energy_shift.weight)

        self.rbf_layer = GaussianSmearingRBF(r_cut=r_cut, num_radial=num_radial)
        self.interactions = nn.ModuleList(
            [
                EquivariantInteractionBlock(hidden_dim=hidden_dim, num_radial=num_radial)
                for _ in range(num_interactions)
            ]
        )
        self.energy_readout = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.repulsive_core = (
            ShortRangeRepulsiveCore(r_short=r_short) if use_repulsive_core else None
        )

    def set_isolated_atomic_energies(self, e0_dict: Dict[int, float]) -> None:
        """Initialize the per-species reference energy table E_0(Z)."""
        with torch.no_grad():
            for z_num, e0_val in e0_dict.items():
                if 0 <= z_num < self.atomic_energy_shift.num_embeddings:
                    self.atomic_energy_shift.weight[z_num, 0] = float(e0_val)

    def forward(
        self,
        data: CrystalGraphData,
        compute_forces: Optional[bool] = None,
        compute_stress: Optional[bool] = None,
    ) -> Dict[str, torch.Tensor]:
        do_forces = self.compute_forces if compute_forces is None else compute_forces
        do_stress = self.compute_stress if compute_stress is None else compute_stress

        pos = data.pos
        cell = data.cell.unsqueeze(0) if data.cell.dim() == 2 else data.cell
        batch = data.batch if data.batch is not None else torch.zeros_like(data.z)
        num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1

        if do_forces and not pos.requires_grad:
            pos = pos.clone().detach().requires_grad_(True)

        strain: Optional[torch.Tensor] = None
        if do_stress:
            strain = torch.zeros(
                (num_graphs, 3, 3), dtype=pos.dtype, device=pos.device, requires_grad=True
            )
            sym_strain = 0.5 * (strain + strain.transpose(1, 2))
            eye = torch.eye(3, dtype=pos.dtype, device=pos.device).unsqueeze(0)
            deform_per_graph = eye + sym_strain
            active_pos = torch.bmm(pos.unsqueeze(1), deform_per_graph[batch]).squeeze(1)
            active_cell = torch.bmm(cell, deform_per_graph)
        else:
            active_pos = pos
            active_cell = cell

        _, d_ij, r_hat_ij = compute_differentiable_edge_vectors(
            pos=active_pos,
            cell=active_cell,
            edge_index=data.edge_index,
            cell_shifts=data.cell_shifts,
            batch=batch,
        )

        rbf, _ = self.rbf_layer(d_ij)
        h = self.atom_embedding(data.z)
        v = torch.zeros((h.size(0), 3, self.hidden_dim), dtype=pos.dtype, device=pos.device)

        for block in self.interactions:
            h, v = block(h=h, v=v, edge_index=data.edge_index, rbf=rbf, r_hat_ij=r_hat_ij)

        e_atomic = self.atomic_energy_shift(data.z).squeeze(-1) + self.energy_readout(h).squeeze(-1)
        if self.repulsive_core is not None:
            e_atomic = e_atomic + self.repulsive_core(d_ij, data.edge_index, h.size(0))

        total_energy = torch.zeros(num_graphs, dtype=pos.dtype, device=pos.device)
        total_energy.index_add_(0, batch, e_atomic)

        output: Dict[str, torch.Tensor] = {
            "energy": total_energy,
            "atomic_energies": e_atomic,
            "scalar_embeddings": h,
        }

        if do_forces or do_stress:
            grad_targets = [pos] if do_forces else []
            if do_stress and strain is not None:
                grad_targets.append(strain)

            grads = torch.autograd.grad(
                outputs=total_energy.sum(),
                inputs=grad_targets,
                create_graph=self.training,
                retain_graph=self.training,
            )

            idx = 0
            if do_forces:
                output["forces"] = -grads[idx]
                idx += 1
            if do_stress and strain is not None:
                grad_strain = grads[idx]
                volumes = torch.abs(torch.linalg.det(cell)).clamp(min=1e-6).view(-1, 1, 1)
                output["stress"] = grad_strain / volumes

        return output
