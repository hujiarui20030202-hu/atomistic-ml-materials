"""
Chapters 1 & 2 Verification Suite: Periodic Multi-Graphs, E(3)/SO(3) Group Symmetry,
Angular Expressivity, and Conservative Autograd Mechanics
====================================================================================
Run via:
    .venv/bin/pytest tests/test_equivariance_and_forces.py -v
"""

from __future__ import annotations

import math
import torch

from src.data.crystal_graph import (
    CrystalGraphData,
    build_periodic_crystal_graph,
    compute_radial_distribution_function,
    generate_synthetic_perovskite_dataset,
)
from src.models.crystal_gnn import EquivariantCrystalMPNN, InvariantCrystalGNN


def _random_so3_rotation_matrix(seed: int = 123, dtype: torch.dtype = torch.float64) -> torch.Tensor:
    """Generate an exact 3x3 proper rotation matrix R in SO(3) (det(R) = +1) via QR."""
    gen = torch.Generator().manual_seed(seed)
    rand_mat = torch.randn((3, 3), generator=gen, dtype=dtype)
    q_mat, r_mat = torch.linalg.qr(rand_mat)
    d_diag = torch.diagonal(r_mat)
    ph = d_diag / torch.abs(d_diag)
    q_mat = q_mat * ph.unsqueeze(0)
    if torch.linalg.det(q_mat) < 0:
        q_mat[:, 0] = -q_mat[:, 0]
    return q_mat


def test_periodic_boundary_condition_supercell_invariance() -> None:
    """
    Verify that a primitive cubic cell of lattice constant a = 4.0 A with r_cut = 4.5 A
    correctly finds all 6 periodic self-image neighbors across unit-cell faces, and that
    g(r) produces non-negative pair correlation densities.
    """
    dtype = torch.float64
    z = torch.tensor([22], dtype=torch.long)
    pos = torch.tensor([[0.0, 0.0, 0.0]], dtype=dtype)
    cell = torch.eye(3, dtype=dtype) * 4.0

    graph = build_periodic_crystal_graph(z=z, pos=pos, cell=cell, r_cut=4.5)
    assert graph.edge_index.size(1) == 6
    r_bins, g_r = compute_radial_distribution_function([graph], r_max=4.5, num_bins=20)
    assert len(r_bins) == 20 and (g_r >= 0.0).all()


def test_angular_expressivity_equivariant_vs_invariant() -> None:
    """
    Verify that for two triatomic O-Ti-O configurations with identical Ti-O bond lengths
    (d = 1.95 A) and r_cut = 2.50 A (no direct O-O edge), a distance-only InvariantCrystalGNN
    predicts the exact same energy for 90 deg vs 180 deg, whereas EquivariantCrystalMPNN
    resolves the bond-angle difference via L=1 inner-product contractions.
    """
    torch.manual_seed(11)
    dtype = torch.float64
    z = torch.tensor([22, 8, 8], dtype=torch.long)
    cell = torch.eye(3, dtype=dtype) * 20.0
    d_bond, r_cut = 1.95, 2.50

    pos_90 = torch.tensor(
        [[10.0, 10.0, 10.0], [10.0 + d_bond, 10.0, 10.0], [10.0, 10.0 + d_bond, 10.0]],
        dtype=dtype,
    )
    pos_180 = torch.tensor(
        [[10.0, 10.0, 10.0], [10.0 + d_bond, 10.0, 10.0], [10.0 - d_bond, 10.0, 10.0]],
        dtype=dtype,
    )
    g_90 = build_periodic_crystal_graph(z, pos_90, cell, r_cut=r_cut)
    g_180 = build_periodic_crystal_graph(z, pos_180, cell, r_cut=r_cut)

    inv_model = InvariantCrystalGNN(hidden_dim=32, num_interactions=2, r_cut=r_cut).to(dtype)
    eq_model = EquivariantCrystalMPNN(hidden_dim=32, num_interactions=2, r_cut=r_cut).to(dtype)
    inv_model.eval()
    eq_model.eval()

    diff_inv = abs(
        inv_model(g_90, compute_forces=False)["energy"].item()
        - inv_model(g_180, compute_forces=False)["energy"].item()
    )
    diff_eq = abs(
        eq_model(g_90, compute_forces=False)["energy"].item()
        - eq_model(g_180, compute_forces=False)["energy"].item()
    )
    assert diff_inv < 1e-12, f"Expected distance-only model to be blind to angle, got {diff_inv}"
    assert diff_eq > 1e-5, f"Expected equivariant model to resolve bond angle, got {diff_eq}"


def test_translation_and_so3_rotation_equivariance() -> None:
    """
    Verify exact 64-bit E(3) energy invariance, SO(3) force equivariance, and rank-2
    virial stress tensor transformation under arbitrary 3D rotation + translation.
    """
    torch.manual_seed(7)
    dtype = torch.float64
    graph_orig = generate_synthetic_perovskite_dataset(num_frames=1, r_cut=5.0, dtype=dtype)[0]

    model = EquivariantCrystalMPNN(
        hidden_dim=32,
        num_radial=16,
        num_interactions=3,
        r_cut=5.0,
        compute_forces=True,
        compute_stress=True,
    ).to(dtype=dtype)
    model.eval()

    out_orig = model(graph_orig)
    rot_mat = _random_so3_rotation_matrix(seed=99, dtype=dtype)
    translation = torch.tensor([[1.73, -2.41, 0.89]], dtype=dtype)

    graph_rot = build_periodic_crystal_graph(
        z=graph_orig.z,
        pos=graph_orig.pos.detach() @ rot_mat.T + translation,
        cell=graph_orig.cell.squeeze(0).detach() @ rot_mat.T,
        r_cut=5.0,
    )
    out_rot = model(graph_rot)

    assert torch.abs(out_rot["energy"] - out_orig["energy"]).item() < 1e-10
    assert torch.max(torch.abs(out_rot["forces"] - out_orig["forces"] @ rot_mat.T)).item() < 1e-9
    s_orig = out_orig["stress"].squeeze(0)
    s_rot = out_rot["stress"].squeeze(0)
    assert torch.max(torch.abs(s_rot - rot_mat @ s_orig @ rot_mat.T)).item() < 1e-9


def test_analytical_autograd_forces_match_central_finite_differences() -> None:
    """
    Verify across all 3N Cartesian coordinates that analytical autograd forces
    F = -dE/dr match numerical central finite differences to < 1e-7 eV/A.
    """
    torch.manual_seed(42)
    dtype = torch.float64
    eps = 1e-5

    base_graph = generate_synthetic_perovskite_dataset(num_frames=1, r_cut=4.8, dtype=dtype)[0]
    model = EquivariantCrystalMPNN(
        hidden_dim=32, num_radial=16, num_interactions=2, r_cut=4.8, compute_forces=True
    ).to(dtype=dtype)
    model.eval()

    f_autograd = model(base_graph, compute_forces=True)["forces"].detach()
    f_fd = torch.zeros_like(f_autograd)
    base_pos = base_graph.pos.detach().clone()
    base_cell = base_graph.cell.squeeze(0).detach()

    for atom_idx in range(base_pos.size(0)):
        for cart_dim in range(3):
            for sign, mult in ((+1.0, 1.0), (-1.0, -1.0)):
                pos_pert = base_pos.clone()
                pos_pert[atom_idx, cart_dim] += sign * eps
                g_pert = CrystalGraphData(
                    z=base_graph.z,
                    pos=pos_pert,
                    cell=base_cell.unsqueeze(0),
                    edge_index=base_graph.edge_index,
                    cell_shifts=base_graph.cell_shifts,
                    batch=base_graph.batch,
                    num_atoms=base_graph.num_atoms,
                )
                e_val = model(g_pert, compute_forces=False)["energy"].item()
                f_fd[atom_idx, cart_dim] -= mult * e_val / (2.0 * eps)

    assert torch.max(torch.abs(f_autograd - f_fd)).item() < 1e-7
