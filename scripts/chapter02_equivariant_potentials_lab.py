#!/usr/bin/env python3
"""
Chapter 2 Guided Laboratory: E(3) Symmetry, Angular Degeneracy & Conservative Forces
====================================================================================
Run this script to explore:
  1. Why a 1-hop distance-only Invariant GNN (SchNet baseline) is completely blind to
     bond angles theta_ijk when neighbor distances d_ij are fixed!
  2. How L=1 Equivariant Vector Channels + Inner-Product Contractions (<U v_i, V v_i>)
     immediately resolve bond-angle differences while remaining strictly O(3)-invariant.
  3. Machine-precision verification of SO(3) force/stress equivariance and exact
     agreement between autograd conservative forces (-dE/dr) and finite differences.

Usage:
    .venv/bin/python scripts/chapter02_equivariant_potentials_lab.py
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.crystal_graph import build_periodic_crystal_graph, generate_synthetic_perovskite_dataset
from src.models.crystal_gnn import EquivariantCrystalMPNN, InvariantCrystalGNN


def build_angular_degeneracy_pair(angle_deg_a: float = 90.0, angle_deg_b: float = 180.0):
    """
    Construct two triatomic molecules (O - Ti - O) inside a large box where BOTH
    Ti-O bond lengths are fixed at exactly d = 1.95 A, and r_cut = 2.50 A so the
    two oxygen atoms do NOT directly share an edge with each other.
      - Configuration A: 90-degree bent geometry
      - Configuration B: 180-degree linear geometry
    """
    dtype = torch.float64
    z = torch.tensor([22, 8, 8], dtype=torch.long)  # Central Ti (0), O1 (1), O2 (2)
    cell = torch.eye(3, dtype=dtype) * 20.0
    d_bond = 1.95
    r_cut = 2.50  # Covers Ti-O (1.95 A) but excludes O-O (2.76 A at 90 deg, 3.90 A at 180 deg)

    def make_graph(deg: float):
        rad = math.radians(deg)
        pos = torch.tensor(
            [
                [10.0, 10.0, 10.0],
                [10.0 + d_bond, 10.0, 10.0],
                [10.0 + d_bond * math.cos(rad), 10.0 + d_bond * math.sin(rad), 10.0],
            ],
            dtype=dtype,
        )
        return build_periodic_crystal_graph(z=z, pos=pos, cell=cell, r_cut=r_cut)

    return make_graph(angle_deg_a), make_graph(angle_deg_b), r_cut


def main() -> None:
    torch.manual_seed(7)
    print("=" * 82)
    print(" CHAPTER 2 LAB: Invariant vs. Equivariant Angular Physics & Autograd Mechanics")
    print("=" * 82)

    # 1. Angular Degeneracy Experiment (90 deg bent vs 180 deg linear O-Ti-O)
    g_90, g_180, r_cut = build_angular_degeneracy_pair(90.0, 180.0)

    inv_gnn = InvariantCrystalGNN(hidden_dim=32, num_interactions=2, r_cut=r_cut).to(torch.float64)
    eq_gnn = EquivariantCrystalMPNN(hidden_dim=32, num_interactions=2, r_cut=r_cut).to(torch.float64)
    inv_gnn.eval()
    eq_gnn.eval()

    e_inv_90 = inv_gnn(g_90, compute_forces=False)["energy"].item()
    e_inv_180 = inv_gnn(g_180, compute_forces=False)["energy"].item()

    e_eq_90 = eq_gnn(g_90, compute_forces=False)["energy"].item()
    e_eq_180 = eq_gnn(g_180, compute_forces=False)["energy"].item()

    print("\n[Experiment 2.1] Angular Expressivity Test: 90° Bent vs. 180° Linear O-Ti-O")
    print("  (Both structures have identical Ti-O bond lengths d = 1.95 A within r_cut = 2.50 A)")
    print(f"  Distance-Only Invariant GNN |E(90°) - E(180°)| : {abs(e_inv_90 - e_inv_180):.3e} eV  <-- BLIND TO BOND ANGLE!")
    print(f"  L=0/L=1 Equivariant MPNN    |E(90°) - E(180°)| : {abs(e_eq_90 - e_eq_180):.3e} eV  <-- RESOLVES cos(theta)!")

    # 2. Exact SO(3) Equivariance Check on Periodic Perovskite
    sample = generate_synthetic_perovskite_dataset(num_frames=1, r_cut=5.0, dtype=torch.float64)[0]
    model = EquivariantCrystalMPNN(
        hidden_dim=32, num_interactions=3, r_cut=5.0, compute_forces=True, compute_stress=True
    ).to(torch.float64)
    model.eval()

    out_orig = model(sample)
    q, _ = torch.linalg.qr(torch.randn(3, 3, dtype=torch.float64))
    if torch.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    shift = torch.tensor([[1.4, -0.9, 2.3]], dtype=torch.float64)

    g_rot = build_periodic_crystal_graph(
        z=sample.z,
        pos=sample.pos.detach() @ q.T + shift,
        cell=sample.cell.squeeze(0).detach() @ q.T,
        r_cut=5.0,
    )
    out_rot = model(g_rot)

    de = abs(out_rot["energy"].item() - out_orig["energy"].item())
    df = torch.max(torch.abs(out_rot["forces"] - out_orig["forces"] @ q.T)).item()
    ds = torch.max(
        torch.abs(out_rot["stress"].squeeze(0) - q @ out_orig["stress"].squeeze(0) @ q.T)
    ).item()

    print("\n[Experiment 2.2] Exact 64-Bit Group Symmetry Verification under Rigid 3D Rotation + Translation")
    print(f"  Scalar Energy Invariance Error |E(R r + t) - E(r)|         : {de:.3e} eV")
    print(f"  Vector Force Equivariance Error ||F(R r) - R F(r)||_max    : {df:.3e} eV/A")
    print(f"  Rank-2 Virial Stress Error ||sigma' - R sigma R^T||_max    : {ds:.3e} eV/A^3")

    # 3. Conservative Force Check vs Central Finite Differences
    eps = 1e-5
    base_pos = sample.pos.detach().clone()
    f_auto = out_orig["forces"].detach()
    pos_p = base_pos.clone()
    pos_m = base_pos.clone()
    pos_p[1, 2] += eps
    pos_m[1, 2] -= eps
    ep = model(
        build_periodic_crystal_graph(sample.z, pos_p, sample.cell.squeeze(0), r_cut=5.0),
        compute_forces=False,
    )["energy"].item()
    em = model(
        build_periodic_crystal_graph(sample.z, pos_m, sample.cell.squeeze(0), r_cut=5.0),
        compute_forces=False,
    )["energy"].item()
    f_fd_ti_z = -(ep - em) / (2.0 * eps)

    print("\n[Experiment 2.3] Conservative Force Identity F = -nabla E on Ti z-coordinate")
    print(f"  Analytical Autograd Force F_{{Ti, z}}       : {f_auto[1, 2].item():+.8f} eV/A")
    print(f"  Central Finite-Difference -[E(+e)-E(-e)]/2e: {f_fd_ti_z:+.8f} eV/A")
    print(f"  Discrepancy                                : {abs(f_auto[1, 2].item() - f_fd_ti_z):.3e} eV/A")
    print("=" * 82)


if __name__ == "__main__":
    main()
