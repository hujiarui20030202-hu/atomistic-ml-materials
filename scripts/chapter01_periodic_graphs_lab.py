#!/usr/bin/env python3
"""
Chapter 1 Guided Laboratory: Periodic Crystals, Reciprocal Heights & Multi-Graphs
=================================================================================
Run this script to explore:
  1. Why naive Minimum Image Convention fails when r_cut > h_perp / 2 in small unit cells.
  2. Coordination shells and directed periodic multi-edges in BaTiO3 perovskite.
  3. Continuity of smooth C^1 cosine cutoff envelopes vs. abrupt step cutoffs.
  4. Pair Correlation / Radial Distribution Function g(r) across thermal trajectories.

Usage:
    .venv/bin/python scripts/chapter01_periodic_graphs_lab.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.crystal_graph import (
    build_periodic_crystal_graph,
    compute_differentiable_edge_vectors,
    compute_max_periodic_offsets,
    compute_perpendicular_cell_heights,
    compute_radial_distribution_function,
    generate_synthetic_perovskite_dataset,
)
from src.models.crystal_gnn import CosineCutoffEnvelope


def main() -> None:
    print("=" * 80)
    print(" CHAPTER 1 LAB: Periodic Crystal Multi-Graphs, Cutoff Smoothness & RDF g(r)")
    print("=" * 80)

    # 1. Inspect a skewed triclinic cell vs. cubic perovskite cell
    skew_cell = torch.tensor(
        [
            [4.0, 0.0, 0.0],
            [2.0, 3.4641, 0.0],  # 60-degree acute angle in ab-plane!
            [0.0, 0.0, 4.0],
        ],
        dtype=torch.float64,
    )
    r_cut = 5.5
    raw_lengths = torch.linalg.norm(skew_cell, dim=-1)
    h_perp = compute_perpendicular_cell_heights(skew_cell)
    n_max = compute_max_periodic_offsets(skew_cell, r_cut=r_cut)

    print("\n[Experiment 1.1] Triclinic Lattice Lengths vs. Perpendicular Slab Heights")
    print(f"  Cutoff radius r_cut            : {r_cut:.2f} A")
    print(f"  Direct vector norms ||a_k||    : {raw_lengths.tolist()}")
    print(f"  Perpendicular heights h_perp_k : {[round(x, 4) for x in h_perp.tolist()]}")
    print(f"  Required supercell bounds n_max: {n_max.tolist()}  (naive ceil(r_cut/||a_k||) would miss corners!)")

    # 2. Periodic self-images and multi-edges in primitive cubic BaTiO3 (a = 4.00 A)
    perovskites = generate_synthetic_perovskite_dataset(
        num_frames=32, r_cut=5.0, thermal_noise_std=0.05
    )
    sample = perovskites[0]
    _, d_ij, _ = compute_differentiable_edge_vectors(
        sample.pos, sample.cell, sample.edge_index, sample.cell_shifts, sample.batch
    )
    self_image_edges = int((sample.edge_index[0] == sample.edge_index[1]).sum().item())

    print("\n[Experiment 1.2] Primitive BaTiO3 Unit Cell (5 atoms, a ≈ 4.00 A, r_cut = 5.00 A)")
    print(f"  Unit-cell volume Omega         : {sample.volume.item():.2f} A^3")
    print(f"  Total directed periodic edges  : {sample.edge_index.size(1)}")
    print(f"  Periodic self-image edges (i=j): {self_image_edges}  (each atom sees its 6 cubic images at ~4.0 A!)")
    print(f"  Shortest bond length d_min     : {d_ij.min().item():.3f} A (Ti-O octahedral bond)")

    # 3. Verify smooth C^1 vanishing of CosineCutoffEnvelope and its derivative at r_cut
    d_grid = torch.linspace(0.5, 6.0, 300, requires_grad=True)
    cutoff_fn = CosineCutoffEnvelope(r_cut=5.0)
    f_vals = cutoff_fn(d_grid)
    df_dd = torch.autograd.grad(f_vals.sum(), d_grid)[0]

    # 4. Radial Distribution Function g(r) across 32 thermal frames
    r_bins, g_of_r = compute_radial_distribution_function(perovskites, r_max=5.5, num_bins=60)
    peak_r = float(r_bins[int(np.argmax(g_of_r))])
    print("\n[Experiment 1.3] Radial Distribution Function g(r) & Cutoff Continuity")
    print(f"  Dominant coordination peak in g(r): r ≈ {peak_r:.2f} A (12-fold Ba-O/O-O shell; Ti-O peak at ~2.0 A)")
    print(f"  Envelope f_cut(r_cut = 5.0 A)    : {cutoff_fn(torch.tensor([5.0])).item():.6f}")

    # Save pedagogical diagnostic plot
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

    axes[0].plot(d_grid.detach().numpy(), f_vals.detach().numpy(), label=r"$f_{\mathrm{cut}}(r)$", lw=2)
    axes[0].plot(d_grid.detach().numpy(), df_dd.detach().numpy(), label=r"$df_{\mathrm{cut}}/dr$", lw=2, ls="--")
    axes[0].axvline(5.0, color="crimson", ls=":", label=r"$r_{\mathrm{cut}} = 5.0\,\mathrm{\AA}$")
    axes[0].set_xlabel(r"Interatomic distance $r$ ($\mathrm{\AA}$)")
    axes[0].set_ylabel("Envelope / Derivative")
    axes[0].set_title("Smooth Cosine Cutoff Envelope & Derivative")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(r_bins, g_of_r, color="navy", lw=2)
    axes[1].set_xlabel(r"Pair separation $r$ ($\mathrm{\AA}$)")
    axes[1].set_ylabel(r"Pair correlation $g(r)$")
    axes[1].set_title(r"Thermal $\mathrm{BaTiO_3}$ Radial Distribution Function")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    plot_path = out_dir / "chapter01_rdf_and_cutoff.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f"\n[Saved Figure] {plot_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
