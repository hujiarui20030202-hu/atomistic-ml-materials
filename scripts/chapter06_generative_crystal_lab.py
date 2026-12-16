#!/usr/bin/env python3
"""
Chapter 6 Guided Laboratory: Torus Riemannian Flow Matching & Convex Hull Stability
===================================================================================
Run this script to explore Inverse Materials Design end-to-end:
  1. Why fractional coordinates live on the periodic 3-torus T^3 = [0, 1)^3 and how
     geodesic torus wrapping finds shortest paths across unit-cell boundaries.
  2. Training a PeriodicCrystalFlowNet via Conditional Riemannian Flow Matching on
     BaTiO3 perovskite structures and generating brand-new candidate crystals from
     pure uniform noise F_0 ~ U([0, 1)^3) via midpoint ODE integration!
  3. Relaxing generated crystals and constructing the BaO - TiO2 Binary Convex Hull
     to compute Energy Above Hull (E_hull in meV/atom) and classify thermodynamic
     stability vs. metastability!

Usage:
    .venv/bin/python scripts/chapter06_generative_crystal_lab.py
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
    compute_analytical_morse_energy_and_forces,
    generate_synthetic_perovskite_dataset,
)
from src.generative.crystal_flow_matching import (
    PeriodicCrystalFlowNet,
    PhaseEntry,
    compute_binary_convex_hull,
    sample_crystal_structures_ode,
    torus_geodesic_displacement,
    train_crystal_flow_matching,
)


def main() -> None:
    torch.manual_seed(42)
    print("=" * 84)
    print(" CHAPTER 6 LAB: Riemannian Flow Matching on T^3 & Thermodynamic Convex Hull (E_hull)")
    print("=" * 84)

    # 1. Demonstrate Periodic Torus Geodesic Displacement vs Naive Euclidean Difference
    f_a = torch.tensor([[0.05, 0.50, 0.92]])
    f_b = torch.tensor([[0.95, 0.50, 0.04]])
    euclid_diff = (f_b - f_a).tolist()[0]
    torus_diff = torus_geodesic_displacement(f_a, f_b).tolist()[0]
    print("\n[Experiment 6.1] Shortest Geodesic Path Across Periodic Unit-Cell Boundaries on T^3")
    print(f"  Fractional site A : {f_a.tolist()[0]} | Fractional site B : {f_b.tolist()[0]}")
    print(f"  Naive Euclidean (B - A)  : {[round(x, 3) for x in euclid_diff]}  (wrongly crosses whole cell!)")
    print(f"  Wrapped Torus Geodesic u : {[round(x, 3) for x in torus_diff]}  (shortest boundary-crossing path!)")

    # 2. Train PeriodicCrystalFlowNet on low-noise BaTiO3 perovskite structures
    train_crystals = generate_synthetic_perovskite_dataset(
        num_frames=24, thermal_noise_std=0.025, strain_std=0.005, seed=7
    )
    flow_net = PeriodicCrystalFlowNet(hidden_dim=64, num_layers=3, num_fourier_freqs=4)
    losses = train_crystal_flow_matching(flow_net, train_crystals, epochs=60, lr=4e-3)
    print("\n[Experiment 6.2] Conditional Riemannian Flow Matching Training on T^3")
    print(f"  Flow Matching Velocity MSE: Epoch 1 = {losses[0]:.5f} -> Epoch 60 = {losses[-1]:.5f}")

    # 3. Sample 4 candidate crystals from pure random torus noise F_0 ~ Uniform([0,1)^3)
    template = train_crystals[0]
    target_epa = float(template.y_energy.item()) / template.z.numel()
    generated_crystals = sample_crystal_structures_ode(
        flow_net,
        z_template=template.z,
        cell_template=template.cell.squeeze(0),
        target_prop=target_epa,
        num_samples=4,
        num_ode_steps=40,
    )

    # Evaluate oracle energy before & after simple coordinate gradient relaxation
    gen_energies_epa = []
    for idx, g_cand in enumerate(generated_crystals):
        pos = g_cand.pos.detach().clone()
        cell_2d = g_cand.cell.squeeze(0).detach()
        e_init, _, _ = compute_analytical_morse_energy_and_forces(g_cand.z, pos, cell_2d)
        # 35 steps of damped force relaxation on the generated candidate
        for _ in range(35):
            e_curr, f_curr, _ = compute_analytical_morse_energy_and_forces(g_cand.z, pos, cell_2d)
            step = torch.clamp(0.04 * f_curr, -0.10, 0.10)
            pos = pos + step
        e_final, f_final, _ = compute_analytical_morse_energy_and_forces(g_cand.z, pos, cell_2d)
        epa = float(e_final.item()) / g_cand.z.numel()
        gen_energies_epa.append(epa)
        print(
            f"  Generated Candidate #{idx+1}: Unrelaxed E = {float(e_init.item())/5:.3f} eV/at -> "
            f"Relaxed E = {epa:.3f} eV/at (max |F| = {f_final.norm(dim=-1).max().item():.3f} eV/A)"
        )

    # 4. Binary Compositional Convex Hull Analysis (BaO [x=0] -- TiO2 [x=1], with BaTiO3 at x=0.5)
    gt_batio3_epa = min(float(g.y_energy.item()) / g.z.numel() for g in train_crystals)
    # Construct illustrative competing binary oxide phase diagram anchored around our ground-state energy
    phase_pool = [
        PhaseEntry(name="BaO (x=0.00)", x_fraction=0.0, energy_per_atom_eV=gt_batio3_epa + 0.42),
        PhaseEntry(name="Ba2TiO4 (x=0.33)", x_fraction=1.0 / 3.0, energy_per_atom_eV=gt_batio3_epa + 0.11),
        PhaseEntry(name="BaTiO3-GroundState (x=0.50)", x_fraction=0.50, energy_per_atom_eV=gt_batio3_epa),
        PhaseEntry(name="BaTi2O5 (x=0.67)", x_fraction=2.0 / 3.0, energy_per_atom_eV=gt_batio3_epa + 0.09),
        PhaseEntry(name="TiO2 (x=1.00)", x_fraction=1.0, energy_per_atom_eV=gt_batio3_epa + 0.30),
    ]
    for idx, epa in enumerate(gen_energies_epa):
        phase_pool.append(
            PhaseEntry(name=f"Generated-BaTiO3-#{idx+1}", x_fraction=0.50, energy_per_atom_eV=epa)
        )

    evaluated_phases, hull_vertices = compute_binary_convex_hull(phase_pool)

    print("\n[Experiment 6.3] Binary Phase Diagram & Convex Hull Screening (BaO - TiO2)")
    print(f"  {'Phase Name':<28} | {'x':>5} | {'E_form (eV/at)':>14} | {'E_hull (meV/at)':>15} | {'Status'}")
    print("  " + "-" * 78)
    for p in evaluated_phases:
        if p.is_on_hull:
            status = "STABLE (On Hull)"
        elif p.e_hull_meV_per_atom <= 50.0:
            status = "Metastable (<=50 meV)"
        else:
            status = "Unstable (>50 meV)"
        print(
            f"  {p.name:<28} | {p.x_fraction:5.2f} | {p.formation_energy_eV_per_atom:+14.4f} | "
            f"{p.e_hull_meV_per_atom:15.2f} | {status}"
        )

    # Save Convex Hull Figure
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    hx = [h.x_fraction for h in hull_vertices]
    hy = [h.formation_energy_eV_per_atom for h in hull_vertices]
    ax.plot(hx, hy, "k-o", lw=2.2, label="0 K Convex Hull")

    for p in evaluated_phases:
        if p.name.startswith("Generated"):
            ax.scatter(
                [p.x_fraction],
                [p.formation_energy_eV_per_atom],
                color="crimson",
                marker="*",
                s=130,
                zorder=5,
                label="Flow-Generated Polymorphs" if p.name.endswith("#1") else None,
            )
    ax.set_xlabel(r"Composition Fraction $x$ in $(1-x)\,\mathrm{BaO} + x\,\mathrm{TiO_2}$")
    ax.set_ylabel(r"Formation Energy $\Delta E_{\mathrm{form}}$ (eV / atom)")
    ax.set_title("Thermodynamic Convex Hull & Generated Crystal Screening")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plot_path = out_dir / "chapter06_convex_hull.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f"\n[Saved Figure] {plot_path}")
    print("=" * 84)


if __name__ == "__main__":
    main()
