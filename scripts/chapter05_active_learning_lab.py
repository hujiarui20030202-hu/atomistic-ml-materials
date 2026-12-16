#!/usr/bin/env python3
"""
Chapter 5 Guided Laboratory: Short-Range Repulsion, Committee UQ & Active Learning
==================================================================================
Run this script to explore:
  1. Why unconstrained neural potentials can collapse at short bond distances r < 1.1 A,
     and how adding an analytical ZBL-style ShortRangeRepulsiveCore restores Pauli repulsion.
  2. Query-by-Committee epistemic uncertainty sigma_F on In-Distribution (low-T) vs.
     Out-of-Distribution (high-T / highly strained) crystal configurations.
  3. One full Closed-Loop Active Learning cycle that automatically acquires the most
     uncertain OOD configurations, queries the reference DFT/Morse oracle, retrains the
     committee, and dramatically lowers OOD force error!

Usage:
    .venv/bin/python scripts/chapter05_active_learning_lab.py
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

from src.active_learning.committee_and_al import (
    MLIPCommittee,
    evaluate_committee_metrics,
    run_active_learning_iteration,
    train_committee,
)
from src.data.crystal_graph import build_periodic_crystal_graph, generate_synthetic_perovskite_dataset
from src.models.crystal_gnn import EquivariantCrystalMPNN


def main() -> None:
    torch.manual_seed(42)
    print("=" * 84)
    print(" CHAPTER 5 LAB: Short-Range Repulsive Priors, Committee UQ & Active Learning Loop")
    print("=" * 84)

    # 1. Compare short-range dimer compression (d = 0.75 A) with vs. without ShortRangeRepulsiveCore
    z_dimer = torch.tensor([8, 8], dtype=torch.long)
    cell_box = torch.eye(3) * 15.0
    pos_compressed = torch.tensor([[5.0, 5.0, 5.0], [5.75, 5.0, 5.0]])  # 0.75 A compressed O-O!
    g_comp = build_periodic_crystal_graph(z_dimer, pos_compressed, cell_box, r_cut=5.0)

    m_plain = EquivariantCrystalMPNN(hidden_dim=32, use_repulsive_core=False)
    m_repul = EquivariantCrystalMPNN(hidden_dim=32, use_repulsive_core=True, r_short=1.15)
    # Match weights so only the physical core prior differs
    m_repul.load_state_dict(m_plain.state_dict(), strict=False)

    f_plain = m_plain(g_comp)["forces"][1, 0].item()
    f_repul = m_repul(g_comp)["forces"][1, 0].item()
    print("\n[Experiment 5.1] Short-Range Pauli Repulsion Prior on Compressed O-O Dimer (d = 0.75 A)")
    print(f"  Force F_x on right atom WITHOUT Repulsive Core : {f_plain:+.3f} eV/A (unconstrained!)")
    print(f"  Force F_x on right atom WITH    Repulsive Core : {f_repul:+.3f} eV/A (strong +x repulsion!)")

    # 2. Train initial 3-member committee ONLY on low-temperature near-equilibrium data
    low_t_train = generate_synthetic_perovskite_dataset(
        num_frames=12, thermal_noise_std=0.02, strain_std=0.003, seed=10
    )
    low_t_eval = generate_synthetic_perovskite_dataset(
        num_frames=10, thermal_noise_std=0.02, strain_std=0.003, seed=11
    )
    # Out-of-distribution high-temperature + high-strain exploration pool & held-out OOD test set
    ood_candidates = generate_synthetic_perovskite_dataset(
        num_frames=20, thermal_noise_std=0.16, strain_std=0.045, seed=20
    )
    ood_test = generate_synthetic_perovskite_dataset(
        num_frames=12, thermal_noise_std=0.16, strain_std=0.045, seed=21
    )

    committee = MLIPCommittee(num_members=3, hidden_dim=48, num_interactions=2, r_cut=5.0)
    train_committee(committee, low_t_train, epochs=22, batch_size=4)

    id_before = evaluate_committee_metrics(committee, low_t_eval)
    ood_before = evaluate_committee_metrics(committee, ood_test)

    print("\n[Experiment 5.2] Epistemic Uncertainty Before Active Learning (Trained on Low-T Seed Only)")
    print(
        f"  In-Distribution (Low-T)  -> Force MAE: {id_before['force_mae_meV_per_A']:6.2f} meV/A | "
        f"Committee max sigma_F: {id_before['mean_max_sigma_meV_per_A']:6.2f} meV/A"
    )
    print(
        f"  Out-of-Distrib  (High-T) -> Force MAE: {ood_before['force_mae_meV_per_A']:6.2f} meV/A | "
        f"Committee max sigma_F: {ood_before['mean_max_sigma_meV_per_A']:6.2f} meV/A"
    )

    # Record per-structure uncertainty vs true error across combined ID + OOD test frames
    combined_eval = low_t_eval + ood_test
    sigmas_before, errs_before = [], []
    committee.eval()
    for g in combined_eval:
        out = committee(g)
        sigmas_before.append(float(out["max_force_sigma"].item()) * 1000.0)
        err = torch.linalg.norm(out["forces"].detach() - g.y_forces, dim=-1).max().item() * 1000.0
        errs_before.append(err)

    # 3. Run Closed-Loop Active Learning Iteration (acquire top 8 uncertain frames from ood_candidates)
    updated_pool, al_info = run_active_learning_iteration(
        committee=committee,
        train_pool=low_t_train,
        candidate_unlabeled_frames=ood_candidates,
        max_acquisitions=8,
        sigma_low=0.02,
        sigma_high=5.0,
        retrain_epochs=40,
    )
    ood_after = evaluate_committee_metrics(committee, ood_test)

    print("\n[Experiment 5.3] Closed-Loop Active Learning Result (Acquired Top-8 Uncertain OOD Frames)")
    print(f"  Candidate Regime Classification : {al_info['regime_counts']}")
    print(f"  Training Pool Expanded          : {len(low_t_train)} -> {len(updated_pool)} structures")
    print(
        f"  OOD High-T Test Force MAE       : {ood_before['force_mae_meV_per_A']:.2f} -> "
        f"{ood_after['force_mae_meV_per_A']:.2f} meV/A"
    )
    print(
        f"  OOD Epistemic max sigma_F       : {ood_before['mean_max_sigma_meV_per_A']:.2f} -> "
        f"{ood_after['mean_max_sigma_meV_per_A']:.2f} meV/A"
    )

    # Plot Uncertainty Calibration & Active Learning Error Reduction
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))

    axes[0].scatter(sigmas_before[:10], errs_before[:10], color="royalblue", label="Low-T (In-Dist)", s=35)
    axes[0].scatter(sigmas_before[10:], errs_before[10:], color="crimson", label="High-T (OOD)", s=35)
    axes[0].set_xlabel(r"Committee Uncertainty $\sigma_{F,\max}$ (meV/$\mathrm{\AA}$)")
    axes[0].set_ylabel(r"True Max Force Error (meV/$\mathrm{\AA}$)")
    axes[0].set_title("Epistemic Uncertainty vs. True Force Error")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    bars_x = ["Before AL\n(12 Low-T frames)", "After AL Round 1\n(+8 OOD frames)"]
    bars_f = [ood_before["force_mae_meV_per_A"], ood_after["force_mae_meV_per_A"]]
    bars_s = [ood_before["mean_max_sigma_meV_per_A"], ood_after["mean_max_sigma_meV_per_A"]]
    xpos = np.arange(2)
    axes[1].bar(xpos - 0.17, bars_f, width=0.32, label="OOD Force MAE", color="teal")
    axes[1].bar(xpos + 0.17, bars_s, width=0.32, label=r"Committee $\sigma_{F,\max}$", color="goldenrod")
    axes[1].set_xticks(xpos)
    axes[1].set_xticklabels(bars_x)
    axes[1].set_ylabel(r"meV / $\mathrm{\AA}$")
    axes[1].set_title("Active Learning Healing of High-T PES")
    axes[1].legend()
    axes[1].grid(axis="y", alpha=0.3)

    fig.tight_layout()
    plot_path = out_dir / "chapter05_active_learning.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f"\n[Saved Figure] {plot_path}")
    print("=" * 84)


if __name__ == "__main__":
    main()
