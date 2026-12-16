#!/usr/bin/env python3
"""
Chapter 3 Guided Laboratory: Reference Energies (E_0), Force-Weighted Training & Delta-ML
=========================================================================================
Run this script to explore:
  1. Why subtracting stoichiometric isolated-atom energies E_0(Z) stabilizes multi-element
     training across BaTiO3 perovskites and Ti-C20 fullerenes.
  2. Joint Energy + Force + Virial Stress training with Huber loss and parity plots.
  3. Delta-Machine Learning (Delta-ML): training a lightweight residual correction model
     on top of a coarse baseline potential.

Usage:
    .venv/bin/python scripts/chapter03_dft_finetuning_lab.py --epochs 25
"""

from __future__ import annotations

import argparse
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
    generate_synthetic_doped_fullerene_dataset,
    generate_synthetic_perovskite_dataset,
)
from src.models.crystal_gnn import EquivariantCrystalMPNN, InvariantCrystalGNN
from src.training.loss_and_trainer import (
    EnergyForceStressLoss,
    MLIPTrainer,
    build_delta_learning_dataset,
    estimate_isolated_atomic_energies_lstsq,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Chapter 3 Lab: DFT Training & Delta-Learning")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--r-cut", type=float, default=5.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    torch.manual_seed(42)

    print("=" * 82)
    print(" CHAPTER 3 LAB: Stoichiometric E_0 Regression, Joint E-F-S Training & Delta-ML")
    print("=" * 82)

    perov = generate_synthetic_perovskite_dataset(num_frames=36, r_cut=args.r_cut, seed=42)
    fuller = generate_synthetic_doped_fullerene_dataset(num_frames=24, r_cut=args.r_cut, seed=43)

    train_data = perov[:24] + fuller[:16]
    val_data = perov[24:30] + fuller[16:20]
    test_data = perov[30:] + fuller[20:]

    # 1. Stoichiometric E_0 regression strictly on training split
    e0_dict = estimate_isolated_atomic_energies_lstsq(train_data)
    e0_str = ", ".join(f"Z={z}: {val:.3f} eV" for z, val in e0_dict.items())
    print(f"\n[Step 3.1] Stoichiometric Reference Energies E_0(Z) Fitted on {len(train_data)} Train Crystals:")
    print(f"  {{ {e0_str} }}")

    # 2. Train EquivariantCrystalMPNN with joint Energy + Force + Stress Huber loss
    model = EquivariantCrystalMPNN(
        hidden_dim=64,
        num_radial=32,
        num_interactions=3,
        r_cut=args.r_cut,
        compute_forces=True,
        compute_stress=True,
    )
    model.set_isolated_atomic_energies(e0_dict)

    loss_fn = EnergyForceStressLoss(w_energy=1.0, w_force=25.0, w_stress=2.0, loss_type="huber")
    trainer = MLIPTrainer(model=model, loss_fn=loss_fn, lr=3e-3, epochs=args.epochs)

    pre_m = trainer.evaluate(test_data, batch_size=8)
    print(
        f"\n[Step 3.2] Pre-Training (E_0 Shifted Only) -> "
        f"Energy MAE: {pre_m['energy_mae_meV_per_atom']:.2f} meV/atom | "
        f"Force MAE: {pre_m['force_mae_meV_per_A']:.2f} meV/A"
    )
    print("-" * 82)
    for ep in range(1, args.epochs + 1):
        trainer.train_epoch(train_data, batch_size=8)
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            vm = trainer.evaluate(val_data, batch_size=8)
            print(
                f"  Epoch {ep:2d}/{args.epochs} | Val E MAE: {vm['energy_mae_meV_per_atom']:6.2f} meV/atom | "
                f"Val F MAE: {vm['force_mae_meV_per_A']:6.2f} meV/A | "
                f"Val Stress MAE: {vm['stress_mae_meV_per_A3']:6.2f} meV/A^3"
            )

    post_m = trainer.evaluate(test_data, batch_size=8)
    print("-" * 82)
    print(
        f"[Step 3.3] Trained Equivariant Test Performance -> "
        f"Energy MAE: {post_m['energy_mae_meV_per_atom']:.2f} meV/atom | "
        f"Force MAE: {post_m['force_mae_meV_per_A']:.2f} meV/A"
    )

    # 3. Delta-Machine Learning demonstration: coarse invariant baseline + equivariant residual
    coarse_base = InvariantCrystalGNN(hidden_dim=32, num_interactions=1, r_cut=args.r_cut)
    with torch.no_grad():
        for z_num, e0_val in e0_dict.items():
            coarse_base.atomic_energy_shift.weight[z_num, 0] = float(e0_val)
    base_trainer = MLIPTrainer(
        coarse_base,
        EnergyForceStressLoss(w_energy=1.0, w_force=15.0),
        lr=3e-3,
        epochs=10,
    )
    for _ in range(10):
        base_trainer.train_epoch(train_data, batch_size=8)
    base_test = base_trainer.evaluate(test_data, batch_size=8)

    delta_train = build_delta_learning_dataset(train_data, coarse_base)
    delta_test = build_delta_learning_dataset(test_data, coarse_base)
    delta_model = EquivariantCrystalMPNN(hidden_dim=32, num_interactions=2, r_cut=args.r_cut)
    delta_trainer = MLIPTrainer(
        delta_model,
        EnergyForceStressLoss(w_energy=1.0, w_force=25.0),
        lr=3e-3,
        epochs=15,
    )
    for _ in range(15):
        delta_trainer.train_epoch(delta_train, batch_size=8)
    delta_res = delta_trainer.evaluate(delta_test, batch_size=8)

    print("\n[Step 3.4] Delta-Learning (E_total = E_coarse_baseline + E_equivariant_delta):")
    print(f"  Coarse 1-Layer Invariant Baseline Force MAE : {base_test['force_mae_meV_per_A']:.2f} meV/A")
    print(f"  After Adding Equivariant Delta-ML Residual  : {delta_res['force_mae_meV_per_A']:.2f} meV/A")

    # 4. Generate Force Parity Plot on held-out Test Set
    model.eval()
    f_true_all, f_pred_all = [], []
    for g in test_data:
        out = model(g)
        f_true_all.append(g.y_forces.detach().cpu().numpy().reshape(-1))
        f_pred_all.append(out["forces"].detach().cpu().numpy().reshape(-1))
    ft = np.concatenate(f_true_all)
    fp = np.concatenate(f_pred_all)

    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 5.2))
    ax.scatter(ft, fp, alpha=0.65, s=18, color="teal", label="Test Force Components")
    lims = [min(ft.min(), fp.min()) - 0.1, max(ft.max(), fp.max()) + 0.1]
    ax.plot(lims, lims, "k--", lw=1.5, label="Exact Parity (y = x)")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_xlabel(r"Reference Force $F_{\alpha}$ ($\mathrm{eV/\AA}$)")
    ax.set_ylabel(r"Predicted MLIP Force $\hat{F}_{\alpha}$ ($\mathrm{eV/\AA}$)")
    ax.set_title(f"Test Force Parity (MAE = {post_m['force_mae_meV_per_A']:.1f} meV/A)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    plot_path = out_dir / "chapter03_force_parity.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f"\n[Saved Figure] {plot_path}")
    print("=" * 82)


if __name__ == "__main__":
    main()
