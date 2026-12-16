#!/usr/bin/env python3
"""
Chapter 4 Guided Laboratory: Molecular Dynamics (NVE/NVT), Equation of State & Phonons
======================================================================================
Run this script to explore how a trained neural interatomic potential behaves as a real
condensed-matter physics engine:
  1. Geometry relaxation of a thermally perturbed BaTiO3 unit cell to mechanical equilibrium.
  2. Isotropic volume scan E(V) and Bulk Modulus B_0 [GPa] estimation.
  3. Zone-center (Gamma-point) Harmonic Phonon Spectrum: verifying the 3 zero-frequency
     acoustic modes (translational symmetry!), optical phonon energies [THz, meV], and
     300 K quantum vibrational Helmholtz free energy F_vib(T).
  4. Microcanonical (NVE) energy conservation vs. Langevin Canonical (NVT) thermostatting.

Usage:
    .venv/bin/python scripts/chapter04_dynamics_and_phonons_lab.py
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

from src.data.crystal_graph import generate_synthetic_perovskite_dataset
from src.models.crystal_gnn import EquivariantCrystalMPNN
from src.physics.dynamics_and_phonons import (
    compute_bulk_modulus_eos,
    compute_gamma_phonon_spectrum,
    relax_crystal_positions,
    run_molecular_dynamics,
)
from src.training.loss_and_trainer import (
    EnergyForceStressLoss,
    MLIPTrainer,
    estimate_isolated_atomic_energies_lstsq,
)


def main() -> None:
    torch.manual_seed(42)
    print("=" * 82)
    print(" CHAPTER 4 LAB: Geometry Relaxation, Equation of State, Phonons & NVE/NVT MD")
    print("=" * 82)

    # Train a clean BaTiO3 equivariant potential on 40 strained + thermal frames (including virial stress!)
    train_data = generate_synthetic_perovskite_dataset(
        num_frames=40, r_cut=5.0, thermal_noise_std=0.06, strain_std=0.04, seed=42
    )
    e0 = estimate_isolated_atomic_energies_lstsq(train_data)
    model = EquivariantCrystalMPNN(
        hidden_dim=64,
        num_radial=32,
        num_interactions=3,
        r_cut=5.0,
        compute_forces=True,
        compute_stress=True,
    )
    model.set_isolated_atomic_energies(e0)
    trainer = MLIPTrainer(
        model,
        EnergyForceStressLoss(w_energy=2.0, w_force=30.0, w_stress=20.0, loss_type="huber"),
        lr=3e-3,
        epochs=30,
    )
    for _ in range(30):
        trainer.train_epoch(train_data, batch_size=8)

    # 1. Relax a perturbed crystal structure to local equilibrium
    relaxed_graph, relax_traj = relax_crystal_positions(
        model, train_data[0], max_steps=80, fmax_ev_per_a=0.005
    )
    print("\n[Experiment 4.1] Structural Geometry Relaxation (BaTiO3)")
    print(f"  Initial max atomic force ||F||_max : {relax_traj['max_force'][0]:.4f} eV/A")
    print(f"  Final   max atomic force ||F||_max : {relax_traj['max_force'][-1]:.4f} eV/A ({len(relax_traj['energy'])} steps)")
    print(f"  Potential energy lowered by        : {(relax_traj['energy'][0] - relax_traj['energy'][-1])*1000.0:.2f} meV")

    # 2. Equation of State & Isothermal Bulk Modulus B_0
    eos = compute_bulk_modulus_eos(model, relaxed_graph, strain_range=0.04, num_points=11)
    print("\n[Experiment 4.2] Hydrostatic Equation of State E(V)")
    print(f"  Equilibrium cell volume V_0        : {eos['v0_A3']:.2f} A^3")
    print(f"  Isothermal Bulk Modulus B_0        : {eos['bulk_modulus_GPa']:.2f} GPa")

    # 3. Gamma-Point Harmonic Phonon Spectrum & Quantum Vibrational Free Energy
    phonons = compute_gamma_phonon_spectrum(model, relaxed_graph, displacement_a=0.004, temperature_k=300.0)
    freqs_thz = [round(f, 3) for f in phonons["frequencies_THz"]]
    print("\n[Experiment 4.3] Zone-Center (Gamma) Harmonic Phonon Spectrum (3N = 15 modes)")
    print(f"  3 Translational Acoustic Modes (THz): {[round(x, 4) for x in phonons['acoustic_modes_THz']]}")
    print(f"  All 15 Mode Frequencies (THz)       : {freqs_thz}")
    print(f"  Imaginary Optical Modes (< -0.15)   : {phonons['num_imaginary_optical_modes']} (0 = dynamically stable minimum!)")
    print(f"  Quantum Zero-Point Energy (ZPE)     : {phonons['zero_point_energy_eV']*1000.0:.2f} meV")
    print(f"  Vibrational Free Energy F_vib(300K) : {phonons['helmholtz_free_energy_eV']*1000.0:.2f} meV")

    # 4. NVE vs NVT Molecular Dynamics
    nve_hist = run_molecular_dynamics(
        model, relaxed_graph, num_steps=60, dt_fs=0.5, temperature_k=300.0, ensemble="nve"
    )
    nvt_hist = run_molecular_dynamics(
        model, relaxed_graph, num_steps=60, dt_fs=0.5, temperature_k=300.0, ensemble="nvt"
    )
    n_at = relaxed_graph.z.numel()
    nve_etot = np.array(nve_hist["e_tot"]) / n_at
    nve_std_mev = float(np.std(nve_etot) * 1000.0)
    print("\n[Experiment 4.4] Symplectic NVE vs. Langevin NVT Molecular Dynamics (60 steps, dt=0.5 fs)")
    print(f"  NVE Total Energy Std Fluctuation    : {nve_std_mev:.4f} meV/atom (strictly conserved!)")
    print(f"  NVT Mean Kinetic Temperature        : {np.mean(nvt_hist['temperature_k']):.1f} K (target: 300.0 K)")

    # Diagnostic Figure
    out_dir = PROJECT_ROOT / "outputs"
    out_dir.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))

    steps_t = np.arange(len(nve_etot)) * 0.5
    axes[0].plot(steps_t, (np.array(nve_hist["e_pot"]) - nve_hist["e_pot"][0]) / n_at * 1000, label=r"$\Delta E_{\mathrm{pot}}$ (NVE)", lw=1.8)
    axes[0].plot(steps_t, (np.array(nve_hist["e_kin"]) - nve_hist["e_kin"][0]) / n_at * 1000, label=r"$\Delta E_{\mathrm{kin}}$ (NVE)", lw=1.8)
    axes[0].plot(steps_t, (nve_etot - nve_etot[0]) * 1000, "k--", label=r"$\Delta E_{\mathrm{tot}}$ (Conserved)", lw=2.2)
    axes[0].set_xlabel("Simulation Time (fs)")
    axes[0].set_ylabel("Energy Change (meV / atom)")
    axes[0].set_title("NVE Velocity-Verlet Energy Conservation")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    vols = np.array(eos["volumes_A3"])
    ens = (np.array(eos["energies_eV"]) - eos["e0_eV"]) * 1000.0 / n_at
    axes[1].plot(vols, ens, "o-", color="darkmagenta", lw=2)
    axes[1].axvline(eos["v0_A3"], color="gray", ls=":", label=f"$V_0 = {eos['v0_A3']:.1f}\\,\\mathrm{{\\AA^3}}$")
    axes[1].set_xlabel(r"Unit-Cell Volume $V$ ($\mathrm{\AA^3}$)")
    axes[1].set_ylabel(r"$\Delta E(V)$ (meV / atom)")
    axes[1].set_title(f"Equation of State ($B_0 = {eos['bulk_modulus_GPa']:.1f}$ GPa)")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    plot_path = out_dir / "chapter04_md_and_eos.png"
    fig.savefig(plot_path, dpi=160)
    plt.close(fig)
    print(f"\n[Saved Figure] {plot_path}")
    print("=" * 82)


if __name__ == "__main__":
    main()
