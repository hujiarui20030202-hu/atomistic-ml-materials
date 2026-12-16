"""
Chapters 3, 4, 5 & 6 Verification Suite: Reference Energies, Lattice Dynamics & Phonons,
Repulsive Priors & Committee Active Learning, and Torus Generative Flow Matching
========================================================================================
Run via:
    .venv/bin/pytest tests/test_physics_al_and_generative.py -v
"""

from __future__ import annotations

import numpy as np
import torch

from src.active_learning.committee_and_al import (
    MLIPCommittee,
    classify_frame_uncertainty,
    run_active_learning_iteration,
    train_committee,
)
from src.data.crystal_graph import (
    build_periodic_crystal_graph,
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
from src.models.crystal_gnn import EquivariantCrystalMPNN
from src.physics.dynamics_and_phonons import (
    compute_bulk_modulus_eos,
    compute_gamma_phonon_spectrum,
    relax_crystal_positions,
    run_molecular_dynamics,
)
from src.training.loss_and_trainer import (
    build_delta_learning_dataset,
    estimate_isolated_atomic_energies_lstsq,
)


def test_stoichiometric_e0_and_delta_learning_dataset() -> None:
    """Verify stoichiometric least-squares E_0 solver and conservative Delta-ML residuals."""
    dataset = generate_synthetic_perovskite_dataset(num_frames=8, r_cut=5.0)
    e0 = estimate_isolated_atomic_energies_lstsq(dataset)
    assert set(e0.keys()) == {8, 22, 56}

    base_model = EquivariantCrystalMPNN(hidden_dim=16, num_interactions=1, r_cut=5.0)
    base_model.set_isolated_atomic_energies(e0)
    delta_ds = build_delta_learning_dataset(dataset, base_model)
    assert len(delta_ds) == len(dataset)
    assert delta_ds[0].y_energy is not None and delta_ds[0].y_forces is not None


def test_relaxation_phonons_acoustic_sum_rule_and_nve_conservation() -> None:
    """
    Verify Chapter 4 physics components:
      1. Structural relaxation reduces max atomic force.
      2. Gamma-point phonon spectrum exhibits 3 translational zero-frequency acoustic modes
         (|f_acoustic| < 0.05 THz) as dictated by continuous translation invariance!
      3. NVE Velocity-Verlet Molecular Dynamics conserves total energy.
    """
    torch.manual_seed(7)
    sample = generate_synthetic_perovskite_dataset(num_frames=1, r_cut=5.0)[0]
    model = EquivariantCrystalMPNN(hidden_dim=16, num_interactions=2, r_cut=5.0, use_repulsive_core=True)

    relaxed, traj = relax_crystal_positions(model, sample, max_steps=25, fmax_ev_per_a=0.01)
    assert traj["max_force"][-1] <= traj["max_force"][0] + 1e-6

    eos = compute_bulk_modulus_eos(model, relaxed, strain_range=0.02, num_points=5)
    assert len(eos["volumes_A3"]) == 5 and eos["v0_A3"] > 0.0

    phonons = compute_gamma_phonon_spectrum(model, relaxed, displacement_a=0.003)
    assert len(phonons["frequencies_THz"]) == 15
    for ac_freq in phonons["acoustic_modes_THz"]:
        assert abs(ac_freq) < 0.05, f"Acoustic translational mode should vanish, got {ac_freq} THz"

    nve = run_molecular_dynamics(model, relaxed, num_steps=15, dt_fs=0.25, temperature_k=200.0, ensemble="nve")
    etot_per_atom = np.array(nve["e_tot"]) / 5.0
    assert np.std(etot_per_atom) < 0.01  # < 10 meV/atom fluctuation


def test_short_range_repulsive_core_and_committee_active_learning() -> None:
    """
    Verify Chapter 5 short-range Pauli repulsion and Query-by-Committee Active Learning cycle.
    """
    z = torch.tensor([8, 8], dtype=torch.long)
    cell = torch.eye(3) * 12.0
    pos = torch.tensor([[5.0, 5.0, 5.0], [5.70, 5.0, 5.0]])  # 0.70 A compressed dimer
    g_short = build_periodic_crystal_graph(z, pos, cell, r_cut=5.0)

    m_no_core = EquivariantCrystalMPNN(hidden_dim=16, num_interactions=1, use_repulsive_core=False)
    m_with_core = EquivariantCrystalMPNN(hidden_dim=16, num_interactions=1, use_repulsive_core=True)
    m_with_core.load_state_dict(m_no_core.state_dict(), strict=False)

    # Atom 1 is at +x relative to Atom 0, so repulsive core MUST push Atom 1 strongly in +x
    fx_diff = m_with_core(g_short)["forces"][1, 0].item() - m_no_core(g_short)["forces"][1, 0].item()
    assert fx_diff > 5.0, f"Expected strong positive repulsive core force, got {fx_diff}"

    assert classify_frame_uncertainty(0.01, sigma_low=0.05, sigma_high=0.8) == "trust"
    assert classify_frame_uncertainty(0.20, sigma_low=0.05, sigma_high=0.8) == "acquire"
    assert classify_frame_uncertainty(1.50, sigma_low=0.05, sigma_high=0.8) == "unphysical"

    seed_pool = generate_synthetic_perovskite_dataset(num_frames=6, thermal_noise_std=0.02, seed=1)
    ood_pool = generate_synthetic_perovskite_dataset(num_frames=6, thermal_noise_std=0.15, seed=2)
    committee = MLIPCommittee(num_members=3, hidden_dim=16, num_interactions=1, r_cut=5.0)
    train_committee(committee, seed_pool, epochs=4, batch_size=3)

    new_pool, summary = run_active_learning_iteration(
        committee,
        train_pool=seed_pool,
        candidate_unlabeled_frames=ood_pool,
        max_acquisitions=2,
        sigma_low=0.0,
        sigma_high=10.0,
        retrain_epochs=3,
    )
    assert summary["num_acquired"] == 2
    assert len(new_pool) == 8


def test_torus_flow_matching_and_convex_hull_stability() -> None:
    """
    Verify Chapter 6 periodic torus geodesic wrapping, zero-COM-drift velocity network,
    ODE sampling onto [0, 1)^3, and binary thermodynamic convex-hull E_hull geometry.
    """
    f_a = torch.tensor([[0.05, 0.90, 0.20]])
    f_b = torch.tensor([[0.95, 0.10, 0.50]])
    u = torus_geodesic_displacement(f_a, f_b)
    assert torch.allclose(u, torch.tensor([[-0.10, 0.20, 0.30]]), atol=1e-6)

    crystals = generate_synthetic_perovskite_dataset(num_frames=4, thermal_noise_std=0.02, seed=5)
    flow_net = PeriodicCrystalFlowNet(hidden_dim=24, num_layers=2, num_fourier_freqs=2)
    losses = train_crystal_flow_matching(flow_net, crystals, epochs=5, lr=5e-3)
    assert len(losses) == 5 and np.isfinite(losses[-1])

    samples = sample_crystal_structures_ode(
        flow_net, z_template=crystals[0].z, cell_template=crystals[0].cell.squeeze(0), num_samples=2, num_ode_steps=10
    )
    assert len(samples) == 2 and samples[0].pos.shape == (5, 3)

    entries = [
        PhaseEntry("A", 0.0, -5.0),
        PhaseEntry("AB_stable", 0.5, -5.8),     # E_form = -5.8 - (-5.5) = -0.3 eV/at (On Hull!)
        PhaseEntry("AB_metastable", 0.5, -5.76),# E_hull = +40 meV/at
        PhaseEntry("B", 1.0, -6.0),
    ]
    evaluated, hull = compute_binary_convex_hull(entries)
    by_name = {e.name: e for e in evaluated}
    assert by_name["AB_stable"].is_on_hull and abs(by_name["AB_stable"].e_hull_meV_per_atom) < 1e-6
    assert abs(by_name["AB_metastable"].e_hull_meV_per_atom - 40.0) < 1e-4
    assert len(hull) == 3
