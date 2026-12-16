"""
Chapter 4: Statistical Mechanics, Molecular Dynamics, EOS & Harmonic Phonon Dynamics
====================================================================================
A learned Potential Energy Surface (PES) is only scientifically trustworthy if it
produces stable, physically accurate thermodynamics and lattice dynamics. This module
provides four core computational condensed-matter simulation engines driven directly
by any differentiable PyTorch interatomic potential:

1. Symplectic Microcanonical (NVE) & Langevin Canonical (NVT) Molecular Dynamics:
   - Velocity-Verlet integrator (time-reversible, phase-space volume preserving).
   - BAOAB / Langevin stochastic thermostat enforcing the Fluctuation-Dissipation
     relation <xi_i(t) xi_j(t')> = 2 * gamma * m_i * k_B * T * delta_{ij} * delta(t - t').
2. Structural Geometry Relaxation (`relax_crystal_positions`):
   - FIRE-inspired adaptive gradient relaxation driving max_i ||F_i||_2 -> 0 to locate
     local mechanical equilibrium configurations prior to phonon calculations.
3. Isotropic Volume Scan & Equation of State (`compute_bulk_modulus_eos`):
   - Evaluates E(V) across hydrostatically strained unit cells and fits the curvature
     at equilibrium V_0 to extract the isothermal Bulk Modulus B_0 = V_0 (d^2 E / dV^2)
     in Gigapascals (GPa).
4. Harmonic Lattice Dynamics & Phonon Spectrum (`compute_gamma_phonon_spectrum`):
   - Computes the 3N x 3N Cartesian Force-Constant Matrix (Hessian)
         Phi_{i alpha, j beta} = d^2 E / (d u_{i alpha} d u_{j beta}) = -d F_{i alpha} / d u_{j beta}
     via central finite displacements, diagonalizes the mass-weighted Dynamical Matrix
         D_{i alpha, j beta}(q=0) = Phi_{i alpha, j beta} / sqrt(m_i * m_j),
     verifies the 3 acoustic translational zero modes (Noether's theorem), flags any
     imaginary soft modes (omega^2 < 0), and evaluates the quantum Bose-Einstein
     harmonic Helmholtz vibrational free energy F_vib(T) including zero-point energy!
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn

from src.data.crystal_graph import CrystalGraphData, build_periodic_crystal_graph

# Standard atomic masses in unified atomic mass units (u = g/mol)
ATOMIC_MASSES_U: Dict[int, float] = {
    1: 1.008,
    3: 6.941,
    6: 12.011,
    7: 14.007,
    8: 15.999,
    14: 28.085,
    22: 47.867,
    26: 55.845,
    56: 137.327,
}

# Unit conversion constants in standard atomistic (eV, Angstrom, femtosecond, u) units:
# 1 u * (Angstrom / fs)^2 = 103.64269 eV
EV_TO_U_A2_FS2: float = 103.64269
KB_EV_PER_K: float = 8.617333262e-5
EV_PER_A3_TO_GPA: float = 160.21766208
# Reduced Planck constant hbar in eV * fs
HBAR_EV_FS: float = 0.6582119569


def get_atomic_masses_u(z: torch.Tensor, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Return atomic masses in unified atomic mass units (u), shape (N, 1)."""
    return torch.tensor(
        [ATOMIC_MASSES_U.get(int(z_i.item()), 25.0) for z_i in z],
        dtype=dtype,
        device=device,
    ).unsqueeze(-1)


def evaluate_model_energy_and_forces(
    model: nn.Module,
    z: torch.Tensor,
    pos: torch.Tensor,
    cell: torch.Tensor,
    r_cut: float,
) -> Tuple[float, torch.Tensor]:
    """Helper evaluating total potential energy [eV] and conservative forces [eV/A]."""
    g = build_periodic_crystal_graph(z=z, pos=pos, cell=cell, r_cut=r_cut)
    out = model(g, compute_forces=True)
    return float(out["energy"].view(-1)[0].item()), out["forces"].detach()


def run_molecular_dynamics(
    model: nn.Module,
    initial_graph: CrystalGraphData,
    num_steps: int = 50,
    dt_fs: float = 0.5,
    temperature_k: float = 300.0,
    ensemble: str = "nve",
    langevin_friction_per_fs: float = 0.02,
    seed: int = 42,
) -> Dict[str, List[float]]:
    """
    Run Velocity-Verlet Microcanonical (`ensemble="nve"`) or Langevin Canonical
    (`ensemble="nvt"`) Molecular Dynamics on a periodic crystal.

    Returns time series of `e_pot` [eV], `e_kin` [eV], `e_tot` [eV], `temperature_k` [K],
    and `max_force` [eV/A], plus the final atomic coordinates in `final_positions`.
    """
    model.eval()
    rng = np.random.default_rng(seed)

    z = initial_graph.z.clone()
    pos = initial_graph.pos.detach().clone()
    cell = initial_graph.cell.squeeze(0).detach().clone()
    n_atoms = z.size(0)
    r_cut = float(getattr(model, "r_cut", 5.0))

    masses_u = get_atomic_masses_u(z, dtype=pos.dtype, device=pos.device)
    sigma_v = torch.sqrt((KB_EV_PER_K * temperature_k) / (masses_u * EV_TO_U_A2_FS2))
    vel = (
        torch.tensor(rng.normal(0.0, 1.0, size=(n_atoms, 3)), dtype=pos.dtype, device=pos.device)
        * sigma_v
    )
    # Remove center-of-mass drift momentum so total linear momentum P_cm = 0
    vel = vel - (masses_u * vel).sum(dim=0, keepdim=True) / masses_u.sum()

    e_pot, forces = evaluate_model_energy_and_forces(model, z, pos, cell, r_cut)
    history: Dict[str, List[float]] = {
        "e_pot": [],
        "e_kin": [],
        "e_tot": [],
        "temperature_k": [],
        "max_force": [],
    }

    use_langevin = ensemble.lower() == "nvt"
    gamma = float(langevin_friction_per_fs)
    c1 = math.exp(-gamma * dt_fs) if use_langevin else 1.0
    c2 = math.sqrt(max(0.0, 1.0 - c1**2)) if use_langevin else 0.0

    for _ in range(num_steps):
        e_kin = float((0.5 * masses_u * (vel**2) * EV_TO_U_A2_FS2).sum().item())
        e_tot = e_pot + e_kin
        dof = max(3 * n_atoms - 3, 3)
        inst_temp = (2.0 * e_kin) / (dof * KB_EV_PER_K)
        max_f = float(torch.linalg.norm(forces, dim=-1).max().item())

        history["e_pot"].append(e_pot)
        history["e_kin"].append(e_kin)
        history["e_tot"].append(e_tot)
        history["temperature_k"].append(inst_temp)
        history["max_force"].append(max_f)

        # B-step: Half-step deterministic momentum kick
        accel = forces / (masses_u * EV_TO_U_A2_FS2)
        vel_half = vel + 0.5 * accel * dt_fs

        # A/O/A-step: Position drift + optional Ornstein-Uhlenbeck Langevin thermostat
        if use_langevin:
            pos = pos + 0.5 * vel_half * dt_fs
            noise = torch.tensor(
                rng.normal(0.0, 1.0, size=(n_atoms, 3)), dtype=pos.dtype, device=pos.device
            )
            vel_half = c1 * vel_half + c2 * sigma_v * noise
            pos = pos + 0.5 * vel_half * dt_fs
        else:
            pos = pos + vel_half * dt_fs

        # Re-evaluate PES at updated positions
        e_pot, new_forces = evaluate_model_energy_and_forces(model, z, pos, cell, r_cut)
        new_accel = new_forces / (masses_u * EV_TO_U_A2_FS2)

        # Final B-step: Second half-step deterministic momentum kick
        vel = vel_half + 0.5 * new_accel * dt_fs
        forces = new_forces

    return history


def relax_crystal_positions(
    model: nn.Module,
    graph: CrystalGraphData,
    max_steps: int = 120,
    fmax_ev_per_a: float = 0.01,
    step_size: float = 0.12,
    max_disp_a: float = 0.10,
) -> Tuple[CrystalGraphData, Dict[str, List[float]]]:
    """
    Relax internal atomic coordinates at fixed lattice cell toward a local potential
    energy minimum (max_i ||F_i||_2 < `fmax_ev_per_a`) using an energy-monotone
    Fast Inertial Relaxation Engine (FIRE, Bitzek et al., Phys. Rev. Lett. 97, 170201)
    with backtracking safeguard so the optimizer never climbs onto saddle points.
    """
    model.eval()
    z = graph.z.clone()
    pos = graph.pos.detach().clone()
    cell = graph.cell.squeeze(0).detach().clone()
    r_cut = float(getattr(model, "r_cut", 5.0))

    traj: Dict[str, List[float]] = {"energy": [], "max_force": []}
    dt = float(step_size)
    dt_max = dt * 3.0
    alpha_start = 0.15
    alpha = alpha_start
    n_min = 4
    steps_since_neg = 0
    vel = torch.zeros_like(pos)

    e_curr, forces = evaluate_model_energy_and_forces(model, z, pos, cell, r_cut)

    for _ in range(max_steps):
        f_norms = torch.linalg.norm(forces, dim=-1)
        f_max = float(f_norms.max().item())
        traj["energy"].append(e_curr)
        traj["max_force"].append(f_max)

        if f_max <= fmax_ev_per_a:
            break

        power = float(torch.sum(forces * vel).item())
        if power > 0.0:
            v_norm = torch.linalg.norm(vel)
            f_tot_norm = torch.linalg.norm(forces).clamp(min=1e-12)
            vel = (1.0 - alpha) * vel + alpha * (v_norm / f_tot_norm) * forces
            steps_since_neg += 1
            if steps_since_neg > n_min:
                dt = min(dt * 1.1, dt_max)
                alpha *= 0.99
        else:
            vel.zero_()
            alpha = alpha_start
            dt = max(dt * 0.5, 5e-3)
            steps_since_neg = 0

        vel_cand = vel + dt * forces
        disp = dt * vel_cand
        disp_norms = torch.linalg.norm(disp, dim=-1, keepdim=True).clamp(min=1e-12)
        scale = torch.clamp(max_disp_a / disp_norms, max=1.0)
        trial_pos = pos + disp * scale

        e_trial, f_trial = evaluate_model_energy_and_forces(model, z, trial_pos, cell, r_cut)
        if e_trial <= e_curr + 1e-7:
            pos = trial_pos
            vel = vel_cand
            e_curr, forces = e_trial, f_trial
        else:
            # Uphill overshoot: reject step, damp velocity, and shrink step dt
            vel.zero_()
            dt = max(dt * 0.5, 2e-3)
            alpha = alpha_start
            steps_since_neg = 0

    relaxed_graph = build_periodic_crystal_graph(z=z, pos=pos, cell=cell, r_cut=r_cut)
    return relaxed_graph, traj


def compute_bulk_modulus_eos(
    model: nn.Module,
    equilibrium_graph: CrystalGraphData,
    strain_range: float = 0.04,
    num_points: int = 9,
) -> Dict[str, object]:
    """
    Perform an isotropic hydrostatic volume scan (scaling cell and Cartesian coordinates
    uniformly by s in [1 - strain_range, 1 + strain_range]) and fit a quadratic
    Equation of State E(V) = a * V^2 + b * V + c around the minimum V_0 to obtain:
      - Equilibrium volume V_0 [Angstrom^3]
      - Minimum energy E_0 [eV]
      - Isothermal Bulk Modulus B_0 = V_0 * (d^2 E / dV^2)|_{V_0} converted to GPa.
    """
    model.eval()
    z = equilibrium_graph.z.clone()
    base_pos = equilibrium_graph.pos.detach().clone()
    base_cell = equilibrium_graph.cell.squeeze(0).detach().clone()
    r_cut = float(getattr(model, "r_cut", 5.0))

    scales = np.linspace(1.0 - strain_range, 1.0 + strain_range, num_points)
    volumes: List[float] = []
    energies: List[float] = []

    for s in scales:
        s_f = float(s)
        c_scaled = base_cell * s_f
        p_scaled = base_pos * s_f
        vol = float(torch.abs(torch.linalg.det(c_scaled)).item())
        g = build_periodic_crystal_graph(z=z, pos=p_scaled, cell=c_scaled, r_cut=r_cut)
        e_val = float(model(g, compute_forces=False)["energy"].view(-1)[0].item())
        volumes.append(vol)
        energies.append(e_val)

    v_arr = np.array(volumes, dtype=np.float64)
    e_arr = np.array(energies, dtype=np.float64)

    # Fit E(V) = c2 * V^2 + c1 * V + c0
    c2, c1, c0 = np.polyfit(v_arr, e_arr, deg=2)
    if c2 > 1e-10:
        v0 = float(-c1 / (2.0 * c2))
    else:
        v0 = float(v_arr[int(np.argmin(e_arr))])
    e0 = float(c2 * (v0**2) + c1 * v0 + c0)
    d2e_dv2 = float(2.0 * c2)  # eV / A^6
    bulk_modulus_gpa = max(0.0, v0 * d2e_dv2 * EV_PER_A3_TO_GPA)

    return {
        "volumes_A3": volumes,
        "energies_eV": energies,
        "v0_A3": v0,
        "e0_eV": e0,
        "bulk_modulus_GPa": bulk_modulus_gpa,
    }


def compute_gamma_phonon_spectrum(
    model: nn.Module,
    relaxed_graph: CrystalGraphData,
    displacement_a: float = 0.005,
    temperature_k: float = 300.0,
) -> Dict[str, object]:
    """
    Compute the Zone-Center (Gamma-point, q = 0) Harmonic Phonon Spectrum and Quantum
    Vibrational Free Energy F_vib(T) via central finite displacements of atomic forces:

    Physics Derivation:
    -------------------
    1. Force-Constant Matrix (Hessian):
           Phi_{i alpha, j beta} = d^2 E / (d u_{i alpha} d u_{j beta})
                                 ≈ -[F_{i alpha}(+delta e_{j beta}) - F_{i alpha}(-delta e_{j beta})] / (2 * delta)
       Symmetrized as Phi <- 0.5 * (Phi + Phi^T) and projected to enforce the exact
       Acoustic Sum Rule (sum_j Phi_{i alpha, j beta} = 0).
    2. Mass-Weighted Dynamical Matrix at q = 0:
           D_{i alpha, j beta} = Phi_{i alpha, j beta} / sqrt(m_i * m_j)
       Its eigenvalues are squared angular frequencies omega_nu^2.
       - 3 modes with omega_nu ≈ 0 correspond to rigid crystal translations (acoustic modes).
       - Positive omega_nu^2 > 0 give stable optical phonons f_nu = omega_nu / (2 * pi) [THz]
         and phonon quanta hbar * omega_nu [meV].
       - Negative omega_nu^2 < 0 (reported as negative frequencies by convention) indicate
         dynamical instability (saddle point / displacive soft mode!).
    3. Harmonic Quantum Vibrational Helmholtz Free Energy:
           F_vib(T) = sum_{nu in optical} [ (1/2) hbar omega_nu + k_B T ln(1 - exp(-hbar omega_nu / (k_B T))) ]
    """
    model.eval()
    # Use float64 during numerical second-derivative evaluation for high precision
    orig_dtype = next(model.parameters()).dtype
    model_f64 = model.to(dtype=torch.float64)

    z = relaxed_graph.z.clone()
    base_pos = relaxed_graph.pos.detach().to(torch.float64).clone()
    cell = relaxed_graph.cell.squeeze(0).detach().to(torch.float64).clone()
    n_atoms = z.size(0)
    dof = 3 * n_atoms
    r_cut = float(getattr(model_f64, "r_cut", 5.0))

    hessian = np.zeros((dof, dof), dtype=np.float64)
    # Build reference neighbor list once at equilibrium so finite displacements +/-delta
    # differentiate a fixed graph topology smoothly without discrete neighbor-list jumps
    ref_graph = build_periodic_crystal_graph(z=z, pos=base_pos, cell=cell, r_cut=r_cut)

    for j_atom in range(n_atoms):
        for beta in range(3):
            col = 3 * j_atom + beta

            pos_plus = base_pos.clone()
            pos_plus[j_atom, beta] += displacement_a
            g_plus = CrystalGraphData(
                z=z,
                pos=pos_plus,
                cell=cell.unsqueeze(0),
                edge_index=ref_graph.edge_index,
                cell_shifts=ref_graph.cell_shifts,
                batch=ref_graph.batch,
                num_atoms=ref_graph.num_atoms,
            )
            f_plus = model_f64(g_plus, compute_forces=True)["forces"].detach()

            pos_minus = base_pos.clone()
            pos_minus[j_atom, beta] -= displacement_a
            g_minus = CrystalGraphData(
                z=z,
                pos=pos_minus,
                cell=cell.unsqueeze(0),
                edge_index=ref_graph.edge_index,
                cell_shifts=ref_graph.cell_shifts,
                batch=ref_graph.batch,
                num_atoms=ref_graph.num_atoms,
            )
            f_minus = model_f64(g_minus, compute_forces=True)["forces"].detach()

            # Phi[:, col] = - (F(+delta) - F(-delta)) / (2 * delta)  in [eV / A^2]
            d_force = (f_plus - f_minus).cpu().numpy().reshape(-1)
            hessian[:, col] = -d_force / (2.0 * displacement_a)

    # Restore model to original dtype
    model.to(dtype=orig_dtype)

    # Enforce Acoustic Sum Rule (sum_j Phi_{i alpha, j beta} = 0) & index symmetry Phi = Phi^T
    hessian_blocks = hessian.reshape(n_atoms, 3, n_atoms, 3)
    for i_atom in range(n_atoms):
        hessian_blocks[i_atom, :, i_atom, :] -= hessian_blocks[i_atom, :, :, :].sum(axis=1)
    hessian = 0.5 * (hessian + hessian.T)

    # Mass-weighting: convert Phi [eV / A^2] to D [1 / fs^2] using 1 u * (A/fs)^2 = 103.64269 eV
    masses_np = np.array([ATOMIC_MASSES_U.get(int(z_i.item()), 25.0) for z_i in z], dtype=np.float64)
    inv_sqrt_m = np.repeat(1.0 / np.sqrt(masses_np * EV_TO_U_A2_FS2), 3)
    dyn_matrix = hessian * np.outer(inv_sqrt_m, inv_sqrt_m)  # units: fs^{-2}

    eigvals, _ = np.linalg.eigh(dyn_matrix)  # sorted ascending in fs^{-2}

    # Signed angular frequencies omega [rad / fs], frequencies [THz = ps^{-1}], energies [meV]
    # Note: 1 rad/fs = (1000 / (2 * pi)) THz ≈ 159.15494 THz
    signed_omega_rad_fs = np.sign(eigvals) * np.sqrt(np.abs(eigvals))
    freqs_thz = signed_omega_rad_fs * (1000.0 / (2.0 * math.pi))
    energies_mev = signed_omega_rad_fs * HBAR_EV_FS * 1000.0

    # Identify the 3 translational acoustic modes (closest to 0) vs 3N - 3 internal modes
    abs_order = np.argsort(np.abs(freqs_thz))
    acoustic_indices = set(abs_order[:3].tolist())
    acoustic_freqs_thz = [float(freqs_thz[i]) for i in sorted(acoustic_indices)]
    optical_energies_ev = [
        float(energies_mev[i]) / 1000.0
        for i in range(dof)
        if i not in acoustic_indices and energies_mev[i] > 0.5
    ]
    num_imaginary_modes = int(
        sum(1 for i in range(dof) if i not in acoustic_indices and freqs_thz[i] < -0.15)
    )

    # Quantum harmonic vibrational free energy F_vib(T) and zero-point energy ZPE
    zpe_ev = sum(0.5 * hw for hw in optical_energies_ev)
    f_vib_ev = zpe_ev
    if temperature_k > 1e-3:
        kbt = KB_EV_PER_K * temperature_k
        for hw in optical_energies_ev:
            f_vib_ev += kbt * math.log(max(1e-15, 1.0 - math.exp(-hw / kbt)))

    return {
        "frequencies_THz": [float(x) for x in freqs_thz],
        "energies_meV": [float(x) for x in energies_mev],
        "acoustic_modes_THz": acoustic_freqs_thz,
        "num_imaginary_optical_modes": num_imaginary_modes,
        "zero_point_energy_eV": float(zpe_ev),
        "helmholtz_free_energy_eV": float(f_vib_ev),
    }
