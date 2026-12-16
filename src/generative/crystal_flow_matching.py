"""
Chapter 6: Generative Crystal Flow Matching on the Periodic Hypertorus & Convex Hull Stability
==============================================================================================
Forward MLIPs answer: "Given a known crystal structure S, what is its energy E(S)?"
Inverse Materials Design answers: "Given a desired composition or target property c,
generate novel, thermodynamically stable 3D crystal structures S = (Z, F, L)!"

Core Mathematical & Physical Pillars Implemented Here:
1. Geometry of the 3D Periodic Hypertorus T^3 = [0, 1)^3:
   Fractional atomic coordinates F in [0, 1)^{N x 3} live on a flat Riemannian torus
   where 0 and 1 are the exact same point in space. Euclidean differences F_1 - F_0
   violate periodic boundary symmetry! Instead, the shortest geodesic tangent vector
   from F_0 to F_1 on T^3 is the wrapped displacement:
       u(F_0 -> F_1) = ((F_1 - F_0 + 0.5) mod 1.0) - 0.5  in [-0.5, 0.5)^3,
   and the constant-speed geodesic interpolant at time t in [0, 1] is:
       F_t = (F_0 + t * u(F_0 -> F_1)) mod 1.0.

2. Periodic Translation-Invariant Riemannian Flow Matching (`PeriodicCrystalFlowNet`):
   Following modern crystal generative models (`FlowMM`, `DiffCSP`, `MatterGen`), our
   velocity network v_theta(F_t, Z, L, t, c) encodes pairwise torus displacements via
   periodic Fourier harmonics sin(2*pi * Delta F_ij), cos(2*pi * Delta F_ij) and
   subtracts the mean velocity across atoms so center-of-mass translation invariance
   on T^3 is preserved identically at every ODE integration step!

3. Thermodynamic Phase Diagrams & Energy Above the Convex Hull (`compute_binary_convex_hull`):
   Generating a local energy minimum (forces = 0) is NOT enough for a crystal to exist
   in nature — it must also beat phase separation into competing compounds! Given a
   binary compositional space A_{1-x} B_x, we construct the lower convex hull of
   formation energy per atom Delta E_form(x) and compute E_hull [meV/atom] for newly
   generated and MLIP-relaxed candidate crystals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.data.crystal_graph import CrystalGraphData, build_periodic_crystal_graph


def wrap_fractional_coords(frac: torch.Tensor) -> torch.Tensor:
    """Wrap fractional coordinates modulo 1.0 onto the canonical flat torus [0, 1)^3."""
    return torch.remainder(frac, 1.0)


def torus_geodesic_displacement(f_start: torch.Tensor, f_end: torch.Tensor) -> torch.Tensor:
    """
    Shortest periodic tangent vector from `f_start` to `f_end` on the flat 3-torus T^3:
        Delta f = ((f_end - f_start + 0.5) mod 1.0) - 0.5   in [-0.5, +0.5)^3.
    """
    return torch.remainder(f_end - f_start + 0.5, 1.0) - 0.5


def torus_geodesic_interpolate(
    f_0: torch.Tensor,
    f_1: torch.Tensor,
    t: float | torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Evaluate the Riemannian geodesic path f_t on T^3 between noise f_0 and crystal f_1
    at flow time t in [0, 1], returning `(f_t, target_velocity_u)`.

    Notice that we remove the global rigid translation offset mean_i(u_i) before
    interpolating so f_0 and f_1 are aligned in the quotient space T^{3N} / T^3!
    """
    raw_u = torus_geodesic_displacement(f_0, f_1)
    # Quotient out rigid crystal translation so center-of-mass drift is zero
    aligned_f0 = wrap_fractional_coords(f_0 + raw_u.mean(dim=0, keepdim=True))
    velocity_u = torus_geodesic_displacement(aligned_f0, f_1)
    f_t = wrap_fractional_coords(aligned_f0 + t * velocity_u)
    return f_t, velocity_u


class PeriodicCrystalFlowNet(nn.Module):
    """
    Periodic, Translation-Invariant Vector Field Network v_theta(F_t, Z, L, t, prop)
    for Conditional Riemannian Flow Matching on T^3.

    Why Fourier edge encodings?
    ---------------------------
    On a unit cell torus [0, 1)^3, sin(2*pi*k * (f_j - f_i)) and cos(2*pi*k * (f_j - f_i))
    are smooth (C^infinity), strictly periodic with period 1, and odd/even under atom
    exchange — eliminating artificial cutoff discontinuities during early noisy flow
    steps t ≈ 0 when atoms move across cell boundaries!
    """

    def __init__(
        self,
        hidden_dim: int = 64,
        num_layers: int = 3,
        num_fourier_freqs: int = 4,
        max_z: int = 95,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.num_fourier_freqs = num_fourier_freqs

        self.atom_emb = nn.Embedding(max_z, hidden_dim)
        # Flow time t in [0, 1] + scalar property condition c + 6 lattice length/angle invariants
        self.cond_mlp = nn.Sequential(
            nn.Linear(1 + 1 + 6, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

        # Pairwise edge feature dim: 2 * 3 * num_fourier_freqs (sin & cos harmonics) + 1 (torus dist)
        edge_in_dim = 6 * num_fourier_freqs + 1 + 2 * hidden_dim
        self.edge_mlps = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(edge_in_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim + 3),
                )
                for _ in range(num_layers)
            ]
        )
        self.node_updates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * hidden_dim, hidden_dim),
                    nn.SiLU(),
                    nn.Linear(hidden_dim, hidden_dim),
                )
                for _ in range(num_layers)
            ]
        )
        self.vel_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, 3),
        )

    @staticmethod
    def _lattice_invariants(cell: torch.Tensor) -> torch.Tensor:
        """Extract O(3)-invariant metric tensor parameters (a, b, c, G_12, G_13, G_23)."""
        c = cell.squeeze(0) if cell.dim() == 3 else cell
        metric = c @ c.T  # Gram matrix G = h @ h^T is strictly O(3)-invariant!
        lengths = torch.sqrt(torch.diagonal(metric).clamp(min=1e-8)) / 10.0
        off_diag = torch.stack([metric[0, 1], metric[0, 2], metric[1, 2]]) / 100.0
        return torch.cat([lengths, off_diag], dim=0)  # shape (6,)

    def forward(
        self,
        frac_t: torch.Tensor,
        z: torch.Tensor,
        cell: torch.Tensor,
        t_scalar: float | torch.Tensor,
        target_prop: float | torch.Tensor = 0.0,
    ) -> torch.Tensor:
        """
        Predict tangent velocity v_theta in R^{N x 3} on T^3 with zero center-of-mass drift.
        """
        n_atoms = z.size(0)
        device = frac_t.device
        dtype = frac_t.dtype

        t_t = torch.as_tensor(t_scalar, dtype=dtype, device=device).view(1)
        p_t = torch.as_tensor(target_prop, dtype=dtype, device=device).view(1)
        lat_inv = self._lattice_invariants(cell.to(dtype=dtype, device=device))
        global_cond = self.cond_mlp(torch.cat([t_t, p_t, lat_inv], dim=0))  # (F,)

        h = self.atom_emb(z) + global_cond.unsqueeze(0)  # (N, F)

        # All-pairs periodic torus displacement Delta f_ij in [-0.5, 0.5)^3, shape (N, N, 3)
        df = torus_geodesic_displacement(frac_t.unsqueeze(1), frac_t.unsqueeze(0))
        torus_dist = torch.sqrt(torch.sum(df**2, dim=-1, keepdim=True) + 1e-8)  # (N, N, 1)

        freqs = torch.arange(1, self.num_fourier_freqs + 1, dtype=dtype, device=device).view(
            1, 1, 1, -1
        )
        angles = 2.0 * math.pi * df.unsqueeze(-1) * freqs  # (N, N, 3, K)
        sin_feat = torch.sin(angles).reshape(n_atoms, n_atoms, -1)
        cos_feat = torch.cos(angles).reshape(n_atoms, n_atoms, -1)
        geom_feat = torch.cat([sin_feat, cos_feat, torus_dist], dim=-1)  # (N, N, 6K+1)

        # Mask out self-edges i == j
        not_self = (~torch.eye(n_atoms, dtype=torch.bool, device=device)).to(dtype).unsqueeze(-1)

        vel_accum = torch.zeros((n_atoms, 3), dtype=dtype, device=device)

        for edge_mlp, node_mlp in zip(self.edge_mlps, self.node_updates):
            h_i = h.unsqueeze(1).expand(n_atoms, n_atoms, self.hidden_dim)
            h_j = h.unsqueeze(0).expand(n_atoms, n_atoms, self.hidden_dim)
            edge_in = torch.cat([h_i, h_j, geom_feat], dim=-1)
            edge_out = edge_mlp(edge_in) * not_self

            msg_h = edge_out[..., : self.hidden_dim].sum(dim=1) / max(n_atoms - 1, 1)
            # Odd antisymmetric directional pull along sin(2*pi * Delta f_ij)
            dir_gate = edge_out[..., self.hidden_dim :]  # (N, N, 3)
            vel_step = (torch.sin(2.0 * math.pi * df) * dir_gate * not_self).sum(dim=1) / max(
                n_atoms - 1, 1
            )

            h = h + node_mlp(torch.cat([h, msg_h], dim=-1))
            vel_accum = vel_accum + vel_step

        vel = vel_accum + 0.1 * self.vel_head(h)
        # Project onto zero-mean subspace so crystal center of mass on T^3 is strictly invariant
        vel = vel - vel.mean(dim=0, keepdim=True)
        return vel


def train_crystal_flow_matching(
    flow_net: PeriodicCrystalFlowNet,
    crystal_dataset: Sequence[CrystalGraphData],
    property_labels: Optional[Sequence[float]] = None,
    epochs: int = 80,
    lr: float = 4e-3,
    seed: int = 42,
) -> List[float]:
    """
    Train `PeriodicCrystalFlowNet` via Conditional Riemannian Flow Matching on T^3:
        L_CFM(theta) = E_{t ~ U(0,1), F_0 ~ U(T^3), F_1} || v_theta(F_t, t, c) - u_t(F_0 -> F_1) ||_2^2.
    """
    torch.manual_seed(seed)
    optimizer = torch.optim.AdamW(flow_net.parameters(), lr=lr, weight_decay=1e-5)
    loss_history: List[float] = []

    # Precompute target fractional coordinates F_1 = (pos @ h^{-1}) mod 1.0
    prepared: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, float]] = []
    for idx, g in enumerate(crystal_dataset):
        c_2d = g.cell.squeeze(0).detach()
        inv_c = torch.linalg.inv(c_2d)
        f_1 = wrap_fractional_coords(g.pos.detach() @ inv_c)
        prop_val = (
            float(property_labels[idx])
            if property_labels is not None
            else (float(g.y_energy.view(-1)[0].item()) / g.z.numel() if g.y_energy is not None else 0.0)
        )
        prepared.append((f_1, g.z, c_2d, prop_val))

    flow_net.train()
    for _ in range(epochs):
        epoch_loss = 0.0
        perm = torch.randperm(len(prepared)).tolist()
        for idx in perm:
            f_1, z, cell_2d, prop_val = prepared[idx]
            f_0 = torch.rand_like(f_1)
            t = torch.rand(1, dtype=f_1.dtype, device=f_1.device).clamp(1e-3, 1.0 - 1e-3)

            f_t, u_target = torus_geodesic_interpolate(f_0, f_1, t)
            v_pred = flow_net(f_t, z=z, cell=cell_2d, t_scalar=t, target_prop=prop_val)

            loss = F.mse_loss(v_pred, u_target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(flow_net.parameters(), 5.0)
            optimizer.step()
            epoch_loss += float(loss.detach().item()) / len(prepared)

        loss_history.append(epoch_loss)

    return loss_history


@torch.no_grad()
def sample_crystal_structures_ode(
    flow_net: PeriodicCrystalFlowNet,
    z_template: torch.Tensor,
    cell_template: torch.Tensor,
    target_prop: float = 0.0,
    num_samples: int = 4,
    num_ode_steps: int = 40,
    r_cut: float = 5.0,
    seed: int = 7,
) -> List[CrystalGraphData]:
    """
    Generate novel 3D periodic crystal structures by integrating the learned torus ODE:
        dF_t / dt = v_theta(F_t, Z, L, t, target_prop),   F_0 ~ Uniform([0, 1)^{N x 3})
    from t = 0 to t = 1 using midpoint (RK2) geodesic steps on T^3.
    """
    torch.manual_seed(seed)
    flow_net.eval()
    c_2d = cell_template.squeeze(0) if cell_template.dim() == 3 else cell_template
    n_atoms = z_template.numel()
    dt = 1.0 / float(num_ode_steps)

    generated: List[CrystalGraphData] = []
    for _ in range(num_samples):
        f_t = torch.rand((n_atoms, 3), dtype=c_2d.dtype, device=c_2d.device)
        for step in range(num_ode_steps):
            t_curr = step * dt
            v1 = flow_net(f_t, z=z_template, cell=c_2d, t_scalar=t_curr, target_prop=target_prop)
            f_mid = wrap_fractional_coords(f_t + 0.5 * dt * v1)
            v2 = flow_net(
                f_mid, z=z_template, cell=c_2d, t_scalar=t_curr + 0.5 * dt, target_prop=target_prop
            )
            f_t = wrap_fractional_coords(f_t + dt * v2)

        cart_pos = f_t @ c_2d
        generated.append(
            build_periodic_crystal_graph(z=z_template.clone(), pos=cart_pos, cell=c_2d, r_cut=r_cut)
        )

    return generated


# ==============================================================================
# Thermodynamic Phase Diagrams & Convex Hull Stability Analysis (E_hull)
# ==============================================================================


@dataclass
class PhaseEntry:
    """
    Represents a polymorph or competing chemical phase in a binary system A_{1-x} B_x.

    Attributes
    ----------
    name : str
        Chemical formula or structure identifier (e.g. `"BaO"`, `"TiO2"`, `"BaTiO3-gen1"`).
    x_fraction : float
        Mole fraction x in [0.0, 1.0] of end-member B (e.g. TiO2 fraction in BaO - TiO2).
    energy_per_atom_eV : float
        Total potential energy per atom (or per formula unit normalized consistently) in eV.
    formation_energy_eV_per_atom : float
        Filled by `compute_binary_convex_hull`: Delta E_form(x) = E(x) - [(1-x)E(0) + x E(1)].
    e_hull_meV_per_atom : float
        Filled by `compute_binary_convex_hull`: vertical distance above lower convex hull [meV/atom].
    is_on_hull : bool
        True if E_hull == 0 (thermodynamically ground-state stable against decomposition!).
    """

    name: str
    x_fraction: float
    energy_per_atom_eV: float
    formation_energy_eV_per_atom: float = 0.0
    e_hull_meV_per_atom: float = 0.0
    is_on_hull: bool = False


def compute_binary_convex_hull(entries: Sequence[PhaseEntry]) -> Tuple[List[PhaseEntry], List[PhaseEntry]]:
    """
    Construct the thermodynamic 0 K binary phase diagram (lower convex hull of formation
    energy vs. composition x in [0, 1]) and evaluate `e_hull_meV_per_atom` for every phase.

    Thermodynamic Meaning of E_hull:
    --------------------------------
    - `E_hull == 0 meV/atom`: Ground-state stable phase on the convex hull.
    - `0 < E_hull <= 50 meV/atom`: Synthesizable metastable polymorph (stabilized by
      finite-temperature vibrational entropy T*S_vib or kinetic barriers).
    - `E_hull > 100 meV/atom`: Thermodynamically unstable; tends to decompose into
      neighboring hull phases.
    """
    end_a = [e.energy_per_atom_eV for e in entries if abs(e.x_fraction - 0.0) < 1e-6]
    end_b = [e.energy_per_atom_eV for e in entries if abs(e.x_fraction - 1.0) < 1e-6]
    if not end_a or not end_b:
        raise ValueError("Convex hull construction requires reference end-members at x=0.0 and x=1.0.")

    e_ref_a = min(end_a)
    e_ref_b = min(end_b)

    evaluated: List[PhaseEntry] = []
    for e in entries:
        x = float(np.clip(e.x_fraction, 0.0, 1.0))
        e_form = e.energy_per_atom_eV - ((1.0 - x) * e_ref_a + x * e_ref_b)
        evaluated.append(
            PhaseEntry(
                name=e.name,
                x_fraction=x,
                energy_per_atom_eV=e.energy_per_atom_eV,
                formation_energy_eV_per_atom=e_form,
            )
        )

    # Lowest-energy polymorph at each unique composition x
    lowest_by_x: Dict[float, PhaseEntry] = {}
    for e in evaluated:
        xk = round(e.x_fraction, 6)
        if xk not in lowest_by_x or e.formation_energy_eV_per_atom < lowest_by_x[xk].formation_energy_eV_per_atom:
            lowest_by_x[xk] = e

    sorted_pts = sorted(lowest_by_x.values(), key=lambda item: item.x_fraction)

    # Andrew's monotone chain algorithm for the LOWER convex envelope
    def cross(o: PhaseEntry, a: PhaseEntry, b: PhaseEntry) -> float:
        return (a.x_fraction - o.x_fraction) * (
            b.formation_energy_eV_per_atom - o.formation_energy_eV_per_atom
        ) - (a.formation_energy_eV_per_atom - o.formation_energy_eV_per_atom) * (
            b.x_fraction - o.x_fraction
        )

    hull: List[PhaseEntry] = []
    for pt in sorted_pts:
        # Only non-positive formation energy phases can sit below the tie-line connecting x=0 and x=1
        if pt.formation_energy_eV_per_atom > 1e-9 and 0.0 < pt.x_fraction < 1.0:
            continue
        while len(hull) >= 2 and cross(hull[-2], hull[-1], pt) <= 1e-12:
            hull.pop()
        hull.append(pt)

    # Piecewise-linear interpolation of the convex hull energy E_hull_line(x)
    hull_xs = np.array([h.x_fraction for h in hull], dtype=np.float64)
    hull_ys = np.array([h.formation_energy_eV_per_atom for h in hull], dtype=np.float64)

    for e in evaluated:
        hull_y_at_x = float(np.interp(e.x_fraction, hull_xs, hull_ys))
        diff_ev = max(0.0, e.formation_energy_eV_per_atom - hull_y_at_x)
        e.e_hull_meV_per_atom = diff_ev * 1000.0
        e.is_on_hull = diff_ev < 1e-6

    return evaluated, hull
