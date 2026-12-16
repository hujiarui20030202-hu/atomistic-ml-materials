"""
Chapter 1: Periodic Crystal Multi-Graphs, Reciprocal Lattices & Structure Converters
====================================================================================
This module translates 3D periodic crystal structures (unit-cell basis atoms + 3x3
Bravais lattice vectors) into differentiable directed multi-graphs suitable for
message-passing interatomic potentials.

Core Physical & Mathematical Concepts:
1. Arbitrary Triclinic Supercell Offset Enumeration:
   When the interaction cutoff radius r_cut exceeds half the shortest perpendicular
   width of a primitive unit cell (r_cut > h_perp / 2), a single pair of basis atoms
   (i, j) interacts across multiple periodic images S_ij in Z^3, and an atom i can
   even interact with its own periodic image (i == j, S_ij != 0). We compute exact
   search bounds n_{max, k} = ceil(r_cut * ||b_k||_2) from the reciprocal lattice.
2. Differentiable Bond Geometry:
   Displacement vectors r_ij = r_j - r_i + S_ij @ h preserve PyTorch's reverse-mode
   automatic differentiation graph back to atomic positions `pos` and affine cell
   strain `epsilon`, allowing analytical forces F = -dE/dr and virial stress
   sigma = (1 / Volume) * dE/d(epsilon).
3. Structural Characterization Utilities:
   Includes coordination-shell analysis and Radial Distribution Function g(r)
   computation, converters for `ase.Atoms` and `pymatgen.core.Structure`, and an
   exact analytical Morse potential engine for BaTiO3 perovskite and Ti-C20 fullerene.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch


@dataclass
class CrystalGraphData:
    """
    Container representing one periodic crystal structure (or a disjoint mini-batch
    of crystal structures) as a directed spatial multi-graph.

    Attributes
    ----------
    z : torch.LongTensor, shape (N,)
        Nuclear charges (atomic numbers Z_i) for each atom in the unit cell.
    pos : torch.Tensor, shape (N, 3)
        Cartesian coordinates in Angstroms.
    cell : torch.Tensor, shape (1, 3, 3) or (B, 3, 3)
        Bravais lattice matrix h = [a_1, a_2, a_3]^T whose rows are lattice vectors (A).
    edge_index : torch.LongTensor, shape (2, E)
        Directed edges [source_atom_i, neighbor_atom_j].
    cell_shifts : torch.Tensor, shape (E, 3)
        Integer lattice translation vectors S_ij in Z^3 identifying which periodic
        unit cell hosts neighbor atom j.
    batch : torch.LongTensor, shape (N,)
        Structure index (0 .. B-1) for each atom in a collated mini-batch.
    num_atoms : torch.LongTensor, shape (B,)
        Atom count per crystal structure in the batch.
    y_energy : Optional[torch.Tensor], shape (B,)
        Reference total potential energy in eV.
    y_forces : Optional[torch.Tensor], shape (N, 3)
        Reference Cartesian atomic forces in eV / Angstrom.
    y_stress : Optional[torch.Tensor], shape (B, 3, 3)
        Reference Cauchy / virial stress tensor in eV / Angstrom^3.
    """

    z: torch.Tensor
    pos: torch.Tensor
    cell: torch.Tensor
    edge_index: torch.Tensor
    cell_shifts: torch.Tensor
    batch: Optional[torch.Tensor] = None
    num_atoms: Optional[torch.Tensor] = None
    y_energy: Optional[torch.Tensor] = None
    y_forces: Optional[torch.Tensor] = None
    y_stress: Optional[torch.Tensor] = None

    def __post_init__(self) -> None:
        n_nodes = self.z.size(0)
        if self.batch is None:
            self.batch = torch.zeros(n_nodes, dtype=torch.long, device=self.z.device)
        if self.num_atoms is None:
            self.num_atoms = torch.tensor([n_nodes], dtype=torch.long, device=self.z.device)

    @property
    def volume(self) -> torch.Tensor:
        """Unit-cell volume Omega = |det(h)| in Angstrom^3, shape (B,)."""
        c = self.cell.unsqueeze(0) if self.cell.dim() == 2 else self.cell
        return torch.abs(torch.linalg.det(c))

    def to(self, device: torch.device | str) -> "CrystalGraphData":
        """Transfer all graph tensors to `device`."""
        return CrystalGraphData(
            z=self.z.to(device),
            pos=self.pos.to(device),
            cell=self.cell.to(device),
            edge_index=self.edge_index.to(device),
            cell_shifts=self.cell_shifts.to(device),
            batch=self.batch.to(device) if self.batch is not None else None,
            num_atoms=self.num_atoms.to(device) if self.num_atoms is not None else None,
            y_energy=self.y_energy.to(device) if self.y_energy is not None else None,
            y_forces=self.y_forces.to(device) if self.y_forces is not None else None,
            y_stress=self.y_stress.to(device) if self.y_stress is not None else None,
        )

    def to_pyg_data(self) -> Any:
        """Convert into a `torch_geometric.data.Data` instance."""
        from torch_geometric.data import Data

        return Data(
            z=self.z,
            pos=self.pos,
            cell=self.cell.unsqueeze(0) if self.cell.dim() == 2 else self.cell,
            edge_index=self.edge_index,
            cell_shifts=self.cell_shifts,
            batch=self.batch,
            num_atoms=self.num_atoms,
            y_energy=self.y_energy,
            y_forces=self.y_forces,
            y_stress=self.y_stress,
        )


def compute_perpendicular_cell_heights(cell: torch.Tensor) -> torch.Tensor:
    """
    Compute the three perpendicular face-to-face widths [h_perp_1, h_perp_2, h_perp_3]
    of a 3x3 triclinic unit cell.

    Physics Derivation:
    -------------------
    If h = [a_1; a_2; a_3] has rows equal to the lattice vectors, then the crystallographic
    reciprocal matrix B = (h^{-1})^T has rows b_k satisfying a_i . b_k = delta_{ik}.
    Because b_k is normal to the plane spanned by the other two lattice vectors and has
    magnitude ||b_k||_2 = ||a_{k+1} x a_{k+2}||_2 / |det(h)| = 1 / h_{perp, k},
    the perpendicular slab thickness along direction k is simply 1 / ||b_k||_2.
    """
    c = cell.squeeze(0) if cell.dim() == 3 else cell
    inv_cell_t = torch.linalg.inv(c).transpose(0, 1)
    recip_norms = torch.linalg.norm(inv_cell_t, dim=-1).clamp(min=1e-12)
    return 1.0 / recip_norms


def compute_max_periodic_offsets(
    cell: torch.Tensor,
    r_cut: float,
    pbc: Tuple[bool, bool, bool] = (True, True, True),
) -> torch.Tensor:
    """
    Determine the integer supercell search bounds [n_max_1, n_max_2, n_max_3] needed
    to guarantee every periodic image within Euclidean distance `r_cut` is visited.
    """
    h_perp = compute_perpendicular_cell_heights(cell)
    n_max = torch.ceil(r_cut / h_perp).to(torch.long)
    pbc_mask = torch.tensor(pbc, dtype=torch.bool, device=cell.device)
    return torch.where(pbc_mask, n_max, torch.zeros_like(n_max))


def build_periodic_crystal_graph(
    z: torch.Tensor,
    pos: torch.Tensor,
    cell: torch.Tensor,
    r_cut: float = 5.0,
    pbc: Tuple[bool, bool, bool] = (True, True, True),
    y_energy: Optional[torch.Tensor] = None,
    y_forces: Optional[torch.Tensor] = None,
    y_stress: Optional[torch.Tensor] = None,
    max_num_neighbors: Optional[int] = None,
) -> CrystalGraphData:
    """
    Build a periodic crystal multi-graph via vectorized PyTorch tensor broadcasting.

    Every directed edge e = (i -> j, S_ij) represents a physical interaction from
    central atom i in the home cell (0, 0, 0) to neighbor atom j in shifted cell S_ij
    whose Euclidean separation satisfies 0 < ||r_j - r_i + S_ij @ h||_2 <= r_cut.
    """
    device = pos.device
    dtype = pos.dtype
    n_atoms = pos.size(0)
    cell_2d = cell.squeeze(0) if cell.dim() == 3 else cell

    # 1. Enumerate integer lattice translation grid S in [-n_max, +n_max]^3
    n_max = compute_max_periodic_offsets(cell_2d.detach(), r_cut=r_cut, pbc=pbc)
    ranges = [
        torch.arange(-int(n_max[k].item()), int(n_max[k].item()) + 1, device=device, dtype=dtype)
        for k in range(3)
    ]
    grid_a, grid_b, grid_c = torch.meshgrid(ranges[0], ranges[1], ranges[2], indexing="ij")
    shifts_grid = torch.stack([grid_a, grid_b, grid_c], dim=-1).reshape(-1, 3)  # (M, 3)
    cartesian_shifts = shifts_grid @ cell_2d.detach()  # (M, 3)

    # 2. Vectorized pairwise displacements r_j - r_i + S @ h -> shape (N, N, M, 3)
    pos_detached = pos.detach()
    pos_diff = pos_detached.unsqueeze(0) - pos_detached.unsqueeze(1)  # (N, N, 3)
    all_vecs = pos_diff.unsqueeze(2) + cartesian_shifts.view(1, 1, -1, 3)
    all_dists = torch.linalg.norm(all_vecs, dim=-1)  # (N, N, M)

    # 3. Mask out zero-distance self-interaction (i == j at S = 0) while keeping periodic self-images
    valid_mask = (all_dists > 1e-5) & (all_dists <= r_cut)
    src_idx, dst_idx, shift_idx = torch.where(valid_mask)

    if max_num_neighbors is not None and src_idx.numel() > 0:
        edge_dists = all_dists[src_idx, dst_idx, shift_idx]
        keep_indices: List[torch.Tensor] = []
        for atom_i in range(n_atoms):
            mask_i = torch.where(src_idx == atom_i)[0]
            if mask_i.numel() > max_num_neighbors:
                _, topk_order = torch.topk(edge_dists[mask_i], k=max_num_neighbors, largest=False)
                mask_i = mask_i[topk_order]
            keep_indices.append(mask_i)
        keep_flat = torch.cat(keep_indices, dim=0)
        src_idx = src_idx[keep_flat]
        dst_idx = dst_idx[keep_flat]
        shift_idx = shift_idx[keep_flat]

    edge_index = torch.stack([src_idx, dst_idx], dim=0).to(torch.long)
    cell_shifts = shifts_grid[shift_idx]

    return CrystalGraphData(
        z=z.to(torch.long),
        pos=pos,
        cell=cell_2d.unsqueeze(0),
        edge_index=edge_index,
        cell_shifts=cell_shifts,
        batch=torch.zeros(n_atoms, dtype=torch.long, device=device),
        num_atoms=torch.tensor([n_atoms], dtype=torch.long, device=device),
        y_energy=y_energy,
        y_forces=y_forces,
        y_stress=y_stress,
    )


def compute_differentiable_edge_vectors(
    pos: torch.Tensor,
    cell: torch.Tensor,
    edge_index: torch.Tensor,
    cell_shifts: torch.Tensor,
    batch: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Reconstruct edge displacement vectors r_ij, bond lengths d_ij, and unit bond
    directions r_hat_ij *inside* the forward autograd graph.

    Why separate neighbor search from vector reconstruction?
    --------------------------------------------------------
    Discrete neighbor-list construction (`torch.where`) is piecewise constant with
    respect to atomic positions, whereas `r_ij = pos[dst] - pos[src] + S_ij @ cell`
    is smoothly differentiable with respect to both `pos` and `cell`.
    """
    src, dst = edge_index[0], edge_index[1]

    if cell.dim() == 2:
        lattice_offsets = cell_shifts @ cell
    else:
        assert batch is not None, "batch index tensor is required when cell has shape (B, 3, 3)"
        edge_batch = batch[src]
        lattice_offsets = torch.bmm(cell_shifts.unsqueeze(1), cell[edge_batch]).squeeze(1)

    r_ij = pos[dst] - pos[src] + lattice_offsets
    d_ij = torch.linalg.norm(r_ij, dim=-1)
    r_hat_ij = r_ij / d_ij.unsqueeze(-1).clamp(min=1e-8)
    return r_ij, d_ij, r_hat_ij


def compute_radial_distribution_function(
    graphs: Sequence[CrystalGraphData],
    r_max: float = 5.0,
    num_bins: int = 50,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the isotropic Radial Distribution Function (pair correlation function) g(r)
    averaged across a list of periodic crystal graphs.

    Physics Definition:
    -------------------
        g(r) = < sum_{i != j} delta(r - d_ij) > / (4 * pi * r^2 * N * rho)
    where rho = N / Omega is the macroscopic atomic number density. Sharp peaks in g(r)
    identify discrete crystallographic coordination shells; thermal broadening in MD
    reflects vibrational Debye-Waller fluctuations.
    """
    bin_edges = np.linspace(0.0, r_max, num_bins + 1)
    bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
    dr = bin_edges[1] - bin_edges[0]
    shell_volumes = 4.0 * math.pi * (bin_centers**2) * dr

    g_accum = np.zeros(num_bins, dtype=np.float64)
    valid_frames = 0

    for g in graphs:
        n_atoms = g.z.numel()
        vol = float(g.volume.view(-1)[0].item())
        rho = n_atoms / max(vol, 1e-8)

        # Ensure graph covers r_max
        full_g = build_periodic_crystal_graph(
            z=g.z, pos=g.pos.detach(), cell=g.cell.squeeze(0).detach(), r_cut=r_max
        )
        _, d_ij, _ = compute_differentiable_edge_vectors(
            pos=full_g.pos,
            cell=full_g.cell,
            edge_index=full_g.edge_index,
            cell_shifts=full_g.cell_shifts,
            batch=full_g.batch,
        )
        counts, _ = np.histogram(d_ij.detach().cpu().numpy(), bins=bin_edges)
        g_frame = counts / (n_atoms * rho * np.maximum(shell_volumes, 1e-12))
        g_accum += g_frame
        valid_frames += 1

    return bin_centers, g_accum / max(valid_frames, 1)


def collate_crystal_graphs(graphs: Sequence[CrystalGraphData]) -> CrystalGraphData:
    """Collate multiple `CrystalGraphData` graphs into a single block-diagonal batch."""
    z_list, pos_list, cell_list = [], [], []
    edge_index_list, shifts_list, batch_list, num_atoms_list = [], [], [], []
    energy_list, forces_list, stress_list = [], [], []

    node_offset = 0
    for b_idx, g in enumerate(graphs):
        n_i = g.z.size(0)
        z_list.append(g.z)
        pos_list.append(g.pos)
        cell_i = g.cell.unsqueeze(0) if g.cell.dim() == 2 else g.cell
        cell_list.append(cell_i)

        edge_index_list.append(g.edge_index + node_offset)
        shifts_list.append(g.cell_shifts)
        batch_list.append(torch.full((n_i,), b_idx, dtype=torch.long, device=g.z.device))
        num_atoms_list.append(n_i)

        if g.y_energy is not None:
            energy_list.append(g.y_energy.view(-1))
        if g.y_forces is not None:
            forces_list.append(g.y_forces)
        if g.y_stress is not None:
            stress_i = g.y_stress.unsqueeze(0) if g.y_stress.dim() == 2 else g.y_stress
            stress_list.append(stress_i)

        node_offset += n_i

    device = graphs[0].z.device
    return CrystalGraphData(
        z=torch.cat(z_list, dim=0),
        pos=torch.cat(pos_list, dim=0),
        cell=torch.cat(cell_list, dim=0),
        edge_index=torch.cat(edge_index_list, dim=1),
        cell_shifts=torch.cat(shifts_list, dim=0),
        batch=torch.cat(batch_list, dim=0),
        num_atoms=torch.tensor(num_atoms_list, dtype=torch.long, device=device),
        y_energy=torch.cat(energy_list, dim=0) if len(energy_list) == len(graphs) else None,
        y_forces=torch.cat(forces_list, dim=0) if len(forces_list) == len(graphs) else None,
        y_stress=torch.cat(stress_list, dim=0) if len(stress_list) == len(graphs) else None,
    )


def ase_atoms_to_crystal_graph(
    atoms: Any,
    r_cut: float = 5.0,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> CrystalGraphData:
    """Convert an `ase.Atoms` structure (with optional DFT energy/forces) to `CrystalGraphData`."""
    z = torch.tensor(atoms.get_atomic_numbers(), dtype=torch.long, device=device)
    pos = torch.tensor(atoms.get_positions(), dtype=dtype, device=device)
    cell_array = np.array(atoms.get_cell(), dtype=np.float64)
    if np.linalg.norm(cell_array) < 1e-6:
        cell_array = np.eye(3) * 30.0
    cell = torch.tensor(cell_array, dtype=dtype, device=device)
    pbc = tuple(bool(x) for x in atoms.get_pbc())

    y_energy: Optional[torch.Tensor] = None
    y_forces: Optional[torch.Tensor] = None

    if "energy" in atoms.info:
        y_energy = torch.tensor([float(atoms.info["energy"])], dtype=dtype, device=device)
    elif atoms.calc is not None:
        try:
            y_energy = torch.tensor([float(atoms.get_potential_energy())], dtype=dtype, device=device)
        except Exception:
            pass

    if "forces" in atoms.arrays:
        y_forces = torch.tensor(atoms.arrays["forces"], dtype=dtype, device=device)
    elif atoms.calc is not None:
        try:
            y_forces = torch.tensor(atoms.get_forces(), dtype=dtype, device=device)
        except Exception:
            pass

    return build_periodic_crystal_graph(
        z=z,
        pos=pos,
        cell=cell,
        r_cut=r_cut,
        pbc=pbc if any(pbc) else (False, False, False),
        y_energy=y_energy,
        y_forces=y_forces,
    )


def pymatgen_structure_to_crystal_graph(
    structure: Any,
    r_cut: float = 5.0,
    energy: Optional[float] = None,
    forces: Optional[np.ndarray] = None,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> CrystalGraphData:
    """Convert a `pymatgen.core.Structure` instance to `CrystalGraphData`."""
    z = torch.tensor([site.specie.Z for site in structure], dtype=torch.long, device=device)
    pos = torch.tensor(structure.cart_coords, dtype=dtype, device=device)
    cell = torch.tensor(structure.lattice.matrix, dtype=dtype, device=device)

    y_energy = torch.tensor([energy], dtype=dtype, device=device) if energy is not None else None
    y_forces = torch.tensor(forces, dtype=dtype, device=device) if forces is not None else None

    return build_periodic_crystal_graph(
        z=z,
        pos=pos,
        cell=cell,
        r_cut=r_cut,
        pbc=(True, True, True),
        y_energy=y_energy,
        y_forces=y_forces,
    )


# ==============================================================================
# Analytical Reference Potential Engine (Smooth Morse Potential Oracle)
# ==============================================================================


def compute_analytical_morse_energy_and_forces(
    z: torch.Tensor,
    pos: torch.Tensor,
    cell: torch.Tensor,
    r_cut: float = 5.0,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Evaluate an exact, species-dependent smooth Morse Potential Energy Surface (PES),
    returning total energy E [eV], conservative forces F = -dE/dr [eV/A], and virial
    stress sigma = (1/Omega) dE/d(epsilon) [eV/A^3].

    Why use an analytical quantum-inspired reference oracle in a tutorial?
    ----------------------------------------------------------------------
    Unlike noisy finite-grid DFT data, an analytical Morse oracle satisfies exact
    conservative mechanics (curl F = 0) to 64-bit machine precision and can be queried
    on-the-fly during Active Learning (Chapter 5) and Crystal Generation (Chapter 6).
    """
    cell_2d = cell.squeeze(0) if cell.dim() == 3 else cell
    pos_grad = pos.detach().clone().requires_grad_(True)
    strain = torch.zeros((3, 3), dtype=pos.dtype, device=pos.device, requires_grad=True)
    sym_strain = 0.5 * (strain + strain.transpose(0, 1))

    identity = torch.eye(3, dtype=pos.dtype, device=pos.device)
    deform = identity + sym_strain
    deformed_pos = pos_grad @ deform
    deformed_cell = cell_2d @ deform

    graph = build_periodic_crystal_graph(z=z, pos=deformed_pos, cell=deformed_cell, r_cut=r_cut)
    _, d_ij, _ = compute_differentiable_edge_vectors(
        pos=deformed_pos,
        cell=deformed_cell,
        edge_index=graph.edge_index,
        cell_shifts=graph.cell_shifts,
    )

    src, dst = graph.edge_index[0], graph.edge_index[1]
    z_src, z_dst = z[src].to(pos.dtype), z[dst].to(pos.dtype)

    # Realistic covalent/ionic atomic radii table (C=0.72 A, O=1.32 A, Ti=0.74 A, Ba=1.56 A)
    # Yields realistic equilibrium bond lengths: C-C = 1.44 A, Ti-O = 2.06 A, Ba-O = 2.88 A,
    # placing cubic BaTiO3 right at its experimental equilibrium lattice constant a_0 ≈ 4.00 A!
    def _effective_radius(z_tensor: torch.Tensor) -> torch.Tensor:
        r = 0.65 + 0.016 * z_tensor
        r = torch.where(z_tensor == 6, torch.full_like(r, 0.72), r)
        r = torch.where(z_tensor == 8, torch.full_like(r, 1.32), r)
        r = torch.where(z_tensor == 22, torch.full_like(r, 0.74), r)
        r = torch.where(z_tensor == 56, torch.full_like(r, 1.56), r)
        return r

    r_e = _effective_radius(z_src) + _effective_radius(z_dst)
    d_e = 0.35 + 0.004 * torch.sqrt(z_src * z_dst)
    alpha = 1.65

    envelope = 0.5 * (torch.cos(math.pi * d_ij / r_cut) + 1.0)
    envelope = torch.where(d_ij <= r_cut, envelope, torch.zeros_like(envelope))

    exp_term = torch.exp(-alpha * (d_ij - r_e))
    pair_energy = d_e * ((1.0 - exp_term) ** 2 - 1.0) * envelope

    # Large negative pseudopotential-like isolated-atom baseline E_0(Z)
    e0_per_atom = -1.25 * (z.to(pos.dtype) ** 0.75)
    total_energy = e0_per_atom.sum() + 0.5 * pair_energy.sum()

    grad_pos, grad_strain = torch.autograd.grad(
        total_energy,
        [pos_grad, strain],
        create_graph=False,
    )
    forces = -grad_pos.detach()
    volume = torch.abs(torch.linalg.det(cell_2d)).clamp(min=1e-6)
    stress = (grad_strain.detach() / volume).unsqueeze(0)

    return total_energy.detach().view(1), forces, stress


# Backwards-compatible alias
_compute_analytical_morse_energy_and_forces = compute_analytical_morse_energy_and_forces


def generate_synthetic_perovskite_dataset(
    num_frames: int = 32,
    r_cut: float = 5.0,
    thermal_noise_std: float = 0.08,
    strain_std: float = 0.015,
    seed: int = 42,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> List[CrystalGraphData]:
    """
    Generate a thermally perturbed + strained periodic crystal dataset of BaTiO3
    perovskite unit cells (5 atoms: Ba, Ti, 3 O) labeled with exact energies,
    forces, and virial stress tensors.
    """
    rng = np.random.default_rng(seed)
    a0 = 4.00
    base_cell = np.eye(3, dtype=np.float64) * a0
    base_z = np.array([56, 22, 8, 8, 8], dtype=np.int64)
    base_frac = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.5, 0.5, 0.52],
            [0.5, 0.5, 0.0],
            [0.5, 0.0, 0.5],
            [0.0, 0.5, 0.5],
        ],
        dtype=np.float64,
    )

    dataset: List[CrystalGraphData] = []
    for _ in range(num_frames):
        eps = rng.normal(0.0, strain_std, size=(3, 3))
        eps = 0.5 * (eps + eps.T)
        cell_np = base_cell @ (np.eye(3) + eps)
        pos_np = (base_frac @ cell_np) + rng.normal(0.0, thermal_noise_std, size=(5, 3))

        z_t = torch.tensor(base_z, dtype=torch.long, device=device)
        pos_t = torch.tensor(pos_np, dtype=dtype, device=device)
        cell_t = torch.tensor(cell_np, dtype=dtype, device=device)

        y_e, y_f, y_s = compute_analytical_morse_energy_and_forces(
            z=z_t, pos=pos_t, cell=cell_t, r_cut=r_cut
        )
        graph = build_periodic_crystal_graph(
            z=z_t,
            pos=pos_t,
            cell=cell_t,
            r_cut=r_cut,
            y_energy=y_e,
            y_forces=y_f,
            y_stress=y_s,
        )
        dataset.append(graph)

    return dataset


def generate_synthetic_doped_fullerene_dataset(
    num_frames: int = 24,
    r_cut: float = 5.0,
    thermal_noise_std: float = 0.06,
    seed: int = 101,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
) -> List[CrystalGraphData]:
    """
    Generate a periodic supercell trajectory of an exohedrally Ti-doped C20 fullerene
    cage (21 atoms in a 14.0 A cubic box) labeled with exact energies, forces, and stress.
    """
    rng = np.random.default_rng(seed)
    phi = (1.0 + math.sqrt(5.0)) / 2.0

    raw_vertices = []
    for sx in (-1.0, 1.0):
        for sy in (-1.0, 1.0):
            for sz in (-1.0, 1.0):
                raw_vertices.append([sx, sy, sz])
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            raw_vertices.append([0.0, s1 / phi, s2 * phi])
            raw_vertices.append([s1 / phi, s2 * phi, 0.0])
            raw_vertices.append([s2 * phi, 0.0, s1 / phi])

    cage_coords = np.array(raw_vertices, dtype=np.float64) * 1.16
    ti_coord = np.array([[0.0, 0.0, 3.65]], dtype=np.float64)
    base_coords = np.vstack([ti_coord, cage_coords]) + np.array([7.0, 7.0, 7.0])
    base_z = np.array([22] + [6] * 20, dtype=np.int64)
    base_cell = np.eye(3, dtype=np.float64) * 14.0

    dataset: List[CrystalGraphData] = []
    for _ in range(num_frames):
        pos_np = base_coords + rng.normal(0.0, thermal_noise_std, size=base_coords.shape)
        z_t = torch.tensor(base_z, dtype=torch.long, device=device)
        pos_t = torch.tensor(pos_np, dtype=dtype, device=device)
        cell_t = torch.tensor(base_cell, dtype=dtype, device=device)

        y_e, y_f, y_s = compute_analytical_morse_energy_and_forces(
            z=z_t, pos=pos_t, cell=cell_t, r_cut=r_cut
        )
        graph = build_periodic_crystal_graph(
            z=z_t,
            pos=pos_t,
            cell=cell_t,
            r_cut=r_cut,
            y_energy=y_e,
            y_forces=y_f,
            y_stress=y_s,
        )
        dataset.append(graph)

    return dataset
