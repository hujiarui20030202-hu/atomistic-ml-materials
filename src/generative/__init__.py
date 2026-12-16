"""
Chapter 6: Riemannian flow matching on the periodic torus and convex-hull stability.
"""

from src.generative.crystal_flow_matching import (
    PeriodicCrystalFlowNet,
    PhaseEntry,
    compute_binary_convex_hull,
    sample_crystal_structures_ode,
    torus_geodesic_displacement,
    torus_geodesic_interpolate,
    train_crystal_flow_matching,
    wrap_fractional_coords,
)

__all__ = [
    "wrap_fractional_coords",
    "torus_geodesic_displacement",
    "torus_geodesic_interpolate",
    "PeriodicCrystalFlowNet",
    "train_crystal_flow_matching",
    "sample_crystal_structures_ode",
    "PhaseEntry",
    "compute_binary_convex_hull",
]
