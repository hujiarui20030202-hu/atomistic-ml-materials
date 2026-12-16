# Machine Learning for Atomistic Materials Science: A Guided Graduate Course

Welcome! This repository is a self-contained, hands-on scientific computing course designed for a physics, chemistry, materials science, or engineering graduate student entering the field of **Machine Learning for Atomistic Simulation and Materials Discovery** with little or no prior background in geometric deep learning.

All software engineering plumbing, virtual-environment dependencies, data structures, and plotting routines have already been configured and tested so that you can focus exclusively on **the underlying condensed-matter physics, mathematical derivations, and core PyTorch algorithms**.

---

## 1. The Big Picture: Why Combine Quantum Physics with Geometric Deep Learning?

Under the **Born–Oppenheimer approximation**, electrons relax instantaneously around comparatively heavy atomic nuclei. Consequently, the ground-state total energy of an $N$-atom crystal or molecule is a deterministic scalar functional of nuclear coordinates $\{\mathbf{r}_i\}_{i=1}^N$, nuclear charges $\{Z_i\}_{i=1}^N$, and periodic Bravais lattice vectors $\mathbf{h} = [\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3]^\top \in \mathbb{R}^{3\times 3}$:

$$E_{\text{BO}} = E\big(\{\mathbf{r}_i, Z_i\}_{i=1}^N, \mathbf{h}\big)$$

This high-dimensional scalar hypersurface $E(\mathbf{r}, \mathbf{h})$ is called the **Potential Energy Surface (PES)**. Almost every equilibrium and dynamical property of matter flows directly from derivatives of the PES:
- **First spatial derivatives** yield atomic forces $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E$ (driving structural relaxation and Molecular Dynamics) and the macroscopic stress tensor $\boldsymbol{\sigma} = \Omega^{-1} \partial E / \partial \boldsymbol{\varepsilon}$ (determining equations of state and elastic moduli).
- **Second spatial derivatives** yield the interatomic force-constant Hessian $\Phi_{i\alpha, j\beta} = \frac{\partial^2 E}{\partial u_{i\alpha}\partial u_{j\beta}}$, whose mass-weighted eigenvalues determine **phonon dispersion spectra**, vibrational entropy, thermal conductivity, and displacive phase transitions.

**The Computational Bottleneck:** Solving the Kohn–Sham Density Functional Theory (DFT) equations scales cubically as $\mathcal{O}(N_e^3)$ with electron count, limiting *ab initio* Molecular Dynamics to a few hundred atoms and tens of picoseconds.  
**The Geometric Deep Learning Solution:** By baking exact **crystallographic periodicity**, **Euclidean $E(3)$ group symmetries**, and **conservative analytical differentiation** directly into neural network architectures, **Machine Learning Interatomic Potentials (MLIPs)** reproduce quantum-mechanical energies, forces, and stresses at $\mathcal{O}(N)$ linear scaling—$10^4$ to $10^6$ times faster than DFT—while **Generative Flow/Diffusion Models** invert the problem to propose entirely new, thermodynamically stable crystal structures.

---

## 2. Environment Setup & Quickstart

Create an isolated Python virtual environment (Python 3.10+) and install the scientific computing dependencies (`torch`, `torch_geometric`, `e3nn`, `ase`, `pymatgen`, `mace-torch`, `chgnet`, `mp-api`, `numpy`, `scipy`, `matplotlib`, `pytest`) together with the local `src` package in editable mode:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# Verify all 6 chapters of physical & mathematical invariants in < 3 seconds:
pytest tests -v
```

---

## 3. Guided Six-Chapter Curriculum

Work through the six chapters in order. For each chapter:
1. **Read the Guided Chapter Note** in `chapters/` (explains the physics, derives every equation from scratch, and points to the exact lines of code).
2. **Inspect the Core Implementation** in `src/` (modular, heavily commented PyTorch).
3. **Run the Interactive Computational Lab** in `scripts/` (prints quantitative physical experiments and saves diagnostic plots into `outputs/`).

| Chapter | Guided Textbook Note | Core Source Module | Runnable Computational Lab | Key Physical & Mathematical Concepts |
| :--- | :--- | :--- | :--- | :--- |
| **Chapter 1** | [01_periodic_crystals_and_graphs.md](chapters/01_periodic_crystals_and_graphs.md) | `src/data/crystal_graph.py` | `scripts/chapter01_periodic_graphs_lab.py` | Bravais & reciprocal lattices, perpendicular cell heights $h_{\perp, k}$, failure of naive minimum-image wrapping, periodic multi-graphs, $C^1$ cutoff envelopes, Radial Distribution Function $g(r)$. |
| **Chapter 2** | [02_symmetry_equivariance_and_forces.md](chapters/02_symmetry_equivariance_and_forces.md) | `src/models/crystal_gnn.py` | `scripts/chapter02_equivariant_potentials_lab.py` | $E(3)$ vs. $SO(3)$ group symmetry, why 2-body invariant GNNs are blind to bond angles, $L=0/L=1$ equivariant message passing & $\mathcal{O}(Nk)$ inner-product contractions, conservative autograd forces $\mathbf{F} = -\nabla E$ & virial stress. |
| **Chapter 3** | [03_dft_training_and_foundation_models.md](chapters/03_dft_training_and_foundation_models.md) | `src/training/loss_and_trainer.py` | `scripts/chapter03_dft_finetuning_lab.py` | Kohn–Sham pseudopotential energy offsets, stoichiometric ridge regression for $E_0(Z)$, intensive/extensive scaling, Huber force-weighted multi-task loss, foundation potentials (`MACE-MP-0`/`CHGNet`) & $\Delta$-Machine Learning. |
| **Chapter 4** | [04_md_relaxation_and_phonons.md](chapters/04_md_relaxation_and_phonons.md) | `src/physics/dynamics_and_phonons.py` | `scripts/chapter04_dynamics_and_phonons_lab.py` | Symplectic Velocity-Verlet NVE & Liouville's theorem, Langevin NVT thermostatting, geometry optimization, Equation of State & Bulk Modulus $B_0$, finite-displacement Hessian, dynamical matrix $D(\mathbf{q}=\mathbf{0})$, acoustic sum rule, soft modes & quantum vibrational free energy $F_{\text{vib}}(T)$. |
| **Chapter 5** | [05_uncertainty_and_active_learning.md](chapters/05_uncertainty_and_active_learning.md) | `src/active_learning/committee_and_al.py` | `scripts/chapter05_active_learning_lab.py` | Short-range PES "holes" & ZBL/Pauli repulsive priors, epistemic vs. aleatoric error, conservative Query-by-Committee ensembles ($\sigma_{F, i}$), 3-regime uncertainty gating, autonomous on-the-fly Active Learning. |
| **Chapter 6** | [06_generative_crystal_design_and_hull.md](chapters/06_generative_crystal_design_and_hull.md) | `src/generative/crystal_flow_matching.py` | `scripts/chapter06_generative_crystal_lab.py` | Product geometry of crystals, wrapped geodesics on the flat 3-torus $\mathbb{T}^3 = [0,1)^3$, zero-drift Conditional Riemannian Flow Matching, ODE crystal generation, structural relaxation & thermodynamic Convex Hull ($E_{\text{hull}}$) phase diagrams. |

---

## 4. Repository Layout

```text
ai4materials_portfolio/
├── README.md                                        # Master syllabus & quickstart guide
├── pyproject.toml                                   # Package configuration & pytest settings
├── requirements.txt                                 # Scientific Python dependencies
├── chapters/                                        # Step-by-step graduate textbook chapters
│   ├── 01_periodic_crystals_and_graphs.md
│   ├── 02_symmetry_equivariance_and_forces.md
│   ├── 03_dft_training_and_foundation_models.md
│   ├── 04_md_relaxation_and_phonons.md
│   ├── 05_uncertainty_and_active_learning.md
│   └── 06_generative_crystal_design_and_hull.md
├── src/                                             # Clean, modular PyTorch implementations
│   ├── data/crystal_graph.py
│   ├── models/crystal_gnn.py
│   ├── training/loss_and_trainer.py
│   ├── physics/dynamics_and_phonons.py
│   ├── active_learning/committee_and_al.py
│   └── generative/crystal_flow_matching.py
├── scripts/                                         # Self-contained runnable labs for Chapters 1-6
│   ├── chapter01_periodic_graphs_lab.py
│   ├── chapter02_equivariant_potentials_lab.py
│   ├── chapter03_dft_finetuning_lab.py
│   ├── chapter04_dynamics_and_phonons_lab.py
│   ├── chapter05_active_learning_lab.py
│   └── chapter06_generative_crystal_lab.py
├── outputs/                                         # Generated physical diagnostic plots (.png)
└── tests/                                           # Automated verification of symmetries & physics
    ├── test_equivariance_and_forces.py
    └── test_physics_al_and_generative.py
```

---

## 5. Running All Six Chapter Laboratories

You can run any chapter's laboratory independently:

```bash
.venv/bin/python scripts/chapter01_periodic_graphs_lab.py
.venv/bin/python scripts/chapter02_equivariant_potentials_lab.py
.venv/bin/python scripts/chapter03_dft_finetuning_lab.py --epochs 25
.venv/bin/python scripts/chapter04_dynamics_and_phonons_lab.py
.venv/bin/python scripts/chapter05_active_learning_lab.py
.venv/bin/python scripts/chapter06_generative_crystal_lab.py
```

Start by opening **[chapters/01_periodic_crystals_and_graphs.md](chapters/01_periodic_crystals_and_graphs.md)**!
