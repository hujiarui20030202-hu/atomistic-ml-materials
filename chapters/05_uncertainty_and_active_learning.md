# Chapter 5: Short-Range Physical Priors, Committee Uncertainty & Active Learning

**Companion Code:** `src/active_learning/committee_and_al.py` & `ShortRangeRepulsiveCore` in `src/models/crystal_gnn.py`  
**Interactive Lab:** `scripts/chapter05_active_learning_lab.py`

---

## 1. Learning Objectives

Suppose you train an equivariant potential on 50 DFT snapshots sampled at room temperature ($300\text{ K}$), achieving an impressive $10\text{ meV/\AA}$ Force MAE. Confident in your model, you launch a long Molecular Dynamics run at $1200\text{ K}$ to study ionic diffusion or melting. After 5 picoseconds, two oxygen atoms happen to collide to a distance of $0.85\,\text{\AA}$—a regime never visited at $300\text{ K}$. Suddenly, the neural network predicts an *attractive* force, fusing the two nuclei together and crashing the simulation!

This notorious failure mode is called a **Potential Energy Surface (PES) hole**. By the end of this chapter, you will know the two industry-standard techniques that solve it:
1. **Physics-Informed Short-Range Priors:** Embedding an analytical Pauli / Ziegler–Biersack–Littmark (ZBL)-style repulsive core $V_{\text{rep}}(r) \propto r^{-p}$ so short-range nuclear collisions are *guaranteed* to repel regardless of neural network weights.
2. **Epistemic Uncertainty Quantification & On-the-Fly Active Learning:** Building a conservative **Query-by-Committee** ensemble that measures its own disagreement $\sigma_{F, i}(\mathbf{r})$ *without ground-truth DFT labels*, flags Out-of-Distribution (OOD) configurations during exploration, queries the quantum oracle only where needed, and heals its own PES holes autonomously!

---

## 2. Physical Theory & Mathematical Formulation

### 2.1 Why Neural Potentials Hallucinate Short-Range "Holes"

In quantum mechanics, when two atoms approach closer than $r \lesssim 1.0\,\text{\AA}$, two fierce repulsive mechanisms dominate:
1. **Pauli Exclusion Principle:** Overlapping closed-shell core electron wavefunctions must orthogonalize, sharply raising kinetic energy.
2. **Screened Nuclear Coulomb Repulsion (ZBL regime):** Bare nuclear charges $+Z_i e$ and $+Z_j e$ repel as $\frac{Z_i Z_j e^2}{4\pi\varepsilon_0 r_{ij}} \phi_{\text{screen}}(r_{ij})$.

Because Boltzmann probability $\exp(-\Delta E / k_B T)$ vanishes exponentially in this high-energy wall, equilibrium DFT datasets contain **zero data points** at $r < 1.1\,\text{\AA}$. Smooth neural basis functions (like Gaussian RBFs) swiftly decay toward zero or extrapolate arbitrarily when $r \to 0$, often creating an unphysical negative energy well ("hole") at $r \approx 0.5\,\text{\AA}$.

#### The Hybrid Physics + ML Fix (`ShortRangeRepulsiveCore`)
In `EquivariantCrystalMPNN(..., use_repulsive_core=True)`, we add a smooth, parameter-free analytical repulsive pair potential active strictly inside $d_{ij} < r_{\text{short}}$ (e.g. $r_{\text{short}} = 1.15\,\text{\AA}$, well below normal covalent bond lengths):
$$V_{\text{rep}}(d_{ij}) = \epsilon_{\text{rep}} \left(\frac{r_0}{d_{ij}}\right)^4 \left[1 - \left(\frac{d_{ij}}{r_{\text{short}}}\right)^2\right]^2 \cdot \mathbb{I}(d_{ij} < r_{\text{short}})$$
Notice the squared factor $\left[1 - (d / r_{\text{short}})^2\right]^2$:
- For $d_{ij} \ge r_{\text{short}}$ (all normal equilibrium bonds!), $V_{\text{rep}} = 0$ and $\frac{dV_{\text{rep}}}{dd} = 0$, so the neural network retains 100% flexibility to fit quantum bonding.
- As $d_{ij} \to 0$, $V_{\text{rep}}(d_{ij}) \to +\infty$ and $-\frac{dV_{\text{rep}}}{dd} \to +\infty$, erecting an impenetrable physical wall against nuclear fusion!

---

### 2.2 Aleatoric vs. Epistemic Uncertainty & Conservative Committees

In statistical learning, prediction error has two distinct sources:
- **Aleatoric Uncertainty (Irreducible Data Noise):** E.g., incomplete k-point mesh convergence or finite plane-wave cutoff jitter in DFT. Collecting more data at the *same* point cannot eliminate it.
- **Epistemic Uncertainty (Model Ignorance due to Missing Data):** High variance in regions of phase space where the model has never seen training structures. Adding a single DFT calculation there collapses epistemic uncertainty!

#### Query-by-Committee (`MLIPCommittee`)
Train $M$ independent equivariant potentials $\{E^{(1)}(\mathbf{r}), \dots, E^{(M)}(\mathbf{r})\}$ (typically $M = 3\text{ to }5$) initialized with different random weight seeds and shuffled mini-batch orders.
1. **Ensemble-Mean Potential & Forces:**
   $$\bar{E}(\mathbf{r}) = \frac{1}{M}\sum_{m=1}^M E^{(m)}(\mathbf{r}), \qquad \bar{\mathbf{F}}_i(\mathbf{r}) = \frac{1}{M}\sum_{m=1}^M \mathbf{F}_i^{(m)}(\mathbf{r}) = -\nabla_{\mathbf{r}_i} \bar{E}(\mathbf{r})$$
   Notice that **averaging $M$ conservative potentials produces an exact conservative potential**—so running MD with the committee mean $\bar{\mathbf{F}}_i$ still conserves total NVE energy!
2. **Per-Atom Epistemic Force Uncertainty $\sigma_{F, i}(\mathbf{r})$:**
   $$\sigma_{F, i}(\mathbf{r}) = \sqrt{\frac{1}{M} \sum_{m=1}^M \left\|\mathbf{F}_i^{(m)}(\mathbf{r}) - \bar{\mathbf{F}}_i(\mathbf{r})\right\|_2^2}, \qquad \sigma_{F, \max}(\mathbf{r}) = \max_{1 \le i \le N} \sigma_{F, i}(\mathbf{r})$$
   - Inside the training manifold, all $M$ networks are pinned to the same DFT forces, so $\sigma_{F, \max}$ is small ($\sim 10\text{–}30\text{ meV/\AA}$).
   - Outside the training manifold (e.g., high-temperature distortion, vacancy hopping, surface cleavage), each network's random nonlinear weights extrapolate differently, causing $\sigma_{F, \max}$ to spike sharply!

---

### 2.3 The Three-Regime Active Learning Gate (`DP-GEN` / `MACE-AL` Paradigm)

During an autonomous exploration simulation (`classify_frame_uncertainty` in `src/active_learning/committee_and_al.py`), every explored frame is routed into one of three physical regimes using two thresholds $(\sigma_{\text{low}}, \sigma_{\text{high}})$:

| Regime | Criterion | Physical Meaning | Automated Action |
| :--- | :--- | :--- | :--- |
| **1. Trust** | $\sigma_{F, \max} < \sigma_{\text{low}}$ | Well inside known training phase space; MLIP is already accurate. | **Skip DFT** (saves 99% of compute!). |
| **2. Acquire** | $\sigma_{\text{low}} \le \sigma_{F, \max} \le \sigma_{\text{high}}$ | Informative Out-of-Distribution configuration (new thermal distortion or reaction barrier). | **Run single-point DFT** & add to training pool! |
| **3. Unphysical** | $\sigma_{F, \max} > \sigma_{\text{high}}$ | Severe atomic overlap or shattered geometry; Kohn–Sham SCF would fail to converge anyway. | **Discard & terminate** trajectory branch. |

Repeating **Explore (MD at increasing $T, P$) $\to$ Filter by $\sigma_{F, \max}$ $\to$ Label via DFT $\to$ Retrain Committee** builds an industrial-grade potential across complex phase diagrams using $10\times\text{–}100\times$ fewer DFT calculations than uniform grid or *ab initio* MD sampling!

---

## 3. Hands-On Laboratory & Self-Check Exercises

Run the Chapter 5 laboratory script:
```bash
.venv/bin/python scripts/chapter05_active_learning_lab.py
```

### What to Observe in the Output & Plot (`outputs/chapter05_active_learning.png`)
- **Experiment 5.1:** On a compressed $0.75\,\text{\AA}$ $\text{O–O}$ dimer, compare the force on the right atom without vs. with `ShortRangeRepulsiveCore`: the analytical core injects a powerful $+x$ restoring repulsion that prevents nuclear collapse even on an untrained network!
- **Experiment 5.2 & Left Panel of `chapter05_active_learning.png`:** When the 3-member committee is trained only on 12 low-temperature ($T \approx 100\text{ K}$) structures, observe how cleanly $\sigma_{F, \max}$ separates low-temperature in-distribution structures (blue cluster, bottom-left) from high-temperature strained out-of-distribution structures (red cluster, top-right), correlating strongly with the actual (hidden!) ground-truth force error.
- **Experiment 5.3 & Right Panel of `chapter05_active_learning.png`:** After automatically acquiring just the **top 8 most uncertain frames** from an unlabeled exploration pool, querying the reference oracle, and retraining, both the held-out High-T OOD Force MAE and the committee's epistemic uncertainty drop dramatically!

### Concept Check Before Moving to Chapter 6
1. *Why do we rank candidate acquisitions by the **maximum** atomic force uncertainty $\max_i \sigma_{F, i}$ in a crystal rather than the **mean** uncertainty $\frac{1}{N}\sum_i \sigma_{F, i}$?*  
   **(Answer:** Local defects, transition states, or diffusing dopants inside a 200-atom supercell involve only 2–5 distorted atoms while the remaining 195 bulk atoms sit near equilibrium! Averaging over $N$ dilutes the local defect signal by $1/N$, whereas $\max_i \sigma_{F, i}$ immediately pinpoints a single poorly modeled local environment.)
