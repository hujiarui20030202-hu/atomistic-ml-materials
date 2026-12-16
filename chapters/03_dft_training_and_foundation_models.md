# Chapter 3: DFT Data Curation, Reference Energies ($E_0$), Loss Balancing & $\Delta$-Learning

**Companion Code:** `src/training/loss_and_trainer.py`  
**Interactive Lab:** `scripts/chapter03_dft_finetuning_lab.py`

---

## 1. Learning Objectives

Having built an equivariant, conservative neural architecture in Chapter 2, how do we train it reliably on real quantum-mechanical **Density Functional Theory (DFT)** data (such as VASP `OUTCAR` / `vasprun.xml` or Quantum ESPRESSO trajectories)?

By the end of this chapter, you will understand:
1. Why raw Kohn–Sham DFT total energies span hundreds or thousands of electron-volts and cause catastrophic gradient explosions if fed unnormalized to a neural network.
2. How **stoichiometric ridge regression** extracts isolated atomic reference energies $E_0(Z)$ strictly from training structures, leaving the GNN to learn pure chemical cohesive/bonding interactions.
3. Why multi-task training requires **per-atom intensive energy normalization** alongside **heavy force weighting ($w_F \gg w_E$)** and **Huber loss** robustness.
4. How **Transfer Learning** from universal foundation potentials (`MACE-MP-0`, `CHGNet`) and **$\Delta$-Machine Learning ($\Delta$-ML)** drastically reduce the number of expensive DFT calculations needed for a new material.

---

## 2. Physical Theory & Mathematical Formulation

### 2.1 Pseudopotential Baselines & Stoichiometric $E_0(Z)$ Subtraction

When VASP or Quantum ESPRESSO computes the total energy of a 5-atom $\text{BaTiO}_3$ cell versus a 21-atom $\text{Ti-C}_{20}$ fullerene cell, the raw total energies look like $-39.4\text{ eV}$ and $-192.8\text{ eV}$. More than **98% of that magnitude** has nothing to do with interatomic chemical bonding—it comes from the internal electronic energy of isolated neutral atoms under a particular Projector Augmented-Wave (PAW) pseudopotential!

Meanwhile, thermal bond vibrations at $300\text{ K}$ change the potential energy by only $k_B T \approx 0.026\text{ eV/atom}$ ($26\text{ meV/atom}$). Asking a randomly initialized neural network readout MLP (whose initial outputs are $\sim 0.01\text{ eV}$) to fit $-192.8\text{ eV}$ forces early epochs to waste capacity learning stoichiometry counts instead of interatomic forces.

#### The Solution: Linear Decomposition of Total Energy
We decompose the total energy of structure $m$ into a linear sum of species-specific baseline offsets $E_0(Z)$ plus an environment-dependent interaction energy learned by our GNN:
$$E_{\text{total}}^{(m)} = \underbrace{\sum_{Z} N_{m, Z} \, E_0(Z)}_{\text{Isolated/Average Atomic Baseline}} + \underbrace{\sum_{i=1}^{N_m} \varepsilon_\theta\big(\mathbf{h}_i^{(L)}\big)}_{\text{GNN Bonding Energy } \sim \mathcal{O}(0.1\text{ eV/atom})}$$

If single-atom vacuum DFT calculations are unavailable, we solve the linear least-squares problem across **only the training split** ($m = 1, \dots, M_{\text{train}}$):
$$\min_{\mathbf{e}_0} \|\mathbf{A}\mathbf{e}_0 - \mathbf{E}_{\text{DFT}}\|_2^2 + \lambda \|\mathbf{e}_0\|_2^2 \quad \Longrightarrow \quad \mathbf{e}_0 = \left(\mathbf{A}^\top \mathbf{A} + \lambda \mathbf{I}\right)^{-1} \mathbf{A}^\top \mathbf{E}_{\text{DFT}}$$
where $A_{m, k}$ is the integer count of element $Z_k$ in crystal $m$, and a tiny ridge penalty ($\lambda = 10^{-6}$) resolves rank deficiency! Look at how `ridge_lambda` saves us in fixed-stoichiometry datasets: if every training frame is $\text{BaTiO}_3$ ($1\text{ Ba} : 1\text{ Ti} : 3\text{ O}$), the columns of $\mathbf{A}$ are collinear ($\text{rank}(\mathbf{A}) = 1 < 3$). Ordinary least squares (`pinv` or `solve` without $\lambda$) becomes ill-conditioned, whereas ridge regression cleanly distributes the constant baseline across $\text{Ba}, \text{Ti}, \text{O}$!

> **Data Hygiene Rule:** Always fit $E_0(Z)$ strictly on `train_data`—never on the combined `train + val + test` dataset—to prevent subtle statistical leakage into test metrics.

---

### 2.2 Intensive vs. Extensive Scaling & Force-Weighted Multi-Task Loss

Suppose a mini-batch contains one 5-atom primitive cell and one 100-atom supercell.
- Total energy $E$ is an **extensive** thermodynamic state variable ($E \propto N$). If we minimized $(E_{\text{pred}} - E_{\text{DFT}})^2$ directly, the 100-atom supercell error would be $20^2 = 400\times$ larger in the loss than the 5-atom cell! Dividing by $N_m$ makes energy-per-atom $E_m / N_m$ **intensive**.
- Atomic forces $\mathbf{F}_i \in \mathbb{R}^3$ and virial stress $\boldsymbol{\sigma} \in \mathbb{R}^{3\times 3}$ are already **intensive** local observables ($\mathcal{O}(1\text{ eV/\AA})$ regardless of supercell size).

Furthermore, a single DFT calculation on an $N$-atom structure gives us:
- **1** scalar energy label,
- **$3N$** force component labels (describing the local slope of the PES in every spatial direction!), and
- **6** independent symmetric stress components.

Because matching gradients $\nabla E$ constrains the shape of a smooth function far more strongly than matching function values $E$ at sparse points, we weight forces much higher than energy ($w_F / w_E \approx 25 \text{ to } 100$):
$$\mathcal{L}(\boldsymbol{\theta}) = w_E \, \ell_\delta\!\left(\frac{\hat{E}}{N}, \frac{E_{\text{DFT}}}{N}\right) + w_F \, \ell_\delta\!\left(\hat{\mathbf{F}}, \mathbf{F}_{\text{DFT}}\right) + w_\sigma \, \ell_\delta\!\left(\hat{\boldsymbol{\sigma}}, \boldsymbol{\sigma}_{\text{DFT}}\right)$$

#### Why Huber Loss $\ell_\delta$ Instead of Pure MSE?
In real DFT datasets (especially active-learning trajectories or rattled structures), occasional close atomic contacts produce massive repulsive forces ($|\mathbf{F}_i| > 15\text{ eV/\AA}$). Under squared error ($L_2$), a single $20\text{ eV/\AA}$ outlier dominates the gradient over thousands of near-equilibrium $0.2\text{ eV/\AA}$ configurations needed for accurate phonons. **Huber loss** behaves quadratically for small errors ($|e| \le \delta$, giving smooth convergence to zero) and linearly in the tails ($|e| > \delta$, bounding outlier gradient influence).

---

### 2.3 Universal Foundation Potentials & $\Delta$-Machine Learning ($\Delta$-ML)

In modern computational materials science, you rarely train an MLIP from scratch on 10,000 DFT frames:
1. **Universal Foundation Potentials (`MACE-MP-0`, `CHGNet`):** Pretrained on $>1.5\text{ million}$ DFT relaxation snapshots spanning 89 elements across the Periodic Table (MPtrj dataset). Both `mace-torch` and `chgnet` are pre-installed in your `.venv`! You can evaluate them zero-shot via ASE calculators and fine-tune their weights on 50–200 system-specific DFT frames.
2. **$\Delta$-Machine Learning (`build_delta_learning_dataset`):** Suppose you have a fast lower-accuracy baseline $E_{\text{base}}(\mathbf{r})$ (for instance, semi-empirical GFN-xTB, PBE-GGA, or a fast 1-layer invariant potential) and a small dataset of expensive high-level quantum calculations $E_{\text{high}}(\mathbf{r})$ (such as hybrid DFT `HSE06`, meta-GGA `r2SCAN`, or Random Phase Approximation `RPA`).
   Because the derivative operator $\nabla_{\mathbf{r}}$ is **linear**, if we train a small equivariant network $E_\Delta(\mathbf{r})$ on the smooth residual labels:
   $$\Delta E = E_{\text{high}} - E_{\text{base}}, \qquad \Delta \mathbf{F} = \mathbf{F}_{\text{high}} - \mathbf{F}_{\text{base}}$$
   then the composite potential $E_{\text{composite}}(\mathbf{r}) = E_{\text{base}}(\mathbf{r}) + E_\Delta(\mathbf{r})$ automatically yields exact conservative forces $\mathbf{F}_{\text{composite}} = \mathbf{F}_{\text{base}} + \mathbf{F}_\Delta = -\nabla_{\mathbf{r}} E_{\text{composite}}$! Because the short-range steric repulsion and coarse bonding are already captured by $E_{\text{base}}$, the residual $\Delta E$ is vastly smoother and learnable from very few samples.

---

## 3. Guided Walkthrough of the Code

Open **`src/training/loss_and_trainer.py`**:
1. **`estimate_isolated_atomic_energies_lstsq(dataset)`**: Constructs stoichiometry matrix `a_mat` and solves `(A^T A + 1e-6 I) x = A^T b` in `float64`.
2. **`EnergyForceStressLoss`**: Computes weighted MSE or Huber loss while simultaneously logging detached physical metrics in **$\text{meV/atom}$** (`energy_mae_meV_per_atom`), **$\text{meV/\AA}$** (`force_mae_meV_per_A`), and **$\text{meV/\AA}^3$** (`stress_mae_meV_per_A3`). *(Rule of thumb in computational materials physics: chemical/thermodynamic accuracy corresponds to Energy MAE $\lesssim 5\text{ meV/atom}$ and Force MAE $\lesssim 30\text{–}50\text{ meV/\AA}$.)*
3. **`build_delta_learning_dataset(target_dataset, baseline_model)`**: Evaluates `baseline_model` on each graph and constructs a clean residual `CrystalGraphData` dataset with `y_energy = E_target - E_base` and `y_forces = F_target - F_base`.

---

## 4. Hands-On Laboratory & Self-Check Exercises

Run the Chapter 3 laboratory script:
```bash
.venv/bin/python scripts/chapter03_dft_finetuning_lab.py --epochs 25
```

### What to Observe
- **Step 3.1 & 3.2:** Even *before* any gradient descent (`Epoch 0`), initializing `model.set_isolated_atomic_energies(e0_dict)` brings the multi-system ($\text{BaTiO}_3$ + $\text{Ti-C}_{20}$) energy error down to just the cohesive bonding scale!
- **Step 3.3 & Parity Figure (`outputs/chapter03_force_parity.png`):** Inspect the generated scatter plot comparing reference vs. predicted Cartesian force components across held-out perovskite and doped fullerene test structures. Notice how points align tightly along the $y = x$ diagonal across negative and positive restoring forces.
- **Step 3.4:** Observe how adding a 2-layer equivariant $\Delta$-ML residual model on top of a coarse 1-layer distance-only baseline cuts the test force error dramatically.

### Concept Check Before Moving to Chapter 4
1. *Suppose you train an MLIP using **only forces** ($w_E = 0, w_F = 25.0$). What happens to the predicted total energies $\hat{E}(\mathbf{r})$?*  
   **(Answer:** Because $\nabla_{\mathbf{r}} (E(\mathbf{r}) + C) = \nabla_{\mathbf{r}} E(\mathbf{r})$, force-only training determines the shape of the PES up to an **arbitrary integration constant $C$** per stoichiometry! Relative energy differences along a fixed-composition MD trajectory will be accurate, but comparing formation energies across different compositions requires $w_E > 0$.)
