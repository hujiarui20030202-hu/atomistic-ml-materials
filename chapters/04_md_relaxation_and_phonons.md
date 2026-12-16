# Chapter 4: Statistical Mechanics, Molecular Dynamics, Equation of State & Phonons

**Companion Code:** `src/physics/dynamics_and_phonons.py`  
**Interactive Lab:** `scripts/chapter04_dynamics_and_phonons_lab.py`

---

## 1. Learning Objectives

A pivotal lesson in atomistic machine learning is that **low static test-set Force MAE does not automatically guarantee physically valid simulations**. A potential with $25\text{ meV/\AA}$ test error can still exhibit energy drift in Molecular Dynamics, predict wrong elastic compressibility, or produce unphysical imaginary phonon modes!

In this chapter, you will turn your trained PyTorch potential into a complete **computational condensed-matter physics engine** and learn:
1. Why naive Euler time-stepping fails in Molecular Dynamics, and how the **symplectic Velocity–Verlet integrator** preserves phase-space volume (Liouville's theorem) and conserves total microcanonical (**NVE**) energy.
2. How the **Langevin (BAOAB) stochastic thermostat** couples a crystal to a heat bath at temperature $T$ (**NVT** ensemble) via the **Fluctuation–Dissipation Theorem**.
3. How to relax perturbed crystals to mechanical equilibrium ($\max_i \|\mathbf{F}_i\|_2 \to 0$) and fit the hydrostatic **Equation of State $E(V)$** to extract the isothermal **Bulk Modulus $B_0$** in Gigapascals ($\text{GPa}$).
4. How to construct the $3N \times 3N$ **Force-Constant Hessian $\boldsymbol{\Phi}$** and mass-weighted **Dynamical Matrix $\mathbf{D}(\mathbf{q}=\mathbf{0})$**, verify the **3 zero-frequency acoustic translational modes**, diagnose dynamical instabilities (soft modes), and compute quantum Bose–Einstein **vibrational Helmholtz free energy $F_{\text{vib}}(T)$**.

---

## 2. Physical Theory & Mathematical Formulation

### 2.1 Atomistic Units: Bridging $(\text{eV}, \text{\AA}, \text{u}, \text{fs})$

In electronic-structure codes (VASP, ASE, Quantum ESPRESSO), energies are measured in electron-volts ($\text{eV}$), positions in Ångströms ($\text{\AA}$), atomic masses in unified atomic mass units ($\text{u} = \text{g/mol}$), and time in femtoseconds ($1\text{ fs} = 10^{-15}\text{ s}$).

Before integrating Newton's Second Law $m_i \ddot{\mathbf{r}}_i = \mathbf{F}_i$, you must account for the dimensional conversion factor (`EV_TO_U_A2_FS2` in `src/physics/dynamics_and_phonons.py`):
$$1\,\text{u}\cdot\left(\frac{\text{\AA}}{\text{fs}}\right)^2 = \frac{1.660539\times 10^{-27}\text{ kg} \times (10^{-10}\text{ m} / 10^{-15}\text{ s})^2}{1.6021766\times 10^{-19}\text{ J/eV}} = 103.64269\,\text{eV}$$

Therefore:
- **Acceleration** in $\text{\AA/fs}^2$: $\quad \mathbf{a}_i = \dfrac{\mathbf{F}_i\,[\text{eV/\AA}]}{103.64269 \times m_i\,[\text{u}]}$
- **Kinetic Energy** in $\text{eV}$: $\quad E_{\text{kin}} = \dfrac{1}{2} \times 103.64269 \sum_{i=1}^N m_i \|\mathbf{v}_i\|_2^2$
- **Instantaneous Kinetic Temperature** (by Equipartition over $N_f = 3N - 3$ internal degrees of freedom after zeroing center-of-mass momentum $\sum_i m_i \mathbf{v}_i = \mathbf{0}$):
  $$\frac{1}{2} N_f k_B T = E_{\text{kin}} \quad \Longrightarrow \quad T = \frac{2 E_{\text{kin}}}{(3N - 3) k_B}, \qquad k_B = 8.617333\times 10^{-5}\,\text{eV/K}$$

---

### 2.2 Symplectic NVE Velocity–Verlet vs. Canonical NVT Langevin Dynamics

#### Microcanonical (NVE) Velocity–Verlet
For an isolated Hamiltonian $H(\mathbf{r}, \mathbf{p}) = \sum_i \frac{\|\mathbf{p}_i\|_2^2}{2m_i} + E(\mathbf{r})$, a forward Euler update ($\mathbf{r}_{t+\Delta t} = \mathbf{r}_t + \mathbf{v}_t \Delta t$, $\mathbf{v}_{t+\Delta t} = \mathbf{v}_t + \mathbf{a}_t \Delta t$) spirals outward in phase space, pumping artificial energy into every harmonic oscillator mode!

The **Velocity–Verlet** algorithm splits time evolution symmetric-reversibly (`B-A-B` Trotter factorization of the Liouville operator):
1. **Half-step momentum kick (`B`):** $\quad \mathbf{v}_i\big(t + \tfrac{\Delta t}{2}\big) = \mathbf{v}_i(t) + \tfrac{1}{2}\mathbf{a}_i(t)\Delta t$
2. **Full-step position drift (`A`):** $\quad \mathbf{r}_i(t + \Delta t) = \mathbf{r}_i(t) + \mathbf{v}_i\big(t + \tfrac{\Delta t}{2}\big)\Delta t$
3. **Recompute conservative forces:** $\quad \mathbf{F}_i(t + \Delta t) = -\nabla_{\mathbf{r}_i} E\big(\mathbf{r}(t + \Delta t)\big)$
4. **Second half-step momentum kick (`B`):** $\quad \mathbf{v}_i(t + \Delta t) = \mathbf{v}_i\big(t + \tfrac{\Delta t}{2}\big) + \tfrac{1}{2}\mathbf{a}_i(t + \Delta t)\Delta t$

Because each sub-step is a shear transformation in $(\mathbf{r}, \mathbf{p})$ phase space with Jacobian determinant $\det J = 1$, Velocity–Verlet is **symplectic** and time-reversible: it conserves an exact "shadow Hamiltonian" $\tilde{H} = H + \mathcal{O}(\Delta t^2)$ indefinitely without secular energy drift—*provided* $\mathbf{F} = -\nabla E$ and $f_{\text{cut}}(r)$ is smooth!

#### Canonical (NVT) Langevin (`BAOAB`) Thermostat
Real laboratory experiments occur at constant temperature $T$ rather than constant internal energy $E$. In `run_molecular_dynamics(..., ensemble="nvt")`, we insert an exact **Ornstein–Uhlenbeck stochastic velocity damping + thermal kick (`O`-step)** in the middle of the position drift:
$$\mathbf{v}_i \leftarrow c_1 \mathbf{v}_i + c_2 \sqrt{\frac{k_B T}{m_i}} \, \boldsymbol{\xi}_i, \qquad c_1 = e^{-\gamma \Delta t}, \quad c_2 = \sqrt{1 - c_1^2}, \quad \boldsymbol{\xi}_i \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_3)$$
Notice that $c_1^2 + c_2^2 = 1$ enforces the **Fluctuation–Dissipation Theorem**: viscous friction ($\gamma$) removes energy at the exact rate thermal Gaussian kicks inject it, sampling the canonical Boltzmann distribution $\rho(\mathbf{r}, \mathbf{p}) \propto \exp(-H / k_B T)$!

---

### 2.3 Hydrostatic Equation of State & Bulk Modulus $B_0$

How stiff is a crystal against uniform compression? If we scale the relaxed unit cell and atomic coordinates isotropically ($\mathbf{h}(s) = s\,\mathbf{h}_0$, $V(s) = s^3 V_0$) around the equilibrium volume $V_0$, the **isothermal Bulk Modulus $B_0$** measures the curvature of $E(V)$ at its minimum:
$$B_0 = -V \left(\frac{\partial P}{\partial V}\right)_T = V_0 \left.\frac{\partial^2 E}{\partial V^2}\right|_{V = V_0}$$
Since $1\,\text{eV/\AA}^3 = 160.21766\,\text{GPa}$, multiplying $V_0 \frac{\partial^2 E}{\partial V^2}$ (in $\text{eV/\AA}^3$) by `160.21766` converts directly into **Gigapascals ($\text{GPa}$)** (typical oxides and perovskites lie in the $100\text{–}250\text{ GPa}$ range).

---

### 2.4 Harmonic Lattice Dynamics, Phonons & Vibrational Free Energy

Expand the Potential Energy Surface in a Taylor series around a relaxed mechanical equilibrium structure $\mathbf{r}^{(0)}$ (where $\mathbf{F}_i(\mathbf{r}^{(0)}) = \mathbf{0}$) in terms of small atomic displacements $\mathbf{u}_i = \mathbf{r}_i - \mathbf{r}_i^{(0)}$:
$$E(\mathbf{r}^{(0)} + \mathbf{u}) = E(\mathbf{r}^{(0)}) + \frac{1}{2} \sum_{i,\alpha} \sum_{j,\beta} \Phi_{i\alpha, j\beta} \, u_{i\alpha} u_{j\beta} + \mathcal{O}(\mathbf{u}^3)$$
where $\boldsymbol{\Phi} \in \mathbb{R}^{3N \times 3N}$ is the **Harmonic Force-Constant Matrix (Hessian)**:
$$\Phi_{i\alpha, j\beta} = \left.\frac{\partial^2 E}{\partial u_{i\alpha} \partial u_{j\beta}}\right|_{\mathbf{u}=\mathbf{0}} = -\left.\frac{\partial F_{i\alpha}}{\partial u_{j\beta}}\right|_{\mathbf{u}=\mathbf{0}} \approx -\frac{F_{i\alpha}(+\delta \mathbf{e}_{j\beta}) - F_{i\alpha}(-\delta \mathbf{e}_{j\beta})}{2\delta}$$

Substituting plane-wave normal modes $\mathbf{u}_i(t) = \frac{1}{\sqrt{m_i}} \boldsymbol{\epsilon}_i e^{-i\omega t}$ at the Brillouin-zone center ($\Gamma$-point, wavevector $\mathbf{q} = \mathbf{0}$) yields the Hermitian eigenvalue equation for the **Mass-Weighted Dynamical Matrix $\mathbf{D}$**:
$$\sum_{j,\beta} D_{i\alpha, j\beta} \, \epsilon_{j\beta} = \omega^2 \, \epsilon_{i\alpha}, \qquad D_{i\alpha, j\beta} = \frac{\Phi_{i\alpha, j\beta}}{\sqrt{m_i m_j}}$$

#### Three Physical Diagnostics Inside the Eigenvalues $\omega_\nu^2$ ($\nu = 1, \dots, 3N$)
1. **The 3 Zero-Frequency Acoustic Modes (Acoustic Sum Rule):**
   Because shifting the entire crystal rigidly by a constant vector $\mathbf{u}_i = \mathbf{c}$ cannot change the energy or create restoring forces ($\sum_j \Phi_{i\alpha, j\beta} = 0$), **every translation-invariant potential MUST exhibit exactly 3 eigenvalues with $\omega_1 = \omega_2 = \omega_3 = 0\,\text{THz}$**! Checking that your 3 acoustic modes vanish to $< 0.01\text{ THz}$ is a razor-sharp test of translational symmetry and numerical convergence.
2. **Dynamical Stability vs. Displacive Soft Modes ($\omega_\nu^2 < 0$):**
   - If all $3N - 3$ optical modes have $\omega_\nu^2 > 0$, the crystal sits in a true local minimum of the PES (dynamically stable).
   - If an optical eigenvalue is negative ($\omega_\nu^2 < 0$, conventionally plotted as a negative frequency $-\sqrt{|\omega_\nu^2|}$), $\mathbf{r}^{(0)}$ is a **saddle point**! Displacing atoms along that eigenvector spontaneously lowers the crystal's energy—this is the exact microscopic mechanism of **ferroelectric soft-mode phase transitions** in perovskites like $\text{BaTiO}_3$!
3. **Quantum Vibrational Helmholtz Free Energy $F_{\text{vib}}(T)$:**
   Quantizing each positive optical normal mode $\omega_\nu > 0$ as an independent quantum harmonic oscillator with Bose–Einstein thermal occupation gives the finite-temperature vibrational contribution to phase stability:
   $$F_{\text{vib}}(T) = \underbrace{\sum_{\nu=4}^{3N} \frac{1}{2}\hbar\omega_\nu}_{\text{Zero-Point Energy (ZPE)}} + k_B T \sum_{\nu=4}^{3N} \ln\!\left(1 - e^{-\hbar\omega_\nu / k_B T}\right)$$

---

## 3. Hands-On Laboratory & Self-Check Exercises

Run the Chapter 4 laboratory script:
```bash
.venv/bin/python scripts/chapter04_dynamics_and_phonons_lab.py
```

### What to Observe in the Output & Plot (`outputs/chapter04_md_and_eos.png`)
- **Experiment 4.1:** Watch adaptive force relaxation drive $\max_i \|\mathbf{F}_i\|_2$ down below $0.005\text{ eV/\AA}$.
- **Experiment 4.2:** Inspect the right panel of `outputs/chapter04_md_and_eos.png`: the smooth parabolic Equation of State $\Delta E(V)$ yields equilibrium volume $V_0$ and Bulk Modulus $B_0$ in $\text{GPa}$.
- **Experiment 4.3:** Look at the 15 printed phonon frequencies of the 5-atom $\text{BaTiO}_3$ unit cell: confirm that the 3 acoustic modes sit right at $0.000\text{ THz}$, while the 12 optical branches have positive frequencies ($\text{num\_imaginary\_optical\_modes} = 0$), yielding a concrete quantum Zero-Point Energy and $300\text{ K}$ Helmholtz free energy $F_{\text{vib}}$.
- **Experiment 4.4:** Inspect the left panel of `outputs/chapter04_md_and_eos.png`: while kinetic energy $\Delta E_{\text{kin}}(t)$ and potential energy $\Delta E_{\text{pot}}(t)$ oscillate out-of-phase by tens of $\text{meV/atom}$ as bonds vibrate, their sum $\Delta E_{\text{tot}}(t)$ remains a flat horizontal line!

### Concept Check Before Moving to Chapter 5
1. *Why did we relax the atomic positions (`Experiment 4.1`) **before** computing the phonon dynamical matrix (`Experiment 4.3`)?*  
   **(Answer:** The harmonic oscillator derivation assumes the linear gradient term $\nabla E(\mathbf{r}^{(0)}) \cdot \mathbf{u}$ in the Taylor expansion vanishes! Evaluating the Hessian at a non-equilibrium configuration where $\mathbf{F}_i \neq \mathbf{0}$ mixes slope curvature with internal stresses and produces spurious imaginary frequencies.)
