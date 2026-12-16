# Chapter 6: Inverse Materials Design — Torus Flow Matching & Convex Hull Phase Stability

**Companion Code:** `src/generative/crystal_flow_matching.py`  
**Interactive Lab:** `scripts/chapter06_generative_crystal_lab.py`

---

## 1. Learning Objectives

Chapters 1–5 solved the **Forward Problem** of computational materials science:
$$\text{Crystal Structure } \mathcal{S} = (\mathbf{Z}, \mathbf{F}, \mathbf{h}) \quad \xrightarrow{\text{Equivariant MLIP}} \quad E, \mathbf{F}_i, \boldsymbol{\sigma}, \omega(\mathbf{q}), F_{\text{vib}}(T)$$

Yet the ultimate goal of materials discovery—finding a room-temperature superconductor, a high-coercivity rare-earth-free permanent magnet, or a solid-state Li-ion electrolyte—is the **Inverse Problem**:
$$\text{Target Composition / Property } c \quad \xrightarrow{\text{Generative Model}} \quad \text{Novel, Synthesizable Crystal } \mathcal{S} = (\mathbf{Z}, \mathbf{F}, \mathbf{h})$$

By the end of this final chapter, you will understand:
1. Why standard Euclidean diffusion models (used for images or isolated molecules in $\mathbb{R}^{3N}$) fail on periodic crystals, and how crystals live on a **Riemannian Product Manifold** involving the flat 3-torus $\mathbb{T}^3 = [0, 1)^3$.
2. How **Conditional Riemannian Flow Matching** (`FlowMM`, and closely related to score-based crystal diffusion in `DiffCSP` and `MatterGen`) transports uniform random noise $\mathbf{F}_0 \sim \mathcal{U}(\mathbb{T}^{3N})$ along shortest periodic torus geodesics into ordered crystal Wyckoff sites—and why global translation drift must be quotiented out!
3. Why local mechanical stability ($\mathbf{F}_i = \mathbf{0}$) is **not sufficient** for a generated crystal to exist in nature, and how to construct a **0 K Binary Thermodynamic Phase Diagram (Convex Hull)** to compute **Energy Above the Hull ($E_{\text{hull}}$)**!

---

## 2. Physical Theory & Mathematical Formulation

### 2.1 The Product Manifold of Periodic Crystals & Flat Torus Geodesics

A periodic crystal with $N$ unit-cell atoms is uniquely specified by three coupled objects living in three distinct mathematical spaces:
$$\mathcal{S} = (\mathbf{Z}, \mathbf{F}, \mathbf{h}) \in \underbrace{\{1, \dots, Z_{\max}\}^N}_{\text{Discrete Species}} \times \underbrace{\mathbb{T}^{3N}}_{\text{Fractional Torus } [0,1)^{N\times 3}} \times \underbrace{\mathbb{R}_+^{3\times 3} / SO(3)}_{\text{Orientation-Quotiented Lattice}}$$

Focus on the fractional coordinates $\mathbf{f}_i \in [0, 1)^3$. Because fractional coordinate $0.98$ and fractional coordinate $0.02$ are separated across the periodic unit-cell face by only **$\Delta f = +0.04$** (not $-0.96$!), $[0, 1)^3$ has the topology and metric of a **3D flat Riemannian hypertorus $\mathbb{T}^3 = (\mathbb{R}/\mathbb{Z})^3$**!

On $\mathbb{T}^3$, the shortest geodesic tangent vector (`torus_geodesic_displacement` in `src/generative/crystal_flow_matching.py`) from a starting point $\mathbf{f}_0$ to a target crystal site $\mathbf{f}_1$ is:
$$\mathbf{u}(\mathbf{f}_0 \to \mathbf{f}_1) = \Big((\mathbf{f}_1 - \mathbf{f}_0 + 0.5) \bmod 1.0\Big) - 0.5 \in [-0.5, +0.5)^3$$

#### Quotienting Out Global Rigid Translation ($\mathbb{T}^{3N} / \mathbb{T}^3$)
Suppose you shift *every* fractional coordinate in a crystal by the same vector $\boldsymbol{\delta} \in \mathbb{T}^3$. Physically, it is the **exact same crystal**! If a random noise draw $\mathbf{F}_0$ happens to have an average displacement $\bar{\mathbf{u}} = \frac{1}{N}\sum_{i=1}^N \mathbf{u}_i \neq \mathbf{0}$ relative to $\mathbf{F}_1$, forcing the neural network to predict $\bar{\mathbf{u}}$ asks it to guess an arbitrary unobservable origin shift!

In `torus_geodesic_interpolate(f_0, f_1, t)`, we first align $\mathbf{F}_0$ to remove the center-of-mass translation offset (`aligned_f0 = (f_0 + raw_u.mean(0)) mod 1`), and we enforce $\sum_{i=1}^N \mathbf{v}_{\theta, i}(\mathbf{F}_t, t) = \mathbf{0}$ inside `PeriodicCrystalFlowNet.forward()` so all flow trajectories evolve strictly on the translation-invariant quotient manifold!

---

### 2.2 Conditional Riemannian Flow Matching on $\mathbb{T}^{3N}$

In **Flow Matching** (Lipman et al. / Chen & Lipman; adapted to crystals in Miller et al. `FlowMM`), we define a probability path $p_t(\mathbf{F}_t)$ interpolating smoothly from the uniform prior $p_0 = \mathcal{U}(\mathbb{T}^{3N})$ at $t = 0$ to the empirical crystal distribution $p_1(\mathbf{F}_1 \mid c)$ at $t = 1$.

Conditioned on a single noise-crystal pair $(\mathbf{F}_0, \mathbf{F}_1)$, the constant-speed geodesic path on $\mathbb{T}^{3N}$ is:
$$\mathbf{F}_t = \big(\tilde{\mathbf{F}}_0 + t \, \mathbf{u}(\tilde{\mathbf{F}}_0 \to \mathbf{F}_1)\big) \bmod 1.0, \qquad t \in [0, 1]$$
whose exact conditional velocity vector field is simply $\mathbf{u}_t = \mathbf{u}(\tilde{\mathbf{F}}_0 \to \mathbf{F}_1)$!

We train a periodic neural velocity network $\mathbf{v}_\theta(\mathbf{F}_t, \mathbf{Z}, \mathbf{h}, t, c)$ by minimizing the remarkably clean **Conditional Flow Matching (CFM)** regression loss:
$$\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t \sim \mathcal{U}(0,1), \, \mathbf{F}_0 \sim \mathcal{U}(\mathbb{T}^{3N}), \, (\mathbf{F}_1, c) \sim p_{\text{data}}} \left[ \left\| \mathbf{v}_\theta(\mathbf{F}_t, \mathbf{Z}, \mathbf{h}, t, c) - \mathbf{u}(\tilde{\mathbf{F}}_0 \to \mathbf{F}_1) \right\|_2^2 \right]$$

#### How `PeriodicCrystalFlowNet` Preserves Exact Periodicity & $O(3)$ Lattice Invariance
1. **Smooth Periodic Fourier Edge Features:** Pairwise fractional offsets $\Delta \mathbf{f}_{ij}$ are encoded via harmonics $\sin(2\pi k \Delta \mathbf{f}_{ij})$ and $\cos(2\pi k \Delta \mathbf{f}_{ij})$ ($k = 1, \dots, K$). Unlike a hard radial cutoff, Fourier harmonics are $C^\infty$ smooth everywhere on $\mathbb{T}^3$ even at $t = 0$ when uniformly distributed atoms cross periodic cell faces!
2. **$O(3)$-Invariant Metric Tensor Conditioning:** Rather than feeding raw lattice matrix entries $\mathbf{h}$ (which change under 3D rotation!), `PeriodicCrystalFlowNet._lattice_invariants(cell)` feeds the **Gram metric tensor** $\mathbf{G} = \mathbf{h}\mathbf{h}^\top$ ($G_{\alpha\beta} = \mathbf{a}_\alpha \cdot \mathbf{a}_\beta$), which encodes cell lengths $(a, b, c)$ and inter-axial angles $(\alpha, \beta, \gamma)$ while remaining strictly invariant under arbitrary rotations $\mathbf{h} \mapsto \mathbf{h}\mathbf{R}^\top$!
3. **ODE Crystal Generation (`sample_crystal_structures_ode`):** Starting from fresh uniform noise $\mathbf{F}_0 \sim \mathcal{U}(\mathbb{T}^{3N})$, we integrate $\frac{d\mathbf{F}_t}{dt} = \mathbf{v}_\theta(\mathbf{F}_t, t, c)$ from $t = 0 \to 1$ using midpoint Runge–Kutta (`RK2`) steps wrapped modulo $1.0$, and then relax the generated crystal using our interatomic potential forces!

---

### 2.3 Thermodynamic Stability: Phase Diagrams & Energy Above the Convex Hull ($E_{\text{hull}}$)

Suppose your generative model proposes a brand-new polymorph of $\text{BaTiO}_3$, and after MLIP + DFT relaxation all atomic forces vanish ($\mathbf{F}_i = \mathbf{0}$) and its formation energy relative to $\text{BaO}$ and $\text{TiO}_2$ is **negative** ($\Delta E_{\text{form}} = -0.15\text{ eV/atom} < 0$). **Is that crystal thermodynamically stable?**

**Not necessarily!** In nature, a candidate compound at composition $x$ does not merely compete against isolated end-members at $x = 0$ ($\text{BaO}$) and $x = 1$ ($\text{TiO}_2$)—it competes against **every possible linear combination of lower-energy intermediate phases** (such as $\text{Ba}_2\text{TiO}_4$ at $x = 1/3$, ground-state perovskite $\text{BaTiO}_3$ at $x = 1/2$, and $\text{BaTi}_2\text{O}_5$ at $x = 2/3$)!

By the Second Law of Thermodynamics (minimizing Gibbs free energy $G = E + PV - TS \approx E$ at $T = 0\text{ K}, P = 0$), the true equilibrium ground states across composition $x \in [0, 1]$ form the **lower convex envelope (Convex Hull)** $E_{\text{hull\_line}}(x)$ of $\Delta E_{\text{form}}(x)$:

```text
  Formation Energy ΔE_form (eV/atom)
   0.00  ● BaO (x=0) ----------------------------------------- ● TiO2 (x=1)
          \                                                   /
           \               ★ Generated Polymorph             /
            \                ↕ E_hull > 0 (Metastable)      /
  -0.31      ● Ba2TiO4 (x=0.33)                      ● BaTi2O5 (x=0.67)
               \                                   /
  -0.42          `-------- ● Ground-State BaTiO3 -'
                            (x=0.50, E_hull = 0)
```

For any generated and relaxed candidate structure $\mathcal{S}$ at composition $x$ with formation energy $\Delta E_{\text{form}}(\mathcal{S})$, its **Energy Above the Convex Hull** is:
$$E_{\text{hull}}(\mathcal{S}) = \Delta E_{\text{form}}(\mathcal{S}) - E_{\text{hull\_line}}(x) \ge 0$$

- **$E_{\text{hull}} = 0\text{ meV/atom}$:** Thermodynamically **stable ground state** (lies directly on the convex hull).
- **$0 < E_{\text{hull}} \le 50\text{–}70\text{ meV/atom}$:** **Synthesizable metastable polymorph** (comparable to room-temperature thermal energy $k_B T_{300\text{K}} \approx 26\text{ meV/atom}$ or synthesis-temperature vibrational entropy $T S_{\text{vib}}$ from Chapter 4; e.g., diamond is metastable relative to graphite by $\sim 20\text{ meV/atom}$!).
- **$E_{\text{hull}} > 100\text{ meV/atom}$:** **Thermodynamically unstable**; strongly driven to phase-separate into neighboring hull compounds.

 *(Note: In benchmark generative materials discovery literature, the headline metric is the **S.U.N. rate**—the fraction of generated structures that are **S**table [$E_{\text{hull}}$ below threshold], **U**nique [not duplicates of each other], and **N**ovel [not already in the training database]!)*

---

## 3. Hands-On Laboratory & Synthesis Across All Six Chapters

Run the Chapter 6 laboratory script:
```bash
.venv/bin/python scripts/chapter06_generative_crystal_lab.py
```

### What to Observe in the Output & Plot (`outputs/chapter06_convex_hull.png`)
- **Experiment 6.1:** Verify how `torus_geodesic_displacement` wraps `[0.05, 0.50, 0.92] -> [0.95, 0.50, 0.04]` into the short boundary-crossing vector `[-0.10, 0.00, +0.12]` instead of the unphysical Euclidean vector `[+0.90, 0.00, -0.88]`.
- **Experiment 6.2:** Watch Conditional Riemannian Flow Matching train smoothly on $\mathbb{T}^{3N}$ and generate 4 candidate $\text{BaTiO}_3$ crystal structures from pure uniform random coordinates via 40-step midpoint ODE integration, followed by force relaxation into low-energy basins!
- **Experiment 6.3 & Figure (`outputs/chapter06_convex_hull.png`):** Inspect the printed $\text{BaO–TiO}_2$ phase stability table and convex hull plot (`outputs/chapter06_convex_hull.png`), seeing how Andrew's monotone chain identifies the lower convex hull vertices and scores every generated candidate's $E_{\text{hull}}$ in $\text{meV/atom}$!

---

## 4. Putting the Complete Scientific Pipeline Together

Congratulations on completing all six chapters! Look back at how every module in this repository connects into one unified closed-loop materials discovery workflow:

1. **Generate** novel candidate crystal structures conditioned on target properties on $\mathbb{T}^{3N}$ (**Chapter 6**).
2. **Represent** each periodic crystal as an exact supercell multi-graph (**Chapter 1**) and **relax** atomic positions and cell vectors rapidly using an **$E(3)$-equivariant conservative potential** trained with stoichiometric $E_0$ shifts and $\Delta$-ML (**Chapters 2 & 3**).
3. **Monitor** committee epistemic uncertainty $\sigma_{F, \max}$ during relaxation and high-temperature MD, triggering **Active Learning** queries to DFT whenever novel chemical motifs exceed $\sigma_{\text{low}}$ (**Chapter 5**).
4. **Screen** surviving candidates for **thermodynamic stability ($E_{\text{hull}}$)** on the compositional convex hull (**Chapter 6**) and **dynamical stability** (zero imaginary phonon modes + finite-temperature vibrational free energy $F_{\text{vib}}(T)$) (**Chapter 4**)!
