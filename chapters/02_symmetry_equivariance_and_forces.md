# Chapter 2: Euclidean Symmetry, $SO(3)$ Equivariance & Conservative Autograd Mechanics

**Companion Code:** `src/models/crystal_gnn.py`  
**Interactive Lab:** `scripts/chapter02_equivariant_potentials_lab.py`

---

## 1. Learning Objectives

Empty space has no preferred origin, no preferred compass direction, and no preferred atom numbering. By **Noether's Theorem**, every continuous symmetry of a physical system corresponds to a fundamental conservation law:
- **Translation invariance** $\implies$ Conservation of linear momentum ($\sum_i \mathbf{F}_i = \mathbf{0}$).
- **Rotation invariance** $\implies$ Conservation of angular momentum ($\sum_i \mathbf{r}_i \times \mathbf{F}_i = \mathbf{0}$ for isolated systems; symmetric Cauchy stress $\sigma_{\alpha\beta} = \sigma_{\beta\alpha}$ in solids).
- **Time-translation invariance (conservative forces $\mathbf{F} = -\nabla E$)** $\implies$ Conservation of total mechanical energy ($E_{\text{kin}} + E_{\text{pot}} = \text{const}$).

By the end of this chapter, you will understand:
1. The precise mathematical difference between **group invariance** and **group equivariance** under $E(3)$ and $SO(3)$.
2. Why early distance-only Graph Neural Networks (`SchNet`, `CGCNN`) suffer from **geometric angular degeneracy**—and how to prove this with a 3-atom experiment.
3. How coupled scalar ($L=0$) and equivariant vector ($L=1$) message passing (`PaiNN`, and generalized to higher spherical harmonics $L \ge 2$ in `NequIP` and `MACE`) captures many-body bond angles in $\mathcal{O}(N k)$ linear time.
4. Why **bias terms and standard elementwise activations (`ReLU`, `SiLU`) are strictly forbidden** on vector/tensor channels.
5. How reverse-mode automatic differentiation computes exact conservative forces and virial stress tensors—and why force training requires second-order computation graphs (`create_graph=True`).

---

## 2. Physical Theory & Mathematical Formulation

### 2.1 Invariance vs. Equivariance Under $E(3)$

Let $g = (\mathbf{R}, \mathbf{t}) \in E(3)$ be a rigid 3D Euclidean transformation consisting of an orthogonal rotation/reflection matrix $\mathbf{R} \in O(3)$ ($\mathbf{R}^\top \mathbf{R} = \mathbf{I}$, $\det \mathbf{R} = \pm 1$; proper rotations with $\det \mathbf{R} = +1$ form $SO(3)$) and a translation vector $\mathbf{t} \in \mathbb{R}^3$. Acting on row-vector coordinates $\mathbf{r}_i$ and lattice matrix $\mathbf{h}$:
$$\mathbf{r}_i' = \mathbf{r}_i \mathbf{R}^\top + \mathbf{t}, \qquad \mathbf{h}' = \mathbf{h} \mathbf{R}^\top$$

Different physical observables transform according to different **irreducible representations (irreps)** of $O(3)$:
1. **Rank-0 Scalar ($L=0$, Invariant):** Total potential energy $E$ must not change when you rotate your coordinate axes:
   $$E(\mathbf{r}\mathbf{R}^\top + \mathbf{t}, \mathbf{h}\mathbf{R}^\top) = E(\mathbf{r}, \mathbf{h})$$
2. **Rank-1 Polar Vector ($L=1$, Equivariant):** If you rotate a crystal by $90^\circ$, every force vector must rotate by the exact same $90^\circ$:
   $$\mathbf{F}_i(\mathbf{r}\mathbf{R}^\top + \mathbf{t}, \mathbf{h}\mathbf{R}^\top) = \mathbf{F}_i(\mathbf{r}, \mathbf{h}) \mathbf{R}^\top$$
3. **Rank-2 Symmetric Tensor ($L=0 \oplus L=2$, Equivariant):** The $3\times 3$ virial stress tensor $\boldsymbol{\sigma}$ transforms by congruence:
   $$\boldsymbol{\sigma}(\mathbf{r}\mathbf{R}^\top + \mathbf{t}, \mathbf{h}\mathbf{R}^\top) = \mathbf{R} \, \boldsymbol{\sigma}(\mathbf{r}, \mathbf{h}) \, \mathbf{R}^\top$$

> **Key Theorem:** If a neural network guarantees that its scalar energy output $E(\mathbf{r}, \mathbf{h})$ is strictly $E(3)$-invariant and differentiable, then its analytical gradient $\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E$ is **automatically** $E(3)$-equivariant by the chain rule of calculus!

---

### 2.2 Why Not Just Use Distances $d_{ij}$? (The Angular Degeneracy Problem)

If $E$ only needs to be invariant, why do we need equivariant internal hidden layers at all? Why not feed only invariant pairwise bond lengths $d_{ij} = \|\mathbf{r}_{ij}\|_2$ into our message-passing layers, as in `InvariantCrystalGNN` (`SchNet`)?

Consider a central Titanium atom bonded to two Oxygen atoms ($\text{O}_1\text{–Ti–O}_2$), both at bond length $d_{\text{Ti–O}} = 1.95\,\text{\AA}$, with cutoff $r_{\text{cut}} = 2.50\,\text{\AA}$:
- **Geometry A (Bent $90^\circ$):** $\text{O}_1$ at $(1.95, 0, 0)$, $\text{O}_2$ at $(0, 1.95, 0)$. Here $d_{\text{O}_1\text{–O}_2} = 2.76\,\text{\AA} > r_{\text{cut}}$.
- **Geometry B (Linear $180^\circ$):** $\text{O}_1$ at $(1.95, 0, 0)$, $\text{O}_2$ at $(-1.95, 0, 0)$. Here $d_{\text{O}_1\text{–O}_2} = 3.90\,\text{\AA} > r_{\text{cut}}$.

In **both** geometries, the graph has the exact same edges ($\text{Ti} \leftrightarrow \text{O}_1$ and $\text{Ti} \leftrightarrow \text{O}_2$) and the exact same scalar edge lengths ($1.95\,\text{\AA}$ and $1.95\,\text{\AA}$)! Every layer of `InvariantCrystalGNN` computes:
$$\mathbf{m}_{\text{Ti}} = \boldsymbol{\phi}(d_{\text{Ti–O}_1}) + \boldsymbol{\phi}(d_{\text{Ti–O}_2}) = 2\boldsymbol{\phi}(1.95\,\text{\AA})$$
**Result:** A distance-only GNN predicts the **exact same energy** for a $90^\circ$ bent molecule and a $180^\circ$ linear molecule! Yet chemically, $d$-orbital hybridization makes octahedral $90^\circ/180^\circ$ bond angles drastically different in energy.

---

### 2.3 Equivariant Vector Channels & $\mathcal{O}(Nk)$ Many-Body Contractions

Traditional empirical potentials (like Stillinger–Weber) fix this by looping over all neighbor triplets $(i, j, k)$ to compute $\cos\theta_{ijk} = \hat{\mathbf{r}}_{ij} \cdot \hat{\mathbf{r}}_{ik}$, which scales quadratically with coordination number $k$ as $\mathcal{O}(N k^2)$ (and $\mathcal{O}(N k^3)$ for 4-body dihedrals).

Equivariant GNNs (`PaiNN`, `NequIP`, `MACE`) use a beautiful algebraic shortcut called the **density trick** (many-body tensor contraction):
1. Maintain **two** hidden representations on each atom $i$:
   - Invariant scalars $\mathbf{h}_i \in \mathbb{R}^F$ ($L=0$)
   - Equivariant vectors $\vec{\mathbf{v}}_i \in \mathbb{R}^{3 \times F}$ ($L=1$, initialized to $\mathbf{0}$)
2. **Sum directional messages first ($\mathcal{O}(N k)$ cost):**
   $$\vec{\mathbf{v}}_i \leftarrow \vec{\mathbf{v}}_i + \sum_{j \in \mathcal{N}(i)} \left( \vec{\mathbf{v}}_j \odot \mathbf{g}_{\text{vec}}(d_{ij}) + \hat{\mathbf{r}}_{ij} \otimes \mathbf{g}_{\text{dir}}(d_{ij}) \right)$$
3. **Contract vectors locally on atom $i$ ($\mathcal{O}(N)$ cost):**
   Take two bias-free channel projections $\vec{\mathbf{u}}_i = \vec{\mathbf{v}}_i \mathbf{W}_U$ and $\vec{\mathbf{w}}_i = \vec{\mathbf{v}}_i \mathbf{W}_V$, and compute their Cartesian dot product across the 3 spatial axes:
   $$\langle \vec{\mathbf{u}}_{i,c}, \vec{\mathbf{w}}_{i,c} \rangle = \sum_{\alpha \in \{x,y,z\}} u_{i,\alpha,c} \, w_{i,\alpha,c}$$

Look at what expands out of that dot product after just one layer ($\vec{\mathbf{v}}_i \sim \sum_j g(d_{ij})\hat{\mathbf{r}}_{ij}$):
$$\left\langle \sum_j g(d_{ij})\hat{\mathbf{r}}_{ij}, \, \sum_k g(d_{ik})\hat{\mathbf{r}}_{ik} \right\rangle = \sum_{j, k \in \mathcal{N}(i)} g(d_{ij}) g(d_{ik}) \underbrace{(\hat{\mathbf{r}}_{ij} \cdot \hat{\mathbf{r}}_{ik})}_{\cos\theta_{ijk}}$$
- For $90^\circ$ bent $\text{O–Ti–O}$, $\hat{\mathbf{r}}_{1} \cdot \hat{\mathbf{r}}_{2} = \cos 90^\circ = 0 \implies \|\hat{\mathbf{r}}_1 + \hat{\mathbf{r}}_2\|_2^2 = 2$.
- For $180^\circ$ linear $\text{O–Ti–O}$, $\hat{\mathbf{r}}_{1} \cdot \hat{\mathbf{r}}_{2} = \cos 180^\circ = -1 \implies \|\hat{\mathbf{r}}_1 + \hat{\mathbf{r}}_2\|_2^2 = 0$.

We recovered full 3-body bond-angle physics in **linear $\mathcal{O}(Nk)$ time**, and stacking $L$ interaction blocks builds higher body-order correlations! *(In `MACE`, this exact same idea is generalized from $L=1$ Cartesian vectors to arbitrary spherical harmonics $Y_l^m(\hat{\mathbf{r}}_{ij})$ contracted with Clebsch–Gordan coefficients to achieve 4-body and 5-body correlation order in just 2 message-passing layers.)*

#### Three Strict Rules for Writing Equivariant Code
In `EquivariantInteractionBlock` (`src/models/crystal_gnn.py`):
1. **NEVER add a bias term to $L \ge 1$ linear layers:** `nn.Linear(hidden_dim, hidden_dim, bias=False)` is mandatory because $\mathbf{R}(\vec{\mathbf{v}}\mathbf{W} + \mathbf{b}) = (\mathbf{R}\vec{\mathbf{v}})\mathbf{W} + \mathbf{R}\mathbf{b} \neq (\mathbf{R}\vec{\mathbf{v}})\mathbf{W} + \mathbf{b}$.
2. **NEVER apply `ReLU` or `SiLU` directly to Cartesian components of $\vec{\mathbf{v}}$:** Componentwise nonlinearities privilege the arbitrary $x, y, z$ coordinate axes. Instead, compute invariant norms $\|\vec{\mathbf{v}}_i\|_2$, pass them through an invariant MLP to obtain **scalar gates** $a_{vv}(\mathbf{h}_i, \|\vec{\mathbf{v}}_i\|_2)$, and multiply $\vec{\mathbf{v}}_i$ by those scalar gates!
3. **Read out total energy purely from the $L=0$ scalar channel $\mathbf{h}_i^{(L)}$.**

---

### 2.4 Conservative Forces, Virial Stress & Higher-Order Autograd

#### Why Direct Force Heads Break Physics
Some fast GNN benchmarks attach a vector readout layer $\hat{\mathbf{F}}_i = \vec{\mathbf{v}}_i^{(L)} \mathbf{w}_{\text{out}}$ to predict forces directly without differentiating an energy scalar. Unless $\frac{\partial \hat{F}_{i\alpha}}{\partial r_{j\beta}} = \frac{\partial \hat{F}_{j\beta}}{\partial r_{i\alpha}}$ everywhere, the vector field has non-zero curl ($\nabla \times \hat{\mathbf{F}} \neq \mathbf{0}$). Around a closed thermal vibration loop $\oint \hat{\mathbf{F}} \cdot d\mathbf{r} \neq 0$, work is continually created out of nothing, causing Molecular Dynamics simulations to heat up exponentially and explode!

In `EquivariantCrystalMPNN.forward()`, we always compute forces and stress as exact analytical derivatives of $E_{\text{total}} = \sum_{i=1}^N E_i$:
1. **Atomic Forces:**
   $$\mathbf{F}_i = -\frac{\partial E_{\text{total}}}{\partial \mathbf{r}_i}$$
2. **Virial Stress via Infinitesimal Affine Strain:**
   Under a homogeneous symmetric strain tensor $\boldsymbol{\varepsilon} = \boldsymbol{\varepsilon}^\top \in \mathbb{R}^{3\times 3}$, every coordinate and lattice vector deforms simultaneously as $\mathbf{r}_i' = \mathbf{r}_i(\mathbf{I} + \boldsymbol{\varepsilon})$ and $\mathbf{h}' = \mathbf{h}(\mathbf{I} + \boldsymbol{\varepsilon})$. Evaluating the gradient with respect to $\boldsymbol{\varepsilon}$ at $\boldsymbol{\varepsilon} = \mathbf{0}$ gives the exact periodic virial stress tensor (automatically handling all periodic multi-cell shifts $\mathbf{S}_{ij}$ without manual virial sum bookkeeping!):
   $$\boldsymbol{\sigma} = \left.\frac{1}{\Omega} \frac{\partial E_{\text{total}}}{\partial \boldsymbol{\varepsilon}}\right|_{\boldsymbol{\varepsilon} = \mathbf{0}}$$

#### Why `create_graph=self.training`?
Look at lines 350–355 of `src/models/crystal_gnn.py`:
```python
grads = torch.autograd.grad(
    outputs=total_energy.sum(),
    inputs=grad_targets,
    create_graph=self.training,
    retain_graph=self.training,
)
```
- **During Training (`self.training == True`):** Our loss function $\mathcal{L}(\boldsymbol{\theta})$ depends on predicted forces $\hat{\mathbf{F}}(\mathbf{r}; \boldsymbol{\theta}) = -\nabla_{\mathbf{r}} E(\mathbf{r}; \boldsymbol{\theta})$. When `loss.backward()` updates network weights $\boldsymbol{\theta}$, PyTorch must differentiate *through the gradient operator itself* to compute mixed second partial derivatives $\frac{\partial^2 E}{\partial \boldsymbol{\theta} \, \partial \mathbf{r}}$! Setting `create_graph=True` keeps the backward force computation differentiable.
- **During Validation / Molecular Dynamics (`self.training == False`):** We do not differentiate with respect to $\boldsymbol{\theta}$, so `create_graph=False` frees the second-order graph immediately, cutting memory usage in half! *(Note also why `MLIPTrainer.evaluate()` does **not** wrap `model(batch)` inside `with torch.no_grad():`—we still need first-order autograd wrt `pos` to compute $\mathbf{F} = -\nabla_{\mathbf{r}} E$!)*

---

## 3. Hands-On Laboratory & Self-Check Exercises

Run the Chapter 2 laboratory script:
```bash
.venv/bin/python scripts/chapter02_equivariant_potentials_lab.py
```

### What to Observe
- **Experiment 2.1:** Confirm that `InvariantCrystalGNN` gives $|\Delta E| = 0.000\times 10^0\text{ eV}$ between $90^\circ$ and $180^\circ$ $\text{O–Ti–O}$ (exact mathematical blindness), whereas `EquivariantCrystalMPNN` clearly distinguishes the two angles.
- **Experiment 2.2:** Confirm that in 64-bit floating point (`float64`), rotating and translating a periodic $\text{BaTiO}_3$ crystal leaves energy invariant to $\sim 10^{-14}\text{ eV}$, rotates forces to $\sim 10^{-14}\text{ eV/\AA}$, and transforms stress as $\mathbf{R}\boldsymbol{\sigma}\mathbf{R}^\top$ to $\sim 10^{-15}\text{ eV/\AA}^3$.
- **Experiment 2.3:** Confirm that analytical autograd force $F_{\text{Ti}, z}$ matches central finite differences $-\frac{E(z+\epsilon) - E(z-\epsilon)}{2\epsilon}$ to 10 significant digits!

### Concept Check Before Moving to Chapter 3
1. *What happens to `test_translation_and_so3_rotation_equivariance` in `tests/test_equivariance_and_forces.py` if you temporarily change `bias=False` to `bias=True` on `self.vec_proj_u` in `src/models/crystal_gnn.py`?*  
   Try predicting the result—and if you test it, remember to change it back to `bias=False`! (The rotation error jumps immediately from $10^{-14}$ to $\mathcal{O}(1)$!)
