# Chapter 1: Periodic Crystals, Reciprocal Lattices & Differentiable Multi-Graphs

**Companion Code:** `src/data/crystal_graph.py`  
**Interactive Lab:** `scripts/chapter01_periodic_graphs_lab.py`

---

## 1. Learning Objectives

When moving from standard deep learning (images on pixel grids or molecules in vacuum) to crystalline solids, the first fundamental obstacle is **3D spatial periodicity**. By the end of this chapter, you will understand:
1. How a bulk crystal of $\sim 10^{23}$ atoms is represented mathematically by $N$ basis atoms inside a triclinic Bravais lattice matrix $\mathbf{h} \in \mathbb{R}^{3\times 3}$.
2. Why the familiar **Minimum Image Convention (MIC)** used in large-box biomolecular simulations **fails catastrophically** for primitive crystal unit cells, and how **reciprocal lattice perpendicular slab heights** guarantee an exact neighbor search.
3. Why crystals must be represented as **directed periodic multi-graphs** where two atoms $i$ and $j$ can share multiple edges labeled by integer lattice shift vectors $\mathbf{S}_{ij} \in \mathbb{Z}^3$.
4. Why an abrupt radial cutoff $r_{\text{cut}}$ destroys energy conservation in Molecular Dynamics, and how smooth $C^1$ cosine cutoff envelopes resolve this.
5. How to connect microscopic graph edges to macroscopic structural observables via the **Radial Distribution Function $g(r)$**.

---

## 2. Physical Theory & Mathematical Formulation

### 2.1 Bravais Lattices and Fractional vs. Cartesian Coordinates

A 3D periodic crystal consists of:
- **Three Bravais lattice vectors** $\mathbf{a}_1, \mathbf{a}_2, \mathbf{a}_3 \in \mathbb{R}^3$ stacked as *rows* of a $3\times 3$ lattice matrix:
  $$\mathbf{h} = \begin{bmatrix} \text{--- } \mathbf{a}_1 \text{ ---} \\ \text{--- } \mathbf{a}_2 \text{ ---} \\ \text{--- } \mathbf{a}_3 \text{ ---} \end{bmatrix} \in \mathbb{R}^{3\times 3}, \qquad \Omega = |\det(\mathbf{h})|$$
  where $\Omega$ is the primitive unit-cell volume (in $\text{\AA}^3$).
- **$N$ basis atoms** inside the home unit cell with nuclear charges $Z_i \in \mathbb{N}$ and Cartesian positions $\mathbf{r}_i \in \mathbb{R}^3$ (for $i = 0, \dots, N-1$).

Every basis atom $j$ is infinitely replicated across all integer lattice translations $\mathbf{S} = (s_1, s_2, s_3) \in \mathbb{Z}^3$:
$$\mathbf{r}_j(\mathbf{S}) = \mathbf{r}_j + s_1 \mathbf{a}_1 + s_2 \mathbf{a}_2 + s_3 \mathbf{a}_3 = \mathbf{r}_j + \mathbf{S}\mathbf{h}$$

Using the row-vector convention, converting between **fractional coordinates** $\mathbf{f}_i \in [0, 1)^3$ and **Cartesian coordinates** $\mathbf{r}_i \in \mathbb{R}^3$ is a clean matrix multiplication:
$$\mathbf{r}_i = \mathbf{f}_i \mathbf{h} \quad \Longleftrightarrow \quad \mathbf{f}_i = \mathbf{r}_i \mathbf{h}^{-1}$$

---

### 2.2 Why the Minimum Image Convention Fails in Small Unit Cells

In classical liquid simulations where the simulation box length $L \approx 50\,\text{\AA}$ is much larger than the interaction cutoff $r_{\text{cut}} \approx 5\,\text{\AA}$, people often compute a single wrapped fractional difference:
$$\Delta \mathbf{f}_{ij}^{\text{MIC}} = (\mathbf{f}_j - \mathbf{f}_i) - \operatorname{round}(\mathbf{f}_j - \mathbf{f}_i)$$

**Why does this fail for crystals?** Consider a primitive cubic perovskite unit cell of $\text{BaTiO}_3$ with lattice constant $a = 4.00\,\text{\AA}$ and a standard GNN cutoff $r_{\text{cut}} = 5.00\,\text{\AA}$:
1. **Lost Periodic Self-Interactions:** The Ti atom at $\mathbf{r}_{\text{Ti}}$ sits at distance $4.00\,\text{\AA} < r_{\text{cut}}$ from *its own 6 periodic images* in the adjacent $(\pm 1, 0, 0)$, $(0, \pm 1, 0)$, and $(0, 0, \pm 1)$ cells! MIC gives $\Delta \mathbf{f}_{ii}^{\text{MIC}} = \mathbf{0}$ and completely misses all 6 self-image bonds.
2. **Lost Multi-Image Interactions:** An oxygen atom at fractional offset $\Delta f_x = 0.5$ ($+2.0\,\text{\AA}$) *also* has a periodic image at $\Delta f_x = -0.5$ ($-2.0\,\text{\AA}$). Both images lie well inside $r_{\text{cut}} = 5.0\,\text{\AA}$ and exert opposite, balancing forces! MIC picks only one arbitrary image, breaking crystal symmetry and producing spurious net forces on symmetric Wyckoff sites.

---

### 2.3 Exact Supercell Search Bounds via Reciprocal Lattice Heights

How many integer unit cells $[-n_{\max, k}, +n_{\max, k}]$ must we search along each lattice vector $\mathbf{a}_k$ to guarantee we never miss a neighbor within distance $r_{\text{cut}}$?

A common mistake is using $\lceil r_{\text{cut}} / \|\mathbf{a}_k\|_2 \rceil$. In a skewed (triclinic or hexagonal $60^\circ$) cell, $\|\mathbf{a}_2\|_2$ can be large while the **perpendicular distance $h_{\perp, 2}$ between opposite cell faces** is much narrower!

Let $\mathbf{B} = (\mathbf{h}^{-1})^\top$ be the crystallographic reciprocal matrix (without the $2\pi$ factor) whose rows $\mathbf{b}_1, \mathbf{b}_2, \mathbf{b}_3$ satisfy $\mathbf{a}_i \cdot \mathbf{b}_k = \delta_{ik}$. Because $\mathbf{b}_k = \frac{\mathbf{a}_{k+1} \times \mathbf{a}_{k+2}}{\det(\mathbf{h})}$ is strictly normal to the face spanned by the other two lattice vectors, the perpendicular slab thickness is:
$$h_{\perp, k} = \frac{|\det(\mathbf{h})|}{\|\mathbf{a}_{k+1} \times \mathbf{a}_{k+2}\|_2} = \frac{1}{\|\mathbf{b}_k\|_2}$$

Therefore, the exact integer supercell search bound along direction $k \in \{1, 2, 3\}$ is:
$$n_{\max, k} = \left\lceil \frac{r_{\text{cut}}}{h_{\perp, k}} \right\rceil = \left\lceil r_{\text{cut}} \, \|\mathbf{b}_k\|_2 \right\rceil$$

---

### 2.4 Directed Periodic Multi-Graphs & Smooth Cutoff Envelopes

With $\mathbf{S} \in [-n_{\max,1}, n_{\max,1}] \times [-n_{\max,2}, n_{\max,2}] \times [-n_{\max,3}, n_{\max,3}]$, we construct a **directed multi-graph** $\mathcal{G} = (\mathcal{V}, \mathcal{E})$:
- **Nodes $\mathcal{V}$:** The $N$ basis atoms inside the home cell ($i \in \{0, \dots, N-1\}$).
- **Directed Multi-Edges $\mathcal{E}$:** One edge $e = (i \leftarrow j, \mathbf{S}_e)$ for every tuple $(i, j, \mathbf{S}_e)$ satisfying:
  $$0 < d_e = \|\mathbf{r}_j - \mathbf{r}_i + \mathbf{S}_e \mathbf{h}\|_2 \le r_{\text{cut}}$$

#### Smooth $C^1$ Cutoff Envelope
Suppose an atom moves from $d = 4.999\,\text{\AA}$ to $d = 5.001\,\text{\AA}$ during a Molecular Dynamics trajectory. If edge messages drop discontinuously to zero at $r_{\text{cut}} = 5.0\,\text{\AA}$, the potential energy $E(\mathbf{r})$ experiences a step jump $\Delta E$, which corresponds to an infinite Dirac-delta impulse force $\mathbf{F} = -\nabla E \to \infty$!

To prevent this, every radial basis function is multiplied by a smooth cosine cutoff envelope:
$$f_{\text{cut}}(d) = \begin{cases} \dfrac{1}{2}\left[\cos\left(\dfrac{\pi d}{r_{\text{cut}}}\right) + 1\right], & d \le r_{\text{cut}} \\[8pt] 0, & d > r_{\text{cut}} \end{cases}$$

Differentiating with respect to $d$:
$$\frac{df_{\text{cut}}}{dd} = -\frac{\pi}{2 r_{\text{cut}}}\sin\left(\frac{\pi d}{r_{\text{cut}}}\right) \xrightarrow{d \to r_{\text{cut}}^-} 0$$
Both the energy contribution **and** its first derivative (the force!) vanish smoothly at $d = r_{\text{cut}}$.

---

## 3. Guided Walkthrough of the Code

Open **`src/data/crystal_graph.py`** alongside this guide and trace three core functions:

1. **`compute_perpendicular_cell_heights(cell)` & `compute_max_periodic_offsets(cell, r_cut)`**:
   - Computes `inv_cell_t = torch.linalg.inv(c).transpose(0, 1)` to obtain reciprocal rows $\mathbf{b}_k$, takes row norms $\|\mathbf{b}_k\|_2$, and returns `torch.ceil(r_cut / h_perp)`.
2. **`build_periodic_crystal_graph(z, pos, cell, r_cut)`**:
   - Notice **no Python `for` loops** are used over atoms or periodic cells! Instead, `pos_diff` has shape `(N, N, 3)` and `cartesian_shifts` has shape `(M, 3)`. PyTorch broadcasts `pos_diff.unsqueeze(2) + cartesian_shifts.view(1, 1, -1, 3)` into `(N, N, M, 3)` and extracts all valid edges in one vectorized `torch.where((all_dists > 1e-5) & (all_dists <= r_cut))` call.
   - Look closely at `all_dists > 1e-5`: when $i = j$ and $\mathbf{S} = (0, 0, 0)$, the distance is $0$ (excluded). When $i = j$ and $\mathbf{S} = (1, 0, 0)$, the distance is $\|\mathbf{a}_1\|_2 > 0$, so periodic self-images are automatically preserved!
3. **`compute_differentiable_edge_vectors(pos, cell, edge_index, cell_shifts, batch)`**:
   - Why do we recompute `r_ij = pos[dst] - pos[src] + lattice_offsets` inside the neural network's `forward()` pass instead of storing `d_ij` as a static float array during preprocessing?
   - **Crucial PyTorch Insight:** Because forces are obtained via `torch.autograd.grad(total_energy, pos)`, PyTorch must trace a live differentiable computation graph all the way from `pos` (and `cell` strain) through `r_ij` and `d_ij` into `total_energy`!

---

## 4. Hands-On Laboratory & Self-Check Exercises

Run the Chapter 1 laboratory script:
```bash
.venv/bin/python scripts/chapter01_periodic_graphs_lab.py
```

### What to Observe in the Output & Plot (`outputs/chapter01_rdf_and_cutoff.png`)
- **Experiment 1.1:** Compare `||a_k||` vs. `h_perp_k` for the $60^\circ$ skewed cell: `||a_2|| = 4.0 A`, yet `h_perp_2 = 3.4641 A`. For $r_{\text{cut}} = 5.5\,\text{\AA}$, `ceil(5.5 / 3.4641) = 2` cells are needed, whereas `ceil(5.5 / 4.0) = 2` (and at $r_{\text{cut}} = 3.8\,\text{\AA}$, `ceil(3.8 / 4.0) = 1` would wrongly search only 1 cell when `ceil(3.8 / 3.4641) = 2` are required!).
- **Experiment 1.2:** In the 5-atom $\text{BaTiO}_3$ unit cell ($a \approx 4.0\,\text{\AA}$, $r_{\text{cut}} = 5.0\,\text{\AA}$), verify that there are **30 periodic self-image edges** ($5\text{ atoms} \times 6\text{ cubic faces}$).
- **Experiment 1.3:** Open `outputs/chapter01_rdf_and_cutoff.png`. On the left panel, verify that both $f_{\text{cut}}(r)$ and $df_{\text{cut}}/dr$ touch zero smoothly at $r = 5.0\,\text{\AA}$. On the right panel, identify the sharp $\text{Ti–O}$ coordination shell peak around $r \approx 2.0\,\text{\AA}$ and the $\text{Ba–O} / \text{O–O}$ shell around $r \approx 2.83\,\text{\AA}$.

### Concept Check Before Moving to Chapter 2
1. *If you double a primitive unit cell into a $2 \times 1 \times 1$ supercell without moving any atoms from their crystal lattice sites, how should the per-atom potential energy $E / N$ and the force $\mathbf{F}_i$ on each atom change?*  
   **(Answer:** Neither may change at all! Because the local multi-graph neighborhood around every atom within $r_{\text{cut}}$ is identical whether neighbors come from cell shifts $\mathbf{S} \neq \mathbf{0}$ in a $1\times 1\times 1$ cell or internal nodes in a $2\times 1\times 1$ supercell, our periodic multi-graph representation guarantees exact **supercell extensivity** $E(2\times 1\times 1) = 2 E(1\times 1\times 1)$.)
