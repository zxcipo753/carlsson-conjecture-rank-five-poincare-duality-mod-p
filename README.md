# The Mod-p Toral Rank Conjecture and Carlsson's Conjecture in Rank Five with Poincaré Duality

**Qian Peng** (corresponding author, [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)) and **Peiwei Wu**

Preprint · December 13, 2026 · Version 1.0.0 · [Manuscript](main.tex) · [Repository](https://github.com/zxcipo753/carlsson-conjecture-rank-five-poincare-duality-mod-p) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Main results

Write $b_k(X)=\sum_j\dim_k H^j(X;k)$ for the total singular Betti number. Translation on the five-torus attains both sharp topological bounds.

**Theorem A.** Let $k$ have characteristic zero or prime characteristic $p\ge7$. If $T=(S^1)^5$ acts continuously on a nonempty connected space $X$ with $H^*(X;k)$ a Poincaré duality algebra, then

$$
b_k(ET\times_T X)<\infty \quad\Longrightarrow\quad b_k(X)\ge32.
$$

The same bound holds for a homotopy fiber $X$ with duality of a map $E\to BT$ with $b_k(E)<\infty$. For an almost free action on a closed connected orientable manifold the Betti bound holds at every prime, by rational duality and universal coefficients. At isotropy primes the Borel cohomology itself can be infinite, as for $T/C_p$.

**Theorem B.** Suppose $G=(\mathbb Z/p)^5$ acts freely and continuously on a nonempty connected finite CW complex or closed connected topological manifold $X$ with mod-$p$ Poincaré duality. Then $b_{\mathbb F_p}(X)\ge32$ for **every prime $p\ge37$**. This includes closed connected $\mathbb F_p$-orientable manifolds. The proof allows a nontrivial action on cohomology, requires no cellular quotient and imposes no dimension or formality condition.

For $p\ge7$ the same conclusion follows if $3l-2<p$, where $J$ is the augmentation ideal of $\mathbb F_pG$ and

$$
l=\sum_d\min\{a\ge0:J^a H^d(X;\mathbb F_p)=0\}.
$$

The inequality $l\ge6$ holds independently of the length test. For any odd prime, even without duality, the lower bound $32$ also follows if the five degree-one covering classes on $X/G$ lift modulo $p^2$ and have nonzero product modulo $p$.

**Theorem C.** Set $S=k[t_1,\ldots,t_5]$ with $|t_i|=2$ and $\mathfrak m=(t_1,\ldots,t_5)$. In the characteristics of Theorem A, let $F$ be a nonnegatively graded finite free differential $S$-module with $\delta F\subset\mathfrak m F$ and $0<\dim_k H(F)<\infty$. Then $\operatorname{rank}_S F\ge32$ if an $S$-bilinear chain map $F\otimes_S F\to F$ of degree zero induces a Poincaré duality algebra on $F/\mathfrak m F$. It also suffices to have duality on $H(F)$ and commutativity and associativity homotopies over $S$.

**Theorem D.** Without multiplication, in every characteristic different from two,

$$
\operatorname{rank}_S F\ \dim_k H(F)
\ \ge\ 32\left|\dim_k H^{\mathrm{even}}(F)-\dim_k H^{\mathrm{odd}}(F)\right|.
$$

This gives $32$ for cohomology in one parity. Without duality a strictly unital graded symmetric chain product gives rank at least $20$ in the characteristics of Theorem A. Both topological conclusions of Theorem A retain the lower bound $20$ for nonempty spaces without duality. The corresponding bound for free actions in Theorem B holds for $p\ge23$.

## Reading the proof

- **Part I, Sections 2–6.** A perfect top pairing passes between the fiber and cohomology. In odd formal dimension an exterior class bounds the symplectic kernel rank. In even formal dimension five relations of the unit give ten independent pair products, forcing incompatible ranks for a four-form.
- **Part II, Section 7.** The singular cochain model gives a relative symmetry homotopy and a minimal free module carrying the cup product on the fiber.
- **Part III, Sections 8–13.** The direct transfer proves the length criterion. Comparing both inputs on one resolution recovers the entire fiber multiplication. At $p=37$ the only remaining possible defect factors through three twelfth powers. The product rule with one cycle suffices for descent over high powers and for the bundle argument.
- **Part IV, Sections 14–17.** The paper treats the additional criteria, the [characteristic-two comparison](https://arxiv.org/abs/2607.22844), six-dimensional three-forms and the arithmetic boundaries. The proof leaves the general mixed-parity cases at $3,5$ in Theorem A and the unrestricted odd primes through $31$ in Theorem B unresolved. The threshold $37$ is sufficient and its optimality is unknown.

Related preprints cover [rank four over the rationals](https://doi.org/10.5281/zenodo.25132063), [rational rank five with duality](https://doi.org/10.5281/zenodo.25133710) and [rank four in positive characteristic](https://doi.org/10.5281/zenodo.25133960).

## Reproducing the finite checks

The [standalone verifier](verify_carlsson_rank5_pd.py) uses only the Python 3 standard library and requires Python 3.8 or later. Run both commands from the repository root.

```sh
python3 -W error -I -B verify_carlsson_rank5_pd.py
python3 -W error -I -B -O verify_carlsson_rank5_pd.py
```

Both modes pass 89 distinct named semantic negative controls by rejecting the altered cases. They produce byte-identical output ending in `PASS`.

```text
LK 6 det 3 {3: 1} Smith {3: 1} ranks(2,3,5,7) [1, 0, 1, 1]
LK 8 det 805306368 {2: 28, 3: 1} Smith {1: 1, 2: 26, 12: 1} ranks(2,3,5,7) [1, 27, 28, 28]
LK 10 det 2785365088392105618523029504 {2: 88, 3: 2} Smith {1: 166, 4: 43, 36: 1} ranks(2,3,5,7) [166, 209, 210, 210]
Hitchin: 20 indeterminates, 216 centroid triples, 36 quadratic pairs, 126 beta units
cup trees 32040 signed trace [0, 0, 0, 120, 120, 120] shuffles 30
Cech supports 32, determinant insertions 25920, four-forms 2187
involutions: integer Euler difference 64 including exterior factor, fields (3, 5, 7, 11, 13, 17, 37, 41, 97)
rank-five PD models: Koszul ranks 32 and 64, 5 independent coefficients, q=2,3,5
polynomial homotopies: 16 symmetry pairs, 64 associators
truncated logarithms 9 diagonals 16, periodic indices 0..12
bounds: pair=58, unary=88, ungrouped=40, grouped=37, double=68<71, p0=37, before grouping at 37: 10
pivot words 65520 surviving exponent triples (31,37,41) [28, 1, 0] 37: [(12, 12, 12)]
shuffle boundaries and cut signs 923 paths
perturbation inclusion, projection, Clifford lift and Frobenius curvature
two-input powers: recurrence through 30, 36, 40
non-PD comparison: h<20, p>=23, mixed cost >=72>69 and double length >=43>38
distinct named semantic negative controls: 89
PASS
```

The computations check finite examples, coefficient identities, signs, matrix reductions and the numerical bounds. The general bundle, topology and transfer arguments are proved analytically in the manuscript.

## Author contributions and use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, and take responsibility for the content of the paper. An AI assistant (Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.
