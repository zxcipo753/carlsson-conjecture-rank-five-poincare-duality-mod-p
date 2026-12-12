# The Mod-p Toral Rank Conjecture and Carlsson's Conjecture in Rank Five with Poincaré Duality

**Qian Peng** ([ORCID](https://orcid.org/0009-0009-2486-2485), corresponding author, [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)) and **Peiwei Wu** ([ORCID](https://orcid.org/0009-0008-3096-1669))

Preprint · December 13, 2026 · Version 2.1.0 · [Paper](main.pdf) · [LaTeX source](main.tex) · [Repository](https://github.com/zxcipo753/carlsson-conjecture-rank-five-poincare-duality-mod-p) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Main results

Write $b_k(X)=\sum_j\dim_k H^j(X;k)$ for the total singular Betti number. Translation on the five-torus attains both sharp topological bounds.

**Theorem A.** Let $k$ have characteristic zero or prime characteristic $p\ge7$. If $T=(S^1)^5$ acts continuously on a nonempty connected space $X$ with $H^*(X;k)$ a Poincaré duality algebra, then

$$
b_k(ET\times_T X)<\infty \quad\Longrightarrow\quad b_k(X)\ge32.
$$

The same bound holds for a homotopy fiber $X$ with duality of a map $E\to BT$ with $b_k(E)<\infty$. For an almost free action on a nonempty closed connected orientable manifold the Betti bound holds at every prime, by rational duality and universal coefficients. At isotropy primes the Borel cohomology itself can be infinite, as for $T/C_p$.

**Theorem B.** Suppose $G=(\mathbb Z/p)^5$ acts freely and continuously on a nonempty connected finite CW complex or closed connected topological manifold $X$ with mod-$p$ Poincaré duality. Then $b_{\mathbb F_p}(X)\ge32$ for **every prime $p\ge23$**. This includes closed connected $\mathbb F_p$-orientable manifolds. The proof allows a nontrivial action on cohomology, requires no cellular quotient and imposes no dimension or formality condition.

For $p\ge7$ the same conclusion follows if $3l-2<p$, where $J$ is the augmentation ideal of $\mathbb F_pG$ and

$$
l=\sum_d\min\{a\ge0:J^a H^d(X;\mathbb F_p)=0\}.
$$

The sum satisfies $l\ge6$ without a restriction on $p$ relative to $l$.

### Free actions at odd primes

Theorem 1.2 gives these unconditional lower bounds. The general row imposes no duality condition.

| Prime $p$ | 3 | 5 | 7 | 11 | 13 | 17, 19 | $\ge23$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| With mod-$p$ duality | 10 | 14 | 16 | 18 | 20 | 26 | 32 |
| General | 10 | 14 | 16 | 18 | 20 | 22 | 22 |

The proof at seven works in rank five. Restriction to a subgroup also gives 16 by the [rank-four theorem for $p\ge7$](https://doi.org/10.5281/zenodo.25136550). At thirteen the polynomial differential is square-zero and exact off the origin through parity size $m=14$. Obtaining a product is a separate step.

For the covering $c:X/G\to BG$ and the coordinate characters $s_i$, let $q$ be the dimension of the space of $s\in H^1(BG;\mathbb F_p)$ with $c^*(\beta s)$ in the span of the $c^*(s_a s_b)$ for $a<b$. Theorem 1.3 gives three further tests.

- If $q=5$, the bound is 32 for every odd prime with duality and for $p\ge5$ without duality. Lifts of all five covering classes modulo $p^2$ imply $q=5$. At three without duality it suffices in addition that $(g-1)^2$ vanish on $H^j(X;\mathbb F_3)$ for each $g\ne1$ and $j=1,2,3$.
- If $q\ge4$ and duality holds, the bound is 32 at $p\ge11$ and 26 at seven.
- With duality in formal dimension $D\le3$, the bound is 32 for every odd prime, independently of $q$. At $D=3$, $\dim H^1\ge25$ and the total is at least 52.

With duality at 17 and 19 the only remaining totals below 32 are 26, 28 and 30. Proposition 22.2 forces odd formal dimension and cut $t=3$ or 4 at total 26. At 19 it also forces kernel ranks $(5,8)$, $H(A)\ne0$, $H(A)^2=0$ and $A^6|_T\ne0$. The threshold 23 is sufficient. Its optimality is open.

### Algebraic bounds

**Theorem C.** Set $S=k[t_1,\ldots,t_5]$ with $|t_i|=2$ and $\mathfrak m=(t_1,\ldots,t_5)$. In the characteristics of Theorem A, let $F$ be a nonnegatively graded finite free $S$-module with an $S$-linear differential $\delta$ of degree one, $\delta F\subset\mathfrak m F$, and $0<\dim_k H(F)<\infty$. Then $\operatorname{rank}_S F\ge32$ if an $S$-bilinear chain map $F\otimes_S F\to F$ of degree zero induces a Poincaré duality algebra on $F/\mathfrak m F$. It also suffices to have duality on $H(F)$ and commutativity and associativity homotopies over $S$.

**Theorem D.** Without multiplication, in every characteristic different from two,

$$
\operatorname{rank}_S F\ \dim_k H(F)
\ \ge\ 32\left|\dim_k H^{\mathrm{even}}(F)-\dim_k H^{\mathrm{odd}}(F)\right|.
$$

This gives 32 for homology in one parity. In the characteristics of Theorem A a two-sided degree-zero unit for the product induced on the fiber suffices for rank at least 22. The original chain map need not be symmetric, associative or strictly unital. Both topological assertions of Theorem A retain the bound 22 for nonempty spaces without duality. Theorem D(iii) gives the general row above.

## Reading guide

- **Part I, Sections 2–6** develops the signed tensor square for odd differential degree, the fourth exterior cup before multiplication, and the symmetric form that excludes an even remainder of rank two. The duality proof uses symplectic contraction or five relations of the unit and a four-form on the fiber.
- **Part II, Section 7** constructs the torus model on singular cochains and relates the relative chain homotopies to cup on its fiber.
- **Part III, Sections 8–13** establishes the Loewy-length criterion and the direct comparison on a periodic resolution, including the three twelfth powers at 37.
- **Sections 14–19** add a cyclic coordinate, recover a polynomial differential from the two exterior states, and distinguish Frobenius descent from the transport of cup. Cuts in a flag control the extra operators. A two-step filtration separates the image and quotient of a square-zero action on homology. With spectator coordinates restored, the one-layer comparison gives ordinary index drop at least $p-2$ in (61). The cyclic comparison (62) counts exponents on both inputs and the output, giving drop at least nine in two layers at 23.
- **Sections 20–22** prove the prime bounds. A local lift controls the remaining error at total 28. At total 30 the top projection and cancellation using the exterior coefficient handle the last cases at 23.
- **Part IV, Sections 23–27** proves the covering and dimension criteria, gives the [characteristic-two comparison](https://arxiv.org/abs/2607.22844v3), and treats three-forms in dimension six and the arithmetic limits of the arguments.

### Related work

[Ustinovsky, Corollary 2.5 of the arXiv text](https://arxiv.org/abs/1203.3685) obtains the rational rank-five bound for almost free torus actions with formal homotopy quotient. Theorem A assumes duality and finite Borel cohomology over the given field, with no formality assumption, in characteristic zero or $p\ge7$.

[Yu](https://arxiv.org/abs/1210.4068) uses augmentation ideals and presentation deficiency to bound first homology. His applications include free cellular actions on two-dimensional finite CW complexes at every prime and free actions on closed three-manifolds at two. Theorem 1.3(iii) treats odd primes in rank five under a cohomological bound $D\le3$, without a geometric dimension or presentation hypothesis.

Related work also covers [rank four over the rationals](https://doi.org/10.5281/zenodo.25132063) and [rational rank five with duality](https://doi.org/10.5281/zenodo.25133710).

## Reproducing the finite calculations

The [standalone verifier](verify_carlsson_rank5_pd.py) uses the standard library of Python 3.8 or later. All six invocations produce byte-identical standard output.

```sh
python3 -W error -I -B verify_carlsson_rank5_pd.py
python3 -W error -I -B -O verify_carlsson_rank5_pd.py
python3 -W error -I -B verify_carlsson_rank5_pd.py --mode primary
python3 -W error -I -B verify_carlsson_rank5_pd.py --mode independent
python3 -W error -I -B -O verify_carlsson_rank5_pd.py --mode primary
python3 -W error -I -B -O verify_carlsson_rank5_pd.py --mode independent
```

The default runs both calculation routes and compares their canonical JSON byte for byte. Each route checks the same fixed digest when run separately. They share finite model tests and use different reductions for selected cut counts, coefficients, matrices and incidence data.

- The verifier computes integral Gram determinants for symplectic contraction and checks degree-six Smith invariants and modular ranks. In degree five and rank eight, it also computes $|\det C|=256$ directly and checks $\det(C^{\mathsf t}C)=65536$.
- It checks cup-tree and determinant-insertion signs, the bar-cochain sign conversion, cyclic cone and bit identities, and the coefficients in the telescoping sums. It enumerates covering incidence profiles and checks length and exponent bounds, including the one-layer restored estimate and the three-leg cyclic estimate.
- The paper proves the flat-block divisor height argument, rank-two bundle splitting, $\det J=1$ and homotopy convergence analytically. The printed Betti rows are regression checks conditional on the analytic exclusions. One route records the stated rows and the other applies the exclusions in increasing parity size.

The 29 structural tests pass inadmissible inputs to validators. The 10 perturbation tests change formulas, coefficients or matrices, for example by clamping a negative residual degree to zero or erasing a column of the contraction matrix. Each test must trigger its designated diagnostic. The 102 named regression guards test predicates directly and are counted separately. The digest covers the canonical record, including the three lists of check names.

```text
Rank five | exact finite checks
Betti rows | regression checks conditional on the analytic exclusions
p             3  5  7 11 13 17 19 23 29 31 37+
PD           10 14 16 18 20 26 26 32 32 32 32
General      10 14 16 18 20 22 22 22 22 22 22
Cup trees 32040 | determinant insertions 25920 | shuffle paths 923
Flags 65520 (32768 of length 15) | comparison envelopes 42
Koszul strands 729 | bit relations 9216 | weight tests 6530
Covering profiles 162 | degree-five Gram determinant 65536
Kernel telescopes (17,19,23) 13 15 17
Named rejections | structural 29 | perturbations 10
Named regression guards 102
Canonical JSON bytes 11242
Canonical JSON SHA-256 29065e41c4f2dd58a5b6e5c212b2d9f32784fa170095c3c5511ba5db10e56d2c
PASS
```

## Author contributions and use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, and take responsibility for the content of the paper. An AI assistant (Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.
