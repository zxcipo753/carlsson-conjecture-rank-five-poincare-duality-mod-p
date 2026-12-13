# The Mod-p Toral Rank Conjecture and Carlsson's Conjecture in Rank Five with Poincaré Duality

**Qian Peng** ([ORCID](https://orcid.org/0009-0009-2486-2485), corresponding author, [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)) and **Peiwei Wu** ([ORCID](https://orcid.org/0009-0008-3096-1669))

Preprint | December 13, 2026 | Version 3.0.0 | [Paper](main.pdf) | [LaTeX source](main.tex) | [Repository](https://github.com/zxcipo753/carlsson-conjecture-rank-five-poincare-duality-mod-p) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Main results

Write $b_k(X)=\sum_j\dim_k H^j(X;k)$ for the total singular Betti number. Translation on the five-torus attains both sharp topological bounds.

**Theorem A.** Let $k$ have characteristic zero or prime characteristic $p\ge7$. If $T=(S^1)^5$ acts continuously on a nonempty connected space $X$ with $H^*(X;k)$ a Poincaré duality algebra, then

$$
b_k(ET\times_T X)<\infty \quad\Longrightarrow\quad b_k(X)\ge32.
$$

The same bound holds for a homotopy fiber $X$ with duality of a map $E\to BT$ with $b_k(E)<\infty$. Without duality both implications give 26 in characteristic zero or $p\ge5$. The transfer of the chain product in Section 7 works at five. Only averaging by two is needed. For an almost free action on a nonempty closed connected orientable manifold the Betti bound holds at every prime, by rational duality and universal coefficients. At isotropy primes the Borel cohomology itself can be infinite, as for $T/C_p$.

**Theorem B.** Suppose $G=(\mathbb Z/p)^5$ acts freely and continuously on a nonempty connected finite CW complex or closed connected topological manifold $X$ with mod-$p$ Poincaré duality. Then $b_{\mathbb F_p}(X)\ge32$ for **every prime $p\ge17$**. This includes closed connected $\mathbb F_p$-orientable manifolds. The proof allows a nontrivial action on cohomology, requires no cellular quotient and imposes no dimension or formality condition.

For $p\ge7$ the same conclusion follows if $3l-2<p$, where $J$ is the augmentation ideal of $\mathbb F_pG$ and

$$
l=\sum_d\min\{a\ge0:J^a H^d(X;\mathbb F_p)=0\}.
$$

The sum satisfies $l\ge6$ without a restriction on $p$ relative to $l$.

### Free actions at odd primes

Theorem 1.2 gives these unconditional lower bounds. The general row imposes no duality condition.

| Prime $p$ | With duality | General | Further bounds by highest degree $D$ |
|---|---:|---:|---|
| $p\ge17$ | 32 | 26 | |
| 13 | 24 | 24 | 26 for odd $D$ in both columns |
| 11 | 24 | 24 | 26 for odd $D$ with duality |
| 7 | 22 | 22 | 24 for even $D$ with duality |
| 5 | 18 | 18 | 20 for even $D$ with duality |
| 3 | 16 | 16 | |

At three the direct rank-five argument gives 12. Restricting to a subgroup of rank four gives 16 by [Theorem C of The Mod-p Toral Rank Conjecture and Carlsson's Conjecture in Rank Four](https://doi.org/10.5281/zenodo.25138882).

For the covering $c:X/G\to BG$ and the coordinate characters $s_i$, let $q$ be the dimension of the space of $s\in H^1(BG;\mathbb F_p)$ with $c^*(\beta s)$ in the span of the $c^*(s_a s_b)$ for $a<b$. Theorem 1.3 gives three further tests.

- If $q=5$, the bound is 32 for every odd prime with duality and for $p\ge5$ without duality. Lifts of all five covering classes modulo $p^2$ imply $q=5$. At three without duality it suffices in addition that $(g-1)^2$ vanish on $H^j(X;\mathbb F_3)$ for each $g\ne1$ and $j=1,2,3$.
- If $q\ge4$ and duality holds, the bound is 32 at $p\ge11$ and 26 at seven.
- With duality in formal dimension $D\le3$, the bound is 32 for every odd prime, independently of $q$. At $D=3$, $\dim H^1\ge25$ and the total is at least 52.

The duality bound still falls short of 32 at five odd primes. At 11 and 13 the first totals left by the argument are 24 in even dimension with kernel ranks $(6,6)$, and 26 in odd dimension with ranks $(5,8)$. Without duality the estimate at $p\ge17$ leaves 26, 28 and 30 below 32.

### Algebraic bounds

**Theorem C.** Set $S=k[t_1,\ldots,t_5]$ with $|t_i|=2$ and $\mathfrak m=(t_1,\ldots,t_5)$. In characteristic zero or $p\ge7$, let $F$ be a nonnegatively graded finite free $S$-module with an $S$-linear differential $\delta$ of degree one, $\delta F\subset\mathfrak m F$, and $0<\dim_k H(F)<\infty$. Then $\operatorname{rank}_S F\ge32$ if an $S$-bilinear chain map $F\otimes_S F\to F$ of degree zero induces a Poincaré duality algebra on $F/\mathfrak m F$. It also suffices to have duality on $H(F)$ and commutativity and associativity homotopies over $S$.

**Theorem D.** Without multiplication, in every characteristic different from two,

$$
\operatorname{rank}_S F\ \dim_k H(F)
\ \ge\ 32\left|\dim_k H^{\mathrm{even}}(F)-\dim_k H^{\mathrm{odd}}(F)\right|.
$$

This gives 32 for homology in one parity. In characteristic zero or $p\ge5$, a chain product with a two-sided unit of degree zero on the fiber gives rank at least 26, for both parities of the highest degree. It also suffices to have a graded symmetric chain product with a two-sided homology unit represented by a degree-zero basis cycle. Theorem D(iii) gives the general free-action bounds above.

## Reading guide

- **Sections 2-6** use the signed tensor square, exterior products of the connecting class and polynomial generators of the two kernel bundles. At total 24 the odd case uses the fourth exterior power of a possibly degenerate alternating form. In the even case a trace with coefficient $-48$ works at five. A determinant calculation in rank four controls the last presentation.
- **Section 7** transfers the chain product from singular cochains for a five-torus action.
- **Sections 8-13** give the Loewy-length criterion and the direct comparison on a periodic resolution.
- **Sections 14-22** use a cyclic coordinate and the two exterior states to recover a polynomial differential. They bound the powers appearing when the cup product is transported and establish the general free-action bounds.
- **Sections 23-27** use a skew-adjoint reduction and two filtration levels. Closure of the common kernel under products raises the index drop to seven at 17. Reading the fourth connection in the last free term, repairing the truncated Pascal sums and changing the skew operator resolve the last duality cases at 17 and 19.
- **Sections 28-32** treat the covering and dimension criteria, the [characteristic-two comparison](https://arxiv.org/abs/2607.22844v3), three-forms in dimension six and the limits of the estimates.

### Related work

[Ustinovsky, Corollary 2.5 of the arXiv text](https://arxiv.org/abs/1203.3685) obtains the rational rank-five bound for almost free torus actions with formal homotopy quotient. Theorem A assumes duality and finite Borel cohomology over the given field, with no formality assumption, in characteristic zero or $p\ge7$.

[Yu](https://arxiv.org/abs/1210.4068) uses augmentation ideals and presentation deficiency to bound first homology. His applications include free cellular actions on two-dimensional finite CW complexes at every prime and free actions on closed three-manifolds at two. Theorem 1.3(iii) treats odd primes in rank five under a cohomological bound $D\le3$, without a geometric dimension or presentation hypothesis.

Related work also covers [rank four over the rationals](https://doi.org/10.5281/zenodo.25132063) and [rational rank five for duality and general spaces](https://doi.org/10.5281/zenodo.25139448).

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

The default runs both calculation routes and compares their canonical JSON byte for byte. Each route checks the same fixed length and SHA-256 digest when run separately. They share finite model tests and use different reductions for selected cut counts, coefficients, matrices and incidence data.

- The verifier computes integral Gram determinants for symplectic contraction and checks degree-six Smith invariants and modular ranks. In degree five and rank eight, it also computes $|\det C|=256$ directly and checks $\det(C^{\mathsf t}C)=65536$.
- It checks cup-tree and determinant-insertion signs, the bar-cochain sign conversion, cyclic cone and bit identities, and the coefficients in the telescoping sums. It enumerates covering incidence profiles and checks length and exponent bounds, including the one-layer restored estimate and the three-leg cyclic estimate.
- The two routes expand the alternating-form identity by minors and matchings. They compute the middle-degree insertion identity by ordered tuples and by bit operations. They check a matrix model of the skew change of an eight-string and the two-level drop estimates at 17 and 19. Tracking frame positions under substitution checks the trace signs in $-48$ and $360$. Sums of squared permutation signs check only factorials.
- The uniform telescope counts $13,15,17$ at $p=17,19,23$ are the numbers of nonzero terms in the expanded high-power identity $\nu B^w-A^w\nu$ before applying the vanishing hypotheses. Each count includes $w+1$ input terms and one output term. The uniform case $(p,r,w)=(19,6,13)$ is conditional on $A^6Z=0$ on both kernels. Section 26 uses $A^7Z=0$ and $A^6T'=0$ with the second input in $T'$, and the sum for $\Psi$ ends at 11. The next output line gives the divided Pascal edges separately, $-462$ at 17 and $-924$ for this one-sided calculation at 19.
- The 36 curved charts sample one normal form for $p=5,7,11,13$ and $2\le s<m=p+2$. They check ranks $(s,r,m,m)$ with $r=m+1-s$. Section 15 excludes the endpoint $s=m$, or $r=1$, analytically using the flag inequality.
- The paper proves the flat-block divisor height argument, rank-two bundle splitting, $\det J=1$ and homotopy convergence analytically. The printed Betti rows are regression checks conditional on the analytic exclusions. One route records the stated rows and the other applies the exclusions in increasing parity size.

The 33 structural tests pass inadmissible inputs to validators. Of the 19 perturbation tests, eight feed prepared incorrect results to validators, such as a reversed Pascal edge or an incorrect frame count. The other eleven compute with altered formulas, coefficients or matrices. For example, `omit_superadjoint` displaces the reflected link in the matrix constructor and recomputes the power ranks and skew defect. The ranks stay unchanged and the validator rejects the nonzero defect with `skew correction`.

Each rejection must trigger its designated diagnostic. The 113 named regression guards test predicates directly and are counted separately. The digest covers the canonical record, including the three lists of check names. The printed summary is outside the digest. Some counts, including the cup-tree count, are printed as constants after the program checks them.

```text
Rank five | exact finite checks
Betti rows | regression checks conditional on the analytic exclusions
p             3  5  7 11 13 17 19 23 29 31 37+
PD           16 18 22 24 24 32 32 32 32 32 32
General      16 18 22 24 24 26 26 26 26 26 26
PD odd D     16 18 22 26 26 32 32 32 32 32 32
PD even D    16 20 24 24 24 32 32 32 32 32 32
General odd  16 18 22 24 26 26 26 26 26 26 26
Cup trees 32040 | determinant insertions 25920 | shuffle paths 923
Flags 65520 (32768 of length 15) | comparison envelopes 42
Koszul strands 729 | bit relations 9216 | weight tests 6530
Covering profiles 162 | degree-five Gram determinant 65536
Uniform telescopes (17,19,23) | nonzero high-power terms 13 15 17 | 19 conditional
Divided Pascal edges (17,19) -462 -924 | trace 360
Five-slot trace -48 | curved chart samples 36
Middle insertions 1960 | two-level drops 7 8
Named rejections | structural 33 | perturbations 19
Named regression guards 113
Canonical JSON bytes 22354
Canonical JSON SHA-256 1d86f0231dda889be0ddbc273053fa36031bd2cb46d10793f5986b39b05c125e
PASS
```

## Author contributions and use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, and take responsibility for the content of the paper. An AI assistant (Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.
