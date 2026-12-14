# The Mod-p Toral Rank Conjecture and Carlsson's Conjecture in Rank Five with Poincaré Duality

**Qian Peng** ([ORCID](https://orcid.org/0009-0009-2486-2485), corresponding author, [qianpeng@student.unimelb.edu.au](mailto:qianpeng@student.unimelb.edu.au)) and **Peiwei Wu** ([ORCID](https://orcid.org/0009-0008-3096-1669))

Preprint | December 14, 2026 | Version 6.1.0 | [Paper](main.pdf) | [LaTeX source](main.tex) | [Repository](https://github.com/zxcipo753/carlsson-conjecture-rank-five-poincare-duality-mod-p) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Main results

Write $b_k(X)=\sum_j\dim_k H^j(X;k)$ for the total singular Betti number and $D$ for the highest nonzero degree. With Poincaré duality (PD), $D$ is the formal dimension. The general bounds impose no duality assumption. Translation on a five-torus attains 32.

### Five-torus actions and homotopy fibers

**Theorem A** applies to a nonempty space with a continuous five-torus action and finite total Borel cohomology over $k$. The same bounds apply to a nonempty homotopy fiber of a map $E\to B(S^1)^5$ with $b_k(E)<\infty$.

| Characteristic | General | General odd $D$ | General even $D$ | PD | PD odd $D$ | PD even $D$ |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 32 | 32 | 32 | 32 | 32 | 32 |
| 3 | 28 | 28 | 28 | 32 | 32 | 32 |
| 5 | 28 | 28 | 28 | 32 | 32 | 32 |
| 0 or $p\ge7$ | 28 | 28 | 30 | 32 | 32 | 32 |

In characteristic zero or $p\ge5$ the general bound is 32 through $D=14$ and 30 through $D=15$. In characteristic zero or $p\ge7$ the latter extends through $D=16$. With duality the sharp uniform bound is **32 over every field in both parities**. The even-dimensional bounds at three and five rise from 24 and 28 to 32. At three the general even-dimensional bound rises from 24 to 28. The characteristic-two row uses [VandeBogert's theorem](https://arxiv.org/abs/2607.22844v3).

For an almost free action on a nonempty finite CW complex, use the **rational** highest degree. The rational bound is 28, improved to 30 for even $D$ or $D\le16$ and to 32 for $D\le14$. The same numerical bounds hold over every prime field by universal coefficients. An almost free action on a closed connected orientable manifold gives 32 over all these fields. At isotropy primes the Borel cohomology itself can be infinite.

### Free elementary abelian actions

**Theorem B.** Suppose $G=(\mathbb Z/p)^5$ acts freely and continuously on a nonempty connected finite CW complex or closed connected topological manifold $X$ with mod-$p$ Poincaré duality. Then $b_{\mathbb F_p}(X)\ge32$ for **every prime $p\ge11$**. This includes closed connected $\mathbb F_p$-orientable manifolds. The proof allows a nontrivial action on cohomology, requires no cellular quotient and imposes no dimension or formality condition.

Together with [VandeBogert's result in characteristic two](https://arxiv.org/abs/2607.22844v3), this gives the sharp bound 32 at $p=2$ and every prime $p\ge11$. The unrestricted duality problem remains open here for $p=3,5,7$. The bounds are 18 in odd and 20 in even formal dimension at three and five, and 24 in both parities at seven.

For $p\ge7$ the short comparison also gives 32 if $3l-2<p$, where $J$ is the augmentation ideal of $\mathbb F_pG$ and

$$
l=\sum_d\min\{a\ge0:J^a H^d(X;\mathbb F_p)=0\}.
$$

The sum satisfies $l\ge6$ unconditionally, so this criterion is subsumed by Theorem B.

**Theorem 1.2** gives the following bounds for $b_{\mathbb F_p}(X)$.

| Prime $p$ | 3 | 5 | 7 | 11 | 13 | 17 | 19 | $\ge23$ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| With duality | 18 | 18 | 24 | 32 | 32 | 32 | 32 | 32 |
| General | 18 | 18 | 22 | 26 | 28 | 28 | 28 | 28 |
| With duality, odd $D$ | 18 | 18 | 24 | 32 | 32 | 32 | 32 | 32 |
| With duality, even $D$ | 20 | 20 | 24 | 32 | 32 | 32 | 32 | 32 |
| General, even $D$ | 18 | 18 | 22 | 28 | 28 | 28 | 30 | 30 |

The general bound is 30 for $p\ge19$ and $D\le16$, and 32 for $p\ge23$ and $D\le14$. All general estimates for $p\ge11$ include disconnected nonempty spaces. At three the proof works directly in rank five.

At thirteen the ordered ranks and an exterior square exclude a second even cycle at odd top. At even top a least odd homology class gives a vanishing in a six-dimensional bundle. At eleven the paired comparison retains both possible nonlinear corrections at odd total 28 and excludes the even cut $(4,9)$ and the descended odd cuts $(5,9),(6,8)$.

The remaining curved cases at eleven and seven use the actual degree order of the even and odd generators. A length-four complex gives constant rank. A perfect alternating form $K_A:A^*\to A$ on the kernel of the symmetric arrow then makes the fourth exterior power of the first connection impossible in ranks four and six. This excludes the twelve rank and partition choices at eleven and total 30 and the six at seven and total 22.

At seven, the sixth power of a flat shift on 13 labels vanishes on a cone of dimension at least two. Two flat shifts at total 26 would therefore force scalar descent and total at least 28. Two regular shifts are also excluded at odd top for totals 24, 26, 28 and 30. These restrictions leave the unconditional free-action rows unchanged.

For every $1\le j<p$, replacing the exponents $1,p-1$ in the two bit maps by $j,p-j$ preserves the required ranks. A common middle partition in two filtrations then constrains the ranks of all its powers. The outer catalogue for $p=3,5,7$ counts 29,133 distinct rank and partition rows across 26 cells, with 177,630,116 incidences with reflected orders. These are necessary conditions under the listed tests. A surviving row need not be realizable.

### Covering classes

For the classifying map $c:X/G\to BG$ of the covering, $q$ is the dimension of the subspace of characters $s$ for which $c^*(\beta s)$ is in the span of the $c^*(s_a s_b)$ with $a<b$. Here $s_i$ are the coordinate characters and $\beta$ is the mod-$p$ Bockstein. **Theorem 1.3** gives four criteria.

1. At every odd prime, $q=5$ gives 32 without any duality or norm assumption. Lifts of the five covering classes modulo $p^2$ suffice.
2. At every odd prime, $q\ge4$ with duality gives 32.
3. With duality and $q\ge3$, the bounds at $3,5,7$ are $20,20,24$, respectively.
4. At every odd prime, duality with $D\le3$ gives 32 independently of $q$. At $D=3$ one has $\dim H^1\ge25$ and total at least 52.

### Minimal differential flags

For Theorems C and D take a nonnegatively graded minimal finite free differential module $F$ over $S=k[t_1,\ldots,t_5]$ with $|t_i|=2$, differential of degree one, $0<\dim_k H(F)<\infty$ and $\operatorname{char}k\ne2$. Write $h=\operatorname{rank}_S F$ and $V=F/(t_1,\ldots,t_5)F$.

**Theorem C** gives $h\ge32$ in either parity when a degree-zero binary chain map $F\otimes_S F\to F$ induces a duality algebra on $V$. Duality on $H(F)$ with commutativity and associativity homotopies over $S$ also suffices. **Theorem D(ii)** gives all the general columns and degree cutoffs for a two-sided degree-zero unit on $V$, or a graded symmetric chain product with homology unit represented by a degree-zero basis cycle.

Without multiplication, write $M,N$ for the even and odd homology modules. **Theorem D(i),(iii)** gives

$$
h\dim_k H(F)\ge32\left|\dim_k M-\dim_k N\right|.
$$

Thus one parity alone gives 32. Measure $D$ after shifting the lowest fiber degree to zero. Without multiplication the bound is 26 at odd top and 28 at even top in every characteristic different from two. Both improve the bound of 24 at three.

| Characteristic | Additive | Additive even $D$ | Unit | Unit odd $D$ | Unit even $D$ | PD | PD odd $D$ | Last $D$ for 30 with unit | Last $D$ for 32 with unit |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 3 | 26 | 28 | 28 | 28 | 28 | 32 | 32 | — | — |
| 5 | 26 | 28 | 28 | 28 | 28 | 32 | 32 | 15 | 14 |
| 0 or $p\ge7$ | 26 | 28 | 28 | 28 | 30 | 32 | 32 | 16 | 14 |

The PD column covers both parities. The final two columns give the cutoffs without duality, with a dash when no such cutoff is proved.

## Reading guide

- **Part I** compares the two ends of the ordered labels. The signed exterior quotient preserves the fourth power at three and gives injection through index three. In odd dimension at five, the rank-ten Pfaffian identities would give a projective line of squares. In even dimension, three primitive lines split off. The determinant estimate lets a Čech primitive use at most two residual inputs at a time, so a fixed bracketing of the binary product suffices. The degree-fourteen calculation includes all three integer weight tables.
- **Part II** transfers the binary chain map from singular cochains for actions and homotopy fibers, and passes from rational to prime-field Betti numbers for almost free actions.
- **Part III** constructs the cyclic comparison and proves the free-action bounds. The arguments use the ordered flag, the linear test after descent, the tenth-power error at eleven, the exterior obstruction at thirteen, the remaining descended cuts at eleven, the merged degree order, inverse pairings and the alternating form. The flat-block proof resolves the four-by-four support at seven. The final section gives the global column counts, complementary bit ranks and the 26-cell table before assembling Theorems B and 1.2.
- **Part IV** proves the covering criteria by contraction into cyclic norm images, treats characteristic two, and separates the remaining cases from the finite calculations.

The principal-extension arguments draw on [the rational rank-four paper](https://doi.org/10.5281/zenodo.25142216). The weight arrays originate in [the rational rank-five paper](https://doi.org/10.5281/zenodo.25143300). The cyclic comparison and the norm estimate for a plane build on [the mod-$p$ rank-four paper](https://doi.org/10.5281/zenodo.25141815).

## Reproducing the finite calculations

The [standalone verifier](verify_carlsson_rank5_pd.py) uses the standard library of Python 3.8 or later. Omitting the mode is equivalent to `--mode default`. The following runs give byte-identical output.

```sh
python3 -W error -I -B verify_carlsson_rank5_pd.py
python3 -W error -I -B verify_carlsson_rank5_pd.py --mode default
python3 -W error -I -B verify_carlsson_rank5_pd.py --mode primary
python3 -W error -I -B verify_carlsson_rank5_pd.py --mode independent
python3 -O -W error -I -B verify_carlsson_rank5_pd.py
python3 -OO -W error -I -B verify_carlsson_rank5_pd.py
```

Invalid arguments give a usage message on standard error and exit status 2. The default mode compares the full merged-order certificates and the sorted-key compact ASCII JSON records of both routes. Each mode checks the canonical record against its fixed byte count and SHA-256 digest. Large word and walk arrays enter the JSON by digest. The routes use different reductions for selected cut, sign, incidence, contraction and weight calculations and share some finite model tests.

The verifier checks the three weight arrays with denominators 210, 45 and 130, every allowed arrow, and the margins for all 1,822 and 1,792 tuples in the two degree ranges. Other checks include the rank-eight determinant of absolute value 256, alternating-form identities, word calculations, the scalar divided-difference and common-translation identities used in the two-copy argument, curved block examples and covering profiles. The uniform calculation at 19 assumes $A^6Z=0$ on both kernels. The one-sided argument uses $A^7Z=0$ and $A^6T'=0$ with the second input in $T'$.

For the descended cases, the program checks the two tail coefficients, signed permutations giving $720\equiv5\pmod{13}$, loss consequences of the supplied path caps, and divided sums. The proof at thirteen uses exterior operations independently of the trace.

The reflected words are crossed with the twelve choices at eleven and the six at seven. The program compares the resulting finite branch records under the listed analytic tests, along with walks and balanced interval patterns. Eleven field models test the matrix identities. Where the correction applies, a direct formula and a recursion calculate $K_A$ across four chosen shears per alternating model. Exterior basis computations over $\mathbb F_{101}$ test the symplectic contraction identities in ranks four and six.

Both routes run twelve additional suites. They check signed exterior quotients, the 88 permitted wedges and 260 deletions for the fixed binary bracketing, the symbolic residual shifts and 15,784 degree choices through $D=52$, symplectic and Pfaffian identities, paired field models and their last coefficients, flat return paths, partition and word tests, covering cocycles and norms, column counts, Koszul examples, and 48 complementary bit pairs with 380 middle power ranks. The 130 additional negative controls have distinct diagnostics and consecutive identifiers from NC-01 through NC-130.

For the outer catalogue the routes share partition and filtration tests. Across the 26 cells they count 102,530 reflected words before rank and run restrictions. The primary route counts prefix excesses. The independent route generates first halves by bit masks, matches columns greedily to earlier opposite labels and accumulates matching capacities. Both routes check the 26 cell counts through the canonical record and verify the same ordered row digest. The latter hashes compact JSON arrays of the form `[cell,[left,right,r,s,branch,word_count]]` with one LF per row, in the order specified in the manuscript. It is distinct from the digest of the full canonical JSON.

The printed bounds are regression checks conditional on the analytic exclusions. The paper proves the bundle, transfer and topological arguments. In addition to the 130 controls above, the verifier retains 33 structural inputs, 19 perturbations, 113 regression guards, 672 additional mutations and 124 named negative controls for the merged order and its algebraic tests. Each rejection requires its designated diagnostic.

```text
Rank five | exact finite checks
Betti rows | regression checks conditional on the analytic exclusions
p             3  5  7 11 13 17 19 23+
PD           18 18 24 32 32 32 32 32
General      18 18 22 26 28 28 28 28
PD odd D     18 18 24 32 32 32 32 32
PD even D    20 20 24 32 32 32 32 32
General even 18 18 22 28 28 28 30 30
General | p >= 19, D <= 16 gives 30 | p >= 23, D <= 14 gives 32
Cover | q = 5 gives 32 | PD q >= 4 gives 32 | PD q >= 3 at 3,5,7 gives 20 20 24
PD D <= 3 gives 32 | D = 3 gives b1 >= 25 and total >= 52
Flags | char   add even   unit odd even   PD odd   last D for 30 32
            3   26   28     28  28   28   32  32              -  -
            5   26   28     28  28   28   32  32             15 14
      0 or 7+   26   28     28  28   30   32  32             16 14
Cup trees 32040 | determinant insertions 25920 | shuffle paths 923
Flags 65520 (32768 of length 15) | comparison envelopes 42
Koszul strands 729 | bit relations 9216 | weight tests 6530
Covering profiles 162 | degree-five Gram determinant 65536
Uniform telescopes (17,19,23) | nonzero high-power terms 13 15 17 | 19 conditional
Divided Pascal edges (17,19) -462 -924 | trace 360
Five-slot trace -48 | curved chart samples 36
Middle insertions 1960 | two-level drops 7 8
Named rejections | structural 33 | perturbations 19
Named regression guards 113 | additional mutations 672
Weight arrows 85 85 100
Degree grid 8 | tuples 1822 | minimum margin 103
Degree grid 9 | tuples 1792 | minimum margin 229
Odd 28 tail at 11 6 6 | trace at 13 720 mod 13 = 5
Descended losses at 11 | even, pivot, unit 2 2 1
p = 11 | words 16384 | tuples 196608 | branches 1179648 | uncovered 0
       | walks 3220 | balanced intervals 340
p = 7 | words 1024 | tuples 6144 | branches 46080 | uncovered 0
       | walks 1100 | balanced intervals 104
Field models 11 | four charts | contraction ranks 4 6
Merged order | named negative controls 124
Even D at 3,5 | basis wedges 88 | degree tests 15784
p = 7 | interval tests 250 | flat pair excluded at 26
      | regular pair excluded at 24, 26, 28, 30 for odd D
Complementary exponents | bit pairs 48 | middle powers 380
Additional suites 12 | named negative controls 130
Outer catalogue | cells 26 | rows 29133 | incidences 177630116
Outer rows SHA-256 723abdf4e229e74a089b591746a580fc9efd6049a56d2d97077d7631b39db98c
Canonical JSON bytes 247375
Canonical JSON SHA-256 49f143dd31143fb38dc673aeb446d2fd2c0d484d78a54a0636c27b7f4a266728
PASS
```

## Author contributions and use of AI

Qian Peng and Peiwei Wu conceived the research program, shaped the mathematical framework and proof strategy, and take responsibility for the content of the paper. An AI assistant (Antigravity) contributed to proof exploration, verification scripting, and manuscript drafting.
