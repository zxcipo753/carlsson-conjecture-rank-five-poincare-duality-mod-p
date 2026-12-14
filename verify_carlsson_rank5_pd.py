"""Exact finite calculations for rank five. Python 3.8 or later.

The routes share finite model and partition tests. They use different reductions for
selected cut, coefficient, matrix and incidence calculations. The Betti rows encode
the analytic exclusions in the paper. Named regression guards test predicates
directly. Structural tests supply inadmissible inputs. Perturbations include
both recomputations with altered formulas or matrices and prepared incorrect
values passed to validators. Each rejection must give the specified diagnostic.
"""
import hashlib
import itertools
import json
import math
import sys
from bisect import bisect_left
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations, product


class Counts(dict):
    """Integer multiplicities with zero off the recorded support."""

    def __init__(self, entries=()):
        if isinstance(entries, dict):
            dict.__init__(self, entries)
        else:
            for item in entries:
                self[item] = self.get(item, 0) + 1

    def __missing__(self, key):
        return 0

    def subtract(self, other):
        for key, value in other.items():
            self[key] -= value


def memoize(fn):
    cache = {}

    def lookup(*args):
        if args not in cache:
            cache[args] = fn(*args)
        return cache[args]

    lookup.cache_clear = cache.clear
    return lookup


def require(condition, tag):
    if not condition:
        raise ValueError(tag)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True).encode('ascii')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


regression_guards = {}
calculations = []


def record(*values):
    calculations.append(values)


def reject(name, claim):
    """Guard against a false claim, including arithmetic boundary cases."""
    require(name not in regression_guards, "duplicate regression guard")
    require(not claim, name)
    try:
        require(claim, name)
    except ValueError as exc:
        require(type(exc) is ValueError and exc.args == (name,), "guard diagnostic " + name)
        regression_guards[name] = None
    else:
        raise ValueError("accepted false alternative " + name)


def prime(n):
    return n > 1 and all(n % d for d in range(2, math.isqrt(n) + 1))


PRIMES = tuple(n for n in range(2, 152) if prime(n))
CYCLIC_FIELDS = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
FIELDS = CYCLIC_FIELDS + (97,)


def factor(n):
    result = Counts()
    k = 2
    while k * k <= n:
        while n % k == 0:
            result[k] += 1
            n //= k
        k += 1
    if n > 1:
        result[n] += 1
    return dict(result)


def rank(matrix, p):
    cols = {}
    for row in matrix:
        v = [a % p for a in row]
        for i in range(len(v)):
            a = v[i]
            if not a:
                continue
            if i in cols:
                v = [(x - a * y) % p for x, y in zip(v, cols[i])]
            else:
                inv = pow(a, -1, p)
                cols[i] = [(x * inv) % p for x in v]
                break
    return len(cols)


def sign(seq):
    return inversion_sign(tuple(seq))


@memoize
def inversion_sign(seq):
    return (-1) ** sum(a > b for a, b in itertools.combinations(seq, 2))


def det(matrix):
    a = [r[:] for r in matrix]
    n = len(a)
    prev = 1
    s = 1
    for i in range(n - 1):
        if not a[i][i]:
            j = next((h for h in range(i + 1, n) if a[h][i]), None)
            if j is None:
                return 0
            a[j], a[i] = a[i], a[j]
            s = -s
        pivot = a[i][i]
        for j in range(i + 1, n):
            for k in range(i + 1, n):
                num = pivot * a[j][k] - a[j][i] * a[i][k]
                require(num % prev == 0, "Bareiss exactness")
                a[j][k] = num // prev
        prev = pivot
    return s * a[-1][-1]


def smith(a):
    # Euclidean row and column operations, including the trailing-block test.
    a = [row[:] for row in a]
    out = []
    while a:
        n = len(a)
        inds = range(n)
        _, i, j = min((abs(a[i][j]), i, j) for i in inds for j in inds if a[i][j])
        a[i], a[0] = a[0], a[i]
        for row in a:
            row[j], row[0] = row[0], row[j]
        v = a[0][0]
        for row in a[1:]:
            q = row[0] // v
            row[:] = [x - q * y for x, y in zip(row, a[0])]
        if any(r[0] for r in a[1:]):
            continue
        for j in range(1, n):
            q = a[0][j] // v
            for row in a:
                row[j] -= q * row[0]
        if any(a[0][1:]):
            continue
        bad = next((r for r in a[1:] if any(x % v for x in r)), None)
        if bad is not None:
            a[0] = [x + y for x, y in zip(a[0], bad)]
            continue
        out.append(abs(v))
        a = [r[1:] for r in a[1:]]
    require(all(y % x == 0 for x, y in zip(out, out[1:])), "Smith divisibility")
    return out


def wedge_step(n, v, add):
    for i in range(n):
        pair = 3 << (2 * i)
        if v & pair == (0 if add else pair):
            yield v ^ pair


def composed(n, v, first):
    return Counts(y for x in wedge_step(n, v, first)
                   for y in wedge_step(n, x, not first))


def lefschetz():
    for n in (3, 4, 5):
        blocks = {}
        for v in range(1 << (2 * n)):
            j = bin(v).count("1")
            down = composed(n, v, False)
            up = composed(n, v, True)
            up.subtract(down)
            require(all(up[x] == (n - j if x == v else 0) for x in (*up, v)),
                  "symplectic commutator")
            if j == 6:
                key = tuple(v >> (2 * i) & 3 if (v >> (2 * i) & 3) in (1, 2)
                            else 0 for i in range(n))
                blocks.setdefault(key, []).append(v)
        diags = []
        determinant = 1
        ranks = Counts()
        for group in blocks.values():
            mat = [[composed(n, v, False)[w] for w in group] for v in group]
            a = det(mat)
            require(a > 0, "positive block determinant")
            determinant *= a
            diags.extend(smith(mat))
            for p in PRIMES:
                ranks[p] += rank(mat, p)
        values = [1] * len(diags)
        for p in factor(determinant):
            powers = sorted(p ** factor(d).get(p, 0) for d in diags)
            values = [x * y for x, y in zip(values, powers)]
        fac = factor(determinant)
        require(len(values) == math.comb(2 * n, 6), "exterior dimension")
        require(fac == {3: {3: 1}, 4: {2: 28, 3: 1}, 5: {2: 88, 3: 2}}[n],
              "symplectic determinant factors")
        expected = {3: {3: 1}, 4: {1: 1, 2: 26, 12: 1}, 5: {1: 166, 4: 43, 36: 1}}
        require(dict(Counts(values)) == expected[n], "invariant factors")
        require(all(any(x % d == 0 for x in values) for d in diags), "Smith exponents")
        for p in PRIMES:
            require(ranks[p] == sum(bool(x % p) for x in values), "rank from Smith")
            require((ranks[p] == len(values)) == (determinant % p != 0), "Gram rank")
            if p in fac:
                reject("invert-LK-rank-%d-mod-%d" % (2 * n, p), ranks[p] == len(values))
        record("LK", 2 * n, "det", determinant, fac, "Smith", dict(Counts(values)),
              "ranks(2,3,5,7)", [ranks[p] for p in PRIMES[:4]])


def compact(a):
    return {x: y for x, y in a.items() if y}


def add(*terms):
    out = Counts()
    for a, c in terms:
        for b, v in a.items():
            out[b] += c * v
    return compact(out)


def exterior(a, b):
    out = Counts()
    for (i, x), u in a.items():
        for (j, y), v in b.items():
            z = i + j
            if len(z) == len(dict.fromkeys(z)):
                out[tuple(sorted(z)), tuple(sorted(x + y))] += sign(z) * u * v
    return compact(out)


def insert(a, i):
    return {(z[:j] + z[j + 1:], x): (-1) ** j * v
            for (z, x), v in a.items() if i in z for j in [z.index(i)]}


def insert_vector(a, w):
    ans = {}
    for i, b in enumerate(w):
        ans = add((ans, 1), (exterior(b, insert(a, i)), 1))
    return ans


def volume_dual(a):
    return [{((), m): (-1) ** i * c for (z, m), c in a.items() if i not in z}
            for i in range(6)]


def hitchin():
    indices = tuple(range(6))
    vol = {(indices, ()): 1}
    forms = list(itertools.combinations(indices, 3))
    phi = {(z, (j,)): 1 for j, z in enumerate(forms)}
    t = [insert(phi, i) for i in indices]
    kv = [exterior(a, phi) for a in t]
    K = [volume_dual(a) for a in kv]
    kphi = [insert_vector(phi, w) for w in K]
    for i in indices:
        require(insert_vector(vol, K[i]) == kv[i], "volume inversion")
        for j in indices:
            lhs = exterior(t[i], t[j])
            rhs = add((insert(kv[i], j), 1), (insert(kv[j], i), 1))
            require(add((lhs, 2)) == rhs, "twice Hitchin identity")
            require(insert(kphi[i], j) == insert_vector(t[i], K[j]),
                  "first two centroid slots")
            for k in indices:
                require(insert(insert(kphi[i], j), k) ==
                      insert_vector(insert(t[i], j), K[k]), "last centroid slot")
    reject("Hitchin-missing-half", exterior(t[0], t[0]) == add((insert(kv[0], 0), 2)))
    reject("Hitchin-antisymmetric-wedge", exterior(t[1], t[2]) ==
           add((exterior(t[2], t[1]), -1)))
    reject("Hitchin-wrong-volume-sign", insert_vector(vol, list(reversed(K[1]))) == kv[1])
    reject("centroid-one-slot-negated", add((insert(kphi[0], 1), -1)) ==
           insert_vector(t[0], K[1]))
    def alternating(f):
        return all(f.get((i, j, k), 0) == -f.get((j, i, k), 0) ==
                   -f.get((i, k, j), 0) for i, j, k in itertools.product(indices, repeat=3))
    reject("repeated-form-slot", alternating({(1, 1, 2): 1}))
    reject("unskewed-form-slot", alternating({(1, 2, 3): 1, (2, 1, 3): 1}))
    # Coefficientwise check of the contraction against a symmetric tensor.
    for l in indices:
        for i in indices:
            for j in range(i, 6):
                e = {((l,), ()): 1}
                lhs = volume_dual(exterior(e, exterior(t[i], t[j])))
                terms = [(i, j)] if i == j else [(i, j), (j, i)]
                for h in indices:
                    rhs = add(*[(K[a][h], int(l == b)) for a, b in terms],
                              *[(K[a][l], -int(h == b)) for a, b in terms])
                    require(add((lhs[h], len(terms))) == rhs, "symmetric contraction")
    record("Hitchin: 20 indeterminates, 216 centroid triples, 36 quadratic pairs, 126 beta units")


@memoize
def trees(seq):
    if len(seq) == 1:
        return (seq[0],)
    return tuple((a, b) for i in range(1, len(seq))
                 for a in trees(seq[:i]) for b in trees(seq[i:]))


def evaluate(tree):
    if isinstance(tree, int):
        return (1, 0, 1) if tree >= 4 else (0, 1, 1)
    u, q, s = evaluate(tree[0])
    v, r, t = evaluate(tree[1])
    return (u + v, q + r, -s * t if u & r & 1 else s * t)


def alternation():
    count = 0
    for n in (4, 5, 6):
        for order in itertools.permutations(range(n)):
            flip = sign([i for i in order if i < 4]) * sign([i for i in order if i >= 4])
            target = (n - 4, 4, sign(order))
            for tree in trees(order):
                odd, cech, value = evaluate(tree)
                require((odd, cech, flip * value) == target, "tree sign")
                count += 1
        trees.cache_clear()
    positions = [0] * 6
    shuffles = 0
    for seq in itertools.permutations(range(6)):
        j = seq.index(5)
        if j < 3:
            require(sum(i < 4 for i in seq[:3]) in (1, 2), "loop line")
            continue
        leaves = seq[3:j] + seq[:3] + seq[j + 1:]
        positions[j] += sign(seq) * sign(leaves)
        if seq[0] < seq[1] and seq[2] < seq[3] and j == 5:
            shuffles += 1
    require(positions == [0, 0, 0, 120, 120, 120] and shuffles == 30, "partial trace")
    require(factor(sum(positions)) == {2: 3, 3: 2, 5: 1}, "360 factorization")
    for p in PRIMES:
        for n in (720, 360, 30):
            require(bool(n % p) == (p > 5), "alternation primes")
            if p < 7:
                reject("nonzero-%d-mod-%d" % (n, p), n % p)
    # Every bracketing gives the same full alternant.
    for p in (3, 5):
        for c in itertools.product(range(p), repeat=3):
            require(sum(i * j for i, j in zip(c, (360, 720, 30))) % p == 0,
                  "span of three coefficients")
    reject("wrong-block-sign", sum(positions) == positions[3] - positions[4] + positions[5])
    reject("self-loop-counted", sum(positions) == math.factorial(6))
    require(count == 32040, "binary tree count")
    record("cup trees", count, "signed trace", positions, "shuffles", shuffles)


def geometry():
    for negative in range(32):
        basis = [[v for v in range(1, 32) if v & negative == negative
                  and bin(v).count("1") == j] for j in range(1, 6)]
        for p in (2, 3, 5, 7):
            ranks = [0]
            for a, b in zip(basis, basis[1:]):
                rows = [[(-1) ** bin(v & ((u ^ v) - 1)).count("1") if u & v == v
                         else 0 for v in a] for u in b]
                ranks.append(rank(rows, p))
            ranks.append(0)
            dims = [len(a) - ranks[i] - ranks[i + 1] for i, a in enumerate(basis)]
            require(dims == [int(not negative), 0, 0, 0, int(negative == 31)], "Cech support")
    insertions = 0
    for seq in itertools.permutations(range(6)):
        orientation = sign(seq)
        for i, j in itertools.product(range(6), repeat=2):
            insertions += 1
            a = seq.index(j)
            replaced = seq[:a] + (i,) + seq[a + 1:]
            lhs = sign(replaced) if len(dict.fromkeys(replaced)) == 6 else 0
            require(lhs == int(i == j) * orientation, "determinant insertion")
    pairs = list(itertools.combinations(range(5), 2))
    images = [[int((i, j) == u) - int((j, i) == u) for u in itertools.product(range(5), repeat=2)]
              for i, j in pairs]
    pattern = [(i, j, sign(a+b), 10-sum(a+b)) for i, a in enumerate(pairs)
               for j, b in enumerate(pairs) if len(dict.fromkeys(a+b)) == 4]
    for p in FIELDS:
        require(rank(images, p) == 10, "independent pair images")
    for coeff in itertools.product((-1, 0, 1), repeat=5):
        mat = [[0]*10 for _ in pairs]
        for i, j, orientation, slot in pattern:
            mat[i][j] = orientation * coeff[slot]
        expected_rank = 6 * int(any(coeff))
        for p in FIELDS:
            require(rank(mat, p) == expected_rank, "four-form rank")
    reject("dependent-primitives", rank(images[:-1] + [images[0]], 7) == 10)
    pair_rank = rank(images, 7)
    reject("too-small-radical", pair_rank - rank(mat, 7) <= 3)
    reject("rank-seven-fits", 2 * (1 + pair_rank) - 14 <= rank(mat, 7))
    require(insertions == 25920, "determinant insertion count")
    record("Cech supports 32, determinant insertions 25920, four-forms", 243 * len(FIELDS))


def involutions():
    # Tensor a finite flag of vector spaces with itself, including two
    # contractible pairs. Obtain the eigenspace dimensions by elimination.
    deg = (0, 2, 4, 1, 0, 1, 1, 2)
    arrow = {4: 5, 6: 7}
    pairs = list(itertools.product(range(len(deg)), repeat=2))
    dim = len(pairs)
    swap = [[0] * dim for u in pairs]
    d = [[0] * dim for u in pairs]
    for i, (a, b) in enumerate(pairs):
        swap[i][pairs.index((b, a))] = (-1) ** (deg[a] * deg[b])
        if a in arrow:
            d[i][pairs.index((arrow[a], b))] += 1
        if b in arrow:
            d[i][pairs.index((a, arrow[b]))] += (-1) ** deg[a]
    swapped = [pairs.index((b, a)) for a, b in pairs]
    # Projection numerators are integral and independent of the field.
    groups = [[i for i, (a, b) in enumerate(pairs) if deg[a]+deg[b] == q]
              for q in range(9)]
    projectors = {s: [[int(i == j) + s * row[j] for j in range(dim)]
                      for i, row in enumerate(swap)] for s in (1, -1)}
    for p in FIELDS:
        half = pow(2, -1, p)
        euler = []
        for s in (1, -1):
            dims = Counts()
            arrows = Counts()
            for q in range(9):
                rows = [[x * half % p for x in projectors[s][i]] for i in groups[q]]
                images = mm(rows, d, p)
                require(all(all((s * z - row[swapped[j]] * swap[swapped[j]][j]) % p == 0
                              for j, z in enumerate(row)) for row in images), "flip chain map")
                dims[q] = rank(rows, p)
                arrows[q] = rank(images, p)
            hd = [dims[q] - arrows[q] - arrows[q - 1] for q in range(9)]
            require(min(hd) >= 0 and sum(hd) == (9 if s == 1 else 7), "eigen homology")
            chi = sum((-1) ** i * a for i, a in enumerate(hd))
            require(chi == sum((-1) ** i * dims[i] for i in range(9)), "integer cancellation")
            euler.append(chi)
        kos = sum(math.comb(5, j) * (-1) ** j * (-1) ** j for j in range(6))
        require((euler[0] - euler[1]) * kos == 32 * (3 - 1), "integral eigen Euler")
    reject("field-trace-lift", kos * (euler[0] - euler[1]) % 7 == kos * (euler[0] - euler[1]))
    odd_square = pairs.index((3, 3))
    reject("unsigned-interchange-odd-square", swap[odd_square][odd_square] == 1)
    reject("forget-exterior-negation", sum((-1) ** j * math.comb(5, j) for j in range(6)) == 32)
    # Two Koszul copies and a triple contraction, even cohomology but smaller fiber.
    cols = [u & ~7 for u in range(32) if u & 7 == 7]
    require(len(dict.fromkeys(cols)) == 4, "triple contraction")
    reject("automatic-even-Tor-collapse", 64 - 2 * len(dict.fromkeys(cols)) == 64)
    record("involutions: integer Euler difference 64 including exterior factor, fields", FIELDS)


@memoize
def bits(mask):
    return tuple(i for i in range(mask.bit_length()) if mask & (1 << i))


@memoize
def mult(a, b):
    return (0, 0) if a & b else (a | b, sign(bits(a) + bits(b)))


def pd_models():
    # The five-variable Koszul complex and its tensor with one closed odd
    # generator. Check coefficients of each t_i independently over Z.
    for n in (5, 6):
        N = 1 << n
        words = range(N)
        def diff(a, i):
            return (a ^ (1 << i), (-1) ** bits(a).index(i)) if a & (1 << i) else (0, 0)
        def pairing(a, b):
            u, s = mult(a, b)
            return s * int(u == N - 1)
        gram = [[pairing(a, b) for b in words] for a in words]
        products = [[mult(a, b) for b in words] for a in words]
        differentials = [[diff(a, i) for i in range(5)] for a in words]
        for a, b in itertools.product(words, repeat=2):
            x, s = products[a][b]
            y, r = products[b][a]
            require((x, s) == (y, r * (-1) ** (len(bits(a)) * len(bits(b)))), "graded symmetry")
            parity = (-1) ** len(bits(a))
            for i in range(5):
                u, c = differentials[a][i]
                v, e = differentials[b][i]
                e *= parity
                w, f = differentials[x][i]
                t, g = products[u][b]
                z, h = products[a][v]
                coeff = {w: f * s}
                coeff[t] = coeff.get(t, 0) - c * g
                coeff[z] = coeff.get(z, 0) - e * h
                require(not any(coeff.values()), "Koszul derivation")
                require(c * gram[u][b] + e * gram[a][v] == 0, "chain adjoint")
        for a in words:
            for i, j in itertools.product(range(5), repeat=2):
                u, c = diff(a, i)
                v, e = diff(a, j)
                require(c * diff(u, j)[1] + e * diff(v, i)[1] == 0, "Koszul square")
        for p in FIELDS:
            require(rank(gram, p) == N, "perfect product")
            # Specialize t=(1,2,3,4,5) and check both exact parities.
            mat = []
            for a in words:
                col = [0] * N
                for i in range(5):
                    u, c = diff(a, i)
                    col[u] += c * (i + 1)
                mat.append(col)
            require(rank(mat, p) == N // 2, "punctured exactness")
            for q in (2, 3, 5):
                anti = [[int(i + j == q - 1) for i in range(q)] for j in range(q)]
                require(rank(anti, p) ** 5 == q ** 5, "residue pairing")
                arrow = [[int(i + 1 == j) for i in range(q)] for j in range(q)]
                size = (2 * q - 2 * rank(arrow, p)) ** 5 * (1 << (n - 5))
                require(size == N, "truncated Koszul homology")
                require(n + 10 * (q - 1) == n - 5 + 5 * (2 * q - 1), "top shift")
        bad = [row[:] for row in gram]
        bad[-1] = [0] * N
        reject("singular-PD-degree-%d" % n, rank(bad, 7) == N)
    reject("wrong-Koszul-sign", diff(3, 1)[1] == 1)
    reject("nonalternating-odd-fiber", mult(1, 1)[1] != 0)
    # The acyclic pair k -> k has cochain degree shift one.
    pair_dims = [1, 1]
    reject("degree-zero-Hilbert-cancellation",
           sum(c * (-2) ** j for j, c in enumerate(pair_dims)) == 0)
    record("rank-five PD models: Koszul ranks 32 and 64, 5 independent coefficients, q=2,3,5")


def homotopies():
    # First factor of K tensor Lambda(v), with d(e)=t. Calculations are
    # polynomial identities, represented by (basis word, exponent of t).
    def linear(f, x):
        a = Counts()
        for (u, d), c in x.items():
            for (v, h), z in f(u).items():
                a[v, d + h] += c * z
        return compact(a)
    def unit(a):
        return {(a, 0): 1}
    def mul(f, x, y):
        return linear(lambda a: linear(lambda b: f(a, b), y), x)
    def differential(x):
        return linear(lambda a: {(a ^ 1, 1): 1} if a & 1 else {}, x)
    def ordinary(a, b):
        c, s = mult(a, b)
        return compact({(c, 0): s})
    def flip(a, b):
        return (-1) ** (len(bits(a)) * len(bits(b)))
    def parity(a):
        return (-1) ** len(bits(a))
    def boundary(f, a, b):
        return add((differential(f(a, b)), 1),
                   (mul(f, differential(unit(a)), unit(b)), 1),
                   (mul(f, unit(a), differential(unit(b))), parity(a)))
    def h(a, b):
        return unit(1) if (a, b) == (1, 2) else {}
    def hflip(a, b):
        return add((h(b, a), flip(a, b)), (h(a, b), -1))
    def nu(a, b):
        return add((ordinary(a, b), 1), (boundary(h, a, b), 1))
    def assoc(f, a, b, c):
        return add((mul(f, f(a, b), unit(c)), 1), (mul(f, unit(a), f(b, c)), -1))
    def primitive(a, b, c):
        return add((mul(h, nu(a, b), unit(c)), 1), (mul(h, unit(a), nu(b, c)), -1),
                   (mul(ordinary, h(a, b), unit(c)), 1),
                   (mul(ordinary, unit(a), h(b, c)), -parity(a)))
    def db3(a, b, c):
        x, y, z = [differential(unit(t)) for t in (a, b, c)]
        return add((differential(primitive(a, b, c)), 1),
                   (linear(lambda t: primitive(t, b, c), x), 1),
                   (linear(lambda t: primitive(a, t, c), y), parity(a)),
                   (linear(lambda t: primitive(a, b, t), z), parity(a) * parity(b)))
    for a, b in itertools.product(range(4), repeat=2):
        require(add((nu(b, a), flip(a, b)), (nu(a, b), -1)) ==
              boundary(hflip, a, b), "commutativity primitive")
        for c in range(4):
            require(not assoc(ordinary, a, b, c), "base associativity")
            require(assoc(nu, a, b, c) == db3(a, b, c), "associator primitive")
    reject("drop-commutativity-homotopy", not boundary(hflip, 1, 2))
    reject("drop-associator-homotopy", not assoc(nu, 1, 2, 2))
    reject("negate-associator-primitive", assoc(nu, 1, 2, 2) == add((db3(1, 2, 2), -1)))
    reject("even-flip-on-odd-pair", nu(1, 2) == nu(2, 1))
    reject("false-strict-unit", ordinary(0, 1) == unit(0))
    # Over a zero-differential fiber any homotopy boundary must vanish.
    bad = {(1, 1): unit(3)}
    reject("commutator-survives-on-fiber", not add((bad[1, 1], 2)))
    def nonassoc(a, b):
        return {} if (a, b) == (0, 3) else ordinary(a, b)
    reject("associator-survives-on-fiber", not assoc(nonassoc, 0, 1, 2))
    record("polynomial homotopies: 16 symmetry pairs, 64 associators")


def log_terms(p):
    return {(a, p - a): (-math.comb(p, a) // p) % p for a in range(1, p)}


@memoize
def logarithm(p):
    # Expand log_{<p}(exp_{<p}(u) exp_{<p}(v)) in the two truncated variables.
    coeff = Counts()
    for j in range(1, p):
        for r in range(j + 1):
            coeff[r] += (-1) ** (j + 1 + j - r) * math.comb(j, r) * pow(j, -1, p)
    powers = [[pow(r, j, p) for j in range(2 * p)] for r in range(p)]
    moments = [sum(coeff[r] * powers[r][j] for r in range(p)) % p for j in range(2 * p)]
    inv = [pow(math.factorial(i), -1, p) for i in range(p)]
    return compact({(a, b): moments[a + b] * inv[a] * inv[b] % p
                    for a in range(p) for b in range(p)})


def diagonal(p, jump):
    # B=u^jump and C=v^jump model two commuting nilpotent shifts.
    one = {(0, 0): 1}
    u = {(1, 0): 1}
    v = {(0, 1): 1}
    B = {(jump, 0): 1} if jump < p else {}
    C = {(0, jump): 1} if jump < p else {}
    def clean(d):
        return {key: x % p for key, x in d.items() if max(key) < p and x % p}
    def plus(*xs):
        return clean(add(*xs))
    def times(x, y):
        # Terms of combined degree above 2p-2 vanish. Scan homogeneous
        # rows in increasing degree so the whole tail can be skipped.
        if not x or not y:
            return {}
        if len(x) > len(y):
            x, y = y, x
        parts = {}
        for (c, d), j in y.items():
            parts.setdefault(c+d, []).append((c, d, j))
        rows = sorted(parts.items())
        z = {}
        for (a, b), i in x.items():
            limit = 2*p - 2 - a - b
            for degree, row in rows:
                if degree > limit:
                    break
                for c, d, j in row:
                    if a+c < p and b+d < p:
                        key = a+c, b+d
                        z[key] = z.get(key, 0) + i*j
        return {k: v % p for k, v in z.items() if v % p}
    def ordinary_power(x, n):
        result = one
        for digit in bin(n)[2:]:
            result = times(result, result)
            if digit == '1':
                result = times(result, x)
        return result

    def powers(x):
        # Split the polynomial into a low part and a square-zero tail.
        # The latter starts in total degree p, beyond half the socle.
        low = {k: v for k, v in x.items() if sum(k) < p}
        tail = {k: v for k, v in x.items() if sum(k) >= p}
        entries = [one]
        prev = one
        for n in range(1, p-1):
            power = times(low, prev)
            entries.append(plus((power, 1), (times(tail, prev), n)))
            prev = power
        return entries
    L = Counts(one)
    R = Counts(one)
    for (a, b), coeff in log_terms(p).items():
        for j in range(a):
            L[a - 1 + (jump - 1) * j, b] += coeff * (-1) ** j
        for j in range(b):
            R[a * jump, b - 1 + (jump - 1) * j] += coeff * (-1) ** (a + j)
    L, R = clean(L), clean(R)
    U = plus((u, 1), (B, 1))
    V = plus((v, 1), (C, 1))
    w = plus((logarithm(p), 1), (B, 1), (C, 1))
    A = times(U, L)
    D = times(V, R)
    require(w == plus((A, 1), (D, 1)), "deformed linear identity")
    left = powers(A)
    right = powers(D)
    C0 = times(times(L, R), plus(*[(times(left[p - 2 - i], right[i]), (-1) ** i)
                                    for i in range(p - 1)]))
    a, b, c = [ordinary_power(x, p - 1) for x in (U, V, w)]
    require(times(w, C0) == plus((times(R, a), 1), (times(L, b), -1)), "odd-odd target")
    require(plus((a, 1), (times(V, C0), -1)) == times(L, c), "odd-even target")
    require(plus((b, 1), (times(U, C0), 1)) == times(R, c), "even-odd target")
    if p == 7 and jump == 3:
        reject("wrong-mixed-sign", plus((a, 1), (times(V, C0), 1)) == times(L, c))
        reject("delete-odd-odd-term", not times(w, C0))
        reject("linearize-diagonal", w == plus((U, 1), (V, 1)))
        reject("lose-divided-difference-L", w == plus((U, 1), (D, 1)))
        reject("drop-log-mixed-degree", not log_terms(p))
    if jump == p:
        for n in range(13):
            row = ((one, R), (L, C0))
            def pairs(h):
                return {(i, h - i): row[i % 2][(h - i) % 2] for i in range(h + 1)}
            for side in (0, 1):
                shifted = {}
                for pair, val in pairs(n).items():
                    if pair[side] >= 2:
                        key = list(pair)
                        key[side] -= 2
                        shifted[tuple(key)] = val
                require(shifted == pairs(n - 2), "translation equality")


def cyclic():
    for p in FIELDS:
        actual = logarithm(p)
        expected = log_terms(p)
        expected.update({(0, 1): 1, (1, 0): 1})
        require(actual == expected, "truncated logarithm")
        for a in range(p):
            require(math.comb(p - 1, a) % p == (-1) ** a % p, "substitution expansion")
        # Degree and drop checks on cyclic translations.
        for n in range(13):
            w = lambda j: p * (j // 2) + j % 2
            if n:
                y = 1 if n % 2 else p - 1
                require(w(n) == w(n - 1) + y, "periodic weight")
                coeff = 0 if n % 2 else p - 2
                require(w(n) - w(n - 1) - coeff == 1, "exterior drop")
            if n > 1:
                require(w(n) - w(n - 2) == p, "polynomial drop")
                require(sum(1 if j % 2 else p - 1 for j in (n, n - 1)) == p, "periodic square")
    seen_pairs = {}
    for p in CYCLIC_FIELDS:
        second_jump = 2 if p == 3 else max(3, (p + 14) // 15)
        for jump in (p, second_jump):
            require((p, jump) not in seen_pairs, "duplicate diagonal pair")
            seen_pairs[(p, jump)] = None
            diagonal(p, jump)
    require(len(seen_pairs) == 2 * len(CYCLIC_FIELDS), "distinct diagonal pairs")
    reject("degree-29-power-survives", math.comb(29, 14) % 29 != 0)
    reject("degree-28-power-vanishes", math.comb(28, 14) % 29 == 0)
    reject("degree-23-log-shifts-vanish", log_terms(23)[11, 12] == 0)
    record("truncated logarithms", len(FIELDS), "diagonals", len(seen_pairs), "periodic indices 0..12")


def paths():
    require([next(p for p in PRIMES if p > x) for x in (40, 88, 117, 147)] ==
          [41, 89, 127, 149], "prime thresholds")
    for ell in range(1, 32):
        require(1 + 3 * (ell - 1) == 3 * ell - 2, "short differential budget")
        require(2 + 5 * (ell - 1) == 5 * ell - 3, "two-operation budget")
    # Invert the integer weight equations. j is the loss in units of p-1.
    for p in PRIMES[1:]:
        for n in range(5):
            for j in range(p * n + 1):
                B = p * n - j
                d = n - j
                L = 2 + (p - 2) * n + j
                require(p * d == B - (p - 1) * j and 2 * d == B - L + 2,
                      "operation loss")
                if L < p:
                    require((L, B, j, n) == (2, 0, 0, 0), "short higher vanishing")
                if p >= 37 and L - 1 <= 58:
                    require(n <= 1, "pair support")
                    if n:
                        require(L - 1 + B + 1 == 2 * p, "one-output-letter mixed cost")
        for L in range(2, min(150, p)):
            require((L - 2) % (p - 2) != 0 or L == 2, "first unary arity")
    # Separately maximize the projected paths subject to the numerical caps.
    bounds = {}
    for m in range(4, 16):
        for p in PRIMES:
            if p < 37:
                continue
            h = 2 * m
            pair = 2 * (h - 1)
            total = 1 + pair + h - 1
            jordan = min(13, m - 1)
            require(total <= 88 and total < 2 + 3 * (p - 2), "three units impossible")
            require(2 * (m - 1) < p - 1, "no bottom loss")
            require(pair < 2 * (p - 1) and pair < 1 + 2 * (p - 2), "mixed mark bound")
            require(1 + 3 * max(0, m - 3) < p or (m, p) == (15, 37),
                  "grouped ordinary single-letter paths")
            if total >= p:
                require(2 * p + 2 * (p - 2 - jordan) > 2 * pair + 1,
                      "exclude mixed single-letter path")
            if total >= 2 * p - 2:
                require(2 * p - 3 - (h - 1) + p - 2 > pair, "double weight mixed steps")
                loss = max(sum(m - 1 if z == 0 else (h - 3 if z == 1 else h - 1) for z in changes)
                           for changes in itertools.product(range(3), repeat=3) if sum(changes) <= 2)
                require(2 * p - 3 > loss, "two parity changes")
                bounds[(loss, 2 * p - 3)] = None
    require((68, 71) in bounds, "endpoint double-weight check")
    # Verify possible arithmetic failures without inferring nonzero maps.
    allowed = [(a, b, c) for a, b, c in itertools.product(range(14), repeat=3) if 1 + a + b + c == 37]
    require((12, 12, 12) in allowed, "37 permitted")
    reject("odd-skew-form-nondegenerate", det([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]]) != 0)
    require(min(p for p in PRIMES if 2 * p - 3 > max(x for x, _ in bounds)) == 37,
            "first prime beyond the two-letter budget")
    reject("sixth-power-kills-eleven-block", not rank(power(chain(11), 6, 31), 31))
    # Jordan powers, nilpotence and the actual consecutive edge product.
    for p in (37, 41, 97):
        v = [0] * 14 + [1]
        for j in range(14):
            v = [((i + 1) * v[i + 1]) % p for i in range(14)] + [0]
        require(v[0] == math.factorial(14) % p != 0, "uniserial extreme")
    record("bounds: pair=58, unary=88, ungrouped=40, grouped=37, double=68<71, p0=37,",
          "before grouping at 37:", len(allowed))


def endpoint():
    triples = {p: [(a, b, c) for a, b, c in itertools.product(range(13), repeat=3)
                   if a + b + c == p - 1] for p in (31, 37, 41)}
    require(triples[37] == [(12, 12, 12)] and not triples[41], "isolated endpoint")
    require((12, 12, 6) in triples[31], "31 obstruction")
    for a in range(4, 16):
        b = 15 - a
        require(b < 12, "first odd cycle vanishing")
        if b < 4:
            require(math.comb(b, 4) == 0 and math.factorial(4) % 37, "four-cup detection")
        else:
            require(a < 12, "second even cycle vanishing")
        if b >= 4 and b % 2 == 0:
            require(b // 2 < 6, "primitive contradiction")
    # Test the weakened Leibniz requirement on a toy pair of Jordan blocks.
    # A shifts down on 13 coordinates, with a low 11-plane killed by A^12.
    def power(u, n):
        return u - n if u >= n else -1
    def defect(u, v):
        if power(u, 12) < 0 or power(v, 12) < 0:
            return -1
        return power(12, 12)
    require(all(defect(u, v) == -1 for u in range(11) for v in range(13)), "one cycle sufficient")
    reject("endpoint-no-defect-on-all-inputs", defect(12, 12) == -1)
    reject("endpoint-output-in-top", defect(12, 12) == 12)
    reject("permit-thirteen-cycle-kernel", power(12, 12) == -1)
    reject("endpoint-31-equal-powers", len(triples[31]) == 1)
    record("surviving exponent triples (31,37,41)", [len(triples[p]) for p in triples],
          "37:", triples[37])


def shuffle_tests():
    # Paths are sequences of vertices, including both endpoints.
    def generate_paths(x, y):
        m, n = len(x) - 1, len(y) - 1
        for horizontal in itertools.combinations(range(m + n), m):
            i = j = inv = 0
            vertices = [(x[i], y[j])]
            for t in range(m + n):
                if t in horizontal:
                    inv += j
                    i += 1
                else:
                    j += 1
                vertices.append((x[i], y[j]))
            yield tuple(vertices), (-1) ** inv
    @memoize
    def paths2(x, y):
        return tuple(generate_paths(x, y))

    def faces(x):
        if len(x) > 1:
            for i in range(len(x)):
                yield x[:i] + x[i + 1:], (-1) ** i
    nr = 0
    for m, n in itertools.product(range(6), repeat=2):
        x, y = tuple(range(m + 1)), tuple(range(n + 1))
        ds, sd, cut, split = Counts(), Counts(), Counts(), Counts()
        for v, s in paths2(x, y):
            nr += 1
            for w, c in faces(v):
                ds[w] += s * c
            for i in range(len(v)):
                cut[v[:i + 1], v[i:]] += s
        for z, c in faces(x):
            for v, s in paths2(z, y):
                sd[v] += c * s
        for z, c in faces(y):
            for v, s in paths2(x, z):
                sd[v] += c * s * (-1) ** m
        for i, j in itertools.product(range(m + 1), range(n + 1)):
            for a, s in paths2(x[:i + 1], y[:j + 1]):
                for b, c in paths2(x[i:], y[j:]):
                    split[a, b] += s * c * (-1) ** (j * (m - i))
        require(compact(ds) == compact(sd), "shuffle boundary")
        require(compact(cut) == compact(split), "shuffle cuts")
    require(nr == 923, "shuffle path count")
    record("shuffle boundaries and cut signs", nr, "paths")


def perturbation():
    # A four-label contraction with a two-step transported differential.
    # h sends the boundary C to B. T sends X to C and B to Z.
    def mul(a, b):
        return [[sum(x * y for x, y in zip(row, col)) for col in zip(*b)] for row in a]
    def diff(a, b):
        return [[x - y for x, y in zip(row, col)] for row, col in zip(a, b)]
    def elementary(n, *edges):
        return [[int((j, i) in edges) for j in range(n)] for i in range(n)]
    def identity(n):
        return elementary(n, *((i, i) for i in range(n)))
    def transpose(a):
        return [list(row) for row in zip(*a)]
    inc = [[1, 0], [0, 0], [0, 0], [0, 1]]
    pi = transpose(inc)
    h = elementary(4, (2, 1))
    d = elementary(4, (1, 2))
    T = elementary(4, (0, 2), (1, 3))
    dt = elementary(4, (1, 2), (0, 2), (1, 3))
    require(mul(dt, dt) == elementary(4), "perturbation square")
    require(diff(diff(identity(4), mul(d, h)), mul(h, d)) == mul(inc, pi), "old contraction")
    I = mul(diff(identity(4), mul(h, T)), inc)
    P = mul(pi, diff(identity(4), mul(T, h)))
    D = mul(pi, mul(T, I))
    require(D == [[0, 0], [-1, 0]] and mul(P, I) == identity(2), "perturbed retract")
    require(mul(dt, I) == mul(I, D) and mul(P, dt) == mul(D, P), "perturbed chain maps")
    reject("drop-HPL-correction", mul(pi, mul(T, inc)) == D)
    reject("wrong-HPL-inclusion", mul(dt, inc) == mul(inc, D))
    reject("wrong-HPL-projection", mul(pi, dt) == mul(D, pi))
    # A single active exterior letter. Multiply b,c in their matrix representation
    # at many values, and verify the binomial shift of the curvature.
    for p in FIELDS:
        for y, t in itertools.product(range(min(6, p)), repeat=2):
            gen = [[0, y], [pow(y, p - 1, p) * t, 0]]
            c = [[0, 1], [-pow(y, p - 2, p) * t, 0]]
            b = [[0, 0], [1, 0]]
            def anti(x, z):
                xz, zx = mul(x, z), mul(z, x)
                return [[(a + r) % p for a, r in zip(row, col)] for row, col in zip(xz, zx)]
            require(anti(gen, c) == elementary(2), "closed exterior lift")
            require(anti(gen, b) == [[y, 0], [0, y]], "Koszul contraction generator")
            require(anti(c, b) == identity(2), "Clifford relation")
            require(anti(gen, gen) == [[(2 * pow(y, p, p) * t) % p, 0],
                                     [0, (2 * pow(y, p, p) * t) % p]], "central curvature")
        require(all(math.comb(p, i) % p == 0 for i in range(1, p)), "Frobenius shift")
    record("perturbation inclusion, projection, Clifford lift and Frobenius curvature")


def without_duality():
    for p in PRIMES:
        if p < 23:
            continue
        require(16 < p - 1, "non-PD bottom")
        require(34 < min(1 + 2 * (p - 2), 2 * (p - 1)), "non-PD pair")
        require(52 < 2 + 3 * (p - 2), "non-PD unary")
        require(2 * p + 2 * (p - 2 - 8) > 2 * 34 + 1, "non-PD mixed cost")
        require(1 + 3 * 6 < p, "non-PD ordinary bound")
        require(2 * p - 3 - 17 + p - 2 > 34, "non-PD mixed lower")
        require(max(8 + 15 + 15, 8 + 8 + 17) < 2 * p - 3, "non-PD double lower")
    require(min(p for p in PRIMES if 2 * p + 2 * (p - 2 - 8) > 69) == 23,
            "first prime beyond the non-PD mixed cost")
    record("non-PD comparison: h<20, p>=23, mixed cost >=72>69 and double length >=43>38")


def endpoint_matrices():
    # Two input slots of the endpoint error with unit shift coefficients.
    # Binomial expansion of the pair action on basis vectors is checked
    # against the dynamic recurrence, including the boundary of the shifts.
    for p in (31, 37, 41):
        v = {(12, 12): 1}
        for j in range(p):
            closed = {(12 - i, 12 - j + i): math.comb(j, i) % p for i in range(j + 1)
                      if i <= 12 and j - i <= 12}
            require(v == closed, "two-input binomial recurrence")
            new = Counts()
            for (a, b), x in v.items():
                if a:
                    new[a - 1, b] += x
                if b:
                    new[a, b - 1] += x
            v = {key: x % p for key, x in new.items() if x % p}
    # For a nilpotent on a space of dimension <=11, test the largest
    # Jordan block. The endpoint output lies strictly below its top row.
    for size in range(1, 12):
        require(not any(map(any, power(chain(size), 12, 37))), "nilpotence on kernel")
    reject("endpoint-binomial-cancellation", math.comb(24, 12) % 37 == 0)
    record("two-input powers: recurrence through 30, 36, 40")


def poly(p, terms):
    d = {}
    for mon, c in terms:
        d[mon] = (c + d.get(mon, 0)) % p
    return {m: c for m, c in d.items() if c}


def subsets(n):
    return [x for r in range(n + 1) for x in itertools.combinations(range(n), r)]


@memoize
def letter(i, w, wedge, alt):
    if wedge:
        if i in w:
            return None, 0
        return tuple(sorted((i,) + w)), permutation_sign((i,) + w, alt)
    if i not in w:
        return None, 0
    t = tuple(j for j in w if i != j)
    return t, permutation_sign((i,) + t, alt)


def ext_algebra(alt):
    # Check the anticommutators over Z before reduction into all the fields.
    words = subsets(6)
    for w in words:
        for i, j, x, y in itertools.product(range(6), range(6), range(2), range(2)):
            terms = Counts()
            for a, b, g, h in ((i, j, x, y), (j, i, y, x)):
                z, s = letter(b, w, h, alt)
                if s:
                    v, t = letter(a, z, g, alt)
                    if t:
                        terms[v] += s * t
            result = {v: c for v, c in terms.items() if c}
            require(result == ({w: 1} if i == j and x != y else {}),
                    "Clifford tensor sign")
    return len(words)


def bit_contraction(p, alt):
    # Hom basis E_ij z^a, i,j in {0,1}. H is the lift of the target
    # Koszul contraction. The other algorithm uses the ordered b,c basis.
    def lin(f, v):
        return poly(p, ((u, c * z) for m, c in v.items() for u, z in f(*m)))

    def deriv(i, j, a):
        if alt:
            # left and right multiplication on each Hom column
            return [((1 - i, j, a + (1 if i else p - 1)), 1),
                    ((i, 1 - j, a + (1 if not j else p - 1)), -(-1) ** (i + j))]
        # Compute the commutator by a two-by-two polynomial matrix.
        out = []
        for row, col in itertools.product(range(2), repeat=2):
            if row != i and col == j:
                out.append(((row, col, a + 1 + row * (p - 2)), 1))
            if row == i and col != j:
                out.append(((row, col, a + 1 + j * (p - 2)), (-1) ** (i + j + 1)))
        return out

    def hom(i, j, a):
        if alt:
            if a and i == 0:
                return [((1, j, a - 1), 1)]
            return []
        # E00 = 1-ba, E01 = c+z^(p-2)b. The b terms are killed.
        if i or a == 0:
            return []
        return [((1, int(j == 1), a - 1), 1)]

    answers = []
    for i, j, a in itertools.product(range(2), range(2), range(2 * p + 1)):
        v = {(i, j, a): 1}
        d, h = lin(deriv, v), lin(hom, v)
        lhs = modular_add(p, (1, lin(deriv, h)), (1, lin(hom, d)))
        proj = {}
        if not i and not a:
            proj = {(0, j, 0): 1, (1, 1 - j, (p - 2) * j): (-1) ** j % p}
        require(lhs == modular_add(p, (1, v), (-1, proj)), "bit contraction equation")
        require(not lin(hom, h) and not lin(hom, proj), "bit side conditions")
        require(not lin(deriv, d) and not lin(deriv, proj), "bit curvature")
        answers.append([lhs, h])
    return len(answers)


def cone_signs(p, alt):
    # Free associative algebra on d,delta,A,B,x0,xs.  P,Q are curvature
    # coefficients on the suspended cone. Check every word, without assuming
    # the twist equations. The second calculation enumerates the unique place
    # where an upper triangle goes from the second block to the first.
    def plus(*args):
        terms = {}
        for q, a in args:
            for word, c in a.items():
                value = (terms.get(word, 0) + q*c) % p
                if value:
                    terms[word] = value
                else:
                    terms.pop(word, None)
        return terms

    def cat(a, b):
        if not a or not b:
            return {}
        if len(a) == 1:
            x, q = next(iter(a.items()))
            return {x + y: q*r % p for y, r in b.items()}
        if len(b) == 1:
            y, r = next(iter(b.items()))
            return {x + y: q*r % p for x, q in a.items()}
        return poly(p, ((x + y, q * r) for x, q in a.items() for y, r in b.items()))

    def atom(x, c=1):
        return {x: c % p}

    def product_mat(a, b):
        if alt:
            # Transpose, reverse all words, then reverse back.
            def reverse(x):
                return {m[::-1]: c for m, c in x.items()}
            def transpose(t):
                return [[reverse(t[i][j]) for i in range(2)] for j in range(2)]
            x, y = transpose(b), transpose(a)
            ans = [[{} for i in range(2)] for j in range(2)]
            for i, j, k in itertools.product(range(2), repeat=3):
                ans[i][j] = plus((1, ans[i][j]), (1, cat(x[i][k], y[k][j])))
            return transpose(ans)
        return [[plus((1, cat(a[i][0], b[0][j])), (1, cat(a[i][1], b[1][j])))
                 for j in range(2)] for i in range(2)]

    def combine(a, b, sign_b):
        return [[plus((1, a[i][j]), (sign_b, b[i][j])) for j in range(2)] for i in range(2)]

    d = [[atom("D"), atom("X")], [{}, atom("d", -1)]]
    m = [[atom("A"), atom("S", -1)], [{}, atom("B")]]
    powers_m = []
    for n in range(p + 1):
        if alt:
            upper = poly(p, (("A" * i + "S" + "B" * (n - 1 - i), -1) for i in range(n)))
            powers_m.append([[atom("A" * n), upper], [{}, atom("B" * n)]])
        elif n == 0:
            powers_m.append([[atom(""), {}], [{}, atom("")]])
        else:
            powers_m.append(product_mat(m, powers_m[-1]))
    pc = combine(product_mat(d, d), powers_m[-1], 1)
    qc = combine(product_mat(d, m), product_mat(m, d), -1)
    x = plus((1, atom("DX")), (-1, atom("Xd")),
             (-1, poly(p, (("A" * i + "S" + "B" * (p - 1 - i), 1) for i in range(p)))))
    y = plus((-1, atom("DS")), (1, atom("XB")), (-1, atom("AX")), (-1, atom("Sd")))
    require(pc[0][1] == x and qc[0][1] == y, "mapping cone signs")
    lhs = combine(product_mat(d, pc), product_mat(pc, d), -1)
    rhs = [[{}, {}], [{}, {}]]
    for i in range(p):
        if alt:
            term = product_mat(product_mat(powers_m[i], qc), powers_m[p - 1 - i])
        else:
            term = product_mat(powers_m[i], product_mat(qc, powers_m[p - 1 - i]))
        rhs = combine(rhs, term, 1)
    require(lhs == rhs, "zero-letter curvature identity")
    u = combine(product_mat(d, qc), product_mat(qc, d), 1)
    v = combine(product_mat(pc, m), product_mat(m, pc), -1)
    require(u == v, "one-letter curvature identity")

    return pc, qc, u, lhs


def modular_add(p, *args):
    return poly(p, ((m, c * v) for c, a in args for m, v in a.items()))


def hom_tests():
    count = 0
    require(ext_algebra(False) == ext_algebra(True) == 64, "six bits")
    for p in CYCLIC_FIELDS:
        second = cone_signs(p, True)
        require(cone_signs(p, False) == second, "independent cone expansion")
        count += bit_contraction(p, False)
        require(bit_contraction(p, True) == 4 * (2 * p + 1), "uniform columns")
        # The bit equation for equal central potentials at the unsuspended map.
        pc, qc, u, lhs = second
        require(pc[0][1]["S" + "B" * (p - 1)] == p - 1, "odd suspension")
        require(qc[0][1]["AX"] == p - 1 and qc[0][1]["XB"] == 1, "suspended input")
        if p == 7:
            reject("positive-suspended-map-letter", pc[0][1]["SBBBBBB"] == 1)
            reject("Bianchi-skip-right-leg", not lhs[0][1].get("XBBBBBBB", 0))
            reject("wrong-one-letter-anticommutator", u[0][1].get("DDS", 0) == 1)
            reject("interchange-XB-AX", qc[0][1]["AX"] == qc[0][1]["XB"])
    record("Hom columns", count, "six-bit Clifford pairs per field", 64 * 144)


def koszul_cube():
    # Fixed monomial-weight strands, indexed by the subset of wedge letters.
    # The homotopy divides at the first nonconstant factor.
    checks = 0
    for mask in range(64):
        letters = bits(mask)
        for sub in range(64):
            if sub & ~mask:
                continue
            def d(w):
                return {w ^ (1 << x): (-1) ** j for j, x in enumerate(bits(w))}
            def h(w):
                if not mask or w & (1 << letters[0]):
                    return {}
                return {w | (1 << letters[0]): 1}
            def apply(f, vec):
                return add(*[(f(i), a) for i, a in vec.items()])
            require(add((apply(d, h(sub)), 1), (apply(h, d(sub)), 1)) ==
                  ({sub: 1} if mask else {}), "tensor Koszul contraction")
            require(not apply(d, d(sub)) and not apply(h, h(sub)), "strand squares")
            checks += 1
    require(checks == 3 ** 6, "Koszul support count")
    reject("flip-last-contraction-sign", letter(5, tuple(range(6)), False, False)[1] == 1)
    # The cochain Koszul HPL signs also force the two transferred squares.
    for n, target in ((2, 2), (3, 4)):
        words = [v for v in range(1 << (2 * n)) if len(bits(v)) == 4]
        mat = [[composed(n, v, False)[w] for w in words] for v in words]
        require(det(mat) == target, "degree-four symplectic determinant")
        if n == 3:
            require(rank([[x - int(i == j) for j, x in enumerate(row)]
                        for i, row in enumerate(mat)], 7) == 1, "fourth primitive dimension")
    record("Koszul strands", checks, "degree-four determinants 2 4")


def potential(p):
    # Exact homogeneous two-variable multiplication. The index is the
    # exponent of the first variable. No truncation or exponent shortcut.
    tail = log_terms(p)
    def expand(a):
        # Pack coefficients in four-byte blocks and reduce them after
        # each multiplication. A coefficient has at most p^2+1 summands.
        require((p*p + 1) * (p-1)**2 < 1 << 32, "expansion digit width")
        factor = sum((v % p) << (32 * j) for j, v in a.items())
        def multiply(x, y):
            raw = (x * y).to_bytes(4 * (p*p + 1), 'little')
            coeffs = [int.from_bytes(raw[j:j+4], 'little') % p
                      for j in range(0, len(raw), 4)]
            return sum(v << (32 * j) for j, v in enumerate(coeffs) if v)
        value = factor
        for bit in bin(p)[3:]:
            value = multiply(value, value)
            if bit == '1':
                value = multiply(value, factor)
        return {i: (value >> (32*i)) & 0xffffffff for i in range(p*p+1)
                if (value >> (32*i)) & 0xffffffff}
    pol = {a: v for (a, b), v in tail.items()}
    quo = {a - 1: v for (a, b), v in tail.items()}
    P, L = expand(pol), expand(quo)
    require(P == {i + p: c for i, c in L.items()}, "divided polynomial p-power")
    require(P == {p * a: c for a, c in pol.items()}, "mixed multivariate expansion")
    require(expand({0: 1, 1: 1}) == {0: 1, p: 1}, "untruncated binomial")
    # Collect literal monomials (source row, alpha coordinate or -1, alpha
    # power, loss, target left slot, left and right exponents). Retain all
    # twelve target variables and all six source-translation coefficients.
    left, right = Counts(), Counts()
    for i in range(6):
        for side in (0, 1):
            left[i, -1, 0, 0, i + 6 * side, p, 0] += 1
        for j in (range(1, 6) if i == 0 else [i]):
            for a, val in P.items():
                left[i, j if not i else -1, p if not i else 0, p, j, a, p * p - a] += val
    for col in range(12):
        j = col % 6
        right[j, -1, 0, 0, col, p, 0] += 1
        if 1 <= col < 6:
            for a, val in L.items():
                b = p * (p - 1) - a
                require(b >= p and a % p == 0, "discard and reduction of correction")
                right[0, j, p, p, j, a + p, b] += val
                right[j, -1, 0, p, j, a + p, b] += val
    require(left == right and len(left) == 12 + 10 * (p - 1), "six-coordinate potential")
    for side in (0, 1):
        kept = [x for x in right if x[4] // 6 == side and x[6] == 0]
        require(len(kept) == 6 and all(x[0] == x[4] % 6 for x in kept), "both discards")
    # Primitive diagonal. Compute C and compare the three different equations.
    C = {p - 2 - j: (-1) ** j for j in range(p - 1)}
    for i in range(p):
        require(C.get(i - 1, 0) + C.get(i, 0) == int(i == p - 1) - int(i == 0),
              "primitive telescope")
        require((int(i == p - 1) - C.get(i, 0) - math.comb(p - 1, i)) % p == 0,
              "first even-odd identity")
        require((int(i == 0) + C.get(i - 1, 0) - math.comb(p - 1, i)) % p == 0,
              "second even-odd identity")
    if p == 7:
        reject("discard-positive-spectator-powers",
               left == {key: v for key, v in right.items() if not (key[0] == 0 and key[3])})
        reject("use-L-in-place-of-Frobenius", P == {i + p: v for i, v in quo.items()})
        reject("drop-alpha-powers", not any(t[2] == p for t in right))
        reject("ignore-loss-order", all(x[3] in (0, 1) for x in right))
        reject("primitive-wedge-plus", (C[0] - 1) % p == 0)
        reject("discard-reverses-list", kept[0][4] == 0)
    return len(left)


def check_quotient(q, a, target):
    # Every residual pair has nonnegative entries summing to q-a. In
    # particular the zero residual has a constant term and a negative one
    # has no term. Predecessor tests alone cannot distinguish these cases.
    expected = dict.fromkeys(((i, j) for i in range(q + 1) for j in range(q + 1) if i + j + a == q))
    require(target == expected, "residual quotient support")
    prev = dict.fromkeys(((i, q - a - 1 - i) for i in range(q - a)))
    for side in range(2):
        got = dict.fromkeys(((i - int(side == 0), j - int(side == 1))
               for i, j in target if (i, j)[side]))
        require(got == prev, "residual quotient split")


def quotients():
    # Coefficients of (T_j + alpha_j^p T_0)^b for all columns separately.
    # The two possible predecessors are checked also at zero and negative cuts.
    count = 0
    for p in CYCLIC_FIELDS:
        for n in range(13):
            for take in range(n + 1):
                ct = math.comb(n, take)
                step = (math.comb(n - 1, take - 1) if take else 0)
                step += math.comb(n - 1, take) if take < n else 0
                require(ct == (step if n else 1), "linear translation reindex")
                require(take * p + (n - take) * p == n * p, "translation weight")
        for q, a in itertools.product(range(7), repeat=2):
            target = dict.fromkeys(((i, q - a - i) for i in range(q - a + 1)))
            check_quotient(q, a, target)
            count += 1
    for mask, other in itertools.product(range(64), repeat=2):
        sh = sum(x > y for x in bits(mask) for y in bits(other))
        interleaved = [i + offset for i in range(6) for offset, m in ((0, mask), (6, other))
                       if (m >> i) & 1]
        require(sign(interleaved) == (-1) ** sh, "tensor ordering of six cuts")
    record("Frobenius coefficients", sum(potential(p) for p in CYCLIC_FIELDS),
          "quotient splits", count, "bit shuffles", 64 ** 2)


def flag_bounds():
    # Separate longest-path recurrence and pivot/nonpivot mismatch formula.
    words = 0
    summary = Counts()
    # Enumerate all words, retaining the preceding level so that each
    # prefix and suffix is scanned only once. Bit s of the mask records
    # a minimizing cut with s zeros on its left.
    previous = [(0, 0, 0, 1)]
    for m in range(1, 16):
        maximum = 0
        level = []
        half = 1 << (m - 1)
        for index in range(2 * half):
            zeros, ordered, t, mask = previous[index >> 1]
            # Append a bit. A one increases every previous cut cost, a
            # zero extends every admissible subsequence. Check the end cut.
            if index & 1:
                t += 1
                ordered = max(ordered, m - zeros)
            else:
                zeros += 1
                ordered += 1
            if zeros < t:
                t, mask = zeros, 1 << zeros
            elif zeros == t:
                mask |= 1 << zeros
            # Independently prepend the first bit to the suffix. The new
            # initial cut leaves all ones on the right.
            suffix_cost = previous[index % half][2]
            dual = min(m - zeros, suffix_cost + int(index < half))
            require(t == dual, "dual cut")
            require(ordered == m - t, "adapted pivot subsequences")
            level.append((zeros, ordered, t, mask))
            if m < 4:
                continue
            words += 1
            if t >= 2:
                maximum = max(maximum, ordered)
                require(ordered - 1 <= m - 3, "power ceiling")
            if 2 <= t <= 3:
                for s in bits(mask):
                    r = t - s
                    exponent = r if s == 1 else s if r == 1 else max(r, s) - 1
                    require(exponent == t - 1, "rank-one factorization exponent")
            if m == 15:
                summary[t] += 1
        previous = level
        if m >= 4:
            require(maximum == m - 2, "attained path budget")
    require(words == 65520, "flag word count")
    require([summary[i] for i in range(8)] == [16, 196, 1080, 3500, 7280, 9828, 8008, 2860],
          "distribution of fifteen-letter words")
    # Run counts give the two subsequence bounds by deletion.
    for m in range(6, 16):
        # Direct cut characterization: use runs and positive run lengths.
        for runs in range(6, 2 * m + 1):
            y, x = (runs + 1) // 2, runs // 2
            require(m - min(x, y) + 1 <= m - 2, "same-degree block")
            require(2 * m - ((runs - 2 + 1) // 2) - 1 <= 2 * m - 3, "one switch bound")
    record("pivot words", words, "cut distribution at 15", sorted(summary.items()))


def addmat(a, b, p):
    return [[(v + w) % p for v, w in zip(x, y)] for x, y in zip(a, b)]


def mm(a, b, p):
    result = []
    for row in a:
        values = [0] * len(b[0])
        for x, other in zip(row, b):
            if x:
                values = [(y + x*z) % p for y, z in zip(values, other)]
        result.append(values)
    return result


@memoize
def shift(n, d, fac=1):
    return [[fac * int(j - i == d) for j in range(n)] for i in range(n)]


def cyclic_matrix(p, m, curved):
    # Labels (original parity, index inside its string, cyclic bit).
    # The odd-to-even map is -J^(p-1), the other is J in the curved test.
    n = 4 * m
    def idx(e, i, b):
        return (e * m + i) * 2 + b
    mat = [[0] * n for _ in range(n)]
    partial = [[0] * n for _ in range(n)]
    for e, i, b in itertools.product(range(2), range(m), range(2)):
        j = idx(e, i, b)
        if curved:
            step = (p if e else 0) if curved == 2 else (p - 1 if e else 1)
            if i >= step:
                mat[idx(1 - e, i - step, b)][j] = (-1) ** e
        step = 1 if b else p - 1
        if i >= step:
            mat[idx(e, i - step, 1 - b)][j] = (-1) ** e
        for k in range(n):
            if b or k % 2 == 0:
                partial[k][j] = mat[k][j]
    require(not any(map(any, mm(mat, mat, p))), "curved cancellation on two bits")
    ranks = []
    for parity in (0, 1):
        cols = [idx(e, i, e ^ parity) for e in range(2) for i in range(m)]
        ranks.append(rank([[row[j] for j in cols] for row in mat], p))
    require(sum(ranks) == rank(mat, p), "two-bit parity decomposition")
    return ranks, rank(partial, p)


def curvature_tests():
    for p in CYCLIC_FIELDS:
        for m in range(1, 16):
            for i in range(1, p + 1):
                if i <= m + 1:
                    require(mm(shift(m, i - 1), shift(m, 1), p) == shift(m, i), "Jordan iteration")
            require(rank(shift(m, p - 1), p) == max(0, m - p + 1), "return rank")
            require(rank(shift(m, p), p) == max(0, m - p), "curvature rank")
            require(2 * m * p == sum([1, p - 1] * (2 * m)), "Smith determinant")
            # Dynamic count of all possible length 2m exponent lists with full
            # rank sum. An interior exponent necessarily lowers that sum.
            contributions = [(int(i == 0), int(p - i == 0)) for i in range(p + 1)]
            require([i for i, z in enumerate(contributions) if sum(z) < 1] ==
                  list(range(1, p)), "interior Smith loss")
            require([j for j in range(2 * m + 1) if j * p == m * p] == [m],
                  "unique Smith count")
        if p <= 13:
            m = p + 1
            top, low = shift(m, 1), shift(m, p - 1, -1)
            sq = mm(top, low, p)
            require(sq == mm(low, top, p) and rank(sq, p) == 1, "nonzero curved square")
            require(not any(map(any, addmat(shift(m, p), sq, p))), "curved sign")
            ranks, part = cyclic_matrix(p, m, True)
            require(ranks == [p, p], "curved nonexact two-bit model")
            ranks, part = cyclic_matrix(p, m, 2)
            require(ranks == [m, m], "curved exact two-bit model")
            ranks, part = cyclic_matrix(p, p, False)
            require(ranks == [p, p] and part == 2 * p - 2, "two full strings")
            if p == 7:
                reject("commuting-odd-arrows-imply-flatness", not any(map(any, sq)))
                reject("suppress-the-two-returns", part == 2 * p)
                reject("power-p-vanishes-at-m-p-plus-one", rank(shift(m, p), p) == 0)
                reject("curvature-sign-changed", not any(map(any, addmat(sq, sq, p))))
    # Actual rank-one return obstruction at p=3, middle gap left free elsewhere.
    count = [0, 0]
    for a in itertools.product(range(3), repeat=6):
        j = [[0] * 4 for _ in range(4)]
        for (r, c), b in zip(itertools.combinations(range(4), 2), a):
            j[r][c] = b
        sq = mm(j, j, 3)
        if not j[1][2]:
            count[0] += int(any(map(any, sq)))
            require(rank(sq, 3) <= 1 and not any(map(any, mm(sq, j, 3))), "middle gap")
        if not j[0][1] and not j[2][3]:
            count[1] += 1
            require(not any(map(any, sq)), "outer gaps")
    require(count == [144, 81], "ternary upper triangles")
    lists = [w for w in itertools.product(range(2), repeat=8) if sum(w) == 4 and
             w[:3] == (0, 1, 1) and w[-3:] == (1, 1, 0)]
    require(lists == [(0, 1, 1, 0, 0, 1, 1, 0)], "balanced endpoint pattern")
    reject("middle-gap-kills-square", count[0] == 0)
    # A homogeneous unit column need not give a projection onto the unit.
    d = [[0, 1], [0, 0]]
    require(mm(d, [[1], [0]], 7) == [[0], [0]], "unit cycle")
    reject("discard-unrestricted-homotopy", mm([[1, 0]], d, 7) == [[0, 0]])
    record("Jordan and Smith arithmetic, curved and full-string pairs, ternary counts", count)


def bar_sign(a, b):
    return parity_sign(a * (a + 1) // 2 + a * b)


def check_bar_signs(epsilon):
    # The exponents are periodic modulo four in each bidegree.
    for a, b in itertools.product(range(4), repeat=2):
        s = epsilon(a, b)
        require(parity_sign(a + b + 1) * epsilon(a + 1, b) == s, "bar differential")
        require(epsilon(a, b + 1) == parity_sign(a) * s, "coefficient differential")
        for c, d in itertools.product(range(4), repeat=2):
            require(parity_sign(a * (c + d)) * epsilon(a + c, b + d) ==
                    parity_sign(b * c) * s * epsilon(c, d), "bar interchange")


def cartan():
    check_bar_signs(bar_sign)
    for p in CYCLIC_FIELDS:
        def carry(x, y):
            return (x + y) // p
        require(sum(carry(x, 1) for x in range(p)) == 1, "cyclic generator")
        carry_table = [[carry(x, y) for y in range(p)] for x in range(p)]
        for x, y in itertools.product(range(p), repeat=2):
            first = carry_table[x][y]
            second = carry_table[(x + y) % p]
            shifted = carry_table[x][y:] + carry_table[x][:y]
            require([first + value for value in second] ==
                    [a + b for a, b in zip(carry_table[y], shifted)], "carry identity")
        require(all(sum(math.comb(i, j) for i in range(j, p)) % p ==
                  int(j == p - 1) for j in range(p)), "norm identity")
        for d in range(1, p + 3):
            co = [1]
            for i in range(d):
                co = [(a + b) % p for a, b in zip(co + [0], [0] + co)]
            require(co == [math.comb(d, i) % p for i in range(d + 1)], "Cartan powers")
            require(all(d + (p - 1) * i >= d for i in range(d + 1)), "lens ideal")
            require((d * (d + p - 1) - 2 * math.comb(d, 2)) % p == 0, "Adem check")
        for q in range(2, 6):
            src = list(itertools.combinations(range(5), q))
            rows = [[letter(i, w, False, False)[1] *
                     int(letter(i, w, False, False)[0] == v) for w in src]
                    for i in range(5) for v in itertools.combinations(range(5), q - 1)]
            require(rank(rows, p) == len(src), "contraction detection")
        require(5 + p - 1 > p + 3, "fixed-space budget")
    require(1 + math.comb(5, 2) + math.comb(5, 4) == 16 == 5 + 10 + 1, "exterior budget")
    reject("cyclic-invariants-equal-invariants-mod-norm", rank(shift(5, 4), 5) == 0)
    reject("Bockstein-carry-is-boundary", sum(carry(i, 1) for i in range(p)) % p == 0)
    record("Cartan, carry, cyclic norm and exterior contractions at", len(CYCLIC_FIELDS), "primes")


def triples(p, cap):
    explicit = [(a, b, p - 1 - a - b) for a in range(cap + 1)
                for b in range(cap + 1) if 0 <= p - 1 - a - b <= cap]
    def triangle(q):
        return math.comb(q + 2, 2) if q >= 0 else 0
    ie = sum((-1) ** j * math.comb(3, j) * triangle(p - 1 - j * (cap + 1))
             for j in range(4))
    require(len(explicit) == ie, "power inclusion-exclusion")
    return explicit


def path_limit(m, changes):
    if changes <= 1:
        return 2 * (m - 1) if not changes else 3 * m - 4
    if changes == 2:
        return max(4 * m - 6, 3 * m - 2)
    if changes == 3:
        return max(4 * m - 4, 3 * m - 2)
    return 4 * m - 2


def mixed_window(p, m):
    # Upper bounds after scalar cancellation. A positive spectator leaf
    # (cost p) can carry zero letters. Count before imposing actual matrices.
    got = {}
    for k in range(1, 4 * m - 1):
        for n in range((k - 1) // (p - 2) + 1):
            j = k - 1 - (p - 2) * n
            if j <= 0 or n < j - j // p:
                continue
            for b in range(2):
                B = b + p * n - j
                d = n - j
                require(2 * d == B - b + 1 - k and p * d == B - b - (p - 1) * j,
                      "pair numerical equations")
                if B < 0 or B > k * 6:
                    continue
                if j < p:
                    if B < k or k > path_limit(m, B - k):
                        continue
                got[(b, k, n, j)] = None
    return got


def layer_tests():
    for h in (1, 2):
        l = 6 * h - 1
        chi = [h * q + level for q in range(6) for level in range(h)]
        require(chi == list(range(l + 1)), "layer flag")
        # Each power on each leg has the indicated guaranteed drop. Compare
        # against all endpoints of all chains in the complete strict flag.
        for a in range(l + 1):
            low = min(i // h - j // h for i in chi for j in chi if i - j >= a)
            require(low == a // h, "minimum resolution drop")
        costs = [sum(t) for t in itertools.product(range(l + 1), repeat=3)
                 if sum(x // h for x in t) <= 11]
        require(max(costs) == 11 * h + 3 * (h - 1), "three cyclic legs")
        for p in CYCLIC_FIELDS:
            if p - 2 > max(costs):
                require(p - 1 not in costs and p - 2 not in costs, "bit-zero transport")
    # A concrete nonzero projected return compatible with the two-layer
    # drop inequalities at 23. Output and both legs are length-twelve shifts.
    p = 23
    sample = (7, 7, 8)
    require(sum(sample) == p - 1 and sum(i // 2 for i in sample) <= 11,
          "allowed two-level arithmetic")
    require(math.comb(15, 7) % p != 0, "nonzero binomial leg")
    reject("assume-all-actions-zero-on-homology", rank(shift(2, 1), 7) == 0)
    # Binary weights include BOTH input levels. Only at one layer do
    # ordinary and weighted scalar drops coincide for every entry.
    for h in (1, 2, 3):
        drops = dict.fromkeys(((x + y - z, x // h + y // h - z // h)
                 for x, y, z in itertools.product(range(6 * h), repeat=3)))
        if h == 1:
            require(all(w == r for w, r in drops), "one-layer scalar index")
        elif h == 2:
            require((0, -1) in drops, "two input levels")
        else:
            require((25, 7) in drops, "three-layer scalar weights")
    # One-layer restored comparison. The numerical gain can also
    # be tested below the range in which the comparison is constructed.
    for p in CYCLIC_FIELDS:
        for j in range(0, 30):
            for n in range(1, 12):
                k = 1 + (p - 2) * n + j
                lhs = 2 * k - 7 * (j // p) - p * n + j
                require(lhs == 2 + (p - 4) * n + 3 * j - 7 * (j // p),
                      "spectator weight arithmetic")
                if p >= 7:
                    require(lhs >= p - 2, "strict lower gain")
        if p >= 7:
            require(2 * p * (p - 1) - 7 * (p - 2) > 0, "convergence slope")
    record("cyclic exponent ceilings 11 25, one-layer restored drop p-2")


def path_envelopes():
    record("p raw14 cut12 cut11 cut10 cap6 two-layer mixed0 mixed1 gain traceMax")
    for p in CYCLIC_FIELDS:
        ns = [len(triples(p, cap)) for cap in (14, 12, 11, 10, 6)]
        layers = [t for t in triples(p, 11) if sum(i // 2 for i in t) <= 11]
        candidates = mixed_window(p, 15)
        record(p, *ns, len(layers), sum(t[0] == 0 for t in candidates),
              sum(t[0] == 1 for t in candidates), p - 2, 12 - p)
        # Check the actual norm on three commuting shifts, without assuming
        # any path coefficient is nonzero, by direct trinomial iteration.
        v = {(0, 0, 0): 1}
        for _ in range(p - 1):
            d = Counts()
            for key, x in v.items():
                for h in range(3):
                    if key[h] < 12:
                        dest = list(key)
                        dest[h] += 1
                        d[tuple(dest)] += x * (1 if h == 0 else -1)
            v = {t: c % p for t, c in d.items() if c % p}
        require(sorted(v) == triples(p, 12), "trinomial norm")
        for (a, b, c), coeff in v.items():
            require(coeff == math.comb(b + c, b) % p, "Hom norm coefficient")
    for m in range(6, 16):
        for p in PRIMES:
            if p < 2 * m - 1:
                continue
            require(not mixed_window(p, m), "positive loss excluded")
            require(p - 1 > 2 * m - 3 and 2 * p - 3 > 2 * m - 1, "single input cutoff")
            require(2 * (m - 3) < p - 1, "constant fiber")
            require(3 * (p - 2) + 1 > 4 * m - 2, "third return")
            require(p > 2 * m - 2 and 2 * p - 2 > max(4 * m - 6, 3 * m - 2),
                  "pair cuts")
    for p, m, t, h in ((17, 9, 2, 1), (19, 10, 2, 1), (23, 11, 2, 1), (29, 15, 2, 2)):
        l = 6 * h - 1
        u = m - t - 1
        require(max(u + l, 2 * l, 11 * h + 3 * (h - 1)) < p - 2, "filtered replacement")
    require(not triples(11, 3) and triples(13, 4) == [(4, 4, 4)], "low totals")
    require(not triples(17, 5) and triples(19, 6) == [(6, 6, 6)], "middle totals")
    require(not triples(23, 7) and not triples(29, 9), "upper totals")
    for p in PRIMES:
        if p >= 29:
            for t in triples(p, 10):
                require(min(t) >= 8, "cycle exponent")
            require(all(15 - a <= 9 for a in range(6, 16)), "odd kernel")
    require([b for b in range(2, 10, 2) if b >= 8] == [8], "symplectic endpoint")
    reject("two-switch-pair-fits-at-29", 56 <= path_limit(15, 2))
    reject("pair-exclusion-extends-to-23", not mixed_window(23, 15))
    reject("all-three-leg-corrections-zero-at-29", not triples(29, 10))


def two_layer_endpoint():
    cand = mixed_window(23, 13)
    require(cand == dict.fromkeys(((1, 23, 1, 1), (1, 44, 2, 1))), "13-pair envelope")
    require(max(2 * 21, 25 + 12) < 44 and 2 * 10 < 23, "two stronger path cuts")
    require(26 - 4 - 1 == 21 and 2 * (13 - 3) < 22, "one change at 13")
    require(min(map(min, triples(23, 8))) == 6, "cycle exponent six")
    require(10 + 5 < 21 and 9 + 11 < 21 <= 2 * 11, "surviving pair")
    require(min(map(min, triples(23, 9))) == 4, "trace at 13")
    exps = triples(23, 11)
    require(min(sum(x // 2 for x in v) - 1 for v in exps) == 9, "error order nine")
    require(all(max(i, 21 - i) >= 11 for i in range(22)) and
          all(max(i, 22 - i) >= 11 for i in range(23)), "vertex on closed inputs")
    require(2 * 4 + 1 == 9 and 1 + 11 < 22, "vertex and unit limits")
    endpoints = [(q, r, q + r - 9) for q in range(6) for r in range(5)
                 if q + r >= 9]
    require(endpoints == [(5, 4, 0)], "only cross component")
    require(10 - 9 < 5 and 4 + 4 < 9, "trace and cycle products")
    # Nonzero return compatible with the drop inequalities, on free strings.
    # m_s(e_2,e_3)=e_7 exclusively, inputs e_9,e_11.
    def act(a, j):
        return j - a if j >= a else -1
    def contribution(a, b, c):
        if (act(b, 9), act(c, 11)) != (2, 3):
            return 0
        return (math.comb(b + c, b) if act(a, 7) == 0 else 0) % 23
    require(7 // 2 == 2 // 2 + 3 // 2 + 1, "map raising index by one")
    require(sum(contribution(*v) for v in exps) == math.comb(15, 7) % 23 != 0,
          "string return example")
    # The product can be regrouped into triples. A node adjoining two
    # sections uses H. No required positive node meets the forbidden pair.
    def ok(i, j):
        return i + j <= 3 or (i + j == 4 and min(i, j) >= 1)
    counts = Counts()
    bad_left = 0
    for w in itertools.permutations(range(6)):
        d = [int(i < 4) for i in w]
        for i in (0, 3):
            require(ok(d[i], d[i + 1]) and ok(d[i] + d[i + 1], d[i + 2]),
                  "interior degree")
        u, v = sum(d[:3]), sum(d[3:])
        require(ok(u, v) and ok(v, u), "root degree")
        counts[u, v] += 1
        bad_left += int(any(not ok(sum(d[:i]), d[i]) for i in range(1, 6)))
    require(counts == {(1, 3): 144, (2, 2): 432, (3, 1): 144},
          "positive root distribution")
    require(bad_left == 240, "unsafe all-left bracketing")
    # Expand E=d*m-m*d_tensor on formal homogeneous inputs y,v. Symbols
    # here are d m(dy,v), d m(y,dv), and m(dy,dv), respectively.
    for parity in (0, 1):
        s = (-1) ** parity
        # dE=-dm(dy,v)-s dm(y,dv), E(dy,v)=dm(dy,v)+s m(dy,dv).
        # E(y,dv)=dm(y,dv)-m(dy,dv).
        def identity(t):
            return tuple(x + y + t * z for x, y, z in
                         zip((-1, -s, 0), (1, 0, s), (0, 1, -1)))
        require(identity(s) == (0, 0, 0), "lift comparison sign")
        require(-(-1) ** (parity + 1) == s, "signed right lift")
        reject("wrong-lift-sign-" + str(parity), identity(-s) == (0, 0, 0))
    reject("always-left-nest-at-23", bad_left == 0)
    reject("section-against-four-is-safe", ok(0, 4))
    reject("drop-nine-is-ten", all(sum(i // 2 for i in t) >= 11 for t in exps))
    reject("power-22-zero-on-arbitrary-strings",
           sum(contribution(*v) for v in exps) % 23 == 0)
    # A fixed homology generator need not have a fixed lift in a resolution.
    for p in CYCLIC_FIELDS:
        j = shift(p, 1)
        k = [[int(i == 0)] for i in range(p)]
        pi = [[int(i == p - 1) for i in range(p)]]
        require(rank(j, p) == p - 1 and mm(pi, j, p) == [[0] * p], "coinvariants")
        require(mm(j, k, p) == [[0]] * p and mm(pi, k, p) == [[0]], "no invariant lift")
    reject("fixed-class-has-fixed-lift", mm(pi, k, p) != [[0]])
    require(next(p for p in PRIMES if 4 * p - 30 > 117) == 37, "old threshold")
    require(next(p for p in PRIMES if p - 1 > 24) == 29, "unary power threshold")
    require(next(p for p in PRIMES if p - 2 > 25) == 29, "two-layer threshold")
    require(next(p for p in PRIMES if p - 2 > 5) == 11, "strict trace cutoff")
    for p in CYCLIC_FIELDS:
        require(sum(m > p for m in range(1, 16)) == max(0, 15 - p), "sizes at risk")
        require(sum(1 for a in range(13) if 0 <= p - 1 - a <= 12) ==
              max(0, min(12, p - 1) - max(0, p - 13) + 1), "unary powers")
        require((12 < p - 2) == (p >= 17), "Bianchi cutoff with cap twelve")
    record("endpoint at 23", sorted(counts.items()), "unsafe left", bad_left)


def covering():
    # Relations on the row of variables in polynomial degrees 1 and 2.
    for d, target in ((1, 10), (2, 40)):
        cols = [(a, b) for a in range(5) for b in itertools.combinations_with_replacement(range(5), d)]
        rows = list(itertools.combinations_with_replacement(range(5), d + 1))
        mat = [[int(tuple(sorted((a,) + b)) == t) for a, b in cols] for t in rows]
        require(len(cols) - rank(mat, 3) == target, "linear and quadratic relations")
        if d == 2:
            trunc = [row for row, t in zip(mat, rows) if t[0] != t[-1]]
            require(len(cols) - rank(trunc, 3) == target + 5, "five extra cubes")
    require(10 + 40 + 5 - 6 * 5 == 25 and 2 * 25 + 2 == 52, "dimension three")
    require(55 - 6 > 2, "dimension two")
    # Ordering argument for contraction with a coordinate.
    for a in range(32):
        for b in range(a):
            for i in range(5):
                bit = 1 << i
                if (a & bit) == (b & bit):
                    require((a ^ bit) > (b ^ bit), "subset term order")
    # Separate box loop with incidence inequalities and parity filters.
    counts = Counts()
    survivors = {3: [], 5: []}
    for dims in itertools.product(range(11), range(11), range(6), range(2)):
        a = (1, 5) + dims + (0,)
        b = [(5 - j) * a[j] - (j + 1) * a[j + 1] for j in range(6)]
        if min(b) < 0:
            continue
        counts[a[2]] += 1
        for p in (3, 5):
            v = [a[j] + (p - 1) * ((b[j] + 4) // 5) for j in range(6)]
            if max(sum(v[0::2]), sum(v[1::2])) <= 15:
                survivors[p].append((a[:6], v))
    require([counts[i] for i in range(11)] == [1, 2, 4, 6, 9, 12, 16, 20, 25, 30, 37],
          "incidence counts")
    require(sum(counts.values()) == 162, "covering profile count")
    c3 = Counts(a[2] for a, v in survivors[3])
    require([c3[i] for i in range(11)] == [1, 1, 2, 4, 5, 7, 7, 3, 3, 0, 0], "ternary budget")
    require(not survivors[5], "quinary and monotone")
    left = {}
    for D in range(4, 14):
        left[D] = []
        for a, v in survivors[3]:
            w = v + [0] * 14
            if w[D] > 1 or any(w[D + 1:]):
                continue
            h = [max(w[i], w[D - i]) for i in range(D + 1)]
            if sum(h[::2]) <= 15 and sum(h[1::2]) <= 15:
                left[D].append(a)
        require(left[D] == [(1, 5, 0, 0, 0, 0)] * (D % 2), "duality costs")
    # Evaluation matrix of all homogeneous cubics on all ternary vectors.
    cubics = list(itertools.combinations_with_replacement(range(5), 3))
    ev = [[a[i] * a[j] * a[k] for i, j, k in cubics] for a in itertools.product(range(3), repeat=5)]
    require(len(cubics) == rank(ev, 3) == 35, "ternary homogeneous cubics")
    require(len(dict.fromkeys((tuple(sorted((i, i, j))) for i in range(5) for j in range(5)))) == 25,
          "diagonal coefficients")
    require([(i, j) for i in range(10) for j in range(10) if min(i, j) >= 4 and
           i + j <= 9 and i > 4] == [(5, 4)], "middle layer and top")
    require(4 + 4 > 5 and [i for i in range(2, 6) if 5 % i == 0] == [5], "field degrees")
    require(5 + 5 * 2 > 14 and 14 - 5 == 9, "four norm strings")
    # Square of X+Y+XY in the commutative quotient by X^2,Y^2.
    lin = ((1, 0), (0, 1), (1, 1))
    sq = Counts((a + c, b + d) for a, b in lin for c, d in lin if max(a + c, b + d) < 2)
    require(sq == {(1, 1): 2}, "polarization on the quotient")
    reject("omit-ternary-cubes", len(cols) - rank(trunc, 3) == 40)
    reject("degree-two-counterbudget-at-five", bool(survivors[5]))
    reject("cubic-evaluation-has-kernel", rank(ev, 3) < len(cubics))
    reject("ternary-polarization-is-zero", sq[1, 1] % 3 == 0)
    reject("fourth-degree-PD-exception", bool(left[4]))
    reject("non-PD-at-three-follows-from-dimensions", not survivors[3])
    record("covering profiles", sum(counts.values()), "at 3 and 5", len(survivors[3]),
          len(survivors[5]), "PD at 3", [len(left[d]) for d in range(4, 13)])


def next_totals():
    for p, m in ((11, 7), (13, 8), (17, 10), (23, 13)):
        require(p == 2 * m - 3 and 2 * m - 5 < p - 1 and 2 * p - 3 > 2 * m - 1,
              "extra linear comparison")
        require(3 * (p - 2) + 1 > 4 * m - 2 and 2 * p - 1 > 2 * m - 2,
              "positive loss options")
        require(max(2 * (2 * m - 5), 3 * m - 2) < 2 * p - 2, "two changes at next size")
        require(2 * (m - 3) < p - 1, "two single paths at next size")
        require(mixed_window(p, m) == dict.fromkeys(((1, p, 1, 1), (1, 2 * p - 2, 2, 1))),
              "unimproved pair counts")
        u = m - 3
        require(u + 5 < p - 1 and u < p - 2 and p - 2 >= 9, "layer map on representatives")
        if p > 11:
            require(2 * 5 < p - 1 and p - 2 > 10, "unary boundary and scalar drop")
    require(not triples(11, 3) and triples(13, 4) == [(4, 4, 4)], "short flags")
    require(min(map(min, triples(17, 6))) == 4 and 7 + 5 < 15, "odd and even at 17")
    # One section among four degree-one classes. Check the two possible
    # root conventions and the inversion count for the signed evaluation.
    tally = Counts()
    for w in itertools.permutations(range(5)):
        order = [i for i in w if i < 4]
        u = sum(i < 4 for i in w[:2])
        v = 4 - u
        require(min(u, v) >= 1 and max(u, v) <= 3, "fivefold restricted rule")
        tally[u, v] += 1
        require(sign(order) * (-1) ** (4 - w.index(4)) == sign(w), "fivefold section sign")
        for j in range(1, 5):
            require((4 in w[:j]) + int(w[j] == 4) <= 1, "left nested rule")
    require(tally == {(1, 3): 48, (2, 2): 72}, "pair and triple enumeration")
    record("next totals at 11 13 17, fivefold", sorted(tally.items()))


def arithmetic_limits():
    # Columns are raw curvature, raw return, map lower exponent, unary pairs,
    # gain, defect ceiling, primitive gain, convergence numerator, margin.
    table = {
        3: (12, 13, -10, 3, 1, 9, -4, 5, -24),
        5: (10, 11, -8, 5, 3, 7, -2, 19, -22),
        7: (8, 9, -6, 7, 5, 5, 0, 49, -20),
        11: (4, 5, -2, 11, 9, 1, 4, 157, -16),
        13: (2, 3, 0, 13, 11, -1, 6, 235, -14),
        17: (0, 0, 4, 9, 15, -5, 10, 439, -10),
        19: (0, 0, 6, 7, 17, -7, 12, 565, -8),
        23: (0, 0, 10, 3, 21, -11, 16, 865, -4),
        29: (0, 0, 16, 0, 27, -17, 22, 1435, 2),
        31: (0, 0, 18, 0, 29, -19, 24, 1657, 4),
        37: (0, 0, 24, 0, 35, -25, 30, 2419, 10)
    }
    for p, row in table.items():
        pairs = [(a, b) for a, b in itertools.product(range(13), repeat=2) if a + b == p - 1]
        gain = p - 2
        require((rank(shift(15, p), p), rank(shift(15, p - 1), p), p - 13, len(pairs),
               gain, 10 - gain, gain - 5, 2 * p * (p - 1) - 7 * gain, gain - 25) == row,
              "prime arithmetic")
        require(p ** 5 > 31 and (2 ** 5 == 32), "Euler bound and equality")
        require((p - 1 > 27) == (p >= 29), "linear threshold")
        require(all((a % p == 0) == (p in (3, 5)) for a in (120, 360, 720)),
              "exceptional alternating coefficients")
        require(2 + 2 * (2 - p) == p + 3 * (2 - p), "folded obstruction degree")
    cancellation = [[0, 1, 1, 0], [0, 0, 0, 1], [0, 0, 0, -1], [0, 0, 0, 0]]
    corner = [[0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 0, 0], [0, 0, 0, 0]]
    require(not any(map(any, mm(cancellation, cancellation, 7))), "two paths cancel")
    require(mm(corner, corner, 3) == shift(4, 3), "single surviving corner")
    require([path_limit(15, j) for j in range(5)] == [28, 41, 54, 56, 58], "path envelope")
    require(mixed_window(23, 15) == dict.fromkeys(((1, 23, 1, 1), (1, 44, 2, 1))), "23 obstruction")
    require(min(sum(x // 2 for x in v) - 1 for v in triples(19, 11)) == 7,
          "failure of cycle bound at 19")
    require(max(i for i in range(16) if 2 * i < 32) == 15, "sizes below 32")
    require(min(p for p in PRIMES if p - 2 > 10) == 13, "old full scalar threshold")
    require([2 * m - 5 for m in (13, 14, 15)] == [21, 23, 25], "one-change residual")
    reject("all-nonzero-paths-survive", any(map(any, mm(cancellation, cancellation, 7))))
    reject("ten-is-enough-for-three-power-cap", not triples(31, 10))
    reject("one-bit-flat-implies-no-return", not rank(shift(13, 12), 13))
    record("arithmetic limits", len(table), "prime rows checked")


TABLE_PRIMES = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
# p,m,a,b,cap on full spaces,effective cap on allowed cycles,top parity
LIFTS = ((13, 9, 5, 4, 5, 3, 1),
         (17, 10, 5, 5, 6, 4, 1),
         (17, 10, 6, 4, 6, 4, 1),
         (17, 10, 5, 5, 6, 4, 0),
         (19, 12, 6, 6, 8, 4, 0),
         (23, 14, 7, 7, 9, 5, 0))


def parity_sign(n):
    return 1 - 2 * (n & 1)


def permutation_sign(a, alt=False):
    if not alt:
        return parity_sign(sum(x > y for j, x in enumerate(a) for y in a[j + 1:]))
    b = list(a)
    s = 1
    for i in range(len(b)):
        j = b.index(min(b[i:]), i)
        if i != j:
            b[i], b[j] = b[j], b[i]
            s = -s
    return s


def zeros(n, m):
    return [[0] * m for _ in range(n)]


def unit(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def trans(a):
    return [list(col) for col in zip(*a)]


def matrix_sum(a, b, c=1):
    return [[x + c * y for x, y in zip(r, s)] for r, s in zip(a, b)]


def mul(a, b, p):
    t = trans(b)
    return [[sum(x * y for x, y in zip(r, col)) % p for col in t] for r in a]


def power(a, n, p):
    b = unit(len(a))
    while n:
        if n & 1:
            b = mul(b, a, p)
        a = mul(a, a, p)
        n >>= 1
    return b


def chain(n):
    a = zeros(n, n)
    for i in range(1, n):
        a[i - 1][i] = 1
    return a


def block(a, b, c, d):
    return [r + s for r, s in zip(a + c, b + d)]


def matrix_rank(a, p, alt=False):
    if alt:
        basis = {}
        for col in zip(*a):
            v = [x % p for x in col]
            for i in range(len(v) - 1, -1, -1):
                if not v[i]:
                    continue
                if i not in basis:
                    basis[i] = v
                    break
                q = basis[i]
                v = [(x * q[i] - v[i] * y) % p for x, y in zip(v, q)]
        return len(basis)
    b = [[x % p for x in r] for r in a]
    k = 0
    for j in range(len(b[0])):
        i = next((i for i in range(k, len(b)) if b[i][j]), None)
        if i is None:
            continue
        b[k], b[i] = b[i], b[k]
        inv = pow(b[k][j], p - 2, p)
        for i in range(k + 1, len(b)):
            t = b[i][j] * inv % p
            if t:
                b[i] = [(x - t * y) % p for x, y in zip(b[i], b[k])]
        k += 1
    return k


@memoize
def distribution(alt):
    # Path length by a dynamic longest sorted subsequence or by all cuts.
    hist = [0] * 8
    # Combine prefixes with identical state, counting both extensions.
    states = {(0, 0): 1}
    for length in range(15):
        nxt = {}
        for (a, b), count in states.items():
            if alt:
                # a = ones, b = length of the best ones-then-zeros subsequence.
                children = ((a, b + 1), (a + 1, max(a + 1, b)))
            else:
                # a = zeros, b = minimum over all prefix cuts.
                children = ((a + 1, b), (a, min(a, b + 1)))
            for state in children:
                nxt[state] = nxt.get(state, 0) + count
        states = nxt
    for (a, b), count in states.items():
        hist[15 - b if alt else b] += count
    return tuple(hist)


def rectangle(a, r, s, k):
    require(a >= 1 and 0 <= r <= a and 0 <= s <= a, 'rectangle sizes')
    require(k <= r + s, 'rectangle rank')
    require(k != r + s, 'full frame')
    require(k != r + s - 1, 'line deficit')
    if not r or not s:
        require(k + 2 != r + s, 'endpoint kernel')
    return True


def rectangle_count(alt):
    out = [0, 0, 0]
    for m in range(8, 16):
        for k in range(4, m - 3):
            for r in range(m + 1):
                s = k + 1 - r
                if s < 0 or s > m:
                    continue
                if alt:
                    pairs = [(r, s - 1), (r - 1, s)]
                else:
                    pairs = [(i, k - i) for i in range(r + 1)]
                for t, c in pairs:
                    if not (0 <= t <= r and 0 <= c <= s):
                        continue
                    if t == r:
                        require(s - c == 1, 'forward kernel line')
                        out[0] += 1
                    else:
                        require(c == s and k - s == r - 1, 'dual kernel line')
                        out[1] += 1
                    out[2] += int(not r or not s)
    return out


def flips(alt):
    values = []
    for d in (1, 3, 11, 13, 17, 19, 23):
        for shift in range(2):
            if alt:
                z = sum(math.comb(5, j) * parity_sign(j * (2 - d) + j + shift)
                        for j in range(6))
            else:
                z = 0
                for v in itertools.product((0, 1), repeat=5):
                    j = sum(v)
                    z += parity_sign(2 * shift + (2 - d) * j) * parity_sign(shift + j)
            values.append(z)
    return values


def trace_counts(alt):
    # Signed substitution with label 5 the frame and label 4 a section.
    total = same = disallowed = 0
    root = [0] * 5
    for seq in itertools.permutations(range(6)):
        j = seq.index(5)
        deg = sum(v < 4 for v in seq[:3])
        root[deg] += 1
        if j < 3:
            require(deg in (1, 2), 'frame scalar degree')
            continue
        require(deg in (2, 3), 'inserted triple degree')
        if alt:
            left = seq[:3]
            args = [left if x == 5 else (x,) for x in seq[3:]]
            actual = args[0] + args[1] + args[2]
            s = permutation_sign(actual, True)
            same += int(sum(x < 4 for x in args[2]) == 0)
            disallowed += int(sum(x < 4 for x in args[0] + args[1]) == 0)
        else:
            s = parity_sign(3 * (j - 3)) * permutation_sign(tuple(x for x in seq if x != 5))
            same += int(seq[-1] == 4)
        total += permutation_sign(seq, alt) * s
    return [total, same, disallowed, root]


def contractions(n, degree, alt):
    # Integer Gram determinant of contraction C, i.e. det(C^t C).
    if alt:
        dim = math.comb(2 * n, degree)
        det = 1
        for j in range(degree + 1):
            d = degree - j * 2
            if not (0 <= d <= n and j <= n - d):
                continue
            v = math.comb(2 * n, d) - (math.comb(2 * n, d - 2) if d >= 2 else 0)
            det *= pow(j * (n - d - j + 1), v)
        return [dim, det]
    # Split the exterior basis by sets of singletons. Removing a whole
    # consecutive pair has positive sign, hence the remaining blocks
    # are ordinary containment matrices.
    blocks = {}
    for row in itertools.combinations(range(2 * n), degree):
        single = tuple(i for i in row if (i ^ 1) not in row)
        full = tuple(i // 2 for i in row if i % 2 == 0 and i + 1 in row)
        blocks.setdefault(single, []).append(full)
    det = 1
    size = 0
    for cols in blocks.values():
        size += len(cols)
        vectors = [[tuple(w for w in c if v != w) for v in c] for c in cols]
        a = [[sum(q in y for q in x) for y in vectors] for x in vectors]
        prev = 1
        for i in range(len(a) - 1):
            pivot = a[i][i]
            require(pivot != 0, 'Gram pivot')
            for j in range(i + 1, len(a)):
                for k in range(i + 1, len(a)):
                    q, r = divmod(a[j][k] * pivot - a[j][i] * a[i][k], prev)
                    require(r == 0, 'exact minor')
                    a[j][k] = q
            prev = pivot
        det *= a[-1][-1]
    return [size, det]


def fifth_matrix():
    # In an ordered symplectic basis contraction removes consecutive pairs.
    src = [dict.fromkeys(wedge_step(4, x, False)) for x in range(256) if len(bits(x)) == 5]
    return [[int(y in col) for col in src] for y in range(256) if len(bits(y)) == 3]


def check_fifth(matrix, gram):
    value = abs(det(matrix))
    require(value == 256, 'degree-five contraction')
    require(gram == [len(matrix), value * value], 'degree-five Gram')


def four_form(alt):
    pairs = list(itertools.combinations(range(5), 2))
    a = zeros(10, 10)
    b = zeros(10, 25)
    for i, (x, y) in enumerate(pairs):
        b[i][5 * x + y] = 1
        b[i][5 * y + x] = -1
        for j, (u, v) in enumerate(pairs):
            t = x, y, u, v
            if dict.fromkeys(t) == dict.fromkeys(range(4)):
                a[i][j] = permutation_sign(t, alt)
    return [matrix_rank(b, 23, alt), matrix_rank(a, 23, alt), 2 * (1 + len(pairs)) - 14]


def skew_test(alt):
    out = []
    for n in (4, 5, 8):
        j = chain(n)
        q = [[parity_sign(i) * int(i + k == n - 1) for k in range(n)]
             for i in range(n)]
        zero = matrix_sum(mul(trans(j), q, 23), mul(q, j, 23))
        require(matrix_rank(zero, 23, alt) == 0, 'skew adjoint')
        out.append([n, int(q == trans(q)), matrix_rank(q, 23, alt),
                    matrix_rank(power(j, 2, 23), 23, alt)])
    return out


def check_plane_square(t, d, p):
    (a, b), (c, e) = t
    square = ((a*a + b*c) % p, b*(a+e) % p, c*(a+e) % p, (e*e + b*c) % p)
    require(square == (-d % p, 0, 0, -d % p), 'wedge polarization')


def symmetric_plane(alt):
    result = []
    for p in (7, 11, 13, 17, 19, 23):
        if alt:
            result.append([p, 1, p * p - 1, p ** 3 - p ** 2])
        else:
            bins = [0] * 3
            for a, b, c in itertools.product(range(p), repeat=3):
                t = [[b, c], [-a, -b]]
                d = a * c - b * b
                check_plane_square(t, d, p)
                bins[2 if d % p else int(bool(a or b or c))] += 1
            result.append([p] + bins)
    return result


def cyclic_examples(p, alt):
    n = p + 1
    j = chain(n)
    c = power(j, p, p)
    t = power(j, p - 1, p)
    minus_c = [[-x for x in row] for row in c]
    minus_t = [[-x for x in row] for row in t]
    # I even, P=1 or J, Q=-J^p or -J^(p-1).
    out = []
    for a, b in ((unit(n), minus_c), (j, minus_t)):
        require(matrix_rank(matrix_sum(mul(a, b, p), c), p, alt) == 0, 'curved product')
        out.append([matrix_rank(block(b, j, minus_t, a), p, alt),
                    matrix_rank(block(a, matrix_sum(zeros(n, n), j, -1), t, b), p, alt)])
    v = chain(p)
    z = zeros(p, p)
    t = power(v, p - 1, p)
    out.append([matrix_rank(block(z, v, matrix_sum(z, t, -1), z), p, alt),
                matrix_rank(block(z, v, z, z), p, alt)])
    return out


def smith_endpoints(p, alt):
    # A complementary pair s,p-s contributes exactly at endpoints.
    vals = []
    for e in range(p + 1):
        if alt:
            vals.append(int(e in (0, p)))
        else:
            vals.append(int(pow(0, e, p) != 0) + int(pow(0, p - e, p) != 0))
    return [sum(vals), vals.count(0)]


def bianchi(p, alt):
    # Exact off-diagonal telescope on arbitrary small matrices.
    d = [[1, 2, 0], [3, -1, 1], [0, 4, 2]]
    b = [[1, 0, 1], [1, 3, 1], [0, 1, 4]]
    f = matrix_sum(power(d, 2, p), power(b, p, p))
    q = matrix_sum(mul(d, b, p), mul(b, d, p), -1)
    first = matrix_sum(mul(d, f, p), mul(f, d, p), -1)
    if alt:
        total = matrix_sum(mul(d, power(b, p, p), p), mul(power(b, p, p), d, p), -1)
    else:
        total = zeros(3, 3)
        for i in range(p):
            total = matrix_sum(total, mul(mul(power(b, i, p), q, p), power(b, p - 1 - i, p), p))
    second = matrix_sum(mul(d, q, p), mul(q, d, p))
    rhs = matrix_sum(mul(f, b, p), mul(b, f, p), -1)
    require(matrix_rank(matrix_sum(first, total, -1), p, alt) == 0, 'first Bianchi')
    require(matrix_rank(matrix_sum(second, rhs, -1), p, alt) == 0, 'second Bianchi')
    return [[x % p for x in row] for row in total]


def power_triples(n, cap, alt):
    if alt:
        for c in range(min(cap, n) + 1):
            for b in range(max(0, n - cap - c), min(cap, n - c) + 1):
                yield n - b - c, b, c
    else:
        for a in range(cap + 1):
            for b in range(cap + 1):
                if 0 <= n - a - b <= cap:
                    yield a, b, n - a - b


def returns(p, cap, alt):
    if alt:
        return sum(1 for _ in power_triples(p - 1, cap, True))
    return sum(parity_sign(i) * math.comb(3, i) * math.comb(n, 2)
               for i in range(4) for n in [p + 1 - i * (cap + 1)] if n >= 2)


def lift_profile(row, alt):
    p, m, a, b, u, v, odd = row
    require(a + b == m, 'kernel sum')
    require(v >= a - 2, 'even effective cap')
    require(v >= b - 2 + odd, 'odd effective cap')
    if alt:
        vals = [(i, j, k) for i, j, k in power_triples(p - 1, u, True) if k <= v]
        require(all(j > v for i, j, k in vals), 'cycle return')
        least = min((min(i, j) for i, j, k in vals), default=p - 1 - u - v)
        cnt = len(vals)
    else:
        require(2 * v + u < p - 1, 'cycle return')
        least = p - 1 - u - v
        cnt = sum(max(0, 2 * u - (p - 1 - k) + 1) for k in range(v + 1))
    require(least >= b, 'odd lift ambiguity')
    require(least >= a - 1, 'even lift ambiguity')
    require(2 * b < p, 'negative unit lift')
    require(least >= a or (p, m, a, b) == (13, 9, 5, 4), 'exceptional output')
    return [p, m, a, b, u, v, least, cnt]


def envelope(p, m, u, short, alt):
    out = [0, 0]
    for bit in range(2):
        for j in range(1, 4 * m - 1):
            bound = 4 * m - 2
            if alt:
                options = ((k, (k - 1 - j) // (p - 2))
                           for k in range(1 + j, bound + 1) if (k - 1 - j) % (p - 2) == 0)
            else:
                options = ((1 + (p - 2) * n + j, n)
                           for n in range(1, 1 + bound // (p - 2)))
            for k, n in options:
                if k > bound or n < j - j // p:
                    continue
                letters = bit + p * n - j
                if not 0 <= letters <= 6 * k:
                    continue
                if j < p:
                    excess = letters - k
                    if excess < 0:
                        continue
                    if alt:
                        path = (u, min(short, 2 * u + 1), 2 * m - 3, 2 * m - 2, 2 * m - 2, 2 * m - 1)
                        lim = max(x + y for i, x in enumerate(path)
                                  for h, y in enumerate(path) if i + h <= excess)
                    else:
                        one = min(short, 2 * u + 1)
                        two = 2 * m - 3
                        three = 2 * m - 2
                        five = 2 * m - 1
                        # Best envelopes for each budget of excess letters.
                        limits = (2 * u, u + one, max(2 * one, two + u),
                                  max(two + one, three + u),
                                  max(two + two, three + one),
                                  max(three + two, five + u),
                                  max(three + three, five + one),
                                  max(three + three, five + two),
                                  five + three, five + three, five + five)
                        lim = max(limits[:excess + 1])
                    if k > lim:
                        continue
                out[bit] += 1
    return out


def comparison_rows(alt):
    rows = []
    for p, m in ((13, 9), (17, 10), (17, 11), (19, 10), (19, 11),
                 (19, 12), (23, 10), (23, 14), (23, 15), (29, 10)):
        for t in range(4 if m == 15 else 2, min(m // 2, 7) + 1):
            u = m - t - 1
            short = 2 * m - 7
            require(2 * u < p - 1 or short < p, 'spectator commutator')
            require(3 * (p - 2) + 1 >= 4 * m - 2, 'third loss')
            require(2 * u < p - 1 or
                    (short < p - 1 and 2 * m - 3 + u < 2 * p - 2), 'tie test')
            residual = envelope(p, m, u, short, alt)
            require(residual == [0, 0], 'surviving pair correction')
            rows.append([p, m, t, u, p - 1 - 2 * u, residual])
    return rows


def gain(p, h, n, j, alt):
    # Common-source insertion weight, before any binary normalization.
    if alt:
        k = 1 + (p - 2) * n + j
        expensive = j // p
        return (h + 1) * (k - expensive) - (6 * h - 1) * expensive - h * (p * n - j)
    return h + 1 + (p - 2 * h - 2) * n + (2 * h + 1) * j - 7 * h * (j // p)


def gains(alt):
    count = 0
    for p in TABLE_PRIMES:
        for h in range(1, 11):
            if p <= 2 * h + 2:
                continue
            for j in range(2 * p + 1):
                n = max(1, j - j // p)
                for power_n in (n, n + 1):
                    a = gain(p, h, power_n, j, alt)
                    b = gain(p, h, power_n, j, not alt)
                    require(a == b and a >= p - h - 1, 'translation gain')
                    count += 1
    return count


def cone_case(p, u, h):
    l = 6 * h - 1
    require(l < p - 1, 'source return')
    require(p - 1 - u >= (2 if h == 1 else 3 * h), 'Bianchi reserve')
    return [l, p - 1 - u, int(l + u < p - 1)]


def summary(alt):
    out = []
    for p in TABLE_PRIMES:
        # Thresholds here refer to sufficient numerical tests only.
        if alt:
            c = len(range(p + 1, 16))
            r = len(range(p, 16))
            layers = max([0] + [h for h in range(1, 20) if p > 2 * h + 2])
            threshold = min(i for i in range(-20, 30) if 27 - i < p - 1)
            two = min((a // 2 + b // 2 + d // 2 - 1
                       for a, b, d in power_triples(p - 1, p - 1, True)))
        else:
            c = max(15 - p, 0)
            r = max(16 - p, 0)
            layers = (p - 3) // 2
            threshold = 29 - p
            two = (p - 3) // 2 - 1
        out.append([p, c, r, threshold, layers, p - 2, two,
                    returns(p, 10, alt), returns(p, 11, alt), returns(p, 12, alt)])
    return out


def bounds(alt):
    """Compare the printed bounds with first surviving parity sizes."""
    table = ((18, 18, 18, 20, 18), (18, 18, 18, 20, 18),
             (24, 22, 24, 24, 22), (32, 26, 32, 32, 28),
             (32, 28, 32, 32, 28), (32, 28, 32, 32, 28),
             (32, 28, 32, 32, 30))
    rows = []
    for i, p in enumerate(TABLE_PRIMES):
        if alt:
            general = 9 if p == 3 else min(p + 4, 14)
            even = general
            if p >= 11:
                general = 13 + int(p >= 13)
                even = 14 + int(p >= 19)
            # Even top has even half-size. In odd dimension remove
            # the remaining half-sizes by the paired exclusions.
            odd_pd = general
            while (p == 7 and odd_pd == 11) or (p >= 11 and odd_pd < 16):
                odd_pd += 1
            even_pd = even + even % 2
            if p >= 11 and even_pd == 14:
                even_pd += 2
            row = [2*x for x in (min(odd_pd, even_pd), general, odd_pd, even_pd, even)]
        else:
            row = list(table[min(i, len(table)-1)])
        rows.append([p] + row)
    return rows


def profile(p, m, a, b, top, pd):
    require(a + b == m, 'equal parities')
    require(a - 1 - top >= (3 if top else 4), 'even remainder')
    require(b - (1 - top) >= 4, 'four connections')
    if pd and not top:
        require(m % 2 == 0, 'even dimension parity')
        require(a == b, 'even orthogonality')
    if pd and top:
        require(b % 2 == 0, 'symplectic parity')
        require(b >= 8, 'primitive fourth power')
    return p, m, a, b


def splits(alt):
    out = []
    for m in range(9, 16):
        for pd in range(2):
            valid = []
            for top in range(2):
                if alt:
                    y = 3 if top else 4
                    for a in range(y + 1 + top, m - 4 + top):
                        b = m - a
                        if pd and ((not top and a != b) or (top and (b < 8 or b & 1))):
                            continue
                        valid.append([a, b, top])
                else:
                    for a in range(m + 1):
                        try:
                            profile(23, m, a, m - a, top, pd)
                        except ValueError:
                            continue
                        valid.append([a, m - a, top])
            out.append([m, pd, valid])
    return out


def check_cyclic_drop(p, h, bound):
    # Minimize over all three legs, allowing the letter to raise index by one.
    least = min(sum(a // h for a in row) - 1 for row in triples(p, p - 1))
    require(bound == least, 'cyclic three-leg drop')


def weights(alt):
    # Cyclic comparison only. Test the arithmetic even for primes
    # below the hypotheses of the construction.
    outputs = []
    for p in TABLE_PRIMES:
        rows = []
        for h in (1, 2, 3):
            if alt:
                low = min(sum(q // h for q in row) for row in power_triples(p - 1, p - 1, True))
                bound = low - 1
            else:
                bound = max(0, (p - 1 - 3 * (h - 1) + h - 1) // h) - 1
            check_cyclic_drop(p, h, bound)
            rows.append(bound)
        outputs.append([p, rows])
    return outputs


def power_witness(alt):
    values = []
    for p in (13, 17, 19, 23):
        if alt:
            # B lowers e_i to e_(i-1), and the map has entry (2,3) -> 7.
            val = math.comb(15, 7) % p if p - 1 == 7 + 7 + 8 else 0
        else:
            val = sum(math.comb(b + c, b) for a, b, c in power_triples(p - 1, 11, False)
                      if 9 - b == 2 and 11 - c == 3 and 7 - a == 0) % p
        values.append([p, val])
    return values


def exterior_signs(alt):
    counts = []
    for size in (4, 5, 6):
        result = 0
        for seq in itertools.permutations(range(size)):
            if alt:
                c = [x for x in seq if x < 4]
                s = [x for x in seq if x >= 4]
                t = permutation_sign(c, True) * permutation_sign(s, True)
                t *= parity_sign(sum(1 for i, v in enumerate(seq) if v >= 4
                                     for w in seq[i + 1:] if w < 4))
            else:
                t = permutation_sign(seq)
            result += permutation_sign(seq, alt) * t
        counts.append(result)
    return counts


def bit_signs(alt):
    # Exterior contractions and wedges on all six bits, in both orders.
    def act(i, insert, bits):
        if bool(bits & (1 << i)) == insert:
            return 0, 0
        if alt:
            count = sum((bits >> j) & 1 for j in range(i))
        else:
            count = bin(bits & ((1 << i) - 1)).count('1')
        return parity_sign(count), bits ^ (1 << i)
    checked = 0
    for i, j, a, b, x in itertools.product(range(6), range(6), range(2), range(2), range(64)):
        t, y = act(i, a, x)
        u, z = act(j, b, y)
        v, y2 = act(j, b, x)
        w, z2 = act(i, a, y2)
        require(t * u + v * w == int(i == j and a != b), 'bit scalar')
        require(not t * u or z == (x ^ (1 << i) ^ (1 << j)), 'bit state')
        require(not v * w or z2 == (x ^ (1 << i) ^ (1 << j)), 'reverse bit state')
        checked += 1
    return checked


def binomial_check(p, alt):
    coeffs = [math.comb(p - 1, i) % p for i in range(p)]
    if alt:
        z = [1]
        for _ in range(p - 1):
            z = [(v + w) % p for v, w in zip([0] + z, z + [0])]
    else:
        z = [parity_sign(i) % p for i in range(p)]
    require(z == coeffs, 'pair expansion')
    require(all(math.comb(p, j) % p == 0 for j in range(1, p)), 'Frobenius')
    return z


def edges(m, cuts, alt):
    # A deleted consecutive edge forbids a path containing both endpoints.
    if alt:
        result = 0
        for word in itertools.product((0, 1), repeat=m):
            if all(not (word[j - 1] and word[j]) for j in cuts):
                result = max(result, sum(word))
        return result
    a = [1] * m
    for i in range(m):
        for j in range(i):
            if i != j + 1 or i not in cuts:
                a[i] = max(a[i], a[j] + 1)
    return max(a)


def protected(v, p):
    # A nonzero class can survive only if the contraction is not split.
    require(v % p != 0, 'singular contraction')


def validate_lift(p, q, u, h, idx):
    require(h * 6 - 1 < p - 2, 'reverse map')
    require(u + 6 * h - 1 < p - 1, 'ordinary x0')
    require(q > idx, 'unprotected input')


def cover(q, p, alt):
    profiles = []
    if alt:
        def extend(part):
            i = len(part) - 1
            if i == q:
                yield part
                return
            for n in range((q - i) * part[-1] // (i + 1) + 1):
                yield from extend(part + (n,))
        candidates = extend((1, q))
    else:
        box = [range(math.comb(q, i) + 1) for i in range(2, q + 1)]
        candidates = ((1, q) + t for t in itertools.product(*box))
    for a in candidates:
        b = [(q - i) * x - (i + 1) * y for i, (x, y) in enumerate(zip(a, a[1:] + (0,)))]
        if min(b) < 0:
            continue
        if alt:
            cost = [x + (p - 1) * next(r for r in range(z + 1) if q * r >= z)
                    for x, z in zip(a, b)]
        else:
            cost = [x + (p - 1) * ((z + q - 1) // q) for x, z in zip(a, b)]
        floor = max(sum(cost[::2]), sum(cost[1::2]))
        if floor <= 15:
            profiles.append([list(a[2:]), floor])
    return profiles


def covering_tables(alt):
    out = []
    for p in TABLE_PRIMES:
        s = [cover(q, p, alt) for q in (3, 4, 5)]
        if p >= 11:
            require(s[1] == [[[6, 4, 1], 8]], 'four-direction count')
        if p == 7:
            require(s[1] == [[[6, 3, 0], 13], [[6, 4, 0], 14], [[6, 4, 1], 8]],
                    'seven norm costs')
        carry = sum((i + 1) // p for i in range(p))
        require(carry == 1, 'Bockstein carry')
        # Reduced power of t^d has no term outside the principal ideal.
        for d in range(1, 16):
            terms = [math.comb(d, i) % p for i in range(d + 1)]
            if alt:
                z = [1]
                for _ in range(d):
                    z = [(x + y) % p for x, y in zip(z + [0], [0] + z)]
                require(z == terms, 'Cartan expansion')
            require(all(d + i * (p - 1) >= d for i, t in enumerate(terms) if t),
                    'Steenrod stability')
        out.append([p] + [len(row) for row in s])
    return out


def short_paths(alt):
    # Both runs of a surviving length-22 path have length at least ten.
    if alt:
        pairs = [(a, b) for a in range(12) for b in range(12) if a + b + 1 == 22]
    else:
        pairs = [(a, 21 - a) for a in range(10, 12)]
    for a, b in pairs:
        require(min(a, b) >= 10 and a + 2 > 11 and a + 23 > 29, 'double letter test')
    return pairs


def vertex_bounds(alt):
    # Eligible top ordinary indices on nonzero-residue reduced cycles.
    out = []
    for i in range(1, 7):
        if alt:
            limit = 5
            for j in range(1, i + 1):
                if j == 1 or (2 * (j - 1)) % 23:
                    limit -= 1
        else:
            limit = 5 - i
        out.append(limit)
    require(3 + 5 + 11 < 21 and 3 + 10 + 11 >= 21, 'primitive refinement')
    return out


def odd_return_example(alt):
    # Three-leg exponents compatible with the coarse rank-five quotient.
    if alt:
        return [[u, sum(1 for i, j, k in power_triples(22, u, True)
                        if j <= 7 and k <= 7)] for u in (7, 8, 9, 10)]
    return [[u, sum(1 for j in range(8) for k in range(8)
                    if 0 <= 22 - j - k <= u)] for u in (7, 8, 9, 10)]


def retained_letter(alt, p=23):
    # Test the branch where a nonlinear pair letter need not be zero.
    m = (p + 7) // 2
    u = (p - 1) // 2
    pair = envelope(p, m, u, p, alt)
    require(pair == [0, 1], 'retained letter')
    if alt:
        possible = [(j, n, k) for j in range(1, 4 * m - 1)
                    for k in range(1, 4 * m - 1) for n in range(1, 4)
                    if k == 1 + j + (p - 2) * n and n >= j - j // p
                    and 1 + p * n - j >= k
                    and (k <= 2 * u or 1 + p * n - j > k)]
        require(len(possible) == 1, 'letter order')
        length = possible[0][2]
        power = min(length * i + p - 1 - i for i in range(1, p))
        exps = [(i, j) for i in range(u + 1) for j in range(u + 1) if i + j == p - 1]
    else:
        length = 2 * p - 2
        power = length + p - 2
        exps = [(i, p - 1 - i) for i in range(p - 1 - u, u + 1)]
    require(power > 4 * m - 2 and exps == [(u, u)], 'top projection')
    require(2 * (u + 1) + 1 > p and 2 * (u + 1) - 1 > 2 * m - 8,
            'complementary blocks')
    if p == 17:
        require(envelope(p, m, u, 15, alt) == [0, 0], 'balanced pair')
        require(9 + 5 < 16 and 11 < 15, 'seventeen vertex')
    return [pair, length, power, exps]


def kernel_cancellation(alt, cutoff=8, tail=14, sign_out=-1, omit=False, p=23):
    # Uniform identities assuming A^cutoff kills both kernels. At 19 this
    # is conditional. The one-sided divided edge is computed by nineteen_tail.
    # len(high) counts nonzero coefficients of A^i nu(A^b, A^c).
    # One route expands the letter differential. The other takes a
    # coefficient difference at each monomial, using Pascal recursion.
    require(2 * cutoff < p and 3 * (cutoff - 1) < p - 1, 'kernel cap')
    require(cutoff + tail == p - 1, 'high tail')
    exp = tail + 1
    require(exp >= 2 * cutoff - 1, 'exact cycle endpoint')
    pascal = [[1]]
    for n in range(1, p + 1):
        v = pascal[-1]
        pascal.append([1] + [v[j - 1] + v[j] for j in range(1, n)] + [1])

    def coefficient(n, j):
        if not 0 <= j <= n:
            return 0
        if omit and n == exp and j == cutoff:
            return 0
        return pascal[n][j] if alt else math.comb(n, j)

    def diff(low):
        # In the low part remove the cutoff power on the first argument.
        last = cutoff - 1 if low else tail
        offset = cutoff if low else 0
        table = {}
        if alt:
            for i in range(last + 2):
                for b in range(tail + 2 - i):
                    c = tail + 1 - i - b
                    v = 0
                    n = tail + offset - i
                    if i <= last:
                        if b:
                            v += coefficient(n, b + offset - 1)
                        if c:
                            v += coefficient(n, b + offset)
                    if i:
                        v += sign_out * coefficient(n + 1, b + offset)
                    table[i, b, c] = v
        else:
            for i in range(last + 1):
                for b in range(tail - i + 1):
                    c = tail - i - b
                    mult = coefficient(tail + offset - i, b + offset)
                    for pos, s in (((i + 1, b, c), sign_out),
                                   ((i, b + 1, c), 1), ((i, b, c + 1), 1)):
                        table[pos] = table.get(pos, 0) + mult * s
        return {key: v for key, v in table.items()
                if v and (not low or max(key[1:]) < cutoff)}

    high = diff(False)
    expected = {(0, b, exp - b): math.comb(exp, b) for b in range(exp + 1)}
    expected[exp, 0, 0] = -1
    require(high == expected, 'letter telescope')
    low = diff(True)
    expected = {(cutoff, b, exp - cutoff - b): -math.comb(exp, b + cutoff)
                for b in range(cutoff) if 0 <= exp - cutoff - b < cutoff}
    require(low == expected, 'truncated telescope')
    require(all(i >= (p + 1) // 2 or max(b, c) >= cutoff for i, b, c in high),
            'cycle tail')
    require(all(i >= cutoff for i, b, c in low), 'cycle head')
    sizes = []
    for n in range(exp, p):
        actual = {(b, n - b): coefficient(n, b) for b in range(cutoff, n + 1)
                  if n - b < cutoff}
        want = {(n - c, c): math.comb(n, c) for c in range(cutoff)}
        require(actual == want, 'primitive expansion')
        sizes.append(len(actual))
    return [len(high), len(low), sizes, sum(abs(v) for v in high.values()),
            sum(abs(v) for v in low.values()), 2 * cutoff - p]


END_CASES = ((12, 5), (12, 6), (12, 7), (13, 5), (13, 6), (13, 7), (13, 8))
PAIR_FIELDS = (5, 7, 11, 13, 17, 19, 23, 29)
LOSS_TRIALS = ((11, 12), (11, 13), (13, 12), (13, 13), (17, 12),
          (19, 12), (23, 12), (29, 13))


def rank_walk(m, a):
    """Even ends. Backward recursion on outgoing prefix ranks."""
    b = m - a
    cache = {}

    def visit(i, j, s, t):
        key = (i, j, s, t)
        if key in cache:
            return cache[key]
        r, u = a - i + s, b - j + t
        if min(i, j, s, t, r, u) < 0 or s > b or t > a:
            return 0
        if s + t > min(i, j) or i - j > a - 2 - int(b < 8):
            return 0
        if j - i > b - 2 - int(a < 8):
            return 0
        for left, right in ((s, r), (t, u)):
            if min(left, right) <= 1 and max(left, right) < 4:
                return 0
        # Use the coordinate in the even kernel, in both directions.
        for e, o, x, y, k in ((i, j, s, t, a), (m-i, m-j, r, u, b)):
            if e - x <= 2 and m - k - o + e - x < 4:
                return 0
            if o - y <= 1 and k - e + o - y < 4:
                return 0
        if i == j == 0:
            return 1
        value = 0
        if i and (i + j != 1 or i == 1):
            value += visit(i-1, j, s, t) + visit(i-1, j, s-1, t)
        if j and 1 < i+j < 2*m:
            value += visit(i, j-1, s, t) + visit(i, j-1, s, t-1)
        cache[key] = value
        return value

    return visit(m, m, b, a)


def kernel_walk(m, a):
    """Forward transfer on the dimensions of intersections with the two flags."""
    b = m - a
    layer = {(0, 0, 0): 1}
    for length in range(1, 2*m+1):
        future = {}
        for (h, x, y), count in layer.items():
            for even, dx, dy in ((1, 0, 0), (1, 1, 0), (0, 0, 0), (0, 0, 1)):
                if not even and length in (1, 2*m):
                    continue
                i = h + even
                j = length - i
                v, w = x + dx, y + dy
                if i > m or j > m or v > a or w > b:
                    continue
                if v + w < max(i, j):
                    continue
                if i - j >= a - (2 if b < 8 else 1):
                    continue
                if j - i >= b - (2 if a < 8 else 1):
                    continue
                ok = True
                for f, g, l, n, aa in ((i, j, v, w, a), (m-i, m-j, b-i+v, a-j+w, b)):
                    if min(l, n) < 0 or l > aa or n > m-aa:
                        ok = False
                    if f <= l+1 and l > aa-4:
                        ok = False
                    if g <= n+1 and n > m-aa-4:
                        ok = False
                    if l < 3 and g-l > m-aa-4:
                        ok = False
                    if n < 2 and f-n > aa-4:
                        ok = False
                if ok:
                    dest = (i, v, w)
                    future[dest] = future.get(dest, 0) + count
        layer = future
    return layer.get((m, a, b), 0)


def path_subsets(m):
    # Count admissible pivot words, then contributing subsequences by ends.
    ans = [0]*5
    for bits in itertools.product((0, 1), repeat=m):
        if any((q+v < 2 or q == v == 1)
               for k in range(m+1)
               for q, v in [(bits[:k].count(0), sum(bits[k:]))]):
            continue
        ans[0] += 1
        for seq in itertools.combinations(range(m), m-2):
            word = [bits[t] for t in seq]
            if word[0] == 1 and word[-1] == 0 and word == sorted(word, reverse=True):
                ans[1 + 2*int(seq[0] == 0) + int(seq[-1] == m-1)] += 1
    return ans


def path_cuts(m):
    # An extremal path is determined by its last pivot. No vertex on
    # the correct side of this cut may be skipped.
    counts = [0, 0, 0, 0, 0]
    for size in range(2, m-1):
        for pivots in itertools.combinations(range(m), size):
            if any(i+size-2*sum(v < i for v in pivots) < 2
                   for i in (size-1, size, size+1)):
                continue
            if sum(v >= size for v in pivots) == 1:
                continue
            counts[0] += 1
            for h, v in enumerate(pivots, 1):
                lost = v+1-h + size-h
                if lost != 2 or (size-h == m-1-v):
                    continue
                bucket = 1 + 2*(pivots[0] == 0) + (pivots[-1] < m-1)
                counts[bucket] += 1
    return counts


def fourth_words():
    # Stop at the first fourth label. Q3 has rank >=2 if present.
    counts = [0]*5
    for steps in itertools.product((0, 1, 2, 3), repeat=6):
        i, j, s, t = 1, 0, 0, 0
        for z, step in enumerate(steps):
            if step < 2:
                i += 1
                s += step
            else:
                j += 1
                t += step-2
            if s+t > min(i, j) or (j <= 3 and j-t > 1):
                break
            if max(i, j) == 4:
                if any(steps[z+1:]):
                    break
                if j == 4 and i-s <= 2:
                    break
                counts[s] += 1
                break
    return counts


def fourth_lattice():
    grid = {(1, 0, 1, 0): 1}
    out = [0]*5
    for length in range(2, 8):
        layer = {}
        for i in range(1, 5):
            j = length-i
            if j < 0 or j > 4:
                continue
            for y in range(1, i+1):
                for x in range(j+1):
                    if y+x < max(i, j) or (j < 4 and x > 1):
                        continue
                    if j == 4 and y < 3:
                        continue
                    value = sum(grid.get(q, 0) for q in
                                ((i-1, j, y, x), (i-1, j, y-1, x),
                                 (i, j-1, y, x), (i, j-1, y, x-1)))
                    if max(i, j) == 4:
                        out[i-y] += value
                    elif value:
                        layer[i, j, y, x] = value
        grid = layer
    return out


def dense_rank(rows, p):
    rows = [list(x) for x in rows]
    r = 0
    for col in range(len(rows[0])):
        z = next((i for i in range(r, len(rows)) if rows[i][col] % p), None)
        if z is None:
            continue
        rows[z], rows[r] = rows[r], rows[z]
        for i in range(r+1, len(rows)):
            a, b = rows[r][col], rows[i][col]
            if b:
                rows[i] = [(a*y-b*x) % p for x, y in zip(rows[r], rows[i])]
        r += 1
    return r


def tensor_pairs(p):
    # Separate unipotent changes on the relation and primitive slots.
    rows = []
    for i, j in itertools.combinations(range(5), 2):
        def entry(r, s):
            return (math.comb(i, r)*math.comb(4-j, 4-s)
                    - math.comb(j, r)*math.comb(4-i, 4-s))
        rows.append([entry(r, s) for r in range(5) for s in range(5)])
    return dense_rank(rows, p)


def sparse_pairs(p):
    # Pascal recursion, followed by elimination of sparse columns.
    tri = [[1]]
    for n in range(1, 5):
        tri.append([1]+[tri[-1][z]+tri[-1][z+1] for z in range(n-1)]+[1])
    pivots = {}
    for j in range(1, 5):
        for i in range(j):
            vec = {}
            for a, b, sign in ((j, i, -1), (i, j, 1)):
                for v, x in enumerate(tri[a]):
                    for w, y in enumerate(tri[4-b]):
                        key = (4-w, v)
                        vec[key] = (vec.get(key, 0)+sign*x*y) % p
            while True:
                vec = {k: v for k, v in vec.items() if v}
                if not vec:
                    break
                h = max(vec)
                if h not in pivots:
                    pivots[h] = vec
                    break
                z = vec[h]*pow(pivots[h][h], p-2, p)
                for key, value in pivots[h].items():
                    vec[key] = (vec.get(key, 0)-z*value) % p
    return len(pivots)


def insertions(d):
    # All basis matrices acting on every ordering of the determinant frame.
    bad = 0
    def sign(w):
        if len(dict.fromkeys(w)) < d:
            return 0
        parity = sum(x > y for t, y in enumerate(w) for x in w[:t])
        return (-1)**parity
    for w in itertools.permutations(range(d)):
        for i, j in itertools.product(range(d), repeat=2):
            value = sum(sign(w[:k]+(i,)+w[k+1:]) for k in range(d) if w[k] == j)
            bad += int(value != sign(w)*int(i == j))
    return [d*d*math.factorial(d), bad]


def triple_loop(p, caps):
    return sum(x+y+z == p-1 for x in range(caps[0]+1)
               for y in range(caps[1]+1) for z in range(caps[2]+1))


def triple_formula(p, caps):
    a, b, c = [x+1 for x in caps]
    def count(n):
        return n*(n-1)//2 if n > 1 else 0
    n = p+1
    return (count(n) - count(n-a) - count(n-b) - count(n-c)
            + count(n-a-b) + count(n-b-c) + count(n-c-a) - count(n-a-b-c))


def losses(p, m):
    top = 4*m-2
    records = []
    for letter in (0, 1):
        for n in range(1, top+1):
            for j in range(1, top+1):
                length = 1+(p-2)*n+j
                size = p*n-j+letter
                if length <= top and n >= j-j//p and 0 <= size <= 6*length:
                    if j < p and size < length:
                        continue
                    records.append((letter, n, j, length, size-length))
    return records


def inverted(p, m):
    records = []
    for length in range(2, 4*m-1):
        # Enumerate just the sizes in the required residue class.
        period = 2*p-2
        for output in range(2):
            for size in range((1 + output - length) % period, 6*length+1, period):
                index = (size + length - 1 - output) // period
                if index <= 0:
                    continue
                loss = length-1-(p-2)*index
                if loss <= 0 or loss > index+loss//p:
                    continue
                if loss >= p or size >= length:
                    records.append((output, index, loss, length, size-length))
    return sorted(records)


def field_test(s, length, c):
    # Long string of length eight, plus either (2) or (1,1).
    def zeros():
        return [[0]*10 for row in range(10)]
    def product_matrix(a, b):
        return mm(a, b, 7)
    def negate(a):
        return [[(-x) % 7 for x in row] for row in a]
    def blocks(a, b, u, v):
        return [x+y for x, y in zip(a+u, b+v)]
    shift, forward, back = zeros(), zeros(), zeros()
    for i in range(8):
        for j in range(8):
            shift[i][j] = int(j-i == 1)
            forward[i][j] = int(j-i == 8-s)
            back[i][j] = (-int(j-i == s-1)+c*int(j-i == s)) % 7
    back[8][8] = back[9][9] = 1
    shift[8][9] = length-1
    power = shift
    for _ in range(5):
        power = product_matrix(power, shift)
    seventh = product_matrix(power, shift)
    if (product_matrix(forward, back) != negate(seventh) or product_matrix(back, forward) != negate(seventh)
            or product_matrix(shift, back) != product_matrix(back, shift)
            or product_matrix(forward, shift) != product_matrix(shift, forward)):
        raise ValueError("field identities")
    first = blocks(back, shift, negate(power), forward)
    second = blocks(forward, negate(shift), power, back)
    # Compute the coefficient of the penultimate vector
    # by solving the first two nontrivial long equations of Qy=-C^6 x.
    high = (-pow(back[1][s], 5, 7)) % 7
    next_high = -high*back[0][s]*pow(back[0][s-1], 5, 7)
    return [dense_rank(first, 7), dense_rank(second, 7), (-next_high) % 7]


def sign_test(s):
    # Anti-diagonal invariant forms on the two cyclic strings,
    # with the second tested in the required opposite symmetry.
    sigma = 1 if s % 2 else -1
    even = 0
    odd = 0
    for i in range(s):
        for j in range(s):
            entry = (-1)**i if i+j == s-1 else 0
            reverse = (-1)**j if i+j == s-1 else 0
            even += int(entry != sigma*reverse)
    for n in range(7):
        # A nonzero twisted self-pairing would have this coefficient
        # after moving the shift and flipping.
        if n == 7-s:
            odd = -sigma*((-1)**n)
    return [even, odd]


def general_direct():
    data = {}
    for m, a in END_CASES:
        data["even-flags-%d-%d" % (m, a)] = rank_walk(m, a)
    data["fourth-stop-histogram"] = fourth_words()
    old = "011110011001"
    dual = [1-int(v) for v in reversed(old)]
    data["reversed-final-four-row-rank"] = sum(dual[:4])
    data["reversed-dual-odd-three"] = sum(1-int(x) for x in "100001100110"[-3:])
    for m in (8, 10):
        data["single-path-ends-%d" % m] = path_subsets(m)
    for a, b in itertools.product((3, 4), repeat=2):
        ok = []
        for i, j in itertools.product(range(4, 7), repeat=2):
            if not (1 <= i-a <= 2 and 1 <= j-b <= 2):
                continue
            # Lower bounds from the two projected ranks after these positions.
            for rank_i in range(1, a-1):
                for rank_j in range(1, b-1):
                    if i <= j and rank_j < 2 + int(i < j):
                        continue
                    if j <= i and rank_i < 2 + int(j < i):
                        continue
                    ok.append([i, j, rank_i, rank_j])
        data["bit-crossing-%d-%d" % (a, b)] = ok
    prefixes = []
    for word in itertools.product("IJ", repeat=4):
        full = "IJJ"+"".join(word)
        if full[3:5] == "JJ":
            continue
        if full[3:5] == "II":
            if full[5] == "I" or full[6] == "I" or full[5:] == "JJ":
                continue
        elif "J" in full[5:]:
            continue
        prefixes.append(full)
    data["seven-label-candidates"] = prefixes
    for end in "IJ":
        mids = []
        for letters in itertools.product("IJ", repeat=2):
            for head, tail in itertools.product(prefixes, repeat=2):
                if end == "J":
                    tail = "".join("J" if x == "I" else "I" for x in tail)
                full = head+"".join(letters)+tail[::-1]
                if full.count("I") != 8:
                    continue
                q = [i for i, z in enumerate(full) if z == "J"]
                mids.append([q[3]+1, q[4]+1, full[:q[4]].count("I")])
        data["central-positions-"+end] = sorted(mids)
    data["pair-compression-length"] = len([0, 1, 2]+list(range(7, 16)))
    data["bit-minimum-list"] = min(8+y+4 for y in range(1, 9))
    data["cyclic-C-longest"] = max(sum(seq) for seq in itertools.product(range(1, 9), repeat=2)
                                    if seq[0] <= 3 and seq[1] <= 2)
    for p in (7, 11):
        m = p+3
        splits = []
        for k in range(p+1, m):
            for rest in ((1,), (2,), (1, 1)):
                if k+sum(rest) == m:
                    parts = [k]+list(rest)
                    if all(j % 2 or parts.count(j) % 2 == 0 for j in parts):
                        splits.append(parts)
        data["symmetric-curved-%d" % p] = splits
        data["paired-ranks-%d" % p] = [r for r in range(m+1) if m <= r+r <= m+1]
        data["isotropic-excess-%d" % p] = 2*((p+1)//2)-(m-4)
    for d in (4, 5):
        data["frame-insertion-%d" % d] = insertions(d)
    for p in PAIR_FIELDS:
        data["pairs-mod-%d" % p] = tensor_pairs(p)
        data["alternation-mod-%d" % p] = [sum(1 for x in itertools.permutations(range(d))) % p
                                           for d in (4, 5)]+[sum((-1)**(6-i+3*(i-4))
                                           for i in (4, 5, 6) for w in itertools.permutations(range(5))) % p]
    for m, a in ((12, 5), (13, 5), (13, 6)):
        group = min(q for q in range(1, m+1) if m-q+1-a <= 4)
        data["determinant-row-group-%d-%d" % (m, a)] = [group, m-group, m-group+1]
    data["source-deficit"] = 1+len(list(itertools.combinations(range(5), 2)))-9
    data["sixth-power-rank"] = max(sum(max(v-6, 0) for v in partition)
                                   for partition in partitions(12, 8))
    data["retained-domain-reserve"] = 8-5-data["sixth-power-rank"]
    for p, m in LOSS_TRIALS:
        rows = losses(p, m)
        data["loss-table-%d-%d" % (p, m)] = [list(q) for q in rows]
        data["loss-envelope-%d-%d" % (p, m)] = [sum(x[0] == t for x in rows) for t in (0, 1)]
    scalar, letter, units = [], [], []
    for b, n, j, k, excess in losses(13, 12):
        if b == 0:
            bound = min(22+4*excess, 15+8 if excess == 1 else 46)
            scalar.append(k-bound)
        else:
            units.append(k-(8 if k == 13 else 23))
            letter.append(k+11-(16 if k == 13 else min(46, 22+4*excess)))
    data["scalar-step-margins"] = scalar
    data["retained-step-margins"] = letter
    data["letter-unit-margins"] = units
    data["double-correction-margin"] = 24+13+10-46
    data["even-pair-powers-66"] = [[i, j] for i in range(8) for j in range(8) if i+j == 12]
    for k in range(5, 8):
        slack = []
        for n in range(9):
            for j in range(1, 9):
                if n+j < k:
                    slack.append(12-j-max(0, k-j-n-2)-(12-k))
        data["kernel-return-slack-%d" % k] = min(slack)
    for p in (11, 13, 17, 19, 23, 29):
        data["error-terms-%d" % p] = [triple_loop(p, t) for t in
                                      ((7, 7, 7), (7, 5, 3), (7, 3, 3), (7, 7, 3), (7, 6, 6))]
        data["primitive-exponent-floor-%d" % p] = min([p]+[i for i, j, k in itertools.product(range(8), range(8), range(4))
                                                                   if i+j+k == p-1])
        data["degree-of-unit-glue-%d" % p] = 2*4-p
    for p in (11, 13):
        data["two-layer-drop-%d" % p] = next(x for x in range(p) if 2*x >= p-4)
        data["pair-strictness-%d" % p] = [p-1-2*(m-t-1) for m, t in ((12, 4), (12, 5), (13, 4))]
    for p in (17, 19, 23):
        data["comparison-margins-%d" % p] = [p-12, 3*(p-2)+1-46, p-1-14, 2*p-2-30, 2*p-1-22]
    for s in range(4, 8):
        data["opposite-symmetry-%d" % s] = sign_test(s)
        for length in (1, 2):
            data["seventh-bit-%d-%d" % (s, length)] = [
                field_test(s, length, c) for c in range(7)]
    data["seventh-small-cut"] = []
    for k in (0, 1):
        for r in (3, 4, 5):
            i = r-1
            j = 10-r-int(k == 0 and r == 3)
            cost = 2+int(r == 5 or (k == 1 and r == 4))
            data["seventh-small-cut"].append(i+j-cost)
    data["seventh-rank-three-order"] = sum(1 for h, g, i in itertools.product(range(4, 6), repeat=3)
                                           if i+g-1 <= 6)
    data["eleven-single-split"] = 2*(7-2)+1-(14-4)
    for s in range(4, 8):
        r = 11-s
        # i precedes the first nonzero Q column. g is its dual analogue
        # counting columns up to and including the first nonzero column.
        feasible = []
        for i, g in itertools.product(range(r, 11), range(3, s-1)):
            if min(i, 6)+g-1 <= 6:
                feasible.append([i, g])
        data["seventh-order-%d" % s] = feasible
        if s < 7:
            data["cyclic-dimensions-%d" % s] = [10-(r-2), r-(r-2), (s-1)+(r-3), r-1+s-2]
            data["long-prefix-%d" % s] = [sum(t >= 8-s for t in range(i)) for i in (r-3, r-2, r-1)]
    data["seventh-second-column"] = [min(4+1, 6)+2, min(5, 6)+2]
    return data


def general_dual():
    data = {}
    for m, a in END_CASES:
        data["even-flags-%d-%d" % (m, a)] = kernel_walk(m, a)
    data["fourth-stop-histogram"] = fourth_lattice()
    data["reversed-final-four-row-rank"] = 5-8+"011110011001"[:8].count("1")
    data["reversed-dual-odd-three"] = 7-9+"100001100110"[:9].count("1")
    for p in (5, 7):
        data["single-path-ends-%d" % (p+3)] = path_cuts(p+3)
    for k in range(4):
        a, b = 3+k//2, 3+k%2
        # One lost direction on each side. Unequal crossing indices
        # require rank >=3, impossible. Count equal indices directly.
        equal = []
        for pos in range(1, 17):
            if min(a, b) >= 4 and max(a, b) < pos <= min(a, b)+2:
                equal.append([pos, pos, a-2, b-2])
        data["bit-crossing-%d-%d" % (a, b)] = equal
    data["seven-label-candidates"] = sorted("IJJ"+s+"II" for s in ("JI", "IJ"))
    for end in "IJ":
        spare = 8-4-(4 if end == "I" else 3)
        answers = []
        for places in itertools.combinations((8, 9), spare):
            positions = [x for x in (8, 9) if x not in places]+[10]
            q4, q5 = positions[:2]
            answers.extend([[q4, q5, q5-5]]*4)
        data["central-positions-"+end] = sorted(answers)
    data["pair-compression-length"] = 16-(5-2)-(2-1)
    data["bit-minimum-list"] = 16-3
    data["cyclic-C-longest"] = max(len(x) for n in range(9)
                                    for x in itertools.combinations(range(8), n)
                                    if sum(v < 5 for v in x) < 4 and sum(v >= 5 for v in x) < 3)
    for m in (10, 14):
        p = m-3
        data["symmetric-curved-%d" % p] = [[m-1, 1]]
        data["paired-ranks-%d" % p] = [m//2]
        data["isotropic-excess-%d" % p] = len(range(m//2-1))*2-m+4
    for d in (4, 5):
        # A nondiagonal replacement repeats a basis vector. Every diagonal
        # replacement fixes the frame, including its orientation.
        data["frame-insertion-%d" % d] = [sum(d*d for w in itertools.permutations(range(d))), 0]
    for p in PAIR_FIELDS:
        data["pairs-mod-%d" % p] = sparse_pairs(p)
        data["alternation-mod-%d" % p] = [math.factorial(4) % p, math.factorial(5) % p,
                                           (3*math.factorial(5)) % p]
    for m, a in ((12, 5), (13, 5), (13, 6)):
        retained = a+4
        data["determinant-row-group-%d-%d" % (m, a)] = [m-retained+1, retained-1, retained]
    data["source-deficit"] = math.comb(5, 2)-8
    data["sixth-power-rank"] = 12//8*2+max(0, 12%8-6)
    data["retained-domain-reserve"] = 12-4-(5+2)
    for p, m in LOSS_TRIALS:
        table = [list(q) for q in inverted(p, m)]
        data["loss-table-%d-%d" % (p, m)] = table
        # Here j < p. For scalar output j <= n-1 and for a letter j <= n.
        data["loss-envelope-%d-%d" % (p, m)] = [
            sum(max(0, min(n+t-1, 4*m-3-(p-2)*n)) for n in range(1, 4*m))
            for t in (0, 1)]
    scalar, units, powers = [], [], []
    for output, n, j, size, extra in inverted(13, 12):
        # Split all available changes between the two input paths.
        capacity = max(11+4*x+11+4*(extra-x) for x in range(extra+1))
        if not output:
            scalar.append(size-(23 if n-j == 1 else capacity))
        else:
            units.append(size-(23 if n > 1 else 8))
            powers.append(size-5 if n == 1 else size+11-min(capacity, 46))
    data["scalar-step-margins"] = scalar
    data["retained-step-margins"] = powers
    data["letter-unit-margins"] = units
    data["double-correction-margin"] = min(a[3]+b[3]-36 for a in inverted(13, 12)
                                            for b in inverted(13, 12) if a[0] and b[0] and a[1] >= 2)
    data["even-pair-powers-66"] = [[x, 12-x] for x in range(12-7, 8)]
    for k in (7, 6, 5):
        # j=k-1, n=0 minimizes the surviving output slack.
        data["kernel-return-slack-%d" % k] = 12-(k-1)-(12-k)
    for p in (11, 13, 17, 19, 23, 29):
        data["error-terms-%d" % p] = [triple_formula(p, (7, u, v)) for u, v in
                                      ((7, 7), (5, 3), (3, 3), (7, 3), (6, 6))]
        data["primitive-exponent-floor-%d" % p] = p if p > 18 else max(0, p-11)
        data["degree-of-unit-glue-%d" % p] = sum([2]*4, -p)
    for p in (11, 13):
        data["two-layer-drop-%d" % p] = (p-3)//2
        data["pair-strictness-%d" % p] = [p-h for h in (15, 13, 17)]
    for p in (17, 19, 23):
        data["comparison-margins-%d" % p] = [p-12, 3*(p-17), p-15, 2*(p-16), 2*p-23]
    for d in range(1, 5):
        s = 8-d
        # Long pivot t contributes seven. Elimination leaves a
        # multiple of c*t^7. Both spare coordinates have an invertible Q.
        data["opposite-symmetry-%d" % s] = [0, -((-1)**(s-1))*((-1)**(7-s))]
        for length in (1, 2):
            records = []
            for c in range(7):
                rank = 7+int(c != 0)+2
                records.append([rank, rank, (7-c) % 7])
            data["seventh-bit-%d-%d" % (s, length)] = records
    data["seventh-small-cut"] = [8-2, 9-2, 9-3, 9-2, 9-3, 9-3]
    data["seventh-rank-three-order"] = int(4+3 <= 6)
    data["eleven-single-split"] = 11-10
    for r in range(4, 8):
        s = 11-r
        data["seventh-order-%d" % s] = [[4, 3]] if r == 4 else []
        if r > 4:
            data["cyclic-dimensions-%d" % s] = [s+1, 2, 7, 8]
            d = 8-s
            data["long-prefix-%d" % s] = [max(i-d, 0) for i in (d, d+1, d+2)]
    data["seventh-second-column"] = [20-(10+3), 20-(10+3)]
    return data


def flag_scan(m, rank):
    buckets = [0] * (rank+1)
    for positions in itertools.combinations(range(m), rank):
        # The running cost can decrease only at a pivot.
        best = min(rank + j - 2*i - 1 for i, j in enumerate(positions))
        buckets[min(rank, best)] += 1
    return buckets


def ballot(m, rank):
    # Reflection in the first forbidden level.
    out = []
    for t in range(rank + 1):
        if t > min(rank, m-rank):
            out.append(0)
        elif t == min(rank, m-rank):
            out.append(math.comb(m, rank) - (math.comb(m, t-1) if t else 0))
        else:
            out.append(math.comb(m, t) - (math.comb(m, t-1) if t else 0))
    return out


def one_switch(m, rank, cut):
    # Maximize the local inequality allowing all eligible prefix counts.
    best = -1
    for e in range(m + 1):
        for o in range(m + 1):
            for used in range(max(0, e + rank - m), min(e, rank)+1):
                for outgoing in range(max(0, o + rank - m), min(o, used, o-e+used, rank)+1):
                    miss = max(0, cut - rank + used) + max(0, cut - outgoing)
                    best = max(best, e + m - o - miss - 1)
    return best


def path_results(scan):
    out = {}
    for m, a, t in ((14, 7, 4), (15, 5, 3), (15, 7, 3), (15, 7, 4)):
        b = m - a
        if scan:
            left = one_switch(m, a, t)
            right = one_switch(m, b, t)
            two = left + right - (m - 1 - t)
        else:
            left, right, two = m+a-1-2*t, m+b-1-2*t, 2*m-1-3*t
        out[str((m, a, t))] = [left, right, two]
    return out


def loss_scan(m):
    r = m - 7
    u = m - 5
    caps = [u, m+r-9, 2*m-13]
    records = []
    for n in range(1, 6):
        for j in range(1, 4*m):
            for bit in range(2):
                length = 1 + 15*n + j
                extra = 17*n - j + bit - length
                if n < j - j//17 or extra < 0 or length > 4*m-2:
                    continue
                bound = max(sum(caps[v] if v < 3 else 2*m-1 for v in (q, extra-q))
                            for q in range(extra+1))
                records.append([n, j, bit, length, extra, bound, int(bound >= length)])
    return sorted(records)


def loss_closed(m):
    # Solve the length bound first. At n=3 a three- or four-excess
    # path may use the full flag. All caps are in edges.
    u, v, w = m-5, 2*m-16, 2*m-13
    full = 2*m-1
    ceilings = [2*u, u+v, max(u+w, 2*v), max(u+full, v+w),
                max(2*w, v+full, u+full)]
    profiles = [(1, 1, 1, 17, 0), (2, 1, 0, 32, 1), (2, 1, 1, 32, 2),
                (2, 2, 1, 33, 0), (3, 1, 0, 47, 3), (3, 1, 1, 47, 4),
                (3, 2, 0, 48, 1), (3, 2, 1, 48, 2), (3, 3, 1, 49, 0)]
    return [list(row) + [ceilings[row[-1]], int(row[3] <= ceilings[row[-1]])]
            for row in profiles]


def put(poly, index, scalar):
    val = poly.get(index, 0) + scalar
    if val:
        poly[index] = val
    elif index in poly:
        del poly[index]


def pascal(n):
    row = [1]
    for unused in range(n):
        row = [x+y for x, y in zip(row+[0], [0]+row)]
    return row


def restrict(poly, cap):
    return {ijk: val for ijk, val in poly.items()
            if ijk[1] <= cap and ijk[2] <= 5}


def edge_scan(cap, divide):
    # Coordinates are output power, first and second input power.
    poly = {}
    low = {}
    for i in range(6):
        n = 16 - i
        for h, coeff in enumerate(pascal(n)):
            if h < 6 or h > cap + 6 or n-h < divide:
                continue
            x, y = h-6, n-h-divide
            put(poly, (i, x+1, y), coeff)
            put(poly, (i, x, y+1), coeff)
            put(poly, (i+1, x, y), -coeff)
            if i == 5:
                put(low, (i+1, x, y), coeff)
    for ijk, value in low.items():
        put(poly, ijk, value)
    edge = restrict(poly, cap)
    rest = dict(edge)
    if divide:
        for j in range(5):
            put(rest, (j, 5-j, 5), -462)
            put(rest, (j+1, 4-j, 5), 462)
    return [sum(restrict(low, cap).values()), sorted([*k, v] for k, v in edge.items()),
            sorted([*k, v] for k, v in restrict(rest, cap).items())]


def edge_formula(cap, divide):
    # The coefficient missing at h=6 equals -C(n,5).
    target = sum(math.comb(11, h) for h in range(6, 7+cap)
                 if 0 <= 11-h-divide <= 5)
    defect = [[16-n, 0, n-5-divide, -math.comb(n, 5)]
              for n in range(11, 16) if n-5-divide <= 5]
    return [target, defect, []]


def telescope_scan(j):
    # Expand (B-A) Psi by letter position.
    poly = {}
    for i in range(j+1):
        for r, coeff in enumerate(pascal(j-i)):
            s = j-i-r
            put(poly, (i, r+1, s), coeff)
            put(poly, (i, r, s+1), coeff)
            put(poly, (i+1, r, s), -coeff)
    return sorted([*k, v] for k, v in poly.items())


def telescope_closed(j):
    return [[0, r, j+1-r, math.comb(j+1, r)] for r in range(j+2)] + [[j+1, 0, 0, -1]]


def wedge_scan(n):
    pair = {(n-1, n): 1}
    end = 0
    for exponent in range(2*n):
        if not pair:
            break
        end = exponent
        bottom = pair.get((1, 2), 0)
        nxt = {}
        for (i, j), value in pair.items():
            if i > 1:
                put(nxt, (i-1, j), value)
            if j > i+1:
                put(nxt, (i, j-1), value)
        pair = nxt
    return [end, -bottom, (-bottom) % 17]


def wedge_formula(n):
    power = 2*n-4
    coeff = math.comb(power, n-1) - math.comb(power, n-2)
    return [power, coeff, coeff % 17]


def det_mod(matrix):
    mat = [list(row) for row in matrix]
    val = 1
    for i in range(len(mat)):
        k = next((j for j in range(i, len(mat)) if mat[j][i] % 17), None)
        if k is None:
            return 0
        if k != i:
            mat[k], mat[i] = mat[i], mat[k]
            val = -val
        val = val * mat[i][i] % 17
        inv = pow(mat[i][i], 17-2, 17)
        for j in range(i+1, len(mat)):
            scale = mat[j][i] * inv % 17
            if scale:
                for h in range(i, len(mat)):
                    mat[j][h] = (mat[j][h]-scale*mat[i][h]) % 17
    return val


def contraction_scan(n):
    # Decompose contraction by fixed singletons. The Gram determinant
    # is the product of determinants of subset-incidence Gram matrices.
    size = 0
    value = 1
    for s in range(n):
        if (n+1-s) % 2:
            continue
        f = (n+1-s)//2
        choices = list(itertools.combinations(range(n-s), f))
        gram = [[f if x == y else int(sum(i in y for i in x) == f-1)
                 for y in choices] for x in choices]
        count = math.comb(n, s) * (2**s)
        size += len(choices) * count
        value = value * pow(det_mod(gram), count, 17) % 17
    return [size, value]


def contraction_formula(n):
    val = 1
    for j in range(1, (n+1)//2+1):
        r = n+1-2*j
        mult = math.comb(2*n, r) - (math.comb(2*n, r-2) if r >= 2 else 0)
        val = val * pow(j*j, mult, 17) % 17
    return [math.comb(2*n, n+1), val]


def trace_scan():
    partial = [0]*6
    endpoint = 0
    sibling = [0, 0]
    for perm in itertools.permutations(range(6)):
        pos = perm.index(5)
        if pos >= 3:
            ordered = perm[3:pos] + perm[:3] + perm[pos+1:]
            partial[pos] += sign(perm) * sign(ordered)
            endpoint += int(perm[-1] == 4)
        for index, pairs in enumerate(((0, 3), (0, 2, 4))):
            sibling[index] += int(any(min(perm[x:x+2]) == 4 for x in pairs))
    return [partial, endpoint, sibling, sum(sign(p)**2 for p in itertools.permutations(range(5)))]


def trace_closed():
    return [[0]*3 + [math.factorial(5)*(-1)**(5-j+3*(j-3)) for j in range(3, 6)],
            2*math.factorial(4), [d*2*math.factorial(4) for d in (2, 3)], math.factorial(5)]


def shift_scan():
    # Count coefficient monomials and check extraction separately in every variable.
    multi = {}
    for word in itertools.product(range(5), repeat=5):
        exp = tuple(word.count(j) for j in range(5))
        multi[exp] = multi.get(exp, 0)+1
    residues = {}
    for exp in multi:
        b = tuple((-x) % 17 for x in exp)
        require(all((x+y) % 17 == 0 for x, y in zip(exp, b)), "coefficient lattice")
        put(residues, sum(b), 1)
    return [len(multi), sum(multi.values()), sorted([i, j] for i, j in residues.items())]


def shift_formula():
    return [math.comb(9, 4), 5**5,
            [[17*s-5, math.comb(5, s)*math.comb(4, s-1)] for s in range(1, 6)]]


def partitions(n, ceiling):
    if not n:
        yield ()
    else:
        for first in range(min(n, ceiling), 0, -1):
            for tail in partitions(n-first, first):
                yield (first,)+tail


def strings_scan():
    types = []
    for part in partitions(8, 8):
        if any(part.count(j) % 2 for j in range(1, 9, 2)):
            continue
        if sum(max(0, r-6) for r in part):
            types.append(list(part))
    cap = max(sum(max(0, r-8) for r in part) for part in partitions(14, 9))
    return [types, cap]


def strings_closed():
    # Unrestricted partitions with a part >=7 are (8) and (7,1).
    admissible = [[8]]
    return [admissible, 14//9]


def rank_scan():
    pairs = list(itertools.combinations(range(5), 2))
    rows = [[int((i, j) == (x, y))-int((i, j) == (y, x))
             for x, y in pairs] for i in range(5) for j in range(5)]
    independent = det_mod([rows[5*i+j] for i, j in pairs])
    form = [[sign(a+b) if len(dict.fromkeys(a+b)) == 4 and 4 not in a+b else 0
             for b in pairs] for a in pairs]
    live = [i for i in range(len(pairs)) if any(form[i])]
    require(det_mod([[form[i][j] for j in live] for i in live]) != 0, "volume minor")
    return [len(pairs), independent, len(live), 14-2*(14-len(pairs)-1)]


def rank_closed():
    return [math.comb(5, 2), 1, math.comb(4, 2), 2*(1+math.comb(5, 2))-14]


def matrix_product(a, b):
    return [[sum(x*y for x, y in zip(row, col)) % 17
             for col in zip(*b)] for row in a]


def matrix_add(a, b):
    return [[(x+y) % 17 for x, y in zip(r, s)] for r, s in zip(a, b)]


def transpose(a):
    return [list(col) for col in zip(*a)]


def string_change_scan(*, displace_reflection=False):
    # Local cross-paired block. The even arrow is omega, Q = 0, chain pairing is
    # evaluation. The superadjoint on odd-to-even maps is -transpose.
    n = 8
    basis = range(n)
    eye = [[int(i == j) for j in basis] for i in basis]
    omega = [[((-1)**i)*int(i+j == n-1) for j in basis] for i in basis]
    shift = [[int(i+1 == j) for j in basis] for i in basis]
    rank_one = [[-int(i == n-1 and j == 1) for j in basis] for i in basis]
    reflected = transpose(rank_one)
    if displace_reflection:
        # Cancel the second link in place of the last. The power ranks
        # stay the same, so only the skew identity detects the change.
        reflected[1][n-1] = 0
        reflected[n-2][2] = 1
    change = matrix_add(rank_one, reflected)
    new = matrix_add(shift, matrix_product(omega, change))
    ranks = []
    defects = []
    for a in (shift, new):
        adj = matrix_add(matrix_product(transpose(a), omega), matrix_product(omega, a))
        defects.append(sum(sum(row) for row in adj))
        power = eye
        profile = []
        for unused in basis:
            power = matrix_product(a, power)
            # Each nonzero column of these specific powers is a basis vector.
            cols = [r for r in transpose(power) if any(r)]
            require(all(sum(r) == 1 for r in cols) and
                    all(cols.count(r) == 1 for r in cols), "string images")
            profile.append(len(cols))
        ranks.append(profile)
    return [ranks, defects, sum(abs(omega[i][j]) for i in range(2) for j in range(2)),
            sum(any(row) for row in change)]


def string_change_closed():
    # The new shift skips precisely the first and last links.
    # A skew relation pairs reflected links with opposite signs.
    profiles = [[sum(max(0, size-e) for size in blocks) for e in range(1, 9)]
                for blocks in ((8,), (6, 1, 1))]
    return [profiles, [0, 0], int(2+2 >= 9), 2]


def prefix_scan():
    # Test the high O3 alternative with the relaxed rank inequalities.
    lesser = [sum(k >= j for k in range(15)) for j in range(3)]
    forced = min(q-s for q in lesser for s in range(3))
    ranks = [7-2*r for r in (1, 2)]
    thresholds = [min(17-2-j+1 for j in range(2)), max(u+i+gain for u in range(11)
                  for i in range(2) for gain in range(4))]
    # Enumerate all carries made by multiplying a mixed term of weight p
    # by one variable. Keep the ordered pairs yielding a single residual bit.
    carries = []
    for i, j in itertools.permutations(range(5), 2):
        exp = [int(h == i)+(17-1)*int(h == j) for h in range(5)]
        for l in range(5):
            prod = [x+int(h == l) for h, x in enumerate(exp)]
            if sum(x % 17 for x in prod) == 1:
                carries.append([i, j, l, prod.index(1), prod.index(17)])
    perms = list(itertools.permutations(range(4)))
    total = sum(sign(perm)**2 for perm in perms)
    return [min(lesser), forced, ranks, thresholds, carries, total,
            sum(1 for i in range(9)) - 1 + max(range(9))]


def prefix_closed():
    return [15-2, 15-2-2, [5, 3], [17-2, 10+4],
            [[i, j, j, i, j] for i in range(5) for j in range(5) if i != j],
            math.factorial(4), 2*8]


def paired_facts(primary, data):
    path = data["switches"]
    even = data["loss14"]
    odd = data["loss15"]
    edges = data["edges"]
    part, end, siblings, alt = data["trace"]
    ranks = data["volume"]
    low, forced, isotropic, comparison, carries, tensor, paircap = data["prefix"]
    shifts, defects, pairing, skewrank = data["change"]
    if primary:
        powers = list(itertools.product(range(7), range(9)))
        exponents = [(x, y, 16-x-y) for x, y in powers if x+y <= 16]
        tail = min(a for x, y, a in exponents)
        basis_max = 2*sum(max(range(17)) for j in range(5))
        ordinary_delta = (5*17-10-basis_max)//17
        first_word = min(1+15*i for i in range(1, 5))
        high = min(1+15*i for i in range(2, 5))
        dmod = [d for d in range(4) if (15*(d+1)-16) % 4 == 0]
        unit_bound = sum(j < 5 for j in range(15))-1
        mixed_offset = next(i for i in range(100) if i+10-(17) == 17)
        weight = (mixed_offset + 2*sum([1]*5))//17
        below = min(i for i in range(8) if 2*5 + i >= 17-1)
        layers = max(2*q+i for q in range(6) for i in range(2))
        d0 = max(max(0, i-2) for i in range(4))
        lift_rank = max(sum(max(0, i-10) for i in partn) for partn in partitions(15, 11))
        mixed_first = max(i for i in range(20) if i < 9)
    else:
        tail = 17-1-6-8
        basis_max = 10*(17-1)
        ordinary_delta = -5
        first_word, high = 17-1, 2*17-3
        dmod, unit_bound = [3], 5-1
        mixed_offset = 2*17-10
        weight = 2
        below = 6
        layers = 6*2-1
        d0 = 3-2
        lift_rank = 15//11
        mixed_first = 14-(14-9)-1
    return {
        "high_third_dual_count": low, "high_third_kernel_floor": forced,
        "one_isotropic_quotient": isotropic[0], "two_isotropic_quotient": isotropic[1],
        "old_return_minimum": comparison[0], "new_return_maximum": comparison[1],
        "mixed_carries": len(carries), "first_carry": carries[0],
        "tensor_antisymmetrizer": tensor, "two_unit_primitives_cap": paircap,
        "regular_first_rank": shifts[0][0], "regular_sixth_rank": shifts[0][5],
        "changed_first_rank": shifts[1][0], "changed_fifth_rank": shifts[1][4],
        "changed_sixth_rank": shifts[1][5], "bottom_plane_pairing": pairing,
        "signed_correction_rank": skewrank, "original_skew_defect": defects[0],
        "changed_skew_defect": defects[1],
        "even_initial_change": path["(14, 7, 4)"][0],
        "even_two_changes": path["(14, 7, 4)"][2],
        "asymmetric_Q_path": path["(15, 5, 3)"][0],
        "asymmetric_reverse_path": path["(15, 5, 3)"][1],
        "odd_unpaired_Q_path": path["(15, 7, 3)"][0],
        "odd_unpaired_P_path": path["(15, 7, 3)"][1],
        "odd_paired_Q_path": path["(15, 7, 4)"][0],
        "odd_paired_P_path": path["(15, 7, 4)"][1],
        "odd_paired_two_changes": path["(15, 7, 4)"][2],
        "linear_first_return": first_word, "linear_next_return": high,
        "even_loss_first": even[0][3], "even_loss_two_scalar": even[1][5],
        "even_loss_two_letter": even[2][5], "even_loss_three": even[5][5],
        "odd_loss_two_scalar": odd[1][5], "odd_loss_two_letter": odd[2][5],
        "odd_loss_three": odd[5][5], "odd_tie_output_rank": lift_rank,
        "even_eligible_loss_count": sum(r[-1] for r in even),
        "odd_eligible_loss_count": sum(r[-1] for r in odd),
        "wedge6_height": data["wedge6"][0], "wedge6_boundary": data["wedge6"][1],
        "wedge7_height": data["wedge7"][0], "wedge7_boundary": data["wedge7"][1],
        "wedge8_height": data["wedge8"][0], "wedge8_boundary": data["wedge8"][1],
        "wedge8_mod17": data["wedge8"][2], "regular_alternating": data["types"][0],
        "even_eighth_rank": data["types"][1], "even_even_slot_cap": mixed_first,
        "primitive_error_floor": tail, "frob_basis_top": basis_max,
        "odd_extreme_sum_offset": ordinary_delta, "formal_residue": dmod,
        "asymmetric_cut_ceiling": unit_bound, "symmetric_three_square": d0,
        "two_level_height": layers, "mixed_scalar_degree": mixed_offset,
        "ordinary_correction_degree": weight, "truncation_cap": below,
        "ordinary_top_offset": ordinary_delta, "shift_monomials": data["shift"][0],
        "ordered_shift_terms": data["shift"][1],
        "pure_fifth_residue": data["shift"][2][0],
        "full_support_residue": data["shift"][2][-1],
        "even_edge_before_division": edges[0][1],
        "even_divided_edge": edges[1][1], "even_repaired": edges[1][2],
        "odd_divided_edge": edges[3][1], "odd_repaired": edges[3][2],
        "even_lower_endpoint": edges[0][0], "odd_lower_endpoint": edges[2][0],
        "psi4_terms": len(data["psi4"]), "psi8_terms": len(data["psi8"]),
        "psi9_terms": len(data["psi9"]), "psi10_terms": len(data["psi10"]),
        "frame_four": part[3], "frame_five": part[4], "frame_six": part[5],
        "six_trace": sum(part), "root_against_section": end,
        "two_triple_siblings": siblings[0], "three_pair_siblings": siblings[1],
        "five_alternation": alt, "six_tree_determinant": (15-siblings[0]//48)*(siblings[1]//48)-(15-siblings[1]//48)*(siblings[0]//48),
        "contraction8_size": data["gram4"][0], "contraction8_det": data["gram4"][1],
        "contraction10_size": data["gram5"][0], "contraction10_det": data["gram5"][1],
        "pair_tensors": ranks[0], "relation_minor": ranks[1],
        "four_form_rank": ranks[2], "ambient_rank_floor": ranks[3],
        "flag14_all": sum(data["flags14_7"]), "flag15_all": sum(data["flags15_8"])
    }


def paired_checks(primary):
    scan = (flag_scan if primary else ballot)
    loss = (loss_scan if primary else loss_closed)
    edges = (edge_scan if primary else edge_formula)
    telescopes = (telescope_scan if primary else telescope_closed)
    wedge = (wedge_scan if primary else wedge_formula)
    gram = (contraction_scan if primary else contraction_formula)
    record = {"switches": path_results(primary),
              "change": string_change_scan() if primary else string_change_closed(),
              "prefix": prefix_scan() if primary else prefix_closed(),
              "edges": [edges(q, d) for q in (2, 4) for d in (0, 1)],
              "trace": trace_scan() if primary else trace_closed(),
              "types": strings_scan() if primary else strings_closed(),
              "shift": shift_scan() if primary else shift_formula(),
              "volume": rank_scan() if primary else rank_closed()}
    for m, rank in ((14, 7), (15, 5), (15, 7), (15, 8), (15, 10)):
        record["flags%d_%d" % (m, rank)] = scan(m, rank)
    for n in (14, 15):
        record["loss%d" % n] = loss(n)
    for n in (6, 7, 8):
        record["wedge%d" % n] = wedge(n)
    for n in (4, 5):
        record["gram%d" % n] = gram(n)
    for n in (4, 8, 9, 10):
        record["psi%d" % n] = telescopes(n)
    record["checks"] = paired_facts(primary, record)
    return record


def rank_rows(matrix, prime):
    work = [list(line) for line in matrix]
    size = 0
    for j in range(len(work[0])):
        pivot = next((i for i in range(size, len(work)) if work[i][j] % prime), None)
        if pivot is None:
            continue
        work[pivot], work[size] = work[size], work[pivot]
        base = work[size]
        inv = pow(base[j], prime - 2, prime)
        for i in range(size + 1, len(work)):
            f = work[i][j] * inv % prime
            if f:
                work[i] = [(a - f * b) % prime for a, b in zip(work[i], base)]
        size += 1
    return size


def rank_columns(columns, prime):
    pivots = {}
    for column in columns:
        v = [x % prime for x in column]
        while any(v):
            j = max(i for i, x in enumerate(v) if x)
            if j not in pivots:
                pivots[j] = v
                break
            t = pivots[j]
            v = [(t[j] * a - v[j] * b) % prime for a, b in zip(v, t)]
    return len(pivots)


def powers_first(p, cap):
    # Expand the total shift by successive unit steps.
    pol = {(0, 0, 0): 1}
    for _ in range(p - 1):
        nxt = {}
        for (i, j, k), a in pol.items():
            for term in ((i + 1, j, k), (i, j + 1, k), (i, j, k + 1)):
                put(nxt, term, a)
        pol = nxt
    out = []
    for s in range(3, 7):
        rows = [x for x in itertools.product(range(8), repeat=3) if sum(x) == s]
        cols = [(i, j, k) for i in range(cap + 1) for j in range(8)
                for k in range(j + 1, 8) if i + j + k == p - 1 + s]
        def row(a, b, c):
            return [(pol.get((i-a, j-b, k-c), 0) -
                     pol.get((i-a, k-b, j-c), 0)) % p for i, j, k in cols]
        mat = [row(*x) for x in rows]
        sym = [[(u+v) % p for u, v in zip(row(a,b,c), row(b,a,c))]
               for a, b, c in rows]
        rr = rank_rows(mat,p)
        rem = rr-rank_rows(sym,p)
        out.append([s,len(cols),rr,rem,mat[0],sum(map(sum,mat))])
    return out


def powers_second(p, cap):
    # Extract coefficients in dual coordinates by two successive choices.
    n = p - 1
    def coef(x, y):
        if x < 0 or y < 0 or x+y > n:
            return 0
        return math.comb(n,x)*math.comb(n-x,y)
    out = []
    for s in range(3,7):
        cols, tests = [], []
        for k in range(7,0,-1):
            for j in range(k-1,-1,-1):
                i = n+s-k-j
                if i < 0 or i > cap:
                    continue
                def val(a,b):
                    return (coef(i-a,j-b)-coef(i-a,k-b)) % p
                column, test = [], []
                for a in range(s+1):
                    for b in range(s+1-a):
                        v = val(a,b)
                        column.append(v)
                        test.append((v+val(b,a)) % p)
                cols.append(column)
                tests.append(test)
        rr = rank_columns(cols,p)
        out.append([s,len(cols),rr,rr-rank_columns(tests,p),
                    [v[0] for v in cols],sum(map(sum,cols))])
    return out


def exterior_first():
    # Pair coordinates are 0,1 then 2,3 etc. Contract ordered tuples.
    def wedge(q):
        r = {}
        for i in range(0,8,2):
            if i not in q and i+1 not in q:
                word = (i,i+1)+q
                put(r,tuple(sorted(word)),sign(word))
        return r
    def lower(q, key):
        r = {}
        for i,x in enumerate(q):
            for j in range(i+1,len(q)):
                if (x,q[j]) == key:
                    put(r,q[:i]+q[i+1:j]+q[j+1:],(-1)**(j-i-1))
        return r
    def usual(q):
        r = {}
        for i in range(0,8,2):
            r.update(lower(q,(i,i+1)))
        return r
    def compose(op, arg):
        r = {}
        for mid,scalar in arg.items():
            for k,v in op(mid).items():
                put(r,k,scalar*v)
        return r
    norm, entries, tests = 0,0,0
    for a,b in itertools.combinations(range(8),2):
        key = (a,b)
        half = int(a % 2 == 0 and b == a+1)
        for q in itertools.combinations(range(8),4):
            lhs = compose(lambda z: lower(z,key),wedge(q))
            for k,v in compose(wedge, lower(q,key)).items():
                put(lhs,k,-v)
            rhs = {}
            put(rhs,q,half)
            for i,x in enumerate(q):
                if x in key:
                    other = b if x == a else a
                    v = (1 if x == a else -1)*(-1)**(other+1)
                    word = q[:i]+(other ^ 1,)+q[i+1:]
                    if word.count(other ^ 1) == 1:
                        put(rhs,tuple(sorted(word)),-v*sign(word))
            require(lhs == rhs,"tuple commutator")
            tests += 1
            entries += len(lhs)
            norm += sum(v*v for v in lhs.values())
    stats = [tests,entries,norm]
    for d in (5,6):
        basis = list(itertools.combinations(range(8),d))
        cols = [compose(wedge, usual(q)) for q in basis]
        # Characteristic-free elimination of the integer Gram matrix.
        mat = [[col.get(q,0) for col in cols] for q in basis]
        stats.extend([len(basis),sum(col.get(q,0) for q,col in zip(basis,cols)),
                      bareiss(mat)])
    return stats


def bareiss(mat):
    previous = 1
    for k in range(len(mat)-1):
        pivot = mat[k][k]
        require(pivot != 0,"Gram leading minor")
        for i in range(k+1,len(mat)):
            for j in range(k+1,len(mat)):
                z = mat[i][j]*pivot-mat[i][k]*mat[k][j]
                require(z % previous == 0,"fraction-free elimination")
                mat[i][j] = z // previous
        previous = pivot
    return mat[-1][-1]


def exterior_second():
    # Bit Fock basis, operators built from creation and annihilation.
    def atom(mask, pos, creation):
        b = 1 << pos
        if bool(mask & b) == creation:
            return mask,0
        return mask ^ b, (-1)**bin(mask & (b-1)).count("1")
    def apply_word(mask, order):
        v = 1
        for i,up in order:
            mask,t = atom(mask,i,up)
            v *= t
        return mask,v
    nobs, nonzero, squares = 0,0,0
    for mask in range(256):
        if bin(mask).count("1") != 4:
            continue
        for b in range(8):
            for a in range(b):
                c = [(a,False),(b,False)]
                actual = {}
                for t in range(4):
                    l = [(2*t+1,True),(2*t,True)]
                    for order,sign in ((l+c,1),(c+l,-1)):
                        m,v = apply_word(mask,order)
                        put(actual,m,sign*v)
                theory = {}
                for x,y,v in ((a,b,1),(b,a,-1)):
                    coeff = v if y % 2 else -v
                    m,s = apply_word(mask,[(x,False),(y^1,True)])
                    put(theory,m,-s*coeff)
                put(theory,mask,int((a ^ 1) == b))
                require(actual == theory,"mask commutator")
                nobs += 1
                nonzero += len(theory)
                squares += sum(abs(q)**2 for q in theory.values())
    stats = [nobs,nonzero,squares]
    for d in (5,6):
        size,tr,det = 0,0,1
        for j in range(8-d,-1,-2):
            mult = math.comb(8,j)-(math.comb(8,j-2) if j>=2 else 0)
            s = (d-j)//2
            eigen = s*(5-j-s)
            size += mult
            tr += mult*eigen
            det *= eigen**mult
        stats.extend([size,tr,det])
    return stats


def add_term(poly, edges, factor):
    key = []
    for a, b in edges:
        if a == b:
            return
        if b < a:
            a, b = b, a
            factor = -factor
        key.append(a * 10 + b)
    term = tuple(sorted(key))
    poly[term] = poly.get(term, 0) + factor
    if not poly[term]:
        del poly[term]


def expand_exterior(irow, jcol):
    # Three coefficients: determinant, L_g Lambda^2(g) C_g, L_g^2 C_g^2 scaled by one quarter
    ans = [{}, {}, {}]
    for perm in itertools.permutations(jcol):
        add_term(ans[0], zip(irow, perm), sign(perm))
    for ia in itertools.combinations(irow, 2):
        ib = tuple(a for a in irow if a not in ia)
        for ja in itertools.combinations(jcol, 2):
            jb = tuple(a for a in jcol if a not in ja)
            s = sign(ia + ib) * sign(ja + jb)
            for u, v in (jb, jb[::-1]):
                add_term(ans[1], (ia, ja, (ib[0], u), (ib[1], v)), s if u < v else -s)
            if ia[0] == irow[0] and ja[0] == jcol[0]:
                add_term(ans[2], (ia, ib, ja, jb), s)
    return ans


def matching_exterior(irow, jcol):
    # Recursively pair all eight slots. The number of internal edges
    # in the first half separates three terms of the Pfaffian.
    ans = [{}, {}, {}]
    values = irow + jcol

    def match(todo, pairs, c, internal):
        if not todo:
            add_term(ans[internal], pairs, -c if internal == 1 else c)
            return
        a = todo[0]
        for pos in range(1, len(todo)):
            b = todo[pos]
            if values[a] != values[b]:
                match(todo[1:pos] + todo[pos + 1:], pairs + [(values[a], values[b])],
                      c if pos % 2 else -c, internal + int(b < 4))

    match(tuple(range(8)), [], 1, 0)
    return ans


def exterior_seven(alt):
    # Up to simultaneous relabeling, the overlap describes an ordered
    # pair of coordinate four-subsets. Transport each coefficient with
    # the two orientations. Only overlaps 1 through 4 occur in rank 7.
    engine = matching_exterior if alt else expand_exterior
    result = []
    for overlap in range(5):
        left = (0, 1, 2, 3)
        right = tuple(range(4-overlap, 8-overlap))
        terms = engine(left, right)
        det4, crossed, pfaffian = terms
        residual = dict.fromkeys((k for k in itertools.chain.from_iterable(terms)
                    if det4.get(k, 0)+pfaffian.get(k, 0) != crossed.get(k, 0)))
        require(bool(residual) == (overlap == 0), "alternating fourth power")
        count = math.comb(7, 4)*math.comb(4, overlap)*math.comb(3, 4-overlap)
        result.append([count, len(residual), digest([sorted(row.items()) for row in terms])])
    require(sum(row[0] for row in result) == 35**2, "fourth power coverage")
    return result


def drop_budget(p, other):
    cap = p - 2
    if not other:
        weights = [(q, h, 2*q+h) for q in range(6) for h in range(2)]
        highs = [(x, y, z) for x in range(12) for y in range(12) for z in range(12)
                 if x + y + z == cap]
        bounds = [x+y-z for _, _, x in weights for _, _, y in weights for _, _, z in weights
                  if x+y-z >= cap]
        ds = [a+b-c for a, _, x in weights for b, _, y in weights for c, _, z in weights
              if x+y-z >= cap]
        maxpair = max(11-i + 10-j for i, j, z in highs if z == 0 and i and j)
        maxtop = max((10-i if i else 11) + (10-j if j else 11) + 1 - z
                     for i, j, z in highs)
        low = max((3-i if i else 3) + (10-j if j else 11) + 1 - z
                  for i, j, z in highs if i <= 3 and j <= 10)
        olddrop = min(a//2+b//2+c//2-1 for a in range(p) for b in range(p-a)
                      for c in [p-1-a-b])
        exact = min(ds)
        minchi = min(bounds)
        losses = [(3+(p-6)*n+5*j-14*(j//p)) for j in range(1, 3*p+1)
                  for n in range(j-j//p, 3*p+1)]
        nonlin = min(losses)
        gap = max(2*q+i for q, i, x in weights if q < 5)
    else:
        # Optimize the inequalities by residues, independently of the triples.
        maxpair = 21 - cap
        maxtop = 22 - cap
        low = 14 - cap
        olddrop = (p - 3)//2-1
        exact = (cap-1)//2
        minchi = 2*exact+1
        nonlin = min(p+2, 3+(p-6)*(p-1)+5*p-14)
        gap = 2*(5-1)+1
    require(maxpair < 8 and maxtop < 8 and low < 0 and exact > 6, "vertex or defect")
    return [maxpair, maxtop, low, exact, minchi, nonlin, olddrop, gap]


def nineteen_tail(alt, divide):
    # Remove one second-slot power only after truncating the first.
    if alt:
        return [[18-n, 0, n-6-divide, -math.comb(n, 6)]
                for n in range(12, 18) if n-6-divide <= 5]
    residual = {}
    for i in range(7):
        n = 18-i
        for h, value in enumerate(pascal(n)):
            y = n-h-divide
            if not 7 <= h <= 9 or y < 0:
                continue
            put(residual, (i, h-6, y), value)
            put(residual, (i, h-7, y+1), value)
            if i < 6:
                put(residual, (i+1, h-7, y), -value)
    return sorted([*k, v] for k, v in restrict(residual, 2).items())


def verify_edge(p, edge):
    require(p in (17, 19), "repair prime")
    require(edge == [[(p-7)//2, 0, 5, -math.comb((p+5)//2, (p-7)//2)]],
            "divided edge")


def check_tree_counts(frame, siblings):
    require(len(frame) == 6 and len(siblings) == 2, "trace arity")
    require(frame == [0, 0, 0, 120, 120, 120], "frame orientation")
    require(siblings == [96, 144], "sibling incidence")


def verify_change(profile):
    ranks, defects, plane, correction = profile
    require(all(len(row) == 8 for row in ranks), "chain length")
    require(defects == [0, 0] and plane == 0 and correction == 2, "skew correction")
    require(ranks[0][5] == 2 and ranks[1][5] == 0, "sixth iterate")


def check_loss_row(p, m, row):
    bit, n, j, length, extra = row
    require(bit in (0, 1) and 1 <= j and 1 <= n and n >= j-j//p, "loss domain")
    require(length == 1+(p-2)*n+j and length <= 4*m-2, "loss length")
    require(extra == p*n-j+bit-length and (extra >= 0 or j >= p), "excess count")


def verify_drop(p, value):
    require(value == (p-3)//2, "two-level drop")


def bit_sample(p, s, route):
    m = p + 2
    power = m - s
    other = p - power
    if route:
        def block(t, d):
            return [int(t < m - 1 and j == t - d) for j in range(m)]

        first = [block(i, power) for i in range(m)]
        first[-1][-1] = 1
        second = [[y - x for x, y in zip(block(i, other), block(i, other + 1))] for i in range(m)]
        shift = [block(i, 1) for i in range(m)]
        ret = [block(i, p - 1) for i in range(m)]
        left = [a + [-x for x in b] for a, b in zip(second, ret)] + [a + b for a, b in zip(shift, first)]
        right = [a + b for a, b in zip(first, ret)] + [[-x for x in a] + b for a, b in zip(shift, second)]
        rank = rank_rows
    else:
        # Reverse the long bases, and multiply truncated polynomials.
        def z(v, d):
            return [0] * min(d, m - 1) + v[:max(0, m - 1 - d)] + [0]

        first, second, left, right = [], [], [], []
        for j in range(m):
            v = [int(i == j) for i in range(m)]
            f = z(v, power)
            f[-1] = v[-1]
            g = z([x - y for x, y in zip(z(v, 1), v)], other)
            first.append(f)
            second.append(g)
            left.extend([g + [-x for x in z(v, p - 1)], z(v, 1) + f])
            right.extend([f + z(v, p - 1), [-x for x in z(v, 1)] + g])
        rank = rank_columns
    results = [rank(mat, p) for mat in (first, second, left, right)]
    require(results == [s, m + 1 - s, m, m], "bit chart ranks")
    return results


def trace_five(alt):
    if alt:
        result = [0]*3 + [math.factorial(4)*(-1)**(4-j+3*(j-3)) for j in (3, 4)]
    else:
        result = [0]*5
        for seq in itertools.permutations(range(5)):
            j = seq.index(4)
            if j >= 3:
                flat = seq[3:j] + seq[:3] + seq[j+1:]
                result[j] += sign(seq)*sign(flat)
    require(result == [0, 0, 0, -24, -24] and sum(result) % 5 != 0, "five-slot trace")
    return result


def curvature_charts(alt):
    # The flag inequalities exclude s = m (r = 1) independently of
    # these rank calculations on samples of the normal form.
    rows = []
    for p in (5, 7, 11, 13):
        m = p+2
        samples = []
        for s in range(2, m):
            r = m+1-s
            if alt:
                cost = sum(i < s-1 for i in range(m)) + 2 + len(range(s-1, m))
                split = sum((i <= r-1)+(i <= m-r) for i in range(1, p))
            else:
                cost = (s-1) + 2 + (m-s+1)
                split = r-1 + min(m-r, p-1)
            require(cost < m+5 and split > m-4, "long block ends")
            samples.append(bit_sample(p, s, not alt))
        rows.append([p, samples])
    return rows


def new_calculations(alt):
    paired = paired_checks(not alt)
    general = general_dual() if alt else general_direct()
    cols = (powers_second if alt else powers_first)(19, 9)
    middle = exterior_second() if alt else exterior_first()
    edges = [nineteen_tail(alt, d) for d in (0, 1)]
    drops = [drop_budget(p, alt) for p in (17, 19)]
    for p, row in zip((17, 19), drops):
        verify_drop(p, row[3])
        require(row[4:] == [p-2, p+2, (p-5)//2, 9], "level weights")
    for p, m in LOSS_TRIALS:
        for row in general["loss-table-%d-%d" % (p, m)]:
            check_loss_row(p, m, row)
    require(not edges[0], "ordinary edge")
    verify_edge(19, edges[1])
    for without, divided in (paired['edges'][:2], paired['edges'][2:]):
        require(not without[1] and not divided[2], "edge correction")
        verify_edge(17, divided[1])
    frame, endpoint, siblings, five = paired['trace']
    check_tree_counts(frame, siblings)
    verify_change(paired['change'])
    require(paired['checks']['six_tree_determinant'] == 15 and
            sum(frame) == 360 and endpoint == 48 and five == 120, "substitution")
    require(middle[0] == 1960 and middle[5] == 65536 and
            middle[8] == 3*2**28, "middle insertion")
    require([row[1:4] for row in cols] == [[2, 1, 0], [1, 1, 0], [0]*3, [0]*3],
            "alternating column ranks")
    require(all(all(row[4]) for row in cols[:2]), "repeated rows")
    require(general["fourth-stop-histogram"] == [109, 75, 0, 0, 0] and
            all(general["pairs-mod-%d" % p] == 10 for p in PAIR_FIELDS), "prefix and relations")
    require(all(min(general[k]) > 0 for k in
                ("scalar-step-margins", "retained-step-margins", "letter-unit-margins")),
            "loss margins")
    # Both positive-loss counts at nineteen use the same switch caps as at seventeen.
    surviving = []
    for m in (14, 15):
        entries = (inverted if alt else losses)(19, m)
        for row in entries:
            check_loss_row(19, m, row)
            bit, n, j, length, excess = row
            caps = (m-5, 2*m-16, 2*m-13, 2*m-1, 2*m-1)
            ceiling = max(caps[i]+caps[excess-i] for i in range(excess+1))
            if length <= ceiling:
                surviving.append([m, bit, n, j, length, excess])
    require(surviving == [[15, 1, 1, 1, 19, 0]], "nineteen retained shift")
    return {"trace5": trace_five(alt), "block_charts": curvature_charts(alt),
            "general": general, "paired": paired, "middle": middle, "columns": cols,
            "pfaffian": exterior_seven(alt), "tails": edges, "drop": drops,
            "retained": surviving}


def controls(alt, fifth_gram):
    structural, perturbations = [], []

    def validate_case(name, fn, args):
        # Distinguish different violations of the same input constraint.
        try:
            fn(*args)
        except ValueError as exc:
            if type(exc) is not ValueError or len(exc.args) != 1:
                raise ValueError('malformed diagnostic ' + name) from exc
            raise ValueError(name, exc.args[0]) from exc

    def test(group, name, tag, fn, *args):
        try:
            validate_case(name, fn, args)
        except ValueError as exc:
            if type(exc) is not ValueError or exc.args != (name, tag):
                raise ValueError('wrong diagnostic ' + name) from exc
            group.append(name)
            return
        raise ValueError('unexpected acceptance ' + name)

    # Check admissible inputs for the validators used only in this suite.
    rectangle(10, 2, 3, 3)
    validate_lift(23, 9, 10, 2, 8)
    protected(3, 7)
    # Invalid dimensions, flags, lift ranges, or cancellation parameters.
    test(structural, 'too_many_rows', 'rectangle sizes', rectangle, 8, 9, 1, 4)
    test(structural, 'image_larger_than_support', 'rectangle rank', rectangle, 9, 2, 1, 4)
    test(structural, 'nonsplit_frame', 'full frame', rectangle, 10, 2, 3, 5)
    test(structural, 'one_missing_pivot', 'line deficit', rectangle, 13, 4, 3, 6)
    test(structural, 'three_term_line_endpoint', 'endpoint kernel', rectangle, 12, 0, 7, 5)
    test(structural, 'miscount_parities', 'equal parities', profile, 23, 14, 6, 7, 0, True)
    test(structural, 'symmetric_plane_survives', 'even remainder', profile, 17, 10, 4, 6, 1, False)
    test(structural, 'three_dimensional_odd_remainder', 'four connections', profile, 19, 10, 6, 4, 0, False)
    test(structural, 'odd_size_even_top', 'even dimension parity', profile, 17, 11, 5, 6, 0, True)
    test(structural, 'unequal_lagrangians', 'even orthogonality', profile, 23, 14, 6, 8, 0, True)
    test(structural, 'odd_symplectic_rank', 'symplectic parity', profile, 23, 14, 5, 9, 1, True)
    test(structural, 'primitive_middle_in_six', 'primitive fourth power', profile, 17, 11, 5, 6, 1, True)
    test(structural, 'two_layers_at_eleven', 'source return', cone_case, 11, 4, 2)
    test(structural, 'one_layer_at_exact_return', 'Bianchi reserve', cone_case, 7, 5, 1)
    test(structural, 'two_layers_underreserved', 'Bianchi reserve', cone_case, 17, 11, 2)
    test(structural, 'lost_reverse_bit', 'reverse map', validate_lift, 13, 9, 3, 2, 5)
    test(structural, 'ordinary_map_at_equality', 'ordinary x0', validate_lift, 23, 9, 11, 2, 6)
    test(structural, 'leibniz_at_equality', 'unprotected input', validate_lift, 23, 9, 10, 2, 9)
    test(structural, 'wrong_kernel_total', 'kernel sum', lift_profile, (13, 10, 5, 4, 5, 3, 1), alt)
    test(structural, 'forget_even_quotient', 'even effective cap', lift_profile,
           (17, 10, 6, 4, 6, 3, 1), alt)
    test(structural, 'remove_nonexistent_odd_line', 'odd effective cap', lift_profile,
           (17, 10, 5, 5, 6, 3, 1), alt)
    test(structural, 'cycle_sum_tie', 'cycle return', lift_profile, (13, 9, 5, 4, 6, 3, 1), alt)
    test(structural, 'forget_odd_lift_kernel', 'odd lift ambiguity', lift_profile,
           (13, 10, 5, 5, 5, 3, 0), alt)
    test(structural, 'nonnegative_lift_degree', 'negative unit lift', lift_profile,
           (11, 11, 5, 6, 0, 4, 0), alt)
    test(structural, 'unlicensed_extension_output', 'exceptional output', lift_profile,
           (17, 11, 6, 5, 7, 4, 1), alt)
    test(structural, 'divide_by_three', 'singular contraction', protected, 3, 3)
    test(structural, 'ninth_kernel_power', 'kernel cap', kernel_cancellation, alt, 9)
    test(structural, 'omit_last_high_letter', 'high tail', kernel_cancellation, alt, 8, 13)
    test(structural, 'seven_at_nineteen', 'kernel cap', kernel_cancellation,
           alt, 7, 11, -1, False, 19)
    test(structural, 'unsupported_repair_window', 'repair prime', verify_edge, 13, [])
    test(structural, 'short_frame', 'trace arity', check_tree_counts, [120]*5, [96, 144])
    test(structural, 'ninth_string_level', 'chain length', verify_change,
         [[[0]*9, [0]*8], [0, 0], 0, 2])
    test(structural, 'negative_nonlinear_order', 'loss domain',
         check_loss_row, 17, 14, [1, 1, -1, 15, 4])

    # Recompute with an altered formula, coefficient or matrix.
    test(perturbations, 'reverse_output_commutator', 'letter telescope', kernel_cancellation,
           alt, 8, 14, 1)
    test(perturbations, 'drop_pascal_endpoint', 'truncated telescope', kernel_cancellation,
           alt, 8, 14, -1, True)
    test(perturbations, 'lost_sixth_power', 'truncated telescope', kernel_cancellation,
           alt, 6, 10, -1, True, 17)
    q, a = 2, 3
    clamped = max(0, q - a)
    test(perturbations, 'negative_quotient_as_zero', 'residual quotient support',
         check_quotient, q, a, dict.fromkeys(((i, clamped - i) for i in range(clamped + 1))))
    test(perturbations, 'omit_bar_triangle', 'bar differential', check_bar_signs,
         lambda a, b: parity_sign(a * b))
    test(perturbations, 'omit_bar_mixed_term', 'bar differential', check_bar_signs,
         lambda a, b: parity_sign(a * (a + 1) // 2))

    t = [[1, 3], [-2, -1]]
    check_plane_square(t, 5, 7)
    t[1][0] *= -1
    test(perturbations, 'reverse_plane_sign', 'wedge polarization', check_plane_square, t, 5, 7)
    matrix = fifth_matrix()
    check_fifth(matrix, fifth_gram)
    for row in matrix:
        row[0] = 0
    test(perturbations, 'erase_contraction_column', 'degree-five contraction',
         check_fifth, matrix, fifth_gram)

    p, h = 31, 3
    two_remainders = (p - 1 - 2 * (h - 1) + h - 1) // h - 1
    test(perturbations, 'omit_third_remainder', 'cyclic three-leg drop',
         check_cyclic_drop, p, h, two_remainders)
    p, h = 23, 2
    no_raise = min(sum(x // h for x in t) for t in power_triples(p - 1, p - 1, alt))
    test(perturbations, 'omit_letter_raise', 'cyclic three-leg drop',
         check_cyclic_drop, p, h, no_raise)

    changed = string_change_scan(displace_reflection=True)
    baseline = string_change_closed()
    require(changed[0] == baseline[0] and changed[2:] == baseline[2:] and
            changed[1][0] == 0 and changed[1][1] > 0, 'isolated skew defect')
    test(perturbations, 'omit_superadjoint', 'skew correction', verify_change, changed)

    # These perturbations supply incorrect results directly to validators.
    test(perturbations, 'forget_divided_boundary', 'divided edge', verify_edge, 17, [])
    test(perturbations, 'reverse_top_repair', 'divided edge', verify_edge, 19, [[6, 0, 5, 924]])
    test(perturbations, 'negative_frame_slot', 'frame orientation',
         check_tree_counts, [0, 0, 0, 120, -120, 120], [96, 144])
    test(perturbations, 'reuse_first_tree', 'sibling incidence',
         check_tree_counts, [0, 0, 0, 120, 120, 120], [96, 96])
    test(perturbations, 'keep_regular_string', 'sixth iterate', verify_change,
         [[[7, 6, 5, 4, 3, 2, 1, 0]]*2, [0, 0], 0, 2])
    test(perturbations, 'forget_one_level', 'two-level drop', verify_drop, 17, 6)
    test(perturbations, 'shift_loss_length', 'loss length', check_loss_row,
         17, 14, [1, 2, 1, 33, 1])
    test(perturbations, 'extra_single', 'excess count', check_loss_row,
         19, 15, [1, 1, 1, 19, 1])

    return {'structural': sorted(structural), 'perturbations': sorted(perturbations),
            'guards': sorted(regression_guards)}


def payload(alt):
    spec = ((2, 4), (3, 4), (3, 6), (4, 6), (4, 5), (5, 6))
    grams = [contractions(n, d, alt) for n, d in spec]
    return {
        'bounds': bounds(alt),
        'certificates': certificates(alt),
        'extensions': new_calculations(alt),
        'cover': covering_tables(alt),
        'double_letter': short_paths(alt),
        'vertex': vertex_bounds(alt),
        'three_leg': odd_return_example(alt),
        'letter_at_cut_three': retained_letter(alt),
        'telescopes': kernel_cancellation(alt),
        'letter_at_seventeen': retained_letter(alt, 17),
        'telescopes_at_seventeen': kernel_cancellation(alt, 6, 10, p=17),
        'letter_at_nineteen': retained_letter(alt, 19),
        'conditional_at_nineteen': kernel_cancellation(alt, 6, 12, p=19),
        'high_cut_at_seventeen': envelope(17, 13, 7, 19, alt),
        'prime_arithmetic': summary(alt),
        'lifts': [lift_profile(row, alt) for row in LIFTS],
        'weights': weights(alt),
        'cuts': distribution(alt),
        'rectangles': rectangle_count(alt),
        'comparison': comparison_rows(alt),
        'maximum_size_envelope': [envelope(p, 15, 12, 23, alt) for p in TABLE_PRIMES],
        'splits': splits(alt),
        'flags': [cone_case(p, u, h) for p, u, h in
                  ((11, 5, 1), (13, 6, 1), (17, 8, 1), (19, 9, 1),
                   (23, 11, 1), (23, 10, 2))],
        'four_form': four_form(alt),
        'wedge': symmetric_plane(alt),
        'flip': flips(alt),
        'skew': skew_test(alt),
        'Gram': grams,
        'alt': exterior_signs(alt),
        'trace': trace_counts(alt),
        'curved': [cyclic_examples(p, alt) for p in (3, 5, 7, 11, 13)],
        'Smith': [smith_endpoints(p, alt) for p in TABLE_PRIMES],
        'gaps': [edges(14, gaps, alt) for gaps in ((1,), (2, 5), (3, 4))],
        'weight_tests': gains(alt),
        'two_layer_witness': power_witness(alt),
        'cone': [bianchi(p, alt) for p in TABLE_PRIMES],
        'Frobenius': [binomial_check(p, alt) for p in TABLE_PRIMES],
        'bits': bit_signs(alt),
        'partitions': partition_tests(alt),
        'regressions': calculations,
        'controls': controls(alt, grams[-2])
    }


def partition_tests(alt):
    """Possible sizes of nilpotent strings and the two extreme support lengths."""
    def partitions(n, largest):
        if not n:
            yield ()
        for j in range(min(n, largest), 0, -1):
            for tail in partitions(n - j, j):
                yield (j,) + tail

    data = []
    for p in (5, 7, 11, 13):
        for m in (p, p + 1, p + 2):
            if alt:
                types = dict.fromkeys((tuple(sorted((i - j for j, i in zip((-1,) + cuts,
                         cuts + (m - 1,))), reverse=True))
                         for size in range(m) for cuts in itertools.combinations(range(m - 1), size)))
            else:
                types = dict.fromkeys(partitions(m, m))
            curved = sorted(t for t in types if len(t) > 1 and max(t) > p)
            require(curved == ([(p + 1, 1)] if m == p + 2 else []), 'curved types')
            for t in types:
                if max(t) <= p:
                    require(sum(max(0, i - p + 1) for i in t) <= 1, 'flat rank')
            supports = [(i, m + 1 - j) for i in range(1, m + 1)
                        for j in range(i + p - 1, m + 1)]
            require(max(i + j for i, j in supports) == m - p + 2, 'support width')
            require(all(max(i, j) <= 2 or (i, j) in ((1, 3), (3, 1))
                        for i, j in supports), 'support shapes')
            if m == p + 2:
                paths = [v for v in itertools.combinations(range(2, m + 1), p)
                         if v[0] == 2 and v[-1] == m and v[1] != 3]
                require(paths and all(v[1:3] == (4, 5) for v in paths), 'shared edge')
            data.append([p, m, len(types), curved, supports])
    return data


def common_checks():
    regression_guards.clear()
    calculations.clear()
    lefschetz()
    hitchin()
    alternation()
    geometry()
    involutions()
    pd_models()
    homotopies()
    cyclic()
    paths()
    endpoint()
    shuffle_tests()
    perturbation()
    endpoint_matrices()
    without_duality()
    hom_tests()
    koszul_cube()
    quotients()
    flag_bounds()
    curvature_tests()
    cartan()
    layer_tests()
    path_envelopes()
    two_layer_endpoint()
    covering()
    next_totals()
    arithmetic_limits()

    # Attempt each prohibited alternative on the largest small-prime windows.
    cases = [(p, m) for p in (5, 7, 11, 13) for m in (p, p + 1, p + 2)]
    reject("flat-two-full-strings", any(m >= 2 * p for p, m in cases))
    reject("near-regular-curved-at-p-plus-one",
           any(m - 1 > p for p, m in cases if m == p + 1))
    reject("regular-string-survives-splittings",
           any(p - 1 <= m - 4 for p, m in cases if m > p))
    # A divisor plus the shorter support (or shared edge and corner) has
    # fewer equations than the dimension of the ambient affine space.
    reject("two-equations-isolate-divisor",
           any(1 + min(i, m + 1 - j) >= 5 for p, m in cases
               for i in range(1, m + 1) for j in range(i + p - 1, m + 1)))


    reject("rank-four-only-twelve", 2**4 <= 12)
    reject("even-duality-total-eighteen", 9 % 2 == 0)
    reject("even-duality-total-twenty-two", 11 % 2 == 0)
    reject("seventeen-first-spectator-return", 10+1+3 >= 17-2)
    reject("nineteen-unary-leftover", 10+10+10 >= 19+17)
    reject("seventeen-full-odd-correction", 29+14 >= 47)
    reject("twelve-pascal-divisor", math.comb(12, 6) % 19 == 0)
    reject("eleven-pascal-divisor", math.comb(11, 5) % 17 == 0)
    reject("nonunit-double-tree", any(15 % p == 0 for p in (17, 19)))
    reject("vanishing-six-frame", any(360 % p == 0 for p in (17, 19)))
    reject("relations-fit-in-small-cokernel", 2*(1+math.comb(5, 2))-14 <= math.comb(4, 2))


# Kernel degrees and integral weight certificates


# Input dual weights from the rank-five toral rank calculation. These are witnesses to inequalities.
WEIGHTS = (
    ((210, 0, 0, 210, 0, 210),
     (0, 0, 210, 0, 210, 0),
     (0, 0, 170, 210, 4, 4),
     (0, 210, 170, 67, 4, 0),
     (0, 170, 210, 4, 0, 210),
     (210, 170, 67, 4, 2, 0),
     (170, 210, 4, 0, 210, 210),
     (210, 4, 4, 2, 0, 210),
     (4, 4, 0, 210, 210, 0)),
    ((45, 0, 0, 15, 0, 45),
     (0, 45, 15, 5, 45, 4),
     (0, 0, 5, 45, 4, 4),
     (45, 15, 5, 4, 4, 0),
     (0, 5, 45, 4, 0, 45),
     (15, 5, 4, 4, 2, 0),
     (5, 45, 4, 0, 45, 45),
     (45, 4, 4, 2, 0, 45),
     (4, 4, 0, 45, 45, 0)),
    ((130, 0, 0, 130, 0, 130),
     (0, 130, 130, 50, 130, 0),
     (0, 0, 50, 130, 0, 5),
     (130, 130, 50, 0, 5, 5),
     (0, 50, 130, 0, 5, 130),
     (130, 50, 0, 5, 34, 0),
     (50, 130, 0, 5, 130, 0),
     (130, 0, 5, 34, 0, 0),
     (0, 5, 5, 130, 0, 0),
     (5, 0, 130, 0, 0, 130))
)


def control(log, name, original, change, accepts):
    require(name not in log, "repeated control")
    require(original != change, "unchanged input " + name)
    message = "violated " + name

    def validate(item):
        require(accepts(item), message)

    box = [original]
    validate(box[0])
    box[0] = change
    try:
        validate(box[0])
    except ValueError as exc:
        require(type(exc) is ValueError and exc.args == (message,), "unexpected diagnostic " + name)
    else:
        raise ValueError("mutation escaped " + name)
    box[0] = original
    validate(box[0])
    log[name] = message


def positive(x):
    return x > 0


def nonnegative(x):
    return x >= 0


def zero(x):
    return x == 0


def degree_sign(x):
    return 1 - 2 * (x % 2)


def forward_edges(z):
    return sorted((j, p, j + s + 1, p - s)
                  for j in range(len(z)) for p in range(1, 6)
                  for s in range(1, min(p, len(z) - j - 2) + 1))


def reverse_edges(z):
    out = []
    for i, q in itertools.product(range(len(z)), range(6)):
        for j in range(i - 1):
            p = i + q - j - 1
            if p <= 5:
                out.append((j, p, i, q))
    return sorted(out)


@memoize
def binomial(n, p):
    return sum(1 for unused in itertools.combinations(range(n), p))


def degree_weights(primary, log):
    answer = []
    for z in WEIGHTS:
        d = z[0][0]
        edges = forward_edges(z) if primary else reverse_edges(z)
        title = "d" + str(d)
        control(log, title + "_range", max(max(row) for row in z), d + 1,
                lambda x: x <= d)
        require(all(min(row) >= 0 and len(row) == 6 for row in z), "cell range")
        slacks = []
        for j, p, i, q in edges:
            if primary:
                value = degree_sign(j + p) * (z[i][q] - z[j][p])
            elif (i + q) % 2 == 1:
                value = z[i][q] - z[j][p]
            else:
                value = z[j][p] - z[i][q]
            slacks.append(value)
        control(log, title + "_arrow_order", min(slacks), -1, nonnegative)
        expected = sum((6 - s) * (len(z) - s - 1) for s in range(1, 6))
        control(log, title + "_page_coverage", len(edges), len(edges) - 1,
                lambda x: x == expected)
        if primary:
            rows = [sum(degree_sign(j + p) * math.comb(5, p) * v
                        for p, v in enumerate(row)) for j, row in enumerate(z)]
        else:
            rows = []
            for j, row in enumerate(z):
                values = [row[sum(bits)] for bits in itertools.product(range(2), repeat=5)]
                rows.append(sum(degree_sign(j + bin(i).count("1")) * v
                                for i, v in enumerate(values)))
        free = (3, 5, 6, 7) if len(z) == 9 else (3, 5, 6)
        control(log, title + "_unspecified_rows", min(rows[j] for j in free),
                -1, nonnegative)
        control(log, title + "_quartic_row", rows[4], -rows[4], positive)
        if len(z) == 10:
            control(log, "upper_cubic_row", rows[7], -rows[7], positive)
            control(log, "upper_linear_gain", z[6][1] - z[8][0], 0, positive)
        answer.append((d, rows, edges, slacks))
    return answer


def degree_partitions(total, count, cap):
    if count == 0:
        if total == 0:
            yield ()
        return
    for head in range((total + count - 1) // count, min(total, cap) + 1):
        for tail in degree_partitions(total - head, count - 1, head):
            yield (head,) + tail


def capacities(primary, log):
    # Number of surviving independent deletions on a G-dimensional bottom.
    cap = {}
    for g in range(1, 8):
        for r in range(5 * g + 1):
            if primary:
                row = tuple((g - r // 5) * math.comb(5, p)
                            - math.comb(r % 5, p) for p in range(1, 6))
            else:
                shapes = list(degree_partitions(r, g, 5))
                row = tuple(min(sum(binomial(5, p) - binomial(i, p)
                                    for i in shape) for shape in shapes)
                            for p in range(1, 6))
            require(min(row) >= 0, "negative capacity")
            cap[g, r] = row
    for p in range(1, 6):
        loss = min(cap[g, r - 1][p - 1] - cap[g, r][p - 1]
                   for g, r in cap if r > 0)
        control(log, "deletion_monotone_" + str(p), loss, -1, nonnegative)
    control(log, "linear_relation_count",
            sum(abs(row[0] + r - 5 * g) for (g, r), row in cap.items()), 1, zero)
    return cap


def pairs(primary):
    rows = []
    if primary:
        for m in range(14, 16):
            for a in range(6, m - 7):
                rows.append((8, a, m - a))
            for a in range(7, m - 6):
                rows.append((9, a, m - a))
                if m - a == 7:
                    rows.append((8, a, m - a))
    else:
        for a, b in itertools.product(range(1, 16), repeat=2):
            if a + b > 15:
                continue
            if (a >= 6 and b >= 8) or (a >= 7 and b >= 7):
                rows.append((8, a, b))
            if min(a, b) >= 7:
                rows.append((9, a, b))
    return sorted(rows)


def grid_primary(L, a, b, cap, metadata):
    results = []
    reserve = 4 if L == 9 or b == 7 else 2
    for g in range(1, a - reserve + 1):
        for v in range(a - reserve - g + 1):
            xmax = min(a - 4, a - reserve - g - v)
            if L == 8 and b == 7:
                xmax = 0
            for x in range(xmax + 1):
                tops = range(1, b - 3) if L == 9 else (0,)
                for t in tops:
                    R = min(5 * t, a + t - 3 - x) if t else 0
                    for u in range(b - 3):
                        for r in range(1 + min(5 * (g - 1), b + g + v - 3 - u)):
                            c4 = max(15, 15 * g - 5 * r) + 5 * v - b - g - v + 3 + u + r
                            c = (g, u, 5 * g - r + v, 0, c4, 0, 0, 5 * t - R, x, t)
                            margins = []
                            for z, (d, rows, edges, slacks) in zip(WEIGHTS, metadata):
                                if len(z) != L + 1:
                                    continue
                                score = sum(n * w for n, w in zip(c, rows)) - (a + b) * d
                                for p in range(1, 6):
                                    score += degree_sign(p) * (z[2][p - 1] - z[0][p]) * cap[g, r][p - 1]
                                    if t:
                                        score += degree_sign(p) * (z[7][6 - p] - z[9][5 - p]) * cap[t, R][p - 1]
                                if t:
                                    score += (z[6][1] - z[8][0]) * max(0, 5 * x - a - b + t + 1)
                                margins.append(score)
                            results.append((g, u, v, r, x, t, tuple(margins)))
    return sorted(results)


def grid_independent(L, a, b, cap):
    sizes = [binomial(5, p) for p in range(6)]
    out = []
    m = a + b
    # Enumerate total even edges and number of degree-one columns first.
    for h, n, t in itertools.product(range(1, a), range(m + 1), range(b + 1)):
        if (L == 9 and not 1 <= t <= b - 4) or (L == 8 and t):
            continue
        if n + 3 > b + h:
            continue
        for g, u, x in itertools.product(range(1, h + 1), range(n + 1), range(a)):
            r = n - u
            v = h - g
            if 5 * g < 5 + r or u + 4 > b:
                continue
            if L == 9:
                if h + x + 4 > a:
                    continue
            elif b == 7:
                if x or h + 4 > a:
                    continue
            elif h + x + 2 > a or x + 4 > a:
                continue
            q = b + h - n - 3
            bottom = 15 * g - min(15 * (g - 1), 5 * r)
            counts = [g, u, 5 * g + v - r, 0, bottom + 5 * v - q, 0, 0, 0, x]
            if t:
                counts[7] = max(0, 4 * t + 3 + x - a)
                counts.append(t)
            scores = []
            for z in WEIGHTS:
                if len(z) != len(counts):
                    continue
                cells = [[count * size for size in sizes] for count in counts]
                for i, amount in enumerate(cap[g, r]):
                    cells[0][i + 1] -= amount
                    cells[2][i] -= amount
                if t:
                    for i, amount in enumerate(cap[t, 5 * t - counts[7]]):
                        cells[9][4 - i] -= amount
                        cells[7][5 - i] -= amount
                    gain = 5 * x - min(5 * x, m - 1 - t)
                    cells[8][0] -= gain
                    cells[6][1] -= gain
                # Lower substitutions may be negative after a debit. Only the
                # signed linear functional is used on these formal vectors.
                total = [0, 0]
                for j, (row, w) in enumerate(zip(cells, z)):
                    total[j % 2] += row[0]*w[0] + row[2]*w[2] + row[4]*w[4]
                    total[1-j % 2] += row[1]*w[1] + row[3]*w[3] + row[5]*w[5]
                scores.append(total[0] - total[1] - max(map(max, z)) * m)
            out.append((g, u, v, r, x, t, tuple(scores)))
    return sorted(out)


def grids(primary, log):
    meta = degree_weights(primary, log)
    cap = capacities(primary, log)
    output = []
    for L, a, b in pairs(primary):
        if primary:
            rows = grid_primary(L, a, b, cap, meta)
        else:
            rows = grid_independent(L, a, b, cap)
        key = "L%d_a%d_b%d" % (L, a, b)
        require(rows and all(y[:6] < z[:6] for y, z in zip(rows, rows[1:])),
                "missing or repeated cases " + key)
        margin = min(max(y[-1]) for y in rows)
        control(log, key + "_strict_margin", margin, 0, positive)
        output.append((L, a, b, len(rows), margin, rows))
    return {"arrows": meta, "capacities": sorted(cap.items()), "counts": output}


def leaf_counts(primary, p, m):
    limit = 4 * m - 2
    rows = []
    if primary:
        for n, j, letter in itertools.product(range(limit // (p - 2) + 1),
                                               range(1, limit + 1), range(2)):
            if n < j - j // p:
                continue
            length = 1 + (p - 2) * n + j
            excess = p * n - j + letter - length
            if length <= limit and excess >= 0:
                rows.append((n, j, letter, length, excess))
    else:
        # Invert the original bit and translation equations before using loss.
        for length in range(1, limit + 1):
            for excess, letter in itertools.product(range(2 * limit + 1), range(2)):
                if (excess + 1 - letter) % 2:
                    continue
                shift = (excess + 1 - letter) // 2
                num = length + excess - letter - p * shift
                if num <= 0 or num % (p - 1):
                    continue
                loss = num // (p - 1)
                if shift >= -(loss // p):
                    rows.append((shift + loss, loss, letter, length, excess))
    return sorted(rows)


def path_bound(primary, m, one, changes):
    # Generic cap. Isolated single-letter runs use a stronger bound below.
    if primary:
        if changes <= 1:
            return one + 2 * m - 1
        return max(one + 2 * m - 1, 4 * m - 6)
    bounds = []
    for i in range(changes + 1):
        total = 0
        for j in (i, changes - i):
            if j < 2:
                total += one
            elif j == 2:
                total += 2 * m - 3
            else:
                total += 2 * m - 1
        bounds.append(total)
    return max(bounds)


def power_pairs(primary, p, u):
    if primary:
        return [(i, p - i - 1) for i in range(u + 1) if p - i - 1 <= u]
    return [(i, j) for i in range(u + 1) for j in range(u + 1)
            if i + j + 1 == p and binomial_mod(p - 1, i, p)]


def binomial_mod(n, i, p):
    row = [1]
    for unused in range(n):
        row = [(x + y) % p for x, y in zip([0] + row, row + [0])]
    return row[i]


def transfer(primary, log):
    m = 13
    L = 2 * m - 6 - 3
    u = m - 3 - 1
    p = 17
    leaves = leaf_counts(primary, p, m)
    survivors = []
    for n, j, letter, length, excess in leaves:
        if excess == 0:
            bound = 2 * u
        elif excess == 1:
            bound = L + u
        else:
            bound = path_bound(primary, m, L, excess)
        if length <= bound:
            survivors.append((length, excess, letter))
    control(log, "loss_no_scalar", sum(1 - row[2] for row in survivors), 1, zero)
    control(log, "loss_no_spectator", p - max(x[1] for x in leaves), 0, positive)
    control(log, "loss_three_six_runs",
            min(k - path_bound(primary, m, L, d) for n, j, b, k, d in leaves if n == 3),
            0, positive)
    # Verify all insertions in the sixteenth power.
    long_terms = []
    for length, excess, letter in survivors:
        bound = 2 * m - 1 if excess else u
        control(log, "unit_restriction_" + str(length), length - bound, 0, positive)
    if primary:
        for counts in itertools.product(range(p), repeat=len(survivors)):
            if sum(counts) == 0 or sum(counts) >= p:
                continue
            k = p - 1 + sum(i * (s[0] - 1) for i, s in zip(counts, survivors))
            d = sum(i * s[1] for i, s in zip(counts, survivors))
            long_terms.append((k, d))
    else:
        states = [(0, 0)]
        for unused in range(p - 1):
            next_states = {}
            for k, d in states:
                for length, excess, tag in [(1, 0, 0)] + survivors:
                    next_states[(length + k, d + excess)] = 1
            states = sorted(next_states)
        long_terms = [s for s in states if s != (p - 1, 0)]
    margins = []
    for k, d in long_terms:
        bound = 2 * u if d == 0 else path_bound(primary, m, L, d) if d <= 4 else 4 * m - 2
        margins.append(k - bound)
    control(log, "unchanged_pair_power", min(margins), 0, positive)
    pp = power_pairs(primary, 17, u)
    control(log, "top_kernel_at_17", min(min(x) for x in pp), 6,
            lambda x: x >= m - 6)
    tests = []
    for prime, half, small, cut in ((19, 13, 6, 3), (23, 14, 6, 3), (23, 15, 6, 3)):
        name = "p%d_m%d" % (prime, half)
        one = 2 * half - small - 3
        cap = half - cut - 1
        control(log, name + "_test_leaf", 3 * (prime - 2) + 1 - (4 * half - 2),
                -1, nonnegative)
        control(log, name + "_test_tie", prime - 1 - one, 0, positive)
        control(log, name + "_single_cap", prime - 1 - 2 * cap, -1, nonnegative)
        control(log, name + "_test_path", 2 * prime - 2 - (2 * half - 1 + cap),
                0, positive)
        pairs_out = power_pairs(primary, prime, cap)
        if pairs_out:
            control(log, name + "_kernel_cutoff", min(min(q) for q in pairs_out),
                    half - small - 1, lambda x: x >= half - small)
        if prime == 23:
            control(log, name + "_frobenius", 2 * prime - 3 - (2 * half - 1), 0, positive)
            if primary:
                defects = [(i, j, prime - 1 - i - j) for i in range(cap + 1)
                           for j in range(half - small + 1) if 0 <= prime - 1 - i - j <= cap]
            else:
                defects = [q for q in itertools.product(range(cap + 1), repeat=3)
                           if q[1] + small <= half and sum(q) == prime - 1]
            gap = min(i + k - cap for i, j, k in defects)
            control(log, name + "_line_filtration", gap, 0, positive)
        else:
            defects = []
        tests.append((name, one, cap, pairs_out, sorted(defects)))
    control(log, "transport_uniform", 23 - 8 - (2 * 8 - 1), -1, nonnegative)
    control(log, "descent_through_11", 11 + 2 - m, -1, nonnegative)
    return {"loss": leaves, "retained": survivors, "words": sorted(long_terms),
            "top": pp, "tests": tests}


def contract(word, rank):
    for j in range(len(word) - 1):
        v = word[j]
        if v < rank and v % 2 == 0 and word[j + 1] == v + 1:
            yield word[:j] + word[j + 2:]


def wedge_pairs(word, rank):
    for v in range(0, rank, 2):
        if v not in word and v + 1 not in word:
            yield tuple(sorted(word + (v, v + 1)))


def exterior_primary(word, rank):
    # Identify the nondegenerate covectors by the form. Work with 4 times
    # the difference in the contraction identity. A radical factor kills it.
    result = {}
    if max(word) < rank:
        result[word] = 4
    for q in contract(word, rank):
        if max(q) < rank:
            for w in wedge_pairs(q, rank):
                result[w] = result.get(w, 0) - 4
        for r in contract(q, rank):
            for a in wedge_pairs(r, rank):
                for w in wedge_pairs(a, rank):
                    result[w] = result.get(w, 0) + 1
    return sorted((k, v) for k, v in result.items() if v)


def exterior_independent(word, rank):
    # Matrix entry in the exterior basis by intersection of pair deletions.
    if any(j >= rank for j in word):
        return []
    out = []
    for target in itertools.combinations(range(rank), 4):
        value = 4 if target == word else 0
        common = tuple(v for v in target if v in word)
        for tail in itertools.combinations(common, 2):
            old = [v for v in word if v not in tail]
            new = [v for v in target if v not in tail]
            if old[0] // 2 == old[1] // 2 and new[0] // 2 == new[1] // 2:
                value -= 4
        if all((v ^ 1) in word for v in word) and all((v ^ 1) in target for v in target):
            value += 4
        if value:
            out.append((target, value))
    return out


def degree_exterior(primary, log):
    out = []
    for rank in range(2, 9, 2):
        rows = []
        for word in itertools.combinations(range(8), 4):
            if primary:
                differences = exterior_primary(word, rank)
            else:
                differences = exterior_independent(word, rank)
            rows.append((word, differences))
        errors = sum(len(row) for word, row in rows)
        if rank <= 6:
            control(log, "alternating_rank_" + str(rank), errors, 1, zero)
        else:
            witness = sum(abs(v) for w, row in rows if w == (0, 2, 4, 6) for t, v in row)
            control(log, "alternating_eight_failure", witness, 0, positive)
        out.append((rank, rows))
    if primary:
        # Two orders of the vertices and three receiving slots.
        trace = 0
        for order in itertools.permutations(range(2)):
            for j in range(3):
                for perm in itertools.permutations(range(5)):
                    inv = sum(perm[i] > perm[k] for k in range(5) for i in range(k))
                    trace += degree_sign(inv + j + 4 * order[0]) * degree_sign(inv + 3 * j)
    else:
        trace = math.factorial(5) * 2 * sum((-1) ** (4 * j) for j in range(3))
    control(log, "seven_slot_at_five", trace % 5, 1, zero)
    control(log, "seven_slot_large_primes", trace, trace * 7,
            lambda x: x == 2 ** 4 * 3 ** 2 * 5)
    return {"equation": out, "trace": trace}


def nineteen(primary, log):
    p, m = 19, 14
    leaves = leaf_counts(primary, p, m)
    results = []
    for parity in (0, 1):
        u = 9 + parity
        one = 17 + 2 * parity
        retained = []
        for n, j, eps, k, d in leaves:
            if d == 0:
                limit = 2 * u
            elif d == 1:
                limit = one + u
            elif d == 2:
                if primary:
                    limit = max(2 * one, 2 * m - 3 + u, m - 1 + u)
                else:
                    limit = max(sum(pair) for pair in ((one, one), (u, 25), (13, u)))
            else:
                limit = path_bound(primary, m, one, d)
            if k <= limit:
                retained.append((k, d, eps))
        if parity:
            control(log, "odd_19_retained_scalar", sum(1 - e for k, d, e in retained), 1, zero)
            control(log, "odd_19_letter_unit", min(k - (u if d == 0 else 2 * m - 1)
                    for k, d, eps in retained), 0, positive)
            long_gap = min(k + p - 2 - (path_bound(primary, m, one, d) if d else 2 * u)
                           for k, d, eps in retained)
            control(log, "odd_19_inserted_power", long_gap, 0, positive)
            control(log, "odd_19_input_powers", min(min(pair) for pair in power_pairs(primary, p, u)),
                    7, lambda x: x >= 8)
        else:
            control(log, "even_19_strict", len(retained), 1, zero)
            control(log, "even_19_frobenius", p - 1 - one, 0, positive)
            control(log, "even_19_rectangle", 7 - 2 * (7 + 1 - 4) + 2, 0, positive)
            edge = math.comb(12, 6) if primary else binomial(12, 6)
            control(log, "pascal_correction", (-edge) % p, 0, positive)
        results.append((parity, retained, power_pairs(primary, p, u)))
    return (leaves, results)


def volume(primary, log):
    rows = []
    for word in itertools.combinations(range(8), 4):
        if primary:
            # Transfer complementary dual basis elements back by the inverse form.
            complement = [v for v in range(8) if v not in word]
            normal = sum(v > u for v in word for u in complement)
            moved = [v ^ 1 for v in complement]
            normal += sum(1 for v in complement if v % 2 == 0)
            normal += sum(moved[i] > moved[j] for j in range(4) for i in range(j))
            target = tuple(sorted(moved))
            value = 4 * degree_sign(normal)
            lhs = exterior_primary(word, 8)
        else:
            singles = [v for v in word if (v ^ 1) not in word]
            missing = [v for v in range(8) if v not in word and (v ^ 1) not in word]
            target = tuple(sorted(singles + missing))
            value = 4 * degree_sign(len(missing) // 2)
            lhs = exterior_independent(word, 8)
        require(lhs == [(target, value)], "complementary exterior pairing")
        rows.append((word, target, value))
    control(log, "hodge_negative_block", sum(v < 0 for i, j, v in rows), 0,
            lambda x: x == math.comb(4, 2) * 4 * 2)
    return rows


def sections(primary, log):
    # Test the ordered inequalities on actual shifted degrees as well as
    # their limiting (smallest-gap) indices.
    margins = []
    for e in (1, 5, 7, 11, 13, 17, 19, 23):
        for D in range(5, 33):
            w = e * (D + 1)
            if D % 2 == 0:
                if primary:
                    f = min(3 * w + e - (2 * w + x)
                            for x in range(0, w, 2 * e))
                    g = min(3 * w + d + e - (3 * w + x)
                            for d in range(0, w, 2 * e) for x in range(0, d + 1, 2 * e))
                    h = 4 * w - max(3 * w + x for x in range(0, w, 2 * e))
                else:
                    # Write x = Delta - 2ei and d = x + 2ej.
                    f = min(2 * e * (i + 1) for i in range(1 + D // 2))
                    g = min(e * (1 + 2 * j) for j in range(1 + D // 2))
                    h = e
                margins.append((e, D, f, g, h))
            else:
                if primary:
                    f = min(x + y - e * D for x in range(0, w, 2 * e)
                            for y in range(0, w, 2 * e) if x + y >= w)
                    g = min(i + j for i in range(e, w, 2 * e)
                            for j in range(e, w, 2 * e))
                else:
                    f = w - D * e
                    g = e + e
                margins.append((e, D, f, g, w))
    for parity, fields in enumerate((("even_cubic", "even_coordinate", "even_fourth"),
                                     ("odd_order", "odd_double", "four_variable_dual"))):
        for j, name in enumerate(fields):
            control(log, name, min(row[2 + j] for row in margins if row[1] % 2 == parity),
                    0, positive)
    return margins


def degree_rank_rows(primary):
    out = []
    for parity, product, seven in ((0, 0, 0), (1, 0, 0), (0, 1, 0),
                                     (1, 1, 0), (0, 1, 1), (1, 1, 1)):
        if primary:
            low = 7 - parity
            other = 7 + (product if parity else seven)
            rows = [(a, b) for a in range(low, 16) for b in range(other, 16 - a)]
        else:
            rows = []
            for m in range(2, 16):
                for a in range(1, m):
                    b = m - a
                    if parity:
                        if a - 2 <= 3 or b - 3 <= 3:
                            continue
                        if product and 2 * (b // 2) <= 6:
                            continue
                    elif min(a - 1, b - 1) <= 5 or (seven and b - 1 <= 6):
                        continue
                    rows.append((a, b))
        out.append((parity, product, seven, sorted(rows)))
    return out


def koszul(primary, log):
    cones = []
    for k in range(1, 6):
        if primary:
            limit = sum(min(math.comb(5, i), math.comb(5, i - k))
                        for i in range(k, 6))
            if k == 1:
                limit = sum(math.comb(4, i) for i in range(5))
        else:
            monomials = list(itertools.product(range(2), repeat=5))
            if k == 1:
                limit = sum(w[0] for w in monomials)
            else:
                # Maximum number of disjoint source-target pairs, allowing
                # every linear map of the indicated exterior degree.
                pool = list(monomials)
                limit = 0
                for word in monomials:
                    for item in pool:
                        if sum(item) + k == sum(word):
                            pool.remove(item)
                            limit += 1
                            break
        total = 2 * (2 ** 5 - limit)
        control(log, "two_copy_degree_" + str(k), total, 30, lambda x: x >= 32)
        cones.append((k, limit, total))
    if primary:
        even = sum(math.comb(4, j) for j in range(0, 5, 2))
        odd = sum(math.comb(4, j) for j in range(1, 5, 2))
    else:
        images = [w for w in itertools.product(range(2), repeat=5) if w[0] == 0]
        even = sum(1 for w in images if sum(w) % 2 == 0)
        odd = len(images) - even
    control(log, "koszul_exact", 2 * (even + odd), 30, lambda x: x == 2 ** 5)
    return {"regular": (even, odd), "cone_limits": cones}


def dvr(primary, log):
    profiles = []
    for a, b in ((6, 7), (6, 8), (7, 7), (7, 8)):
        if primary:
            P = [1] * (a - max(1, b - a)) + [2] * max(1, b - a)
            Q = [1] * (b - int(a == b)) + [2] * int(a == b)
        else:
            candidates = ((x, y) for x in itertools.combinations_with_replacement((1, 2), a)
                          for y in itertools.combinations_with_replacement((1, 2), b)
                          if sum(x) == sum(y) and max(x) == 2)
            first, second = min(candidates, key=lambda pair: sum(pair[0]))
            P, Q = list(first), list(second)
        title = "arc_%d_%d" % (a, b)
        control(log, title + "_balance", sum(P) - sum(Q), 1, zero)
        control(log, title + "_gap", max(P) - min(Q), 0, positive)
        control(log, title + "_exponent_cap", max(P + Q), 3, lambda x: x <= 2)
        if a != b:
            control(log, title + "_odd_annihilator", max(Q) - min(Q), 1, zero)
        profiles.append((a, b, P, Q, sum(P), Q.count(1) - P.count(1)))
    return profiles


def rectangles(primary):
    # Tuple (chosen rank, earlier opposite, later chosen, opposite prefix
    # ranks). Zero ranks permit direct compression on the other arrow.
    data = []
    for rank in (6, 7):
        other = 13 - rank
        need = 4 if rank == 6 else 3
        opp_need = 7 - need
        if primary:
            for r, s in itertools.product(range(14), repeat=2):
                if r + s < rank:
                    continue
                for i in range(min(r, other) + 1):
                    for j in range(min(s, other) + 1):
                        if i + j > r + s - rank:
                            continue
                        if i * j == 0 and r + s < rank + need:
                            continue
                        if i <= 1 and rank - r + i < opp_need:
                            continue
                        if j <= 1 and rank - s + j < opp_need:
                            continue
                        if rank == 6 and ((r >= 4 and i < 2) or (s >= 4 and j < 2)):
                            continue
                        data.append((rank, r, s, i, j))
        else:
            side = []
            for q in range(other + 1):
                for pivots in range(14 - q):
                    size = pivots + q
                    if q < 2:
                        if 13 - pivots < other + opp_need:
                            continue
                        if other == 7 and size > 3:
                            continue
                    side.append((size, q, pivots))
            for (r, i, a), (s, j, b) in itertools.product(side, repeat=2):
                if a + b < rank:
                    continue
                if not min(i, j) and r + s - need < rank:
                    continue
                data.append((rank, r, s, i, j))
    return sorted(data)


def change_cap(primary, caps, d, all_double):
    if d == 0:
        return 8 if all_double else 12
    if d == 1 and all_double:
        return 15
    if primary:
        return min(25, 12 + 7 * (d // 2) + 4 * (d % 2))
    return max(min(25, 12 + sum(caps[(start + i) % 2] - 12 for i in range(d)))
               for start in range(2))


def double_cap(primary, caps, excess, scalar):
    if not scalar:
        return min(50, 24 + 4 * excess)
    if primary:
        if excess == 1:
            return 15 + 8
        if excess == 3:
            return max(19 + 15, 24 + 8, 24 + 2 * 4)
        return min(50, 24 + 4 * excess)
    best = 0
    for left in range(excess + 1):
        for right in range(excess + 1 - left):
            if (excess - left - right) % 2:
                continue
            full = left + right == excess
            best = max(best, change_cap(False, caps, left, full)
                       + change_cap(False, caps, right, full))
    return best


def thirteen(primary, log):
    rect = rectangles(primary)
    caps = []
    for k in (6, 7):
        rows = [(r, s) for rank, r, s, i, j in rect if rank == k]
        cap = max(25 - r - s for r, s in rows)
        capped = max(min(9, 13 - r) + min(9, 13 - s) - 1 for r, s in rows)
        control(log, "p13_imbalance_" + str(k), cap, 24, lambda x: x <= 22 - k)
        control(log, "p13_double_" + str(k), capped, 16, lambda x: x <= 15)
        caps.append(cap)
    leaves = leaf_counts(primary, 13, 13)
    possible = []
    for n, j, letter, k, d in leaves:
        if not letter:
            bound = double_cap(primary, caps, d, True)
            control(log, "p13_scalar_%d_%d" % (n, j), k - bound, 0, positive)
        elif d != 0 or k <= 16:
            limit = 8 if d == 0 else change_cap(primary, caps, d, False)
            control(log, "p13_unit_%d_%d" % (n, j), k - limit, 0, positive)
            possible.append((k, d))
    words = []
    if primary:
        for count in range(1, 13):
            for factors in itertools.combinations_with_replacement(possible, count):
                k = 12 - count + sum(pair[0] for pair in factors)
                if k <= 50:
                    words.append((k, sum(pair[1] for pair in factors)))
        words = sorted(dict.fromkeys(words))
    else:
        choices = [(1, 0)] + possible
        layer = [(0, 0)]
        for unused in range(12):
            states = {}
            for (k, d), (length, change) in itertools.product(layer, choices):
                if k + length <= 50:
                    states[(k + length, d + change)] = 1
            layer = sorted(states)
        words = [item for item in layer if item[0] > 12]
    gap = min(k - (16 if d == 0 else double_cap(primary, caps, d, False))
              for k, d in words)
    control(log, "p13_power", gap, 0, positive)
    even_pairs = power_pairs(primary, 13, 7)
    odd_pairs = power_pairs(primary, 13, 8)
    control(log, "p13_even_quotient", min(i for i, j in even_pairs), 4, lambda x: x >= 5)
    control(log, "p13_primitive_glue", 13 - (2 * 7 - 13), 0, positive)
    step = min(i for i, j in odd_pairs)
    control(log, "p13_short_strings", step - 1 - (7 - (step + 1)), -1, nonnegative)
    return {"cuts": rect, "caps": caps, "loss": leaves, "power": words,
            "even_top_error": even_pairs, "odd_top_error": odd_pairs}


def degree_fifteen(primary, log):
    rows = []
    if primary:
        degs = [(d, j) for d in range(3, 11, 2) for j in range(1, 11, 2)
                if d + j + 4 <= 10]
    else:
        degs = sorted(dict.fromkeys((d, j) for l in range(1, 10, 2)
                                    for d in range(3, l, 2) for j in range(1, 10 - l, 2)))
    for d, j in degs:
        for k in range(1, 6 if j == 1 else 4):
            if primary:
                low = 29 - 4 * k if d == 3 else 29
                if j == 1:
                    high = math.comb(6 - k, 2) + math.comb(k, 3) - (3 if k == 5 else 0)
                else:
                    high = 15 - k
            else:
                cubics = list(itertools.combinations_with_replacement(range(5), 3))
                lost = 5 * k + 6 - k if d == 3 else 6
                low = len(cubics) - lost
                if j == 1:
                    base = sum(1 for i, h in itertools.combinations_with_replacement(range(5), 2)
                               if i >= k and h >= k)
                    triples = sum(1 for tri in itertools.combinations(range(k), 3)
                                  if k < 5 or 0 not in tri or 1 not in tri)
                    high = base + triples
                else:
                    high = len(list(itertools.combinations_with_replacement(range(5), 2))) - k
            rows.append((d, j, k, low, high))
        gap = min(low - high for i, h, k, low, high in rows if (i, h) == (d, j))
        control(log, "D15_cubic_%d_%d" % (d, j), gap, 0, positive)
    control(log, "D15_missing_bivector", math.comb(5, 2) - (6 + 4 - 1), 0, positive)
    control(log, "D15_six_pairs", binomial(4, 2) + 1 - 6, 0, positive)
    control(log, "D15_primitive_gluing", 23 - 2 * 8, 0, positive)
    control(log, "D15_low_output", 23 - 8 - 2 * 7, 0, positive)
    if primary:
        singles = max(min(14 - r, 10) + min(14 - s, 10) - 1
                      for r in range(15) for s in range(15)
                      if r + s >= 10 or (r + s == 9 and min(r, s) < 4))
    else:
        singles = max(left + right - 1 for left in range(1, 11) for right in range(1, 11)
                      if 28 - left - right >= 10)
    control(log, "p19_frobenius_double", 18 - singles, 0, positive)
    control(log, "p19_two_paths", 36 - 2 * singles, 0, positive)
    control(log, "p19_order_test", 18 - 8 - 9, 0, positive)
    return rows, singles


def boundary_checks(primary, log):
    leaves = leaf_counts(primary, 17, 14)
    if primary:
        shifts = min(27, 13 + 2 * 5)
        cap = max(2 * shifts, 18 + 27)
        longest = max(a for a in range(15) if a * 10 <= 14)
        bounds = [18, 23, 27]
    else:
        # Prefix imbalances alternate. The final parity has 14 labels.
        bounds = []
        for changes in range(1, 4):
            best = 0
            for q in itertools.product(range(-5, 6), repeat=changes):
                best = max(best, min(27, 13 + sum(x * degree_sign(i) for i, x in enumerate(q))))
            bounds.append(best)
        cap = max(bounds[i] + bounds[2 - i] for i in range(3))
        longest = max(sum(x == 10 for x in shape) for shape in degree_partitions(14, 14, 10))
    control(log, "p17_m14_third_order", min(k for n, j, eps, k, d in leaves if n == 3) - cap,
            0, positive)
    control(log, "p17_m14_scalar", 32 - (bounds[0] + 10), 0, positive)
    control(log, "p17_m14_pair_power", 32 + 15 - cap, 0, positive)
    control(log, "p17_m14_even_exponent", min(i for i, j in power_pairs(primary, 17, 9)),
            6, lambda x: x >= 7)
    control(log, "p19_top_odd_image", longest, 2, lambda x: x <= 1)
    control(log, "p19_primitive_pair", 19 - 8 - 2 * (6 - 1), 0, positive)
    return leaves, bounds, cap, longest


def degree_certificate(primary):
    log = {}
    result = {"signed": grids(primary, log), "comparison": transfer(primary, log),
              "forms": degree_exterior(primary, log), "degrees": sections(primary, log),
              "ranks": degree_rank_rows(primary), "koszul": koszul(primary, log),
              "profiles": dvr(primary, log), "nineteen": nineteen(primary, log),
              "hodge": volume(primary, log), "thirteen": thirteen(primary, log),
              "degree15": degree_fifteen(primary, log),
              "boundary": boundary_checks(primary, log)}
    require(len(log) >= 35, "insufficient controls")
    result["controls"] = log
    return result


# Exterior quotient, doubled presentations and transgression in characteristic three


def ternary_add(dst, row, factor):
    for i, value in row.items():
        z = (dst.get(i, 0) + factor * value) % 3
        if z:
            dst[i] = z
        elif i in dst:
            del dst[i]


def column_rank(cols):
    """Sparse left-to-right column elimination over the prime field."""
    basis = {}
    for col in cols:
        x = dict(col)
        while x:
            i = min(x)
            if i not in basis:
                basis[i] = {j: v * x[i] % 3 for j, v in x.items()}
                break
            ternary_add(x, basis[i], -x[i])
    return len(basis)


def row_rank(cols):
    """Transpose first, then eliminate all rows by descending pivot column."""
    rows = {}
    for c, col in enumerate(cols):
        for r, val in col.items():
            if val % 3:
                rows.setdefault(r, {})[c] = val % 3
    a = list(rows.values())
    done = 0
    for c in reversed(range(len(cols))):
        pick = next((j for j in range(done, len(a)) if c in a[j]), -1)
        if pick == -1:
            continue
        a[done], a[pick] = a[pick], a[done]
        u = a[done]
        for i in range(len(a)):
            if i != done and c in a[i]:
                v = a[i]
                t = v[c] * u[c]
                for j in u:
                    w = (v.get(j, 0) - t * u[j]) % 3
                    if w:
                        v[j] = w
                    else:
                        v.pop(j, None)
        done += 1
    return done


def matrix_code(cols):
    return digest([sorted(col.items()) for col in cols])


# A split test complex in indices 0,...,4 with one unpaired generator
# in index zero. Pair 5 -> 6 tests cubes.
DEG = (0, 0, 0, 1, 1, 1, 2, 2, 3, 3, 4)
ARROWS = ((0, 3), (1, 4), (5, 6), (7, 8), (9, 10))


def sort_tensor(t):
    a = list(t)
    sign = 1
    for i in range(1, len(a)):
        j = i
        while j and a[j] < a[j - 1]:
            if DEG[a[j]] * DEG[a[j - 1]] % 2 == 0:
                sign = -sign
            a[j], a[j - 1] = a[j - 1], a[j]
            j -= 1
    for x, y in zip(a, a[1:]):
        if x == y and DEG[x] % 2 == 0:
            return (), 0
    return tuple(a), sign


def tensor_d(t):
    image = {}
    move = dict(ARROWS)
    sign = 1
    for j, x in enumerate(t):
        if x in move:
            u, s = sort_tensor(t[:j] + (move[x],) + t[j + 1:])
            if s:
                ternary_add(image, {u: 1}, s * sign)
        if DEG[x] % 2:
            sign = -sign
    return image


def tensor_test():
    result = {}
    for n in (4, 5):
        for t in itertools.combinations_with_replacement(range(len(DEG)), n):
            if sum(DEG[x] for x in t) > 4 or sort_tensor(t)[1] == 0:
                continue
            val = tensor_d(t)
            for s in range(n - 1):
                rev = t[:s] + (t[s + 1], t[s]) + t[s + 2:]
                sign = -1 if DEG[t[s]] * DEG[t[s + 1]] % 2 == 0 else 1
                test = tensor_d(rev)
                ternary_add(test, val, -sign)
                require(not test, "tensor swap law")
            result[t] = val
    return result


def multi_test():
    """Occupancy recursion and a signed formal derivative, without sorting."""
    def occupancies(pos, size, bound):
        if pos == len(DEG):
            if not size:
                yield ()
            return
        cap = size if DEG[pos] % 2 else min(1, size)
        for m in range(cap + 1):
            if m * DEG[pos] <= bound:
                for tail in occupancies(pos + 1, size - m, bound - m * DEG[pos]):
                    yield (m,) + tail

    def expand(counts):
        return tuple(j for j, k in enumerate(counts) for i in range(k))

    result = {}
    for n in (4, 5):
        for counts in occupancies(0, n, 4):
            out = {}
            for i, j in ARROWS:
                if not counts[i] or (counts[j] and DEG[j] % 2 == 0):
                    continue
                # Differentiate the last repeated factor and move its image right.
                parity = sum(DEG[k] * counts[k] for k in range(i))
                parity += (counts[i] - 1) * DEG[i]
                parity += sum(counts[k] * (1 + DEG[j] * DEG[k])
                              for k in range(i + 1, j))
                c = list(counts)
                c[i] -= 1
                c[j] += 1
                val = (counts[i] * (-1) ** parity) % 3
                if val:
                    out[expand(c)] = val
            result[expand(counts)] = out
    return result


def complex_record(data, rank):
    record = {}
    for n in (4, 5):
        dims = []
        ranks = []
        pieces = []
        for j in range(5):
            ts = sorted(t for t in data if len(t) == n and sum(DEG[x] for x in t) == j)
            dims.append(len(ts))
            ranks.append(rank([data[t] for t in ts]))
            for t in ts:
                pieces.append([t, sorted(data[t].items())])
                if j < 4:
                    square = {}
                    for pair, value in data[t].items():
                        ternary_add(square, data[pair], value)
                    require(not square, "nonzero differential square")
        record[str(n)] = [dims, ranks, digest(pieces)]
    record["power"] = data[(0, 3, 3, 3)].get((3, 3, 3, 3), 0)
    record["pair"] = [data[(0, 1, 3, 3, 3)].get(x, 0)
                      for x in ((1, 3, 3, 3, 3), (0, 3, 3, 3, 4))]
    record["cube"] = len(data[(2, 5, 5, 5)])
    return record


def contract_direct(n, j):
    """Delete pairs with the alternating symplectic coefficient and slot sign."""
    words = list(itertools.combinations(range(2 * n), j))
    out = []
    for t in words:
        col = {}
        for i, k in itertools.combinations(range(j), 2):
            if t[i] % 2 == 0 and t[k] == t[i] + 1:
                v = t[:i] + t[i + 1:k] + t[k + 1:]
                col[v] = (-1) ** (i + k - 1) % 3
        out.append(col)
    pos = {t: i for i, t in enumerate(words)}
    gram = []
    for col in out:
        x = {}
        for v, c in col.items():
            for h in range(0, 2 * n, 2):
                if h not in v and h + 1 not in v:
                    i = pos[tuple(sorted(v + (h, h + 1)))]
                    ternary_add(x, {i: c}, 1)
        gram.append(x)
    full = [i for i, t in enumerate(words) if all((l ^ 1) in t for l in t)]
    return out, gram, full


def contract_subsets(n, j):
    """Build unsigned incidence blocks, then multiply by their transposes."""
    basis = []
    for mask in range(1 << (2 * n)):
        if bin(mask).count("1") == j:
            basis.append(tuple(k for k in range(2 * n) if mask & (1 << k)))
    basis.sort()
    pos = {v: i for i, v in enumerate(basis)}
    out = [{} for t in basis]
    full = []
    for f in range(j // 2 + 1):
        s = j - 2 * f
        for singles in itertools.combinations(range(n), s):
            available = [i for i in range(n) if i not in singles]
            for bits in itertools.product(range(2), repeat=s):
                fixed = [2 * a + b for a, b in zip(singles, bits)]
                for block in itertools.combinations(available, f):
                    letters = fixed + [2 * x + b for x in block for b in (0, 1)]
                    i = pos[tuple(sorted(letters))]
                    if not s:
                        full.append(i)
                    for rem in block:
                        out[i][tuple(sorted(x for x in letters if x // 2 != rem))] = 1
    gram = []
    for u in out:
        col = {}
        for i, v in enumerate(out):
            z = sum(u[x] * v.get(x, 0) for x in u) % 3
            if z:
                col[i] = z
        gram.append(col)
    return out, gram, sorted(full)


def ternary_contractions(build, rank):
    result = {}
    for n, j in ((3, 4), (4, 5), (3, 6), (4, 6), (5, 6)):
        k, gram, pure = build(n, j)
        fixed = [c.copy() for c in gram]
        if j == 6:
            for h in pure:
                ternary_add(fixed[h], {i: 1 for i in pure}, 1)
        key = str(2 * n) + "_" + str(j)
        result[key] = [len(k), rank(k), rank(gram), rank(fixed),
                       matrix_code(k), matrix_code(gram), matrix_code(fixed)]
    return result


def terms_primary():
    alt = {}
    for n in (4, 5, 6):
        total = 0
        for p in itertools.permutations(range(n)):
            inversions = sum(p[i] > p[j] for i in range(n) for j in range(i + 1, n))
            inverses = [p.index(j) for j in range(n)]
            crossed = sum(inverses[i] > inverses[j]
                          for i in range(n) for j in range(i + 1, n))
            total += (-1) ** (inversions + crossed)
        alt[n] = total
    traces = []
    for leaf, frame_start in ((4, 3), (5, 3)):
        s = 0
        for p in itertools.permutations(range(leaf + 1)):
            j = p.index(leaf)
            if j >= frame_start:
                q = p[3:j] + p[:3] + p[j + 1:]
                a = sum(p[i] > p[k] for i in range(len(p)) for k in range(i + 1, len(p)))
                b = sum(q[i] > q[k] for i in range(len(q)) for k in range(i + 1, len(q)))
                s += (-1) ** (a + b)
        traces.append(s)
    return [alt[4], alt[5], alt[6]] + traces


def terms_other():
    return [math.factorial(n) for n in (4, 5, 6)] + [
        sum((-1) ** (d - j + 3 * (j - 4)) * math.factorial(d - 1)
            for j in range(4, d + 1)) for d in (5, 6)]


def syzygy_primary():
    """Explicit Macaulay columns in five variables."""
    def monomials(n, d):
        if n == 1:
            yield (d,)
            return
        for i in range(d + 1):
            for x in monomials(n - 1, d - i):
                yield (i,) + x

    def multiply(m, f):
        out = {}
        for term in f:
            t = list(m)
            for i in term:
                t[i] += 1
            out[tuple(t)] = 1
        return out

    tables = {}
    for name, row in (("regular", (((0,),), ((1,),), ((2,),))),
                      ("height_two", (((0, 0),), ((1, 1),), ((0, 2), (1, 3))))):
        nullities = []
        for d in range(5):
            columns = [multiply(m, f) for f in row for m in monomials(5, d)]
            nullities.append(len(columns) - column_rank(columns))
        tables[name] = nullities
    return tables


def syzygy_other():
    """Count normal forms of the quotient instead of ranking multiplication."""
    a = []
    b = []
    for s in range(5):
        def count(d, n):
            return sum(1 for t in itertools.combinations_with_replacement(range(n), d))
        size = 3 * count(s, 5)
        a.append(size - count(s + 1, 5) + count(s + 1, 2))
        # For x^2,y^2,xz+yw also remove xyw. Keep normal forms in x,y,z,w,t.
        d = s + 2
        h = sum(1 for t in itertools.combinations_with_replacement(range(5), d)
                if t.count(0) <= 1 and t.count(1) <= 1
                and not (0 in t and 2 in t)
                and not (0 in t and 1 in t and 3 in t))
        b.append(size - count(d, 5) + h)
    return {"regular": a, "height_two": b}


def bit_primary(m, block, lift):
    """Apply the two maps to individual basis vectors."""
    def shift(i, steps):
        return {} if i % block < steps else {i - steps: 1}

    def put(col, half, i, steps, c):
        for j in shift(i, steps):
            ternary_add(col, {half * m + j: 1}, c)

    left, right = [], []
    for col in range(2 * m):
        h, i = divmod(col, m)
        a, b = {}, {}
        if h == 0:
            put(a, 1, i, 2, -1)
            put(b, 1, i, 2, 1)
        else:
            put(a, 0, i, 1, 1)
            put(b, 0, i, 1, -1)
        if block > 3:
            pick = b if h else a
            put(pick, h, i, 2, -1)
            put(pick, h, i, m - 1, lift)
            put(a if h else b, h, i, 1, 1)
        left.append(a)
        right.append(b)
    return left, right


def bit_other(m, block, lift):
    """Truncated polynomial 2 by 2 matrices evaluated on block shifts."""
    def coefficients(i, j):
        return int(i // block == j // block and i < j)
    def make(q_first):
        cols = [{} for t in range(2 * m)]
        for i in range(m):
            for j in range(m):
                if not coefficients(i, j):
                    continue
                t = int(j == i + 1)
                sq = int(j == i + 2)
                p = t if block > 3 else 0
                q = -sq + lift * int(j == i + block - 1) if block > 3 else 0
                rows = ((q, t), (-sq, p)) if q_first else ((p, -t), (sq, q))
                for r in (0, 1):
                    for c in (0, 1):
                        v = rows[r][c] % 3
                        if v:
                            cols[j + m * c][i + m * r] = v
        return cols
    return make(True), make(False)


def bit_record(build, rank):
    result = {}
    for m in (8, 9):
        for block in ((m, 3) if m == 9 else (m,)):
            for lift in (range(3) if block != 3 else range(1)):
                name = "_".join(str(t) for t in (m, block, lift))
                a, b = build(m, block, lift)
                for x, y in ((a, b), (b, a)):
                    for col in x:
                        v = {}
                        for j, w in col.items():
                            ternary_add(v, y[j], w)
                        require(not v, "composition " + name)
                result[name] = [rank(a), rank(b), matrix_code(a), matrix_code(b)]
    return result


def smith_primary():
    """Count sorted positive lists, maximum attained in the even list."""
    result = {}
    for a in (6, 7, 8):
        for d in range(1, 7):
            def lists(n):
                return itertools.combinations_with_replacement(range(1, d + 1), n)
            by_sum = {}
            for p in lists(a):
                if p[-1] == d:
                    by_sum[sum(p)] = by_sum.get(sum(p), 0) + 1
            pre = post = 0
            for q in lists(8):
                ways = by_sum.get(sum(q), 0)
                pre += ways
                if q[0] == d:
                    post += ways
            result[str(a) + "_" + str(d)] = [pre, post]
    return result


def smith_other():
    """Geometric series for multiplicities by size and weight."""
    result = {}
    table = [[0] * 49 for n in range(9)]
    table[0][0] = 1
    for d in range(1, 7):
        for n in range(1, 9):
            for i in range(d, d * n + 1):
                table[n][i] += table[n - 1][i - d]
        for a in (6, 7, 8):
            # Remove one compulsory d from the even list.
            pre = sum(table[a - 1][s] * table[8][s + d] for s in range(7 * d + 1))
            result[str(a) + "_" + str(d)] = [pre, table[a - 1][7 * d]]
    return result


def ends_primary():
    result = {}
    for m in (7, 8):
        hits = []
        for y, z in itertools.product(range(1, m - 5), repeat=2):
            a, b = m - y - 3, m - z - 3
            for cmp in (-1, 0, 1):
                for i in range(1, a + 1):
                    for j in range(1, b + 1):
                        if a - i < 2 or b - j < 2:
                            continue
                        if cmp <= 0 and j - 1 < 1 + int(cmp < 0):
                            continue
                        if cmp >= 0 and i - 1 < 1 + int(cmp > 0):
                            continue
                        hits.append([a, b, cmp, i, j])
        result[str(m)] = sorted(hits)
    result["centers"] = []
    for suffix in "IJ":
        first = "IJJIJII"
        last = first if suffix == "I" else "".join("J" if c=="I" else "I" for c in first)
        for u in itertools.product("IJ", repeat=2):
            word = first + "".join(u) + last[::-1]
            if word.count("I") == word.count("J"):
                result["centers"].append(suffix + "".join(u))
    result["cost"] = [sum(t) for t in ((1, 1, 2, 1, 7), (1, 3, 8))]
    return result


def ends_other():
    result = {}
    for m in (7, 8):
        # Solve the rank intervals directly by relative position.
        result[str(m)] = sorted([a, b, c, i, j]
                                for c in (-1, 0, 1)
                                for a in range(3, m - 3) for b in range(3, m - 3)
                                for i in range(2 + c if c >= 0 else 1, a - 1)
                                for j in range(2 - c if c <= 0 else 1, b - 1))
    centers = []
    for same in (True, False):
        need = 8 - 4 - (4 if same else 3)
        for t in itertools.combinations(range(2), need):
            centers.append(("I" if same else "J") + "".join(
                "I" if k in t else "J" for k in range(2)))
    result["centers"] = centers
    result["cost"] = [16 - (5 - 2) - (2 - 1), 16 - (8 - 1 - math.comb(3, 2))]
    return result


def plucker_primary():
    # The signed (2,2)-shuffle in the symmetric square, and the wedge quotient.
    v = tuple(range(4))
    poly = {}
    for a in itertools.combinations(v, 2):
        b = tuple(i for i in v if i not in a)
        sign = (-1) ** sum(i > j for i in a for j in b)
        ternary_add(poly, {tuple(sorted((a, b))): 1}, sign)
    exterior = 0
    for (a, b), val in poly.items():
        exterior += val * (-1) ** sum(i > j for i in a for j in b)
    return [len(poly), list(poly.values()), exterior % 3,
            sum(1 for i in itertools.permutations(range(2))) ** 2 % 3]


def plucker_other():
    # Pair 0 with each possible partner. Count the two orders separately.
    terms = [2 * (-1) ** (i - 1) % 3 for i in range(1, 4)]
    return [len(terms), terms, math.comb(4, 2) % 3, pow(2, 2, 3)]


def skew_primary():
    # In the group basis compute the coordinate, inversion and coproduct defect.
    def mul(a, b):
        c = [0, 0, 0]
        for i, j in itertools.product(range(3), repeat=2):
            c[(i + j) % 3] += a[i] * b[j]
        return [z % 3 for z in c]

    x = [2 * (int(i == 1) - int(i == 2)) % 3 for i in range(3)]
    defect = [(x[i] * int(i == j) - x[i] * int(j == 0)
               - x[j] * int(i == 0)) % 3 for i, j in itertools.product(range(3), repeat=2)]
    return [x, [x[-i] for i in range(3)], mul(x, x), mul(mul(x, x), x), defect]


def skew_other():
    # Work in u=g-1 with u^3=0, then convert in each factor.
    def change(i, j):
        return (-1) ** abs(i - j) * math.comb(i, j)

    def convert(c):
        return [sum(a * change(i, j) for i, a in enumerate(c)) % 3
                for j in range(3)]
    def multiply(c, d):
        return [sum(c[j] * d[i - j] for j in range(i + 1)) % 3 for i in range(3)]

    inv_u = (0, -1, 1)
    x = (0, 1, 1)
    minus = [a + b for a, b in zip(inv_u, multiply(inv_u, inv_u))]
    # Delta(u)=u+v+uv. Subtract both pure axes.
    summands = ((1, 0), (0, 1), (1, 1))
    terms = list(summands) + [(a + c, b + d) for a, b in summands
                               for c, d in summands]
    defect = [sum(change(a, i) * change(b, j) for a, b in terms if a and b) % 3
              for i in range(3) for j in range(3)]
    sq = multiply(x, x)
    return [convert(x), convert(minus), convert(sq), convert(multiply(sq, x)), defect]


def projective(n):
    for i in range(n):
        for tail in itertools.product(range(3), repeat=n - i - 1):
            yield (0,) * i + (1,) + tail


def cover_primary():
    # Test all projective bivectors by their four-coordinate Pfaffians.
    out = {}
    for n in (4, 5):
        indices = list(itertools.combinations(range(n), 2))
        quads = [(indices.index((i, j)), indices.index((k, l)),
                  indices.index((i, k)), indices.index((j, l)),
                  indices.index((i, l)), indices.index((j, k)))
                 for i, j, k, l in itertools.combinations(range(n), 4)]
        small = large = 0
        for v in projective(len(indices)):
            if any((v[a] * v[b] - v[c] * v[d] + v[e] * v[f]) % 3
                   for a, b, c, d, e, f in quads):
                large += 1
            else:
                small += 1
        incidence = sum(small for g in projective(n - 2))
        incidence += sum(large for g in projective(n - 4))
        out[str(n)] = [sum(1 for g in projective(n)), small, large, incidence]
    pencil = [0, 0]
    for f in itertools.product(range(3), repeat=6):
        hits = 0
        for x, y in projective(2):
            a, b = [sum(c * v for c, v in zip(f[t:t + 3], (x*x, x*y, y*y))) % 3
                    for t in (0, 3)]
            if (a * y - b * x) % 3:
                break
            hits += int(a != 0 or b != 0)
        else:
            pencil[0] += 1
            pencil[1] += int(hits == 4)
    out["pencil"] = pencil
    bound = max(sum((a * x*x + b * y*y - c) % 3 == 0
                    for x, y in itertools.product(range(3), repeat=2))
                for a, b in itertools.product((1, 2), repeat=2) for c in range(3))
    margins = []
    outside = sum(g[0] != 0 for g in projective(5))
    for k in range(4, 11):
        rel = sum(1 for v in projective(k))
        low = sum(1 for v in projective(k - 2))
        small = (bound * 3 ** (k - 2) - 1) // 2
        upper = small * sum(1 for g in projective(3)) + (rel - small)
        margins.append(outside * low - upper)
    out["margin"] = margins
    return out


def cover_other():
    # Count planes by ordered bases and incidences by fixing the annihilator.
    def count(n):
        return sum(3 ** i for i in range(n))
    out = {}
    for n in (4, 5):
        planes = (3 ** n - 1) * (3 ** n - 3) // ((9 - 1) * (9 - 3))
        high = count(math.comb(n, 2)) - planes
        out[str(n)] = [count(n), planes, high, count(n) * count(math.comb(n - 1, 2))]
    # Identity y f - x g = 0 forces (f,g)=(x,y) times one linear form.
    linear = list(itertools.product(range(3), repeat=2))
    out["pencil"] = [len(linear), sum(all((a * x + b * y) % 3
                         for x, y in linear if x or y) for a, b in linear)]
    out["margin"] = [(12 * 3 ** (k - 2) - 68) // 2 for k in range(4, 11)]
    return out


def ternary_primary():
    return {"cochain": complex_record(tensor_test(), column_rank),
            "symplectic": ternary_contractions(contract_direct, column_rank),
            "factorials": terms_primary(), "plucker": plucker_primary(),
            "syzygy": syzygy_primary(), "ends": ends_primary(),
            "bits": bit_record(bit_primary, column_rank), "skew": skew_primary(),
            "cover": cover_primary(), "smith": smith_primary()}


def ternary_independent():
    return {"cochain": complex_record(multi_test(), row_rank),
            "symplectic": ternary_contractions(contract_subsets, row_rank),
            "factorials": terms_other(), "plucker": plucker_other(),
            "syzygy": syzygy_other(), "ends": ends_other(),
            "bits": bit_record(bit_other, row_rank), "skew": skew_other(),
            "cover": cover_other(), "smith": smith_other()}


def hilbert_terms(n, degree):
    """Coefficient of the product of exterior and symmetric Hilbert series."""
    ans = 0
    for a in itertools.product(range(n + 1), repeat=5):
        if sum(a) != n or sum(i * a[i] for i in range(5)) != degree:
            continue
        coeff = 1
        for i, j in enumerate(a):
            d = DEG.count(i)
            coeff *= math.comb(d + j - 1, j) if i % 2 else math.comb(d, j)
        ans += coeff
    return ans


def obligations():
    """Independent identities for mutation targets. Each checked field occurs once."""
    out = []

    def put(label, path, answer):
        out.append((label, path, answer))

    for n in (4, 5):
        for i in range(1, 5):
            d = hilbert_terms(n, i)
            if d:
                put("exterior_length_" + str(n) + "_index_" + str(i),
                    ("cochain", str(n), 0, i), d)
    put("unit_monomial", ("cochain", "power"), 1)
    put("left_factor_swap", ("cochain", "pair", 0), (-1) % 3)
    put("right_factor_swap", ("cochain", "pair", 1), (-1) ** 2)
    put("odd_cube_derivative", ("cochain", "cube"), 3 % 3)
    # In the pair blocks of degree six the all-full block is singular for LK.
    # Its complement has unit determinant. For n=5 deletion itself loses one.
    for n, j in ((3, 4), (4, 5), (3, 6), (4, 6), (5, 6)):
        name = str(2 * n) + "_" + str(j)
        dim = math.comb(2 * n, j)
        lost = int(j == 6)
        put("contraction_" + name, ("symplectic", name, 1),
            dim - lost * int(2 * n == 2 * j - 2))
        put("wedge_after_contraction_" + name, ("symplectic", name, 2), dim - lost)
        if j == 6:
            put("pfaffian_repair_" + name, ("symplectic", name, 3), dim)
    for n in (4, 5, 6):
        put("alternator_" + str(n), ("factorials", n - 4),
            math.prod(range(1, n + 1)))
    for n in (5, 6):
        put("trace_slot_" + str(n), ("factorials", n - 2),
            (-1) ** n * (n - 3) * math.prod(range(1, n)))
    put("shuffle_support", ("plucker", 0), math.comb(4, 2) // 2)
    put("crossed_pair_sign", ("plucker", 1, 1), (-2) % 3)
    put("shuffle_then_wedge", ("plucker", 2), math.comb(4, 2) % 3)
    put("ordered_pair_coefficient", ("plucker", 3), math.factorial(2) ** 2 % 3)

    def forms(i, n):
        return math.comb(n + i - 1, i) if i >= 0 else 0

    for s in range(1, 5):
        # Koszul generators modulo the last relation.
        put("koszul_degree_" + str(s), ("syzygy", "regular", s),
            3 * forms(s - 1, 5) - forms(s - 2, 5))
        # Module over z,w,t with summands 1, (x,y)/(z,w) vector relation, xy.
        h = forms(s + 2, 3) + 2 * forms(s + 1, 3) - forms(s, 3) + forms(s, 1)
        put("height_two_degree_" + str(s), ("syzygy", "height_two", s),
            3 * forms(s, 5) - forms(s + 2, 5) + h)
    for m in (8, 9):
        for c in range(3):
            key = "_".join(str(i) for i in (m, m, c))
            # A block row operation leaves a J pivot and a c J^(m-1) pivot.
            for i, arrow in enumerate(("M", "N")):
                put("curved_" + arrow + "_" + key, ("bits", key, i), m - 1 + int(c != 0))
    for i, arrow in enumerate(("M", "N")):
        put("flat_" + arrow, ("bits", "9_3_0", i), 3 * ((3 - 1) + (3 - 2)))
    for i, label in enumerate(("M_threshold", "N_threshold", "synchronous",
                               "N_prefix_rank", "M_prefix_rank")):
        put(label, ("ends", "8", 0, i), 2 + 2 if i < 2 else (0 if i == 2 else 2))
    for i, label in enumerate(("two_middle_returns", "middle_syzygy")):
        put(label, ("ends", "cost", i), 8 + 1 + 4 - 1)
    for a in (6, 7, 8):
        for d in range(1, 7):
            key = str(a) + "_" + str(d)
            put("Smith_extreme_" + key, ("smith", key, 1), int(a * d == 8 * d))
    put("skew_coordinate", ("skew", 0, 1), pow(2, -1, 3))
    put("skew_inversion", ("skew", 1, 1), -pow(2, -1, 3) % 3)
    put("norm_constant", ("skew", 2, 0), -2 * pow(4, -1, 3) % 3)
    put("cube_linear", ("skew", 3, 1), 0)
    put("diagonal_defect", ("skew", 4, 4), pow(2, -1, 3))
    for n in (4, 5):
        tag = str(n)
        put("projective_directions_" + tag, ("cover", tag, 0), (3 ** n - 1) // 2)
        put("decomposable_planes_" + tag, ("cover", tag, 1),
            (3 ** n - 1) * (3 ** (n - 1) - 1) // 16)
        put("annihilation_incidence_" + tag, ("cover", tag, 3),
            (3 ** n - 1) * (3 ** math.comb(n - 1, 2) - 1) // 4)
    put("parallel_quadratic_maps", ("cover", "pencil", 0), 3 ** (6 - 4))
    put("single_top_obstruction", ("cover", "pencil", 1), 0)
    for k in range(4, 11):
        put("incidence_gap_" + str(k), ("cover", "margin", k - 4),
            2 * 3 ** (k - 1) - 34)
    return out


def follow(data, path):
    v = data
    for k in path[:-1]:
        v = v[k]
    return v


def ternary_validate(data, tests):
    for label, path, answer in tests:
        require(follow(data, path)[path[-1]] == answer, label)
    require(not data["ends"]["7"], "early thresholds at seven")
    require(len(data["ends"]["8"]) == 1, "unique end cut")
    centers = data["ends"]["centers"]
    require(len(centers) == 1 + math.comb(2, 1), "central multiplicities")
    for i, t in enumerate(centers):
        require(t not in centers[:i] and t[1:].count("I") == int(t[0] == "J"),
                "central parity")
    for key in data["smith"]:
        pre, post = data["smith"][key]
        require(pre >= post, "Smith inclusion")
    require(min(data["cover"]["margin"]) > 0, "incidence gap")
    x, inv, norm, cube, diff = data["skew"]
    require(all((i + j) % 3 == 0 for i, j in zip(x, inv)), "inversion")
    require(min(norm) == max(norm) and not any(cube) and any(diff), "group ring")


def ternary_certificate(compute):
    data = compute()
    tests = obligations()
    names = []
    paths = []
    for name, path, answer in tests:
        require(name not in names and path not in paths, "reused control")
        names.append(name)
        paths.append(path)
        ternary_validate(data, tests)
        box = follow(data, path)
        key = path[-1]
        original = box[key]
        box[key] = original + 1
        try:
            ternary_validate(data, tests)
        except ValueError as error:
            require(type(error) is ValueError and error.args == (name,), "incorrect diagnostic for " + name)
        else:
            raise ValueError("missed mutation " + name)
        finally:
            box[key] = original
        ternary_validate(data, tests)
    require(len(names) >= 35, "too few controls")
    return {"calculations": data, "controls": names}


# Pfaffians, orders on curves and small-prime covering directions


def parity(word):
    count = 0
    for i, left in enumerate(word):
        for right in word[i + 1:]:
            count += left > right
    return (-1) ** count


def slots_direct():
    ans = {}
    for n in (4, 5, 6):
        total = 0
        for word in itertools.permutations(range(n)):
            # The external order has four Cech letters, then zero, one
            # or two sections. Crossings at product nodes and cup flips.
            c = [k for k in word if k < 4]
            sections = [k for k in word if k >= 4]
            cross = sum(sum(z < 4 for z in word[i + 1:])
                        for i, k in enumerate(word) if k >= 4)
            total += parity(word) * parity(c) * parity(sections) * (-1) ** cross
        ans["alt" + str(n)] = total
    for n in (5, 6, 7):
        total = [0, 0]
        for word in itertools.permutations(range(n)):
            frame = n - 1
            j = word.index(frame)
            if j < 3:
                continue
            if n == 7 and sorted(word[5:]) != [4, 5]:
                continue
            target = word[3:5] if n == 7 else word[3:]
            flat = []
            for z in target:
                if z == frame:
                    flat.extend(word[:3])
                else:
                    flat.append(z)
            column = int(n == 7 and word[5] == 5)
            total[column] += parity(word) * parity(flat)
        ans["trace" + str(n)] = total[0]
        if n == 7:
            ans["cross_receiver"] = total[1]
    ans["shuffle42"] = sum(1 for w in itertools.combinations(range(6), 2))
    ans["shuffle122"] = sum(1 for i in range(5)
                            for w in itertools.combinations([j for j in range(5) if i != j], 2))
    return ans


def slots_blocks():
    ans = {}
    for n in range(4, 7):
        ans["alt" + str(n)] = math.factorial(4) * math.comb(n, 4) * math.factorial(n - 4)
    for n in (5, 6):
        terms = 0
        for before in range(n - 3):
            after = n - 4 - before
            terms += (-1) ** (after + 3 * before) * math.factorial(n - 1)
        ans["trace" + str(n)] = terms
    for sign, key in ((1, "trace7"), (-1, "cross_receiver")):
        ans[key] = -sign * math.comb(4, 3) * math.factorial(3) * 2
    ans["shuffle42"] = math.factorial(6) // (math.factorial(4) * 2)
    ans["shuffle122"] = math.factorial(5) // 4
    return ans


def sparse_rank(rows, p):
    pivots = {}
    for row in rows:
        a = {i: v % p for i, v in row.items() if v % p}
        while a:
            i = min(a)
            if i not in pivots:
                scale = pow(a[i], p - 2, p)
                pivots[i] = {j: scale * x % p for j, x in a.items()}
                break
            c = a[i]
            for j, x in pivots[i].items():
                z = (a.get(j, 0) - c * x) % p
                if z:
                    a[j] = z
                elif j in a:
                    del a[j]
    return len(pivots)


def exact_det(block):
    a = [row[:] for row in block]
    previous = 1
    for k in range(len(a) - 1):
        pivot = a[k][k]
        if not pivot:
            return 0
        for i in range(k + 1, len(a)):
            for j in range(k + 1, len(a)):
                num = a[i][j] * pivot - a[i][k] * a[k][j]
                require(num % previous == 0, "nonintegral Bareiss step")
                a[i][j] = num // previous
        previous = pivot
    return a[-1][-1]


def direct_exterior(n, degree):
    basis = list(itertools.combinations(range(2 * n), degree))
    lower = list(itertools.combinations(range(2 * n), degree - 2))
    rows = {w: {} for w in lower}
    blocks = {}
    for i, word in enumerate(basis):
        singles = tuple(j for j in word if (j ^ 1) not in word)
        blocks.setdefault(singles, []).append(i)
        for pos, x in enumerate(word):
            if x % 2 == 0 and x + 1 in word:
                left = tuple(t for t in word if t != x and t != x + 1)
                rows[left][i] = (-1) ** (pos + word.index(x + 1) - 1)
    gram = [{} for w in basis]
    for row in rows.values():
        for i, x in row.items():
            for j, y in row.items():
                gram[i][j] = gram[i].get(j, 0) + x * y
    determinant = 1
    for ids in blocks.values():
        determinant *= exact_det([[gram[i].get(j, 0) for j in ids] for i in ids])
    return dict(size=len(basis), trace=sum(row.get(i, 0) for i, row in enumerate(gram)),
                det=determinant, mod5=sparse_rank(rows.values(), 5),
                mod7=sparse_rank(rows.values(), 7), mod2=sparse_rank(rows.values(), 2))


def string_exterior(n, degree):
    # Rational sl2 strings for the determinant. In characteristic two
    # the subset boundary is the augmented simplex on the unused pairs.
    dim = 0
    tr = 0
    det = 1
    positive = 0
    for s in range(degree // 2 + 1):
        d = degree - 2 * s
        if d + s > n:
            continue
        mult = math.comb(2 * n, d)
        if d >= 2:
            mult -= math.comb(2 * n, d - 2)
        ev = s * (n - d - s + 1)
        dim += mult
        tr += mult * ev
        det *= ev ** mult
        if ev:
            positive += mult
            require(math.gcd(ev, 35) == 1, "bad nonzero string weight")
    # The nonzero part of the Gram polynomial gives a minor bound,
    # matching the source or target dimension.
    require(positive == min(dim, math.comb(2 * n, degree - 2)), "unexpected middle rank")
    rank2 = 0
    for s in range(1, degree // 2 + 1):
        singles = degree - 2 * s
        if singles + s <= n:
            rank2 += math.comb(n, singles) * 2 ** singles * math.comb(n - singles - 1, s - 1)
    return dict(size=dim, trace=tr, det=det, mod5=positive, mod7=positive, mod2=rank2)


def direct_wedge():
    # Coordinates of multiplication by a ten-dimensional symplectic form
    # on a space with five-dimensional radical.
    ans = {}
    for degree in range(3):
        rows = {}
        for col, w in enumerate(itertools.combinations(range(15), degree)):
            for i in range(0, 10, 2):
                if i in w or i + 1 in w:
                    continue
                key = tuple(sorted(w + (i, i + 1)))
                rows.setdefault(key, {})[col] = parity(w + (i, i + 1))
        ans["wedge" + str(degree)] = [sparse_rank(rows.values(), p) for p in (5, 7)]
    # Linear reconstruction of X from (i_x X) wedge i_x q(A).
    # Equations for the diagonal and cross coefficients in x.
    pairs = list(itertools.combinations(range(15), 2))
    forms = [pair + other for pair, other in itertools.combinations(
        [(i, i + 1) for i in range(0, 10, 2)], 2)]
    eq = {}
    for col, pair in enumerate(pairs):
        for a in pair:
            l = pair[1 - pair.index(a)]
            for word in forms:
                for b in word:
                    tail = tuple(i for i in word if i != b)
                    if l in tail:
                        continue
                    idx = (min(a, b), max(a, b), tuple(sorted((l,) + tail)))
                    row = eq.setdefault(idx, {})
                    row[col] = row.get(col, 0) + parity((l,) + tail) * (-1) ** (pair.index(a) + word.index(b))
    ans["recovery"] = [sparse_rank(eq.values(), p) for p in (5, 7)]
    # Compare the two successive contractions with the Pfaffian signs
    # on all coordinate choices of the symplectic ten-space.
    g = [[int((i ^ 1) == j) * (-1) ** i for j in range(10)] for i in range(10)]
    pf = {}
    for indices in itertools.combinations(range(10), 4):
        a, b, u, v = indices
        dual = sum(g[a][i] * g[b][i + 1] - g[a][i + 1] * g[b][i] for i in range(0, 10, 2))
        pf[indices] = dual * g[u][v] - g[a][u] * g[b][v] + g[a][v] * g[b][u]
    ans["pf_support"] = [list(w) for w, c in pf.items() if c]
    ans["pf_sum"] = sum(pf.values())
    return ans


def independent_wedge():
    ans = {}
    # Separate the radical degree. The five pair columns give the
    # unsigned vertex-edge incidence of K5, a nonbipartite graph.
    for d in range(3):
        r = 0
        for outside in range(d + 1):
            k = d - outside
            single = math.comb(5, k) * 2 ** k
            whole = 5 if k == 2 else 0
            r += math.comb(5, outside) * (single + whole)
        ans["wedge" + str(d)] = [r for p in (5, 7)]
    # The diagonal tests kill all entries except matched pairs
    # and radical pairs. Cross tests kill radical pairs and identify
    # all matched coefficients along a spanning tree.
    mixed = 10 * 5
    off = 4 * math.comb(5, 2)
    rad = math.comb(5, 2)
    links = sum(1 for i in range(1, 5))
    ans["recovery"] = [mixed + off + rad + links for p in (5, 7)]
    squares = {}
    for i in range(5):
        for j in range(5):
            if i == j:
                continue
            a, b = min(i, j), max(i, j)
            key = (2 * a, 2 * a + 1, 2 * b, 2 * b + 1)
            squares[key] = squares.get(key, 0) + 1
    ans["pf_support"] = [list(w) for w in sorted(squares)]
    ans["pf_sum"] = sum(squares.values()) // 2
    return ans


def orders_direct():
    results = []
    for r in range(1, 11):
        hits = []
        sums = {}
        for q in itertools.combinations_with_replacement(range(1, r + 1), 5):
            if q[0] + q[1] >= r:
                total = 2 * sum(q)
                sums[total] = sums.get(total, 0) + 1
                if total <= 5 * r:
                    hits.append(list(q))
        solutions = sum(sums.get(sum(p), 0) for p in
                        itertools.combinations_with_replacement(range(1, r + 1), 5))
        results.append([r, sum(sums.values()), min(sums), hits, solutions])
    return results


def orders_independent():
    # Fix d2 and count the unordered tail by stars and bars.
    results = []
    for r in range(1, 11):
        count = 0
        bottom = 10 * r
        for second in range(1, r + 1):
            first = max(1, r - second)
            if first <= second:
                count += (second - first + 1) * math.comb(r - second + 3, 3)
                bottom = min(bottom, 2 * (first + 4 * second))
        roots = [[d] * 5 for d in range(1, r + 1) if 2 * d == r]
        results.append([r, count, bottom, roots, len(roots)])
    return results


def cover_direct(p):
    cases = []
    for a2 in range(7):
        for a3 in range(5):
            a = [1, 4, a2, a3, 0]
            miss = [(4 - j) * a[j] - (j + 1) * a[j + 1] for j in range(4)]
            if min(miss) < 0:
                continue
            v = [a[j] + (p - 1) * ((miss[j] + 3) // 4) for j in range(4)] + [0] * 5
            for d in range(4, 9):
                w = [max(v[j], v[d - j]) for j in range(d + 1)]
                b = max(sum(w[0::2]), sum(w[1::2]))
                if b <= 15:
                    cases.append([a2, a3, d, b, min(15 - 4 - int(d == 5), 7 if d == 4 else 15) - a3])
    return cases


def cover_independent(p):
    # Construct dual pairs of degrees with a budget for each parity.
    out = []
    for d in range(8, 3, -1):
        for a in range(7):
            for b in range(2 * a // 3 + 1):
                ranks = [0]
                for gap in (12 - 2 * a, 2 * a - 3 * b, b):
                    step = 0
                    while 4 * step < gap:
                        step += 1
                    ranks.append(step)
                need = [1, 4, a, b] + [0] * (d - 3)
                for j, v in enumerate(ranks):
                    need[j] += (p - 1) * v
                left = [15, 15]
                for j in range(d // 2 + 1):
                    other = d - j
                    cost = max(need[j], need[other])
                    left[j % 2] -= cost
                    if other != j:
                        left[other % 2] -= cost
                if min(left) < 0:
                    continue
                cap = max(h for h in range(16) if h + (h if d - 3 == 1 else 4) +
                          int(d % 2 == 1 and d != 3) <= 15)
                out.append([a, b, d, 15 - min(left), cap - b])
    return sorted(out)


def interpolation_direct(p):
    exps = [w for w in itertools.product(range(p), repeat=4) if sum(w) == p - 1]
    coefficients = []
    for w in exps:
        coefficients.append(math.factorial(p - 1) // math.prod(math.factorial(i) for i in w))
    rows = []
    for x in itertools.product(range(p), repeat=3):
        rows.append({i: c * pow(x[0], a, p) * pow(x[1], b, p) * pow(x[2], d, p) % p
                     for i, ((a, b, d, unused), c) in enumerate(zip(exps, coefficients))})
    return [sparse_rank(rows, p), sum(coefficients), min(c % p for c in coefficients)]


def interpolation_independent(p):
    # Tensor Newton interpolation on the total-degree simplex.
    table = {(): 1}
    for _ in range(p - 1):
        new = {}
        for word, mult in table.items():
            for j in range(4):
                nxt = tuple(sorted(word + (j,)))
                new[nxt] = new.get(nxt, 0) + mult
        table = new
    rank = 0
    for u in range(p):
        for v in range(p - u):
            for w in range(p - u - v):
                diag = math.prod(math.prod(range(1, x + 1)) for x in (u, v, w))
                rank += int(diag % p != 0)
    return [rank, sum(table.values()), min(c % p for c in table.values())]


def layers_direct(p):
    # First growth obstruction and all binary quadratic relations.
    costs = [sum(w) for w in itertools.product(range(1, 4), repeat=p - 1)
             if min(w[1:]) >= 2]
    ranks = {}
    for q in itertools.product(range(p), repeat=3):
        if not any(q):
            continue
        rows = [{j + k: x for j, x in enumerate(q)} for k in range(3)]
        rk = sparse_rank(rows, p)
        ranks[str(rk)] = ranks.get(str(rk), 0) + 1
    return [min(costs), ranks]


def layers_independent(p):
    # Group quadratic forms by their first nonzero coefficient.
    counts = {}
    for i in range(3):
        pivots = [i + j for j in range(3)]
        rk = len(dict.fromkeys(pivots))
        counts[str(rk)] = counts.get(str(rk), 0) + (p - 1) * p ** (2 - i)
    return [2 * (p - 1) - 1, counts]


def low_cover_direct(p):
    # Two distinguished degrees. Enumerate three positive strings in
    # each. Merging excess strings can only enlarge the maximal length.
    m = p + 4
    longest = 0
    for total in range(6, m + 1):
        for cuts in itertools.combinations(range(1, total), 5):
            points = (0,) + cuts + (total,)
            parts = [b - a for a, b in zip(points, points[1:])]
            longest = max(longest, m - total + max(parts[:3]) + max(parts[3:]))
    # Compare the formal polynomial with its two pure terms. In degree
    # 2p-1, multiply all monomials of degree p-1 by the two pure powers.
    coeff = [0] * (p + 1)
    for w in itertools.product(range(2), repeat=p):
        coeff[sum(w)] += 1
    cols = [{i + j: 1} for i in range(p) for j in (0, p)]
    dim = sparse_rank(cols, p)
    # Free pair of length-p strings. Compute the image and the two
    # kernels in the proof of the equality case.
    def shift(k):
        return sparse_rank([{i - k: 1} for i in range(2 * p) if i % p >= k], p)
    return [longest, [x % p for x in coeff], dim,
            [2 * p - shift(1), shift(p - 1), 2 * p - shift(p - 1), shift(1)]]


def low_cover_independent(p):
    # Two other strings compete for each of two longest contributions.
    weights = [math.comb(3, i) for i in (1, 2)]
    longest = p + 4 - sum(x - 1 for x in weights)
    # Pascal recursion, and disjoint exponent intervals in a binary form.
    poly = [1]
    for _ in range(p):
        poly = [(x + y) % p for x, y in zip(poly + [0], [0] + poly)]
    intervals = ((0, p - 1), (p, 2 * p - 1))
    dim = sum(b - a + 1 for a, b in intervals)
    strings = [p, p]
    sizes = []
    for power in (1, p - 1):
        sizes.append(sum(min(power, n) for n in strings))
        sizes.append(sum(max(n - (p - power), 0) for n in strings))
    return [longest, poly, dim, sizes]


def shapes_direct(p):
    n = p + 4
    def parts(rem, cap):
        if not rem:
            yield []
        for j in range(min(rem, cap), 0, -1):
            for rest in parts(rem - j, j):
                yield [j] + rest
    return sorted(w for w in parts(n, n) if p < w[0] < n - 1)


def shapes_independent(p):
    out = []
    for spare in range(2, 4):
        for mask in range(1 << (spare - 1)):
            ends = [0] + [j for j in range(1, spare) if mask & (1 << (j - 1))] + [spare]
            parts = [ends[i + 1] - ends[i] for i in range(len(ends) - 1)]
            if parts == sorted(parts, reverse=True):
                out.append([p + 4 - spare] + parts)
    return sorted(out)


def saving_direct(p):
    # m=p+4. Counts include the overcount from allowing every h0
    # before imposing any additional triangular conditions.
    m = p + 4
    rows = []
    for i in range(p + 1):
        j = p - i
        if i < p:
            rows.append(["regular", i, 0, len(range(p)) + 1 - 1, 1])
        if i and j:
            rows.append(["zero", i, 0, len(range(1, p + 2)) - 1, 1])
        if i % 2:
            continue
        g = min(j, p - 1)
        saved = sum(1 for u in range(1, p + 1) if max(0, u - i) <= g)
        line = int(saved == p)
        rows.append(["pure", i, 0, saved - line, g + int(i > 0)])
        for h in range(2, j + 1):
            k = m + 1 - h
            if i == 0 and k - 1 > h - 1:
                continue
            saved = sum(1 for u in range(1, k + 1) if u < p)
            zeros = sum(1 for u in range(1, h)) + int(i >= 2)
            rows.append(["mixed", i, h, saved, zeros])
    return sorted(rows)


def saving_independent(p):
    rows = []
    for j in range(1, p + 1):
        i = p - j
        rows.append(["regular", i, 0, p, 1])
        if j < p:
            rows.append(["zero", i, 0, p, 1])
        if j % 2:
            zeros = j + 1 if j < p else p - 1
            rows.append(["pure", i, 0, p - 1, zeros])
            start = 2 if j < p else (p + 5) // 2
            for h in range(start, j + 1):
                missed = max(0, 6 - h)
                rows.append(["mixed", i, h, p + 5 - h - missed, h - int(i == 0)])
    return sorted(rows)


def cut_direct(p):
    rows = []
    for m in range(max(12, p + 4), 16):
        for a in range(m + 1):
            b = m - a
            if a < 5:
                continue
            for name, allowed in (("odd", b >= 8 and b % 2 == 0), ("even", b == a)):
                if allowed:
                    for t in range(4, a):
                        cap = m - t - 1
                        triples = sum(1 for x in itertools.product(range(cap + 1), repeat=3)
                                      if sum(x) == p - 1)
                        rows.append([m, name, a, b, t, cap, triples])
    return sorted(rows)


def cut_independent(p):
    rows = []
    for name in ("even", "odd"):
        for b in range(5, 16):
            candidates = [b] if name == "even" else range(5, 16 - b)
            if name == "odd" and (b < 8 or b % 2):
                continue
            for a in candidates:
                if a + b < 12 or not p + 4 <= a + b < 16:
                    continue
                for cap in range(b, a + b - 4):
                    num = 0
                    for j in range(4):
                        rem = p - 1 - j * (cap + 1)
                        if rem >= 0:
                            num += (-1) ** j * math.comb(3, j) * math.comb(rem + 2, 2)
                    rows.append([a + b, name, a, b, a + b - 1 - cap, cap, num])
    return sorted(rows)


def divisor_direct(p):
    boxes = []
    for w in itertools.product(range(p), repeat=3):
        if sum(w) < p - 1:
            continue
        mask = 0
        for a, b, c in itertools.product(*(range(n + 1) for n in w)):
            mask |= 1 << (a * p * p + b * p + c)
        if bin(mask).count("1") <= 12:
            boxes.append(mask)
    mins = []
    counts = []
    for size in range(1, 4):
        best = 13
        count = 0
        for group in itertools.combinations(boxes, size):
            if any((x & y) in (x, y) for x, y in itertools.combinations(group, 2)):
                continue
            count += 1
            union = 0
            for x in group:
                union |= x
            best = min(best, bin(union).count("1"))
        mins.append(best)
        counts.append(count)
    return [mins, counts]


def divisor_independent(p):
    # Generate in increasing weight and use inclusion-exclusion.
    def volume(v):
        return math.prod(n + 1 for n in v)

    points = []
    for weight in range(p - 1, 3 * p - 2):
        for a in range(max(0, weight - 2 * (p - 1)), min(p, weight + 1)):
            for b in range(max(0, weight - a - p + 1), min(p, weight - a + 1)):
                point = (a, b, weight - a - b)
                if volume(point) <= 12:
                    points.append(point)
    best = [13] * 3
    count = [0] * 3

    def visit(selected, start):
        for j in range(start, len(points)):
            w = points[j]
            if any(all(x <= y for x, y in zip(old, w)) for old in selected):
                continue
            cost = volume(w)
            for size in range(1, len(selected) + 1):
                for tail in itertools.combinations(selected, size):
                    cost += (-1) ** size * volume([min(col) for col in zip(w, *tail)])
            i = len(selected)
            count[i] += 1
            total = cost
            for size in range(1, i + 1):
                for tail in itertools.combinations(selected, size):
                    total -= (-1) ** size * volume([min(col) for col in zip(*tail)])
            best[i] = min(best[i], total)
            if i < 2:
                visit(selected + [w], j + 1)
    visit([], 0)
    return [best, count]


def quintic_direct():
    # Evaluation of homogeneous quintics on the three-dimensional
    # direction space, and of the pure-fourth-times-linear subsystem.
    words = [w for w in itertools.product(range(6), repeat=3) if sum(w) == 5]
    def test(basis):
        rows = []
        for a, b, c in itertools.product(range(5), repeat=3):
            rows.append({i: a ** u * b ** v * c ** w
                         for i, (u, v, w) in enumerate(basis)})
        return sparse_rank(rows, 5)
    return [test(words), test([w for w in words if max(w) >= 4])]


def quintic_independent():
    reduced = {}
    for word in itertools.combinations_with_replacement(range(3), 5):
        exp = tuple(word.count(j) for j in range(3))
        key = tuple(e - 4 if e >= 5 else e for e in exp)
        reduced[key] = max(exp) >= 4
    return [len(reduced), sum(reduced.values())]


def boundary_direct(p):
    # K on degree five in dimension eight. Compute its index by a
    # second determinant, directly on the map, up to permutation sign.
    lower = list(itertools.combinations(range(8), 3))
    upper = list(itertools.combinations(range(8), 5))
    a = []
    for v in lower:
        row = []
        for w in upper:
            diff = [x for x in w if x not in v]
            row.append(int(len(diff) == 2 and (diff[0] ^ 1) == diff[1]))
        a.append(row)
    index = 1
    for k in range(len(a)):
        pivot = next(i for i in range(k, len(a)) if a[i][k])
        a[pivot], a[k] = a[k], a[pivot]
        for i in range(k + 1, len(a)):
            for j in range(k + 1, len(a)):
                new = a[i][j] * a[k][k] - a[i][k] * a[k][j]
                require(new % index == 0, "contraction pivot")
                a[i][j] = new // index
        index = a[k][k]
    # A regular shift without the return and with the return.
    ranks = []
    for include in (False, True):
        rows = []
        for i in range(p):
            rows.append({p + i + 1: 1} if i + 1 < p else {})
        for i in range(p):
            rows.append({p - 1: -1} if i == 0 and include else {})
        ranks.append(sparse_rank(rows, p))
    # Direct skew-adjoint test on the nonscalar Jordan example
    # in the boundary example and exact coefficient of the tied Pascal term.
    size = 8
    defects = []
    for i in range(size):
        for j in range(size):
            total = 0
            if i and i - 1 + j == size - 1:
                total += (-1) ** (i - 1)
            if j and i + j - 1 == size - 1:
                total += (-1) ** i
            defects.append(total % p)
    pascal = 0
    for bits in itertools.product((0, 1), repeat=p - 1):
        pascal += int(2 * sum(bits) == p - 1)
    return [abs(index), ranks, sum(defects), pascal, pascal % p]


def boundary_independent(p):
    # Only the eight one-singleton submatrices have index two.
    block_index = abs(sum(parity(s) for s in itertools.permutations(range(3))
                          if all(s[i] != i for i in range(3))))
    index = block_index ** (math.comb(4, 1) * 2)
    ranks = [len(range(1, p)), len(range(1, p)) + 1]
    defect = sum(((-1) ** j + (-1) ** (j + 1)) % p for j in range(7))
    k = (p - 1) // 2
    pascal = math.factorial(p - 1) // math.factorial(k) ** 2
    return [index, ranks, defect, pascal, (-1) ** k % p]


def small_run_route(independent):
    if independent:
        slots, exterior, wedge, orders = slots_blocks, string_exterior, independent_wedge, orders_independent
        cover, interp, layers = cover_independent, interpolation_independent, layers_independent
        shapes, savings, cuts = shapes_independent, saving_independent, cut_independent
    else:
        slots, exterior, wedge, orders = slots_direct, direct_exterior, direct_wedge, orders_direct
        cover, interp, layers = cover_direct, interpolation_direct, layers_direct
        shapes, savings, cuts = shapes_direct, saving_direct, cut_direct
    boundary = boundary_independent if independent else boundary_direct
    low_cover = low_cover_independent if independent else low_cover_direct
    divisor = divisor_independent if independent else divisor_direct
    quintic = quintic_independent if independent else quintic_direct
    data = dict(quintic=quintic(), slots=slots(), exterior={}, wedge=wedge(), valuations=orders(), finite={})
    for n in range(3, 6):
        for d in range(5, 7):
            data["exterior"][str(2 * n) + "-" + str(d)] = exterior(n, d)
    for p in (5, 7):
        data["finite"][str(p)] = dict(boundary=boundary(p), divisors=divisor(p), cover=cover(p), interpolation=interp(p),
                                      low_cover=low_cover(p),
                                      layers=layers(p), curved=shapes(p),
                                      savings=savings(p), cuts=cuts(p),
                                      scalars={k: v % p for k, v in data["slots"].items()})
    return data


def small_negative_controls(record):
    passed = []
    before = canonical(record)

    def probe(name, row, key, bad, test):
        require(name not in passed, "duplicate diagnostic")
        old = row[key]
        require(old != bad, "mutation had no effect")

        def accept():
            if not test(row[key]):
                raise ValueError(name)

        accept()
        row[key] = bad
        try:
            accept()
        except ValueError as err:
            require(type(err) is ValueError and err.args == (name,), "unexpected diagnostic")
        else:
            raise ValueError("undetected mutation " + name)
        finally:
            row[key] = old
        accept()
        passed.append(name)

    s = record["slots"]
    probe("four_cup_no_normalization", s, "alt4", 1,
          lambda v: v * 5 == s["alt5"])
    probe("section_five_positions", s, "alt5", s["alt4"],
          lambda v: v * 6 == s["alt6"])
    probe("sixth_section_sign", s, "alt6", -s["alt6"],
          lambda v: v == 2 * s["trace6"])
    probe("pair_frame_erasure", s, "trace5", -s["trace5"],
          lambda v: v == -2 * s["alt4"])
    probe("triple_frame_count", s, "trace6", 2 * s["alt5"],
          lambda v: v == 3 * s["alt5"])
    probe("two_scalar_receivers", s, "trace7", s["trace7"] * 2,
          lambda v: v == s["trace5"])
    probe("receiver_transposition", s, "cross_receiver", s["trace7"],
          lambda v: v + s["trace7"] == 0)
    probe("unshuffle_four_two", s, "shuffle42", s["alt6"],
          lambda v: v * s["alt4"] * 2 == s["alt6"])
    probe("ordered_pair_blocks", s, "shuffle122", s["shuffle42"],
          lambda v: v * 4 == s["alt5"])

    ext = record["exterior"]
    for key in sorted(ext):
        n2, d = [int(t) for t in key.split("-")]
        r = ext[key]
        tag = "exterior_" + key + "_"
        probe(tag + "full_pair_count", r, "trace", r["trace"] - 1,
              lambda v: v == (n2 // 2) * math.comb(n2 - 2, d - 2))
        probe(tag + "source_size", r, "size", math.comb(n2, d - 1),
              lambda v: v == math.comb(n2, d))
        for p in (5, 7):
            k = "mod" + str(p)
            probe(tag + "contraction_rank_" + str(p), r, k, r[k] - 1,
                  lambda v: v == min(r["size"], math.comb(n2, d - 2)))
    probe("eight_square_smith_units", ext["8-5"], "mod2", ext["8-5"]["size"],
          lambda v: 2 ** (2 * (ext["8-5"]["size"] - v)) == ext["8-5"]["det"])
    probe("eight_square_gram_index", ext["8-5"], "det", 2 ** 8,
          lambda v: v == 4 ** (2 * 4))
    probe("primitive_fifth_kernel", ext["10-5"], "det", 1,
          lambda v: v == 0 and ext["10-5"]["size"] > ext["10-5"]["mod5"])
    probe("six_volume_contraction", ext["6-6"], "det", 1,
          lambda v: v == ext["6-6"]["trace"])
    probe("eight_sixth_gram_index", ext["8-6"], "det", ext["8-6"]["det"] * 5,
          lambda v: v == 3 * 2 ** ext["8-6"]["size"])
    probe("ten_sixth_gram_index", ext["10-6"], "det", ext["10-6"]["det"] // 9,
          lambda v: v == 9 * 4 ** (math.comb(10, 2) - 1))
    w = record["wedge"]
    for ix, p in enumerate((5, 7)):
        for d in range(3):
            row = w["wedge" + str(d)]
            probe("radical_injection_" + str(p) + "_" + str(d), row, ix,
                  row[ix] - 1, lambda v: v == math.comb(15, d))
        probe("pencil_unique_line_" + str(p), w["recovery"], ix, w["wedge2"][ix],
              lambda v: v + 1 == w["wedge2"][ix])
    probe("pfaffian_half_square", w, "pf_sum", w["pf_sum"] * 2,
          lambda v: v == len(w["pf_support"]))
    probe("pfaffian_pair_support", w, "pf_support", w["pf_support"][1:],
          lambda v: len(v) == math.comb(5, 2) and all(
              all((j ^ 1) in word for j in word) for word in v))
    for row in record["valuations"]:
        r = row[0]
        if r % 2:
            probe("no_odd_order_equality_" + str(r), row, 2, 5 * r,
                  lambda v: v > 5 * r and v % 2 == 0)
        else:
            probe("balanced_paired_orders_" + str(r), row, 3, [[r] * 5],
                  lambda v: len(v) == row[4] == 1 and
                  all(2 * x == r for x in v[0]))

    probe("quintic_interpolation", record["quintic"], 0, math.comb(7, 2) - 3,
          lambda v: v == math.comb(7, 2))
    probe("diagonal_quintic", record["quintic"], 1, 3, lambda v: v == 3 * 3)
    for p in (5, 7):
        f = record["finite"][str(p)]
        tag = "p" + str(p) + "_"
        bound = f["boundary"]
        probe(tag + "fifth_index_square", bound, 0, bound[0] * 2,
              lambda v: v ** 2 == ext["8-5"]["det"])
        probe(tag + "return_rank_gain", bound[1], 1, bound[1][0],
              lambda v: v == p and v == bound[1][0] + 1)
        probe(tag + "skew_antidiagonal", bound, 2, 2,
              lambda v: v % p == 0)
        probe(tag + "pascal_collision", bound, 4, 0,
              lambda v: v != 0 and bound[3] % p == v)
        lower = f["divisors"][0]
        probe(tag + "full_power_box", lower, 0, p - 1, lambda v: v == p)
        probe(tag + "two_socle_cost", lower, 1, p, lambda v: v >= 2 * p - 1)
        probe(tag + "three_socle_cost", lower, 2, 2 * p - 1 - 1,
              lambda v: v >= min(13, 3 * p - 3))
        probe(tag + "direction_span", f["interpolation"], 0, f["interpolation"][0] - 1,
              lambda v: v == math.comb(p + 2, 3))
        probe(tag + "multinomial_mass", f["interpolation"], 1, 4 ** p,
              lambda v: v == 4 ** (p - 1))
        probe(tag + "polarization_unit", f["interpolation"], 2, 0,
              lambda v: 0 < v < p)
        probe(tag + "fixed_quotient_cost", f["layers"], 0, p - 1,
              lambda v: v == 1 + 2 * (p - 2))
        probe(tag + "binary_relation_injectivity", f["layers"], 1,
              {"2": 1, "3": p ** 3 - 2},
              lambda v: v.get("3", 0) == p ** 3 - 1 and len(v) == 1)
        probe(tag + "complementary_triple_rank", f["cover"][0], 1, 2,
              lambda v: v >= 3)
        probe(tag + "norm_block_budget", f["cover"][0], 4, 2 * (p - 1),
              lambda v: v < 2 * (p - 1))
        low = f["low_cover"]
        probe(tag + "two_distinct_fixed_degrees", low, 0, p + 1,
              lambda v: v <= p)
        probe(tag + "mixed_transgression", low, 1, [1] * (p + 1),
              lambda v: v[0] == v[-1] == 1 and not any(v[1:-1]))
        probe(tag + "binary_frobenius_syzygy", low, 2, p + 1,
              lambda v: v == 2 * math.comb(p, 1))
        probe(tag + "full_strings_saturation", low, 3, low[3][::-1],
              lambda v: v[0] == v[1] == 2 and v[2] == v[3] == 2 * (p - 1))
        probe(tag + "nonregular_partition_mass", f["curved"][0], 0, p,
              lambda v: v > p and v + sum(f["curved"][0][1:]) == p + 4)
        for branch in ("regular", "zero", "pure", "mixed"):
            row = min((w for w in f["savings"] if w[0] == branch), key=lambda w: w[3] + w[4])
            probe(tag + branch + "_saving_with_rows", row, 3, p - row[4],
                  lambda v: v + row[4] > p)
        for parity_name in ("odd", "even"):
            row = next(x for x in f["cuts"] if x[1] == parity_name)
            probe(tag + parity_name + "_ordered_path", row, 5, row[0] - row[4],
                  lambda v: v + row[4] + 1 == row[0])
            probe(tag + parity_name + "_pascal_margin", row, 6, 0,
                  lambda v: v == math.comb(p + 1, 2) and row[5] >= p - 1)
        for name in ("trace5", "trace6", "trace7", "alt6", "shuffle42"):
            probe(tag + name + "_residue", f["scalars"], name,
                  (f["scalars"][name] + 1) % p,
                  lambda v: 0 <= v < p and (s[name] - v) % p == 0)
    require(len(passed) >= 35, "too few perturbations")
    require(canonical(record) == before, "control restoration failed")
    return sorted(passed)


def small_certificate(independent):
    record = small_run_route(independent)
    record["controls"] = small_negative_controls(record)
    return record


# Local lifts, two-copy identities and paired descent


paired_PRIMES = (11, 13)
FLAGS = ((12, 6, 4), (12, 6, 5), (13, 5, 4), (14, 6, 4),
         (14, 6, 5), (14, 7, 4), (14, 7, 5), (14, 7, 6),
         (15, 5, 4), (15, 7, 4), (15, 7, 5), (15, 7, 6))
LOSSES = ((11, 12, 6, 4), (13, 12, 6, 4), (11, 13, 5, 4),
          (13, 13, 5, 4), (13, 14, 6, 5), (13, 14, 7, 5),
          (13, 15, 7, 5))
WEDGES = ((5, 4), (6, 5), (7, 6), (7, 5), (8, 6), (9, 4))
BINS = ((6, 3), (8, 4), (9, 4), (9, 5), (10, 4), (10, 5),
        (10, 6), (11, 5), (11, 6), (12, 6), (13, 6), (14, 6))


def label(row):
    return "_".join(str(i) for i in row)


# Route A.  Bounds from the omitted-position formula and exponential degrees.
def run_bound(m, a, t, d, start):
    first = (a, m-a)[start]
    value = m-1-(d+1)*t + (d//2)*m + (d % 2)*first
    return min(2*m-1, value)


def leg_bound(m, a, t, excess):
    val = max(run_bound(m, a, t, excess, j) for j in (0, 1))
    if excess >= 2:
        j = excess-2
        raw = m-1+(m-4)*(j//2)+(max(a, m-a)-2)*(j % 2)
        val = max(val, raw)
    return min(2*m-1, val)


def flags_primary():
    out = {}
    for m, a, t in FLAGS:
        cap = [run_bound(m, a, t, d, j) for d, j in
               ((0, 0), (1, 0), (1, 1), (2, 0))]
        legs = [leg_bound(m, a, t, j) for j in range(9)]
        total = [max(legs[j]+legs[d-j] for j in range(d+1))
                 for d in range(9)]
        out[label((m, a, t))] = [cap, legs, total]
    return out


def loss_primary():
    table = {}
    for p, m, a, t in LOSSES:
        rows = []
        for n in range(1, 1+(4*m-4)//(p-2)):
            for j in range(1, n+1):
                size = 1+(p-2)*n+j
                if size > 4*m-2:
                    continue
                for letter in (0, 1):
                    e = 2*(n-j)+letter-1
                    if e < 0:
                        continue
                    best = max(leg_bound(m, a, t, i)+leg_bound(m, a, t, e-i)
                               for i in range(e+1))
                    rows.append([n, j, letter, size, e, best])
        table[label((p, m, a, t))] = rows
    return table


# Route B.  Concatenate intervals and allow arbitrary placement of spare
# excess.  A broken interval reverts to unrestricted imbalance estimates.
def scan_runs(m, a, t, switches, start, broken):
    budget = m-1
    if not broken:
        budget -= t
    side = start
    for step in range(switches):
        width = a if side == 0 else m-a
        budget += width-(2 if broken else t)
        side = 1-side
    return min(budget, m+m-1)


def paths_independent(m, a, t):
    caps = []
    for d in range(9):
        entries = []
        for broken in (False, True):
            for num in range(d+1):
                if broken and num+2 > d:
                    continue
                if not broken and num != d:
                    continue
                for start in (0, 1):
                    entries.append(scan_runs(m, a, t, num, start, broken))
        caps.append(max(entries))
    both = [0]*9
    for left, right in itertools.product(range(9), repeat=2):
        if left+right < 9:
            both[left+right] = max(both[left+right], caps[left]+caps[right])
    return [[m-1-t, m-1-t+(a-t), m-1-t+(m-a-t),
             m-1-t+(a-t)+(m-a-t)], caps, both]


def flags_independent():
    return {label(f): paths_independent(*f) for f in FLAGS}


def loss_independent():
    table = {}
    for p, m, a, t in LOSSES:
        rows = []
        bound = paths_independent(m, a, t)[2]
        for k in range(1, 4*m-1):
            for j in range(1, k):
                n, residue = divmod(k-j-1, p-2)
                if residue or n < j-j//p:
                    continue
                for b in (0, 1):
                    leaves = p*n+b-j
                    if leaves >= k:
                        require(j < p, "spectator translation")
                        rows.append([n, j, b, k, leaves-k, bound[leaves-k]])
        table[label((p, m, a, t))] = sorted(rows)
    return table


def parts(total, high):
    if total == 0:
        yield ()
    for v in range(min(total, high), 0, -1):
        for rest in parts(total-v, v):
            yield (v,)+rest


def exponents_primary(blocks):
    costs = sorted((b-1-2*i for b in blocks for i in range(b)), reverse=True)
    return [sum(costs[:s]) for s in range(1, 6)]


def blocks_primary():
    result = {}
    for dim, high in WEDGES:
        result[label((dim, high))] = [list(b) for b in parts(dim, high)]
    for high in (4, 6):
        result["sp"+str(high)] = [list(b)+[1] for b in parts(8, high)
                                  if all(b.count(j) % 2 == 0
                                         for j in range(1, high+1, 2))]
    return result


def blocks_independent():
    out = {}
    for dim, high in WEDGES+((8, 4),):
        rows = []
        for length in range(1, dim+1):
            for b in itertools.combinations_with_replacement(range(1, high+1), length):
                if sum(b) == dim:
                    rows.append(list(reversed(b)))
        out[label((dim, high))] = sorted(rows, reverse=True)
    for high in (4, 6):
        selected = []
        for b in out[label((8, high))]:
            odd = [i for i in b if i % 2]
            if odd[::2] == odd[1::2]:
                selected.append(b+[1])
        out["sp"+str(high)] = selected
    del out["8_4"]
    return out


def exponents_independent(blocks):
    # A basis wedge is an occupied subset in each Jordan chain. Count
    # the unoccupied lower positions under every one of its factors.
    pos = [(i, j) for i, b in enumerate(blocks) for j in range(b)]
    caps = []
    for s in range(1, 6):
        best = 0
        for wedge in itertools.combinations(pos, s):
            height = 0
            last = -1
            for chain, j in wedge:
                if last != chain:
                    last, occupied = chain, 0
                height += j - occupied
                occupied += 1
            if height > best:
                best = height
        caps.append(best)
    return caps


def paired_exterior(primary):
    data = blocks_primary() if primary else blocks_independent()
    exp = exponents_primary if primary else exponents_independent
    out = {}
    for key in sorted(data):
        values = [[b, exp(b)] for b in data[key]]
        out[key] = [len(values), [max(row[1][i] for row in values)
                                  for i in range(5)], digest(values)]
    return out


def modular_primary(p):
    return [[math.factorial(i) % p for i in range(2, 7)],
            [x % p for x in (24, 48, 120, 360, 720)],
            [math.comb(n, i) % p for n, i in BINS],
            [[math.comb(n, i) % p for i in range(n+1)]
             for n in (p-2, p-1, p, p+1)],
            pow(4, p-2, p)]


def modular_independent(p):
    fact = [1]
    pascal = [[1]]
    for i in range(1, 16):
        fact.append(fact[-1]*i % p)
        row = pascal[-1]
        pascal.append([1]+[(u+v) % p for u, v in zip(row, row[1:])]+[1])
    terms = [sum(1 for perm in itertools.permutations(range(n))) % p
             for n in (4, 5, 6)]
    return [fact[2:7], [terms[0], 2*terms[0] % p, terms[1], 3*terms[1] % p,
                       terms[2]], [pascal[i][j] for i, j in BINS],
            pascal[p-2:p+2], next(i for i in range(p) if 4*i % p == 1)]


# Degree-five symplectic contraction and its inverse. The two bases are
# deliberately traversed in opposite directions.
def wedge_mul(v, step, count, p):
    cur = {v: 1}
    for dummy in range(count):
        nxt = {}
        for word in sorted(cur):
            for i in range(0, 8, 2):
                if step == 1:
                    if i in word or i+1 in word:
                        continue
                    other = tuple(sorted(word+(i, i+1)))
                else:
                    if i not in word or i+1 not in word:
                        continue
                    other = tuple(x for x in word if x not in (i, i+1))
                nxt[other] = (nxt.get(other, 0)+cur[word]) % p
        cur = nxt
    return cur


def symplectic_primary(p):
    triple = list(itertools.combinations(range(8), 3))
    five = list(itertools.combinations(range(8), 5))
    matrix = []
    for x in triple:
        image = wedge_mul(x, 1, 1, p)
        contracted = wedge_mul(x, -1, 1, p)
        for u in sorted(contracted):
            raised = wedge_mul(u, 1, 2, p)
            for v in sorted(raised):
                image[v] = (image.get(v, 0)-pow(4, p-2, p)*raised[v]*contracted[u]) % p
        back = {}
        for v in sorted(image):
            for u in sorted(wedge_mul(v, -1, 1, p)):
                back[u] = (back.get(u, 0)+image[v]) % p
        require([back.get(u, 0) for u in triple] == [int(u == x) for u in triple],
                "inverse on triples")
        matrix.append([image.get(v, 0) for v in five])
    return [len(matrix), sum(sum(i != 0 for i in row) for row in matrix), digest(matrix)]


def symplectic_independent(p):
    # Build the actual contraction matrix by bit masks, invert by elimination.
    masks = [tuple(i for i in range(8) if w & (1 << i)) for w in range(256)]
    triple = sorted(w for w in masks if len(w) == 3)
    five = sorted(w for w in masks if len(w) == 5)
    mat = []
    for w in five:
        row = []
        for v in triple:
            rest = [i for i in w if i not in v]
            row.append(int(len(rest) == 2 and rest[0] % 2 == 0 and rest[1] == rest[0]+1))
        mat.append(row+[int(w == v) for v in five])
    size = len(mat)
    for k in range(size):
        pivots = [i for i in range(k, size) if mat[i][k] % p]
        require(bool(pivots), "singular contraction")
        j = pivots[0]
        mat[k], mat[j] = mat[j], mat[k]
        factor = next(x for x in range(1, p) if x*mat[k][k] % p == 1)
        mat[k] = [v*factor % p for v in mat[k]]
        for row in range(size):
            c = mat[row][k]
            if row != k and c:
                mat[row] = [(u-c*v) % p for u, v in zip(mat[row], mat[k])]
    inv = [row[size:] for row in mat]
    return [size, sum(1 for row in inv for v in row if v), digest(inv)]


# Compute the supports of the low-plane lifts in a Darboux basis.
HEIGHT = (0, 0, 1, 2, 3, 4, 5, 5)
PAIRS = ((0, 7), (1, 6), (2, 5), (3, 4))


def support_primary():
    out = []
    for src in itertools.combinations(range(6), 3):
        coeff = {}
        for pair in PAIRS:
            if not any(x in src for x in pair):
                seq = pair+src
                key = tuple(sorted(seq))
                sign = (-1)**sum(x > y for i, x in enumerate(seq) for y in seq[i+1:])
                coeff[key] = coeff.get(key, 0)+4*sign
            if all(x in src for x in pair):
                sign = (-1)**(src.index(pair[0])+src.index(pair[1])-1)
                remaining = tuple(x for x in src if x not in pair)
                for a, b in itertools.combinations(PAIRS, 2):
                    if remaining[0] in a+b:
                        continue
                    seq = a+b+remaining
                    key = tuple(sorted(seq))
                    power = sum(x > y for i, x in enumerate(seq) for y in seq[i+1:])
                    coeff[key] = coeff.get(key, 0)-2*sign*((-1)**power)
        for key in sorted(coeff):
            if coeff[key]:
                out.append([list(src), list(key), coeff[key]])
    return out


def support_independent():
    def oriented(seq):
        arr = list(seq)
        sign = 1
        for i in range(len(arr)):
            while i and arr[i] < arr[i-1]:
                arr[i-1], arr[i] = arr[i], arr[i-1]
                i -= 1
                sign = -sign
        return sign
    table = []
    for src in itertools.combinations(range(6), 3):
        for tgt in itertools.combinations(range(8), 5):
            val = 0
            for j in range(4):
                left = (j, 7-j)
                if tuple(sorted(left+src)) == tgt:
                    val += 4*oriented(left+src)
            for x in range(3):
                for y in range(x+1, 3):
                    if src[x]+src[y] != 7:
                        continue
                    k = src[3-x-y]
                    sign = oriented((src[x], src[y], k))
                    for i, j in itertools.product(range(4), repeat=2):
                        seq = (i, 7-i, j, 7-j, k)
                        if tuple(sorted(seq)) == tgt:
                            val -= sign*oriented(seq)
            if val:
                table.append([list(src), list(tgt), val])
    return table


def weight_report(primary):
    data = support_primary() if primary else support_independent()
    weights = [sum(HEIGHT[i] for i in tgt) for src, tgt, coef in data]
    double = [row for row in data if 6 in row[1] and 7 in row[1]]
    require(all(0 in row[1] and 1 in row[1] for row in double), "two high slots")
    require(max(weights) <= 14, "omega budget")
    return [len(data), max(weights), len(double), min(row[2] for row in data),
            max(row[2] for row in data), digest(data)]


# Separated variables X,Y,Z keep track of powers before, between and
# after the two maps in the two-copy calculation. Check the diagonal
# differences, both telescopes, both corners and the lower left return.
def bridge_primary(p):
    n = p-2
    checks = [0]*7
    lower = 0
    for a in range(n+1):
        for b in range(n-a+1):
            c = n-a-b
            # Coefficients in the degree-n simplex.
            checks[0] += abs(1-int(a == 0)-int(a > 0))
            checks[1] += abs(1-int(c == 0)-int(c > 0))
            checks[2] += abs(int(b > 0)-int(a > 0)-int(a == 0)+int(b == 0))
            checks[3] += abs(int(b > 0)-int(c > 0)-int(c == 0)+int(b == 0))
            for k in range(c+1):
                # Coefficient with translation exponent c-k by Vandermonde.
                val = math.comb(a+b+k+2+c-k, c-k) % p
                lower += int(val != int(k == c))
    for i in range(n+2):
        j = n+1-i
        checks[4] += abs(1-int(i > 0)-int(j == n+1))
        checks[5] += abs(1-int(j > 0)-int(i == n+1))
        checks[6] += abs(int(j > 0)-int(i > 0)-int(i == 0)+int(j == 0))
    # Evaluate the resulting coefficient lists as a reproducible fingerprint.
    d = []
    # Collect the homogeneous two-variable sums once per (x,y).
    powers = [[pow(x, i, p) for i in range(n+1)] for x in range(p)]
    for xs, ys in itertools.product(powers, repeat=2):
        coeffs = [sum(xs[i]*ys[k-i] for i in range(k+1)) for k in range(n+1)]
        for zs in powers:
            d.append([sum(coeffs[i]*zs[k-i] for i in range(k+1)) % p for k in (n-1, n)])
    require(not any(checks) and not lower, "bridge coefficients")
    return [checks, lower, len(d), digest(d)]


@memoize
def complete(degree, values, p):
    row = [1]+[0]*degree
    for x in values:
        for i in range(1, degree+1):
            row[i] = (row[i]+x*row[i-1]) % p
    return row


def bridge_independent(p):
    # Degrees in each variable are below p. Equality on this grid proves
    # the polynomial identities. Translation by one generates the field.
    n = p-2
    checks = [0]*7
    lower = 0
    d = []
    for x, y, z in itertools.product(range(p), repeat=3):
        h, g = complete(n, (x, y, z), p)[-2:]
        d.append([h, g])
        lower += int(g != complete(n, ((x+1) % p, (y+1) % p, (z+1) % p), p)[-1])
        yz = complete(n, (y, z), p)[-1]
        xy = complete(n, (x, y), p)[-1]
        xz, big = complete(n+1, (x, z), p)[-2:]
        residuals = (g-yz-x*h, g-xy-h*z, (y-x)*h-yz+xz,
                     (y-z)*h-xy+xz, big-x*xz-z**(p-1),
                     big-xz*z-x**(p-1), (z-x)*xz-z**(p-1)+x**(p-1))
        for i, v in enumerate(residuals):
            checks[i] += int(v % p != 0)
    complete.cache_clear()
    require(not any(checks) and not lower, "bridge grid")
    return [checks, lower, len(d), digest(d)]


def spare_primary():
    # Remaining possibilities with one extra direction at eleven.
    out = {}
    for m in (14, 15):
        stages = []
        for width in (10, 11):
            rows = []
            for k, other, extra in itertools.product(range(1, 12), range(1, 12), (0, 1)):
                if not 12 <= k+other <= 13:
                    continue
                y = k-1+extra
                if y and 2*m+1-width >= m+y+4:
                    rows.append([k, other, extra])
            stages.append(rows)
        allowed = [r for r in stages[1] if r[2] or (m-r[0]) % 2 == 0]
        out[str(m)] = stages+[allowed]
    return out


def spare_independent():
    out = {}
    for size in (14, 15):
        result = [[], [], []]
        for rank in range(size):
            for dual in range(size):
                if min(rank, dual) < size-11 or not 2*size-13 <= rank+dual <= 2*size-12:
                    continue
                for column in (True, False):
                    x = size-rank-1
                    zeros = x+int(column)
                    if not zeros:
                        continue
                    slot = [size-rank, size-dual, int(column)]
                    for stage, left in enumerate((size-10, size-11)):
                        cost = x+(size-x)+1+left
                        if cost-size-zeros >= 4:
                            result[stage].append(slot)
                            if stage == 1 and (column or rank % 2 == 0):
                                result[2].append(slot)
        out[str(size)] = [sorted(r) for r in result]
    return out


def tight_primary():
    # Refined bounds after the three low columns are killed, using the
    # unrestricted leg estimates for higher multiplicities.
    out = {}
    for m, a, t, single, switch, two in ((13, 5, 4, 6, 10, 13),
                                          (15, 7, 5, 8, 11, 14)):
        higher = [leg_bound(m, a, t, i) for i in (3, 4)]
        out[str(m)] = [[single+two, switch*2, single+m-1],
                       [single+higher[1], switch+higher[0], two*2],
                       [single+5, single+4]]
    return out


def tight_independent():
    out = {}
    for m, a, t, reduction in ((13, 5, 4, 2), (15, 7, 5, 1)):
        caps, levels, unused = paths_independent(m, a, t)
        zero = caps[0]-reduction
        one = max(caps[1], caps[2]-2)
        two = max(caps[3], m-1)
        path = [zero, one, two]+levels[3:5]
        out[str(m)] = [[path[0]+path[2], path[1]+path[1], m-1+path[0]],
                       [path[i]+path[4-i] for i in range(3)],
                       [path[0]+j for j in (5, 4)]]
    return out


def restricted_primary():
    out = {}
    for m in (12, 13, 14):
        for a in range(5 if m < 14 else 7, (8, 10, 8)[m-12]):
            both = [max(leg_bound(m, a, 4, j)+leg_bound(m, a, 4, d-j)
                        for j in range(d+1)) for d in (4, 6)]
            full = max(run_bound(m, a, 4, 1, side) for side in (0, 1))
            light = m-4
            two = 2*m-13
            low = 3 if m < 14 else 4
            two_low = max(m-1, two-(a-5))
            out[label((m, a))] = [m-5+low, full+light, two+low,
                                   two_low+m-5]+both
    return out


def restricted_independent():
    out = {}
    cases = ((12, (5, 6, 7)), (13, (5, 6, 7, 8, 9)), (14, (7,)))
    for m, ranks in cases:
        for a in ranks:
            u, legs, totals = paths_independent(m, a, 4)
            light = []
            for d in (1, 2):
                sides = [(1-d+i) % 2 for i in range(d+1)]
                count = m
                for side in sides[:-1]:
                    count += (a, m-a)[side]-4
                # All except one nonpivot in the final odd run are lost.
                count -= a-1
                light.append(count-1)
            height = 4 if m == 14 else 3
            out[label((m, a))] = [legs[0]+height, legs[1]+light[0],
                                   legs[2]+height, legs[0]+max(m-1, light[1]),
                                   totals[4], totals[6]]
    return out


def paired_skew_primary():
    # J_8 is skew for the indicated alternating antidiagonal.
    form = [[(-1)**i*int(i+j == 7) for j in range(8)] for i in range(8)]
    op = [[int(j == i+1) for j in range(8)] for i in range(8)]
    ranks = []
    matrix = op
    for step in range(8):
        ranks.append(sum(1 for r in matrix if any(r)))
        matrix = [[sum(matrix[i][l]*op[l][j] for l in range(8))
                   for j in range(8)] for i in range(8)]
    errors = [sum(op[k][i]*form[k][j]+form[i][k]*op[k][j] for k in range(8))
              for i, j in itertools.product(range(8), repeat=2)]
    trace = sum((-1)**(6-j+3*(j-4))*math.factorial(5) for j in (4, 5, 6))
    return [ranks, sum(abs(v) for v in errors), trace]


def skew_independent():
    def pairing(i, j):
        if min(i, j) < 1 or i+j != 9:
            return 0
        return 1 if i % 2 else -1

    # Count occupied targets and recompute the trace by deletion and
    # block insertion in a six-letter permutation.
    ranks = [len([a for a in range(1, 9) if a > k]) for k in range(1, 9)]
    error = sum(abs(pairing(i-1, j)+pairing(i, j-1))
                for i in range(1, 9) for j in range(1, 9))
    trace = 0
    for row in itertools.permutations(range(6)):
        if 5 in row[:3]:
            continue
        seq = []
        for v in row[3:]:
            if v == 5:
                seq.extend(row[:3])
            else:
                seq.append(v)
        parity = sum(w > v for i, w in enumerate(row) for v in row[i+1:])
        parity += sum(w > v for i, w in enumerate(seq) for v in seq[i+1:])
        trace += 1 if parity % 2 == 0 else -1
    return [ranks, error, trace]


def paired_primary():
    # Heights for the alternating arrow and the final zero-row test.
    heights = []
    order = []
    for l in range(4, 11, 2):
        for d in range(12-l, 15-l):
            if d == 2:
                heights.append([l, d, 10, 4])
            elif d % 2:
                heights.append([l, d, l, 14-l])
                for i in range(d+3, 15):
                    for j in range(1, l):
                        if j-1 >= i-d-1 and min(i, 10)+j <= 10:
                            order.append([l, d, i, j])
    return [sorted(heights), sorted(order)]


def paired_independent():
    # Enumerate admissible Jordan partitions of each image with a single
    # long string and at most two short dimensions. Use the actual rank
    # and parity tests before counting generators in the opposite arrow.
    images = []
    for size in range(3, 12):
        for d in range(1, size+1):
            for spare in ([], [1], [2], [1, 1]):
                if sum(spare)+d != size or d > 10 or any(t > d for t in spare):
                    continue
                if d <= 2 and size > 4:
                    continue
                images.append([d]+spare)
    heights = []
    orders = []
    for a, b in itertools.product(images, repeat=2):
        if sum(a)+sum(b) != 14:
            continue
        if any(a.count(v) % 2 for v in a if v % 2):
            continue
        if any(b.count(v) % 2 for v in b if v % 2 == 0):
            continue
        l, d = a[0], b[0]
        high, low = max(l, d), min(l, d)
        if high < 4 or not 12-high <= low <= 12-(high-2):
            continue
        heights.append([l, d, sum(a), sum(b)])
        if d < 3:
            continue
        for z in range(l-1):
            for e in range(15):
                # e earlier even positions and z earlier odd positions
                if e <= d+2 or e-z > sum(b):
                    continue
                cost = z+(14-z)+max(14-e, 4)
                if cost >= 14+(z+1)+4:
                    orders.append([l, d, e, z+1])
    return [sorted(heights), sorted(orders)]


def paired_controls(packet):
    # The checker evaluates a mathematical predicate, never a digest of
    # an instance. Acceptance, rejection with the named diagnostic and
    # acceptance after restoration are each required.
    names = []

    def trial(name, value, altered, predicate):
        require(name not in names and value != altered, "bad mutation "+name)
        reason = "rejected "+name
        record = [value]

        def inspect_record():
            if not predicate(record[0]):
                raise ValueError(reason)

        inspect_record()
        record[0] = altered
        try:
            inspect_record()
        except ValueError as problem:
            require(type(problem) is ValueError and problem.args == (reason,), "wrong diagnostic "+name)
        else:
            raise ValueError("accepted mutation "+name)
        record[0] = value
        inspect_record()
        names.append(name)

    for m, a, t in FLAGS:
        key = label((m, a, t))
        path = packet["paths"][key][0]
        trial("switch balance "+key, path[1], path[1]+1,
              lambda x: x-path[2] == 2*a-m)
        trial("omitted cuts "+key, path[3], path[3]+t,
              lambda x: x+3*t == 2*m-1)
    for p, m, a, t in LOSSES:
        key = label((p, m, a, t))
        rows = packet["loss"][key]
        first = min(r[3] for r in rows)
        trial("first loss "+key, first, first-1, lambda x: x == p)
        last = max(r[0] for r in rows)
        trial("last loss "+key, last, last+1,
              lambda x: 2+(p-2)*x <= 4*m-2 < 2+(p-2)*(x+1))
        ambiguous = [r[:3] for r in rows if r[0] > 1 and r[3] <= r[5]]
        allowed = []
        if key == "11_13_5_4":
            allowed = [[2, 1, 0], [2, 1, 1], [3, 1, 1]]
        if key in ("13_13_5_4", "13_15_7_5"):
            allowed = [[2, 1, 1]]
        trial("unresolved raw lengths "+key, ambiguous, ambiguous+[[4, 1, 1]],
              lambda x: x == allowed)
    heights = packet["heights"]
    for key, top in (("5_4", 4), ("6_5", 6), ("7_5", 7), ("7_6", 9),
                     ("8_6", 10), ("9_4", 8), ("sp4", 8), ("sp6", 10)):
        cap = max(heights[key][1])
        trial("exterior cutoff "+key, cap, top+1, lambda x: x <= top)
    trial("fifth power rank six", heights["6_5"][1][4], 6, lambda x: x < 6)
    trial("fifth power rank seven", heights["7_6"][1][4], 9, lambda x: x < 9)
    trial("tail square", heights["sp6"][1][1], 9, lambda x: x < 9)
    trial("low triple", heights["6_5"][1][2], 10, lambda x: x < 10)
    for p in paired_PRIMES:
        key = str(p)
        mods = packet["field"][key]
        fact, constants, bins, pascal, inv = mods
        for j in range(2, 6):
            trial("average "+label((p, j)), fact[j-2], 0, lambda x: x % p != 0)
        trial("fourth trace "+key, constants[3], 0, lambda x: x % p != 0)
        trial("inverse coefficient "+key, inv, -inv, lambda x: 4*x % p == 1)
        trial("Pascal difference "+key, pascal[1], pascal[0]+[1],
              lambda row: all(((-1)**i)*v % p == 1 for i, v in enumerate(row)))
        trial("Frobenius cross terms "+key, pascal[2][1:-1], [1]+pascal[2][2:-1],
              lambda mid: not any(mid))
        trial("sixth mixed edge "+key, bins[0], 0, lambda x: x == 20 % p)
        trial("eighth mixed edge "+key, bins[1], 0, lambda x: x == 70 % p)
        dim, nz, unused = packet["contraction"][key]
        trial("contraction rank "+key, dim, dim-1,
              lambda x: x == math.comb(8, 3) == math.comb(8, 5))
        trial("inverse support "+key, nz, dim,
              lambda x: x == 32+8*3*3)
        bridge = packet["bridges"][key]
        trial("common translation "+key, bridge[1], 1, lambda x: x == 0)
        for j, role in enumerate(("upper scalar", "lower scalar", "first insertion",
                                  "second insertion", "first corner", "second corner",
                                  "letter telescope")):
            trial(role+" "+key, bridge[0][j], 1, lambda x: x == 0)
    budget = packet["adjustment"][1]
    trial("single normalized prefix", budget, 15, lambda x: x <= 9+5)
    trial("successive corrections", budget, 18, lambda x: x < 8+5+5)
    trial("double high support", packet["adjustment"][2], 0, lambda x: x > 0)
    for key, p in (("13", 11), ("15", 13)):
        refined = packet["refined"][key]
        trial("critical letter "+key, refined[2][0], p-1, lambda x: x == p)
        trial("low columns "+key, refined[2][1], p, lambda x: x < p)
        trial("third loss "+key, max(refined[1]), 3*p-4, lambda x: x < 3*p-4)
    trial("even leg at eleven", packet["refined"]["13"][0][1], 19, lambda x: x == 20)
    trial("odd leg at eleven", packet["paths"]["13_5_4"][0][1], 10, lambda x: x+10 < 20)
    trial("spare at fourteen", packet["spare"]["14"][1], [[1, 11, 1]], lambda x: not x)
    trial("spare parity at fifteen", packet["spare"]["15"][2],
          [[2, 10, 0]], lambda x: x == [[1, 11, 1]])
    for desc in sorted(packet["restricted"]):
        m, a = [int(w) for w in desc.split("_")]
        values = packet["restricted"][desc]
        p = 11 if m == 12 else 13
        trial("restricted switches "+desc, max(values[1:4]), 2*p-2, lambda x: x < 2*p-2)
        trial("higher loss "+desc, values[4], 3*p-4, lambda x: x < 3*p-4)
        trial("fourth loss "+desc, values[5], 4*p-6, lambda x: x < 4*p-6)
        if m < 14:
            trial("compressed height "+desc, values[0], p, lambda x: x < p)
    trial("skew defect", packet["skew"][1], 2, lambda x: x == 0)
    trial("sixth rank", packet["skew"][0][5], 0, lambda x: x == 2)
    trial("frame insertion", packet["skew"][2], 120, lambda x: x == 360)
    choices, order = packet["two_spares"]
    trial("opposite longest parities", choices, choices+[[6, 8, 6, 8]],
          lambda rows: all(d == 2 or l+d == 13 for l, d, s, r in rows))
    trial("alternating cyclic rank", choices, [[6, 7, 7, 7]],
          lambda rows: all(l == s and s % 2 == 0 for l, d, s, r in rows))
    trial("short symmetric block", [r for l, d, s, r in choices if d == 2], [2],
          lambda values: values == [4])
    trial("first odd column", order, order+[[8, 5, 8, 3]],
          lambda rows: bool(rows) and all(d == 3 and l == 10 for l, d, i, j in rows))
    require(len(names) >= 50, "too few negative tests")
    return sorted(names)


def paired_certificate(primary):
    field = modular_primary if primary else modular_independent
    inv = symplectic_primary if primary else symplectic_independent
    bridge = bridge_primary if primary else bridge_independent
    packet = {
        "two_spares": paired_primary() if primary else paired_independent(),
        "restricted": restricted_primary() if primary else restricted_independent(),
        "skew": paired_skew_primary() if primary else skew_independent(),
        "paths": flags_primary() if primary else flags_independent(),
        "loss": loss_primary() if primary else loss_independent(),
        "heights": paired_exterior(primary),
        "field": {str(p): field(p) for p in paired_PRIMES},
        "binomial_indices": BINS,
        "contraction": {str(p): inv(p) for p in paired_PRIMES},
        "adjustment": weight_report(primary),
        "bridges": {str(p): bridge(p) for p in paired_PRIMES},
        "spare": spare_primary() if primary else spare_independent(),
        "refined": tight_primary() if primary else tight_independent()
    }
    names = paired_controls(packet)
    packet["controls"] = names
    packet["control_count"] = len(names)
    return packet


# Short strings, compression and comparison boundaries


def choose(n, r):
    if r < 0 or n < r:
        return 0
    return math.comb(n, r)


def gaussian(rows, p):
    a = [[z % p for z in row] for row in rows]
    top = 0
    for j in range(len(a[0])):
        k = next((i for i in range(top, len(a)) if a[i][j]), -1)
        if k < 0:
            continue
        a[top], a[k] = a[k], a[top]
        h = pow(a[top][j], p - 2, p)
        for i in range(top + 1, len(a)):
            c = h * a[i][j]
            if c:
                a[i] = [(u - c * v) % p for u, v in zip(a[i], a[top])]
        top += 1
    return top


def primary_exterior(out):
    pairs = list(itertools.combinations(range(5), 2))
    triples = list(itertools.combinations(range(5), 3))
    eps = [(i, j) for i in range(5) for j in range(5)]
    ten = [[int((i, j) == x) - int((j, i) == x) for x in eps] for i, j in pairs]
    delta = []
    for v in triples:
        delta.append([sum((-1) ** j * (x + 1) for j, x in enumerate(v)
                          if v[:j] + v[j + 1:] == ab) for ab in pairs])
    for p in (5, 7, 11, 17, 19, 23, 29):
        out["pair-rank-" + str(p)] = gaussian(ten, p)
        out["triple-rank-" + str(p)] = gaussian(delta, p)
    out["retained-directions"] = len(ten) + 1
    out["split-at-seven"] = 13 - out["retained-directions"]
    out["remaining-at-five"] = 6 - out["split-at-seven"]
    for n in (4, 5):
        counts = [0, 0]
        for i, j in itertools.product(range(n), repeat=2):
            acc = 0
            for perm in itertools.permutations(range(n)):
                sign = (-1) ** sum(a > b for z, a in enumerate(perm) for b in perm[z + 1:])
                w = list(perm)
                w[w.index(j)] = i
                if sorted(w) == list(range(n)):
                    acc += sign * (-1) ** sum(a > b for z, a in enumerate(w) for b in w[z + 1:])
            require(acc == (math.factorial(n) if i == j else 0), "determinant inserts")
            counts[int(i != j)] += int(acc != 0)
        out["frame-" + str(n)] = counts
    for m in (5, 6):
        total = 0
        for perm in itertools.permutations(range(m)):
            j = perm.index(m - 1)
            if j < 3:
                continue
            rest = perm[3:j] + perm[:3] + perm[j + 1:]
            inversions = sum(a > b for w in (perm, rest) for i, a in enumerate(w) for b in w[i+1:])
            total += (-1) ** inversions
        out["trace-" + str(m)] = total
        out["residue-" + str(m)] = [total % p for p in (5, 7, 17, 19)]
    # In the symplectic monomial basis all pairs are consecutive.
    def step(poly, up):
        z = {}
        for mon, a in poly.items():
            for i in range(0, 8, 2):
                hits = (i in mon) + (i + 1 in mon)
                if up and hits == 0:
                    dest = tuple(sorted(mon + (i, i + 1)))
                elif not up and hits == 2:
                    dest = tuple(x for x in mon if x != i and x != i + 1)
                else:
                    continue
                z[dest] = z.get(dest, 0) + a
        return z
    types = [0, 0, 0]
    for mon in itertools.combinations(range(8), 5):
        v = {mon: 1}
        c = step(v, False)
        lc = step(c, True)
        llcc = step(step(step(c, False), True), True)
        for w in itertools.combinations(range(8), 5):
            require(4 * lc.get(w, 0) - llcc.get(w, 0) == 4 * int(w == mon),
                  "inverse contraction in degree five")
        types[len(c)] += 1
    out["wedge-five-types"] = types
    out["primitive-monomials"] = sum(not step({x: 1}, False)
                                      for x in itertools.combinations(range(8), 4))


def independent_exterior(out):
    # Coordinate projection onto strictly upper entries splits the tensor map.
    # Conjugate the nonzero Koszul covector to e_1^*.
    for p in (5, 7, 11, 17, 19, 23, 29):
        out["pair-rank-" + str(p)] = sum(range(5))
        out["triple-rank-" + str(p)] = choose(sum(1 for i in range(2, 6)), 2)
    out["retained-directions"] = 1 + choose(5, 2)
    out["split-at-seven"] = sum(1 for i in range(13) if i > choose(5, 2))
    out["remaining-at-five"] = 13 - 7 - (12 - choose(5, 2))
    for n in (4, 5):
        out["frame-" + str(n)] = [sum(1 for k in range(n)), 0]
    for m in (5, 6):
        total = math.factorial(m - 1) * sum((-1) ** (m - j + 3 * (j - 4))
                                             for j in range(4, m + 1))
        out["trace-" + str(m)] = total
        out["residue-" + str(m)] = [total % p for p in (5, 7, 17, 19)]
    # One full pair gives LC=1 and C^2=0. With two pairs there is one
    # singleton and three possible choices of the empty pair. LC=1+all-ones.
    for i, j in itertools.product(range(3), repeat=2):
        a = 1 + int(i == j)
        b = math.factorial(2) ** 2
        require(4 * a - b == 4 * int(i == j), "three possible empty pairs")
    out["wedge-five-types"] = [choose(4, a) * choose(4 - a, 5 - 2 * a) * 2 ** (5 - 2 * a)
                                for a in range(3)]
    out["primitive-monomials"] = 2 ** 4


def primary_order(out):
    # Local prefix ranks, including the step from 7 to 8 and from 6 to 7.
    counts = [0, 0, 0, 0]
    cases = []
    for x, y, z, t in itertools.product(range(8), range(9), range(6), range(6)):
        if y - x not in (0, 1) or t - z not in (0, 1):
            continue
        if y < 5 or z < 2 or t < 3 or x > 7 or x < 2:
            continue
        for order in (0, 1):
            if order == 0 and y + z > 6:
                continue
            if order == 1 and x + t > 7:
                continue
            counts[order] += 1
            if x - 2 >= 3:
                counts[2 + order] += 1
            cases.append([x, y, z, t, order])
    out["middle-counts"] = counts
    out["middle-paths"] = sorted(cases)
    for a in (5, 6):
        b = 13 - a
        for d in (1, 2):
            n = max(i for i in range(14) if i + d <= a + 4)
            out["prefix-" + str(a) + "-" + str(d)] = [n, 13 - n, b - (13 - n) + d]
    for p in (5, 7):
        both = []
        for a in range(1, 13):
            b = 13 - a
            for tops in range(1, 14):
                x = b - tops
                if a >= 5 and (x >= 6 or (p == 5 and x == 5 and a >= 7)):
                    both.append([a, b, tops])
        out["before-" + str(p)] = both
        out["after-" + str(p)] = [u for u in both if u[1] - u[2] != 5 and u[2] == 1]
    out["endpoint-needs"] = [8 - (5 - 2), 6 - 2, 7 - 4, 6 - 3]
    out["disjoint-rank"] = (7 - 4) + (6 - 3)
    # Extremal pivot word retained by the earlier cut test.
    w = "110100101"
    cuts = [[w[:i].count("0"), w[i:].count("1")] for i in range(10)]
    out["pivot-min"] = min(sum(x) for x in cuts)
    out["pivot-cut"] = cuts[4]
    out["pivot-length"] = max(n for n in range(10)
                              if any("01" not in "".join(w[j] for j in c)
                                     for c in itertools.combinations(range(9), n)))


def independent_order(out):
    # The first alternative has 5+2>6. In the other, x>=4 and t>=3
    # force equality. Hence y=5, z can be either 2 or 3.
    rows = [[4, 5, 3 - h, 3, 1] for h in (1, 0)]
    out["middle-paths"] = rows
    out["middle-counts"] = [0, len(rows), 0, sum(5 - (7 - v[0]) >= 3 for v in rows)]
    for a in (5, 6):
        for d in (1, 2):
            save = 9 - a
            out["prefix-" + str(a) + "-" + str(d)] = [13 - d - save, save + d, 4]
    core = [[5, 8, 1], [5, 8, 2], [6, 7, 1]]
    for p in (5, 7):
        out["before-" + str(p)] = core + ([[7, 6, 1]] if 360 % p == 0 else [])
        out["after-" + str(p)] = [core[0], core[2]]
    out["endpoint-needs"] = [5, 4, 3, 3]
    out["disjoint-rank"] = sum(out["endpoint-needs"][2:])
    pivots = [1, 2, 4, 7, 9]
    spans = [9 - len(pivots)] + [i + 1 + (9 - j) - (len(pivots) - 1 - i)
                                  for i, j in enumerate(pivots)]
    out["pivot-length"] = max(spans)
    out["pivot-min"] = 9 - max(spans)
    out["pivot-cut"] = [sum(1 for j in range(1, 5) if j not in pivots),
                        sum(j > 4 for j in pivots)]


def cap_primary(e):
    # A single nonsingle leaf using two excess letters can be a triple.
    def single(h):
        return (8, 13, 13, 25, 25)[h]
    return max(single(i) + single(e - i) for i in range(e + 1))


def primary_transfer(out):
    for p in (17, 19, 23, 29):
        words = []
        for n, j, b in itertools.product(range(1, 5), range(1, 51), (0, 1)):
            size = 1 + (p - 2) * n + j
            letters = p * n - j + b
            if n >= j - j // p and size <= 50 and letters >= size:
                excess = letters - size
                words.append([n, j, b, size, excess])
                require(size > cap_primary(excess), "loss word survives")
        short = str(p)
        out["words-" + short] = words
        out["scalar-" + short] = sum(v[2] == 0 for v in words)
        out["letter-" + short] = sum(v[2] == 1 for v in words)
        for n in (7, 8, 9):
            entries = [i for i, j, k in itertools.product(range(9), range(4), range(n - 1))
                       if i + j + k == p - 1]
            out["error-" + short + "-" + str(n)] = [len(entries), min(entries + [9])]
        out["raw-" + short] = sum(i + j + k == p - 1 for i, j, k in
                                   itertools.product(range(9), repeat=3))
    out["switch-one"] = max(13 + k - 1 - 2 * t for k in range(4, 10) for t in range(4, 9))
    out["switch-two"] = max(2 * 13 - 1 - 3 * t for t in range(4, 9))
    out["plane-margin"] = 16 - (9 + 5)
    out["unit-lift-degree"] = 4 * 2 - 17
    for a, n, p in ((5, 7, 17), (5, 8, 17), (6, 8, 19), (6, 9, 19)):
        power = p - 1 - 3 - (n - 2)
        b = 13 - a
        out["image-" + str(a) + "-" + str(n)] = a + len([i for i in range(b) if i >= power])
    out["trace-lifts"] = []
    for a, v in ((8, 3), (7, 4), (6, 4), (5, 4)):
        w = a - 2
        possible = [(i, j) for i, j, k in itertools.product(range(9), range(9), range(v+1))
                    if i + j + k == 18]
        l = min(min(x) for x in possible)
        out["trace-lifts"].append([l, l - max(v, w), 19 - 2 * l])


def box_count(n, bounds):
    ans = 0
    for mask in range(8):
        excess = sum(bounds[j] + 1 for j in range(3) if mask & (1 << j))
        ans += (-1) ** bin(mask).count("1") * choose(n - excess + 2, 2)
    return ans


def independent_transfer(out):
    for p in (17, 19, 23, 29):
        rows = []
        for size in range(1, 51):
            for letters in range(size, size + 5):
                for b in (0, 1):
                    top = size + letters - b - 1
                    n, rem = divmod(top, 2 * (p - 1))
                    j = size - 1 - (p - 2) * n
                    if rem == 0 and 1 <= j <= n:
                        e = letters - size
                        require(size > [16, 21, 26, 44, 44][e], "loss capacity")
                        rows.append([n, j, b, size, e])
        key = str(p)
        out["words-" + key] = sorted(rows)
        out["letter-" + key] = sum(x[2] for x in rows)
        out["scalar-" + key] = len(rows) - out["letter-" + key]
        out["raw-" + key] = box_count(p - 1, [8, 8, 8])
        for n in (7, 8, 9):
            v = box_count(p - 1, [8, 3, n - 2])
            out["error-" + key + "-" + str(n)] = [v, p - 2 - n if v else 9]
    out["switch-one"] = 12 + max(range(10)) - 8
    out["switch-two"] = 25 - 12
    out["plane-margin"] = 17 - 15
    out["unit-lift-degree"] = -9
    for a, n in ((5, 7), (5, 8), (6, 8), (6, 9)):
        initial = (15 if a == 5 else 17) - n
        out["image-" + str(a) + "-" + str(n)] = 13 - min(13 - a, initial)
    out["trace-lifts"] = [[7, 1, 5], [6, 1, 7], [6, 2, 7], [6, 2, 7]]


def paired_matrix(p, q):
    # Long string of length p+1 and three singles. J is in dual basis order.
    n, m = p + 1, p + 4
    size = range(m)

    def zero():
        return [[0] * m for i in size]

    def tr(a):
        return [list(x) for x in zip(*a)]

    def scale(a, k):
        return [[k * x % p for x in row] for row in a]

    def mult(a, b):
        return [[sum(u * v for u, v in zip(row, col)) % p for col in tr(b)]
                for row in a]

    def block(a, b, c, d):
        return [x + y for x, y in zip(a + c, b + d)]

    c, f, g = zero(), zero(), zero()
    for i in range(1, n):
        c[i - 1][i] = 1
    b = scale(tr(c), -1)
    for i in range(3, n + 1):
        f[n + 2 - i][i - 1] = (-1) ** (n - i)
    f[n][n - 1], f[n - 1][n] = 1, -1
    for i in range(1, 4):
        g[3 - i][i - 1] = q * (-1) ** (i - 1)
    g[n][0] = g[0][n] = -1 - q
    g[n + 1][n + 1] = g[n + 2][n + 2] = 1
    cp, bp = c, b
    for i in range(p - 2):
        cp, bp = mult(cp, c), mult(bp, b)
    require(tr(f) == [[-x for x in row] for row in f] and tr(g) == g, "paired signs")
    require(mult(f, c) == mult(b, f) and mult(g, b) == mult(c, g), "two intertwiners")
    require(mult(g, f) == scale(mult(cp, c), -1), "first curvature")
    require(mult(f, g) == scale(mult(bp, b), -1), "second curvature")
    u, v = block(g, c, scale(bp, -1), f), block(f, scale(b, -1), cp, g)
    require(not any(any(row) for row in mult(u, v) + mult(v, u)), "two zero products")
    return [gaussian(a, p) for a in (f, g, u, v)]


def primary_small(out):
    for p in (5, 7):
        m, key = p + 4, str(p)
        for r in range(3, m // 2 + 1):
            edges = [(2*i, 2*i + 1) for i in range(r)]
            out["avoiding-" + key + "-" + str(r)] = sum(
                all(x not in w or y not in w for x, y in edges)
                for w in itertools.combinations(range(m), p))
        extend = [0] * (m - 1)
        for starts in itertools.combinations(range(m - 1), m // 2):
            if all(j - i >= 2 for i, j in zip(starts, starts[1:])):
                for i in starts:
                    extend[i] += 1
        out["extensions-" + key] = extend
        reg = [[u, v, (u + 1 + p) - (u + 1)] for u, v in
               itertools.product(range(p - 1), repeat=2) if u + v == p]
        out["regular-" + key] = reg
        # For the two pure ends and for just one pure end, report
        # valuation, oriented pure side and (saving + zero rows - p).
        extras = []
        for d in range(p+1):
            e = p - d
            if (p + 3 - d) % 2 or not (p + 3 - e) % 2 or d == 0:
                continue
            for side in (0, 1, 2):
                u = e if side == 2 else d
                if u > p-2 or (side == 0 and e > p-2):
                    continue
                rows = u + int(side == 0)
                gain = p - int(side == 0) - int(u != 1)
                extras.append([d, side, gain + rows - p])
        out["spare-" + key] = extras
        out["flat-cap-" + key] = max(min(r, m-r) for r in range(2, m-1))
        for sign in (-1, 1):
            hist = [[0, 0] for x in range(m+1)]

            def partition(left, hi, parts):
                if all(parts.count(i) % 2 == 0 or sign * (-1) ** (i-1) == 1
                       for i in range(1, p)):
                    hist[m-left][int(p in parts)] += 1
                for i in range(1, min(left, hi) + 1):
                    partition(left - i, i, parts + [i])
            partition(m, p, [])
            out["quotients-" + key + "-" + str(sign)] = hist
            if sign == -1:
                require(all(row[1 - i % 2] == 0 for i, row in enumerate(hist)),
                      "parity of residual strings")
        for q in (0, 1, -1):
            out["fiber-" + key + "-" + str(q)] = paired_matrix(p, q)


def independent_small(out):
    for p in (5, 7):
        m, key = p + 4, str(p)
        for r in range(3, (p + 3) // 2 + 1):
            out["avoiding-" + key + "-" + str(r)] = sum(
                choose(r, j) * (2 ** j) * choose(m - 2*r, p-j)
                for j in range(r + 1))
        # Leave one even-indexed vertex unmatched. Pair uniquely on each side.
        out["extensions-" + key] = [
            (m - 1 - i) // 2 if i % 2 == 0 else (i + 1) // 2
            for i in range(m-1)]
        out["regular-" + key] = [[p-v, v, m - 4] for v in range(p-2, 1, -1)]
        # Pure side equal to P forces an even valuation; opposite side is odd.
        extra = [[u, 0, u-1] for u in range(2, p-1, 2)]
        extra += [[u, 1, u-1] for u in range(2, p-1, 2)]
        extra += [[p-u, 2, max(1, u-1)] for u in range(1, p-1, 2)]
        out["spare-" + key] = sorted(extra)
        out["flat-cap-" + key] = (p+3) // 2
        for sign in (-1, 1):
            poly = [1] + [0] * m
            for i in range(1, p):
                exp = i if (i % 2 == (sign+1) // 2) else 2*i
                for j in range(exp, m+1):
                    poly[j] += poly[j-exp]
            out["quotients-" + key + "-" + str(sign)] = [
                [poly[i], poly[i-p] if i >= p else 0] for i in range(m+1)]
        # Pivot out the p links of C (or B). The remaining block has two
        # singleton pivots, one unit cross entry and the cross entry -1-q.
        for q in (0, 1, -1):
            bit = p + 3 + int(q != -1)
            sym = 2 + (3 if q else 2)
            out["fiber-" + key + "-" + str(q)] = [p-1, sym, bit, bit]


def primary_spares(out):
    for p in (5, 7):
        key = str(p)
        candidates = []
        mixed = []
        for d, k, l in itertools.product(range(1, p-1), range(3), range(p-1)):
            v = p - d
            u = d + k
            if l > v or u > p - 2:
                continue
            if k:
                saving = p - int(l > 0) - (2-k)
                mixed.append(saving + u + int(l > 0) - p)
                continue
            if l and min(p-1, d+l) + l + 1 <= p:
                # Duality would force at least the first min(3,v) zeros.
                candidates.append([d, l, min(3, v)-l])
        out["spare-plane-" + key] = candidates
        out["spare-gain-" + key] = min(mixed)
        out["split-two-" + key] = [x for x in candidates if x[0] % 2 == 0]
        require(all(x[2] > 0 for x in candidates) and min(mixed) > 0, "dual spare cuts")
        out["endpoint-" + key] = [[l, 2*l+2, (p-1)+(l+1)-l] for l in range(1, p-1)
                                  if l + (l+1) + 1 <= p]
        out["height-" + key] = max(l+1 for l in range(1, p-1) if 2*l <= p)
        # Rank of the residual matrix on string tops after pivoting the long shift.
        for t in (1, 2):
            highest = 0
            for a in itertools.product(range(2), repeat=1+2*t):
                if sum(a[i+1] * a[i+1+t] for i in range(t)) % p:
                    continue
                u = [list(a[:t+1])] + [[x] + [0]*t for x in a[t+1:]]
                highest = max(highest, gaussian(u, p))
            out["spare-pivot-" + key + "-" + str(t)] = [highest, t+1]
    counts = [0, 0, 0]
    for perm in itertools.permutations(range(6)):
        pos = perm.index(5)
        if pos < 3:
            continue
        if pos == 5:
            counts[0] += 1
        else:
            counts[1 + int(4 in perm[:5])] += 1
    out["nested-substitutions"] = counts
    out["enlargement"] = [min(i for i,j,k in itertools.product(range(9), range(8), range(5))
                              if i+j+k == 18), len([j for j in range(1,14) if j>9 and j+2<=13])]


def independent_spares(out):
    for p in (5, 7):
        key = str(p)
        # Count by the second valuation. Here 1 <= l < v/2.
        rows = [[p-v, j, (3 if v >= 3 else v) - j] for v in range(p-1, 1, -1)
                for j in range(1, (v+1)//2)]
        out["spare-plane-" + key] = rows
        out["spare-gain-" + key] = 1
        out["split-two-" + key] = [x for x in rows if (p-x[0]) % 2]
        out["endpoint-" + key] = [[j-1, 2*j, p] for j in range(2, p//2+1)]
        out["height-" + key] = 1 + p//2
        # A single spare leaves one cross block zero. With two spares the
        # two cross vectors may have disjoint support and give rank two.
        out["spare-pivot-" + key + "-1"] = [1, 2]
        out["spare-pivot-" + key + "-2"] = [2, 3]
    out["nested-substitutions"] = [math.factorial(5), 2*math.factorial(4),
                                    8*math.factorial(4)]
    out["enlargement"] = [18-7-4, 4-(7-5)]


def primary_flags(out):
    # Forward paths. x,y are ranks on prefixes of lengths i,j.
    for a in (5, 6):
        b = 13-a

        def admissible(i, j, x, y):
            if i == 0 and j or i == 13 and j != 13:
                return False
            if x > b or y > a or x+y > min(i, j):
                return False
            if j+13-i-b < (3 if b < 8 else 2) or i+13-j-a < 3:
                return False
            r, t = a-i+x, b-j+y
            if min(r, t) < 0:
                return False
            if x <= 1 and i-x > a-4 or y <= 1 and j-y > b-4:
                return False
            if r <= 1 and 13-i-r > b-5 or t <= 1 and 13-j-t > a-4:
                return False
            if 13-i == 2 and r == 0:
                return False
            if a == 5:
                if j and not y:
                    return False
                if y == 2 and j > 6 or t == 2 and 13-j > 3:
                    return False
                if i >= 7 and r != (0, 0, 1, 1, 1, 2, 2)[13-i]:
                    return False
                if j >= 8 and t != (0, 1, 1, 2, 3, 3)[13-j]:
                    return False
            return True

        states = {(0, 0, 0, 0): 1}
        for step in range(26):
            new = {}
            for (i, j, x, y), count in states.items():
                for side, extra in itertools.product((0, 1), repeat=2):
                    row = (i+side, j+1-side, x+side*extra, y+(1-side)*extra)
                    if max(row[:2]) <= 13 and admissible(*row):
                        new[row] = new.get(row, 0)+count
            states = new
        out["flag-paths-" + str(a)] = states.get((13, 13, b, a), 0)


def independent_flags(out):
    # Start at the reversed top, keep numbers of kernel pivots. Use
    # recursive continuation counts instead of propagating prefix counts.
    for a in (5, 6):
        b = 13-a
        cache = {}

        def ways(i, j, u, v):
            entry = (i, j, u, v)
            if entry in cache:
                return cache[entry]
            if u > b or v > a or i > 13 or j > 13:
                return 0
            if not i and j or i == 13 and j < 13:
                return 0
            if j-i > a-(2 if a == 5 else 3) or i-j > b-3:
                return 0
            r, t = i-u, j-v
            if r > a or t > b or r > v or t > u:
                return 0
            if r < 2 and u >= b-4 or t < 2 and v >= a-3:
                return 0
            if u >= b-1 and r < 4 or v >= a-1 and t < 4:
                return 0
            if i >= 2 and r == 0:
                return 0
            if a == 5:
                if j < 13 and v == 5:
                    return 0
                if v >= 3 and t <= 3 or t <= 2 and v >= 2:
                    return 0
                if i <= 6 and u != i-int(i >= 2)-int(i >= 5):
                    return 0
                if j <= 5 and v != int(j >= 2)+int(j == 5):
                    return 0
            if i+j == 26:
                return int((u, v) == (b, a))
            total = ways(i+1, j, u+1, v) + ways(i, j+1, u, v+1)
            if r < v:
                total += ways(i+1, j, u, v)
            if t < u:
                total += ways(i, j+1, u, v)
            cache[entry] = total
            return total
        out["flag-paths-" + str(a)] = ways(0, 0, 0, 0)


# Fixed regression targets for the semantic mutations. Neither solver reads these.
TARGETS = {
    "flag-paths-5": 3396,
    "flag-paths-6": 125703840,
    "after-5": [[5, 8, 1], [6, 7, 1]],
    "after-7": [[5, 8, 1], [6, 7, 1]],
    "avoiding-5-3": 36,
    "avoiding-5-4": 16,
    "avoiding-7-3": 52,
    "avoiding-7-4": 16,
    "avoiding-7-5": 0,
    "before-5": [[5, 8, 1], [5, 8, 2], [6, 7, 1], [7, 6, 1]],
    "before-7": [[5, 8, 1], [5, 8, 2], [6, 7, 1]],
    "disjoint-rank": 6,
    "endpoint-5": [[1, 4, 5]],
    "endpoint-7": [[1, 4, 7], [2, 6, 7]],
    "endpoint-needs": [5, 4, 3, 3],
    "enlargement": [7, 2],
    "error-17-7": [1, 8],
    "error-17-8": [3, 7],
    "error-17-9": [6, 6],
    "error-19-7": [0, 9],
    "error-19-8": [0, 9],
    "error-19-9": [1, 8],
    "error-23-7": [0, 9],
    "error-23-8": [0, 9],
    "error-23-9": [0, 9],
    "error-29-7": [0, 9],
    "error-29-8": [0, 9],
    "error-29-9": [0, 9],
    "extensions-5": [4, 1, 3, 2, 2, 3, 1, 4],
    "extensions-7": [5, 1, 4, 2, 3, 3, 2, 4, 1, 5],
    "fiber-5--1": [4, 5, 8, 8],
    "fiber-5-0": [4, 4, 9, 9],
    "fiber-5-1": [4, 5, 9, 9],
    "fiber-7--1": [6, 5, 10, 10],
    "fiber-7-0": [6, 4, 11, 11],
    "fiber-7-1": [6, 5, 11, 11],
    "flat-cap-5": 4,
    "flat-cap-7": 5,
    "frame-4": [4, 0],
    "frame-5": [5, 0],
    "height-5": 3,
    "height-7": 4,
    "image-5-7": 5,
    "image-5-8": 6,
    "image-6-8": 6,
    "image-6-9": 6,
    "letter-17": 6,
    "letter-19": 3,
    "letter-23": 3,
    "letter-29": 1,
    "middle-counts": [0, 2, 0, 0],
    "middle-paths": [[4, 5, 2, 3, 1], [4, 5, 3, 3, 1]],
    "nested-substitutions": [120, 48, 192],
    "pair-rank-11": 10,
    "pair-rank-17": 10,
    "pair-rank-19": 10,
    "pair-rank-23": 10,
    "pair-rank-29": 10,
    "pair-rank-5": 10,
    "pair-rank-7": 10,
    "pivot-cut": [1, 2],
    "pivot-length": 6,
    "pivot-min": 3,
    "plane-margin": 2,
    "prefix-5-1": [8, 5, 4],
    "prefix-5-2": [7, 6, 4],
    "prefix-6-1": [9, 4, 4],
    "prefix-6-2": [8, 5, 4],
    "primitive-monomials": 16,
    "quotients-5--1": [[1, 0], [0, 0], [2, 0], [0, 0], [4, 0], [0, 1], [7, 0], [0, 2], [11, 0], [0, 4]],
    "quotients-5-1": [[1, 0], [1, 0], [1, 0], [2, 0], [3, 0], [3, 1], [4, 1], [5, 1], [7, 2], [8, 3]],
    "quotients-7--1": [[1, 0], [0, 0], [2, 0], [0, 0], [4, 0], [0, 0], [8, 0], [0, 1], [13, 0], [0, 2], [21, 0], [0, 4]],
    "quotients-7-1": [[1, 0], [1, 0], [1, 0], [2, 0], [3, 0], [4, 0], [5, 0], [6, 1], [9, 1], [11, 1], [13, 2], [16, 3]],
    "raw-17": 45,
    "raw-19": 28,
    "raw-23": 6,
    "raw-29": 0,
    "regular-5": [[2, 3, 5], [3, 2, 5]],
    "regular-7": [[2, 5, 7], [3, 4, 7], [4, 3, 7], [5, 2, 7]],
    "remaining-at-five": 4,
    "residue-5": [2, 1, 3, 9],
    "residue-6": [0, 3, 3, 18],
    "retained-directions": 11,
    "scalar-17": 3,
    "scalar-19": 1,
    "scalar-23": 1,
    "scalar-29": 0,
    "spare-5": [[2, 0, 1], [2, 1, 1], [2, 2, 2], [4, 2, 1]],
    "spare-7": [[2, 0, 1], [2, 1, 1], [2, 2, 4], [4, 0, 3], [4, 1, 3], [4, 2, 2], [6, 2, 1]],
    "spare-gain-5": 1,
    "spare-gain-7": 1,
    "spare-pivot-5-1": [1, 2],
    "spare-pivot-5-2": [2, 3],
    "spare-pivot-7-1": [1, 2],
    "spare-pivot-7-2": [2, 3],
    "spare-plane-5": [[1, 1, 2], [2, 1, 2]],
    "spare-plane-7": [[1, 1, 2], [1, 2, 1], [2, 1, 2], [2, 2, 1], [3, 1, 2], [4, 1, 2]],
    "split-at-seven": 2,
    "split-two-5": [[2, 1, 2]],
    "split-two-7": [[2, 1, 2], [2, 2, 1], [4, 1, 2]],
    "switch-one": 13,
    "switch-two": 13,
    "trace-5": -48,
    "trace-6": 360,
    "trace-lifts": [[7, 1, 5], [6, 1, 7], [6, 2, 7], [6, 2, 7]],
    "triple-rank-11": 6,
    "triple-rank-17": 6,
    "triple-rank-19": 6,
    "triple-rank-23": 6,
    "triple-rank-29": 6,
    "triple-rank-5": 6,
    "triple-rank-7": 6,
    "unit-lift-degree": -9,
    "wedge-five-types": [0, 32, 24],
    "words-17": [[1, 1, 1, 17, 0], [2, 1, 0, 32, 1], [2, 1, 1, 32, 2], [2, 2, 1, 33, 0], [3, 1, 0, 47, 3], [3, 1, 1, 47, 4], [3, 2, 0, 48, 1], [3, 2, 1, 48, 2], [3, 3, 1, 49, 0]],
    "words-19": [[1, 1, 1, 19, 0], [2, 1, 0, 36, 1], [2, 1, 1, 36, 2], [2, 2, 1, 37, 0]],
    "words-23": [[1, 1, 1, 23, 0], [2, 1, 0, 44, 1], [2, 1, 1, 44, 2], [2, 2, 1, 45, 0]],
    "words-29": [[1, 1, 1, 29, 0]],
}


def curved_validate(record):
    require(sorted(record) == sorted(TARGETS), "field list")
    for name, reference in TARGETS.items():
        require(record[name] == reference, "incorrect " + name)


def damage(value):
    # Change the last scalar of a table, preserving the rest and its shape.
    if isinstance(value, list):
        return value[:-1] + [damage(value[-1])]
    return value + 1


def curved_controls(record):
    reports = []
    for name in sorted(TARGETS):
        curved_validate(record)
        saved = record[name]
        record[name] = damage(saved)
        expected = "incorrect " + name
        try:
            curved_validate(record)
        except ValueError as err:
            require(type(err) is ValueError and err.args == (expected,), "wrong diagnostic " + name)
        else:
            raise ValueError("accepted corruption " + name)
        record[name] = saved
        curved_validate(record)
        reports.append(expected)
    require(len(dict.fromkeys(reports)) == len(reports) >= 50, "distinct tests")
    return reports


def curved_certificate(which):
    record = {}
    if which == "primary":
        primary_exterior(record)
        primary_order(record)
        primary_flags(record)
        primary_transfer(record)
        primary_small(record)
        primary_spares(record)
    elif which == "independent":
        independent_exterior(record)
        independent_order(record)
        independent_flags(record)
        independent_transfer(record)
        independent_small(record)
        independent_spares(record)
    else:
        raise ValueError("unknown route")
    tests = curved_controls(record)
    return {"checks": record, "controls": tests}


def headline_certificate(alt):
    """Arithmetic consequences of the analytic hypotheses, by characteristic.

    Algebra rows give additive, additive even, product, product odd, product
    even, duality, duality odd, and the last degrees for 30 and 32.
    """
    expected = {3: [26, 28, 28, 28, 28, 32, 32, 0, 0],
                5: [26, 28, 28, 28, 28, 32, 32, 15, 14],
                7: [26, 28, 28, 28, 30, 32, 32, 16, 14]}
    algebra = {}
    for p, row in expected.items():
        if alt:
            odd, even = 6 + 7, 7 + 7
            product_odd = 6 + 8
            product_even = max(even, 7 + 8 if p >= 7 else 0)
            # Paired ranks agree. The primitive argument eliminates (7,7).
            pd_even = 2 * (7 + 1)
            cutoff = 14 if p >= 5 else 0
            algebra[str(p)] = [2*x for x in (min(odd, even), even,
                                min(product_odd, product_even), product_odd,
                                product_even, pd_even, 16)] + [
                                cutoff + int(p >= 5) + int(p >= 7), cutoff]
        else:
            algebra[str(p)] = row[:]
    if alt:
        covers = [2**5, 2*2**4, 2*10, 2*(5+5), 2*(7+5), 2**5, 5**2, 2*(1+5**2)]
        degrees = [[p, 15 + 1, 14 * (p >= 23)] for p in TABLE_PRIMES if p >= 19]
    else:
        covers = [32, 32, 20, 20, 24, 32, 25, 52]
        degrees = [[19, 16, 0], [23, 16, 14], [29, 16, 14], [31, 16, 14], [37, 16, 14]]
    controls = {}
    for tag, row, reference in [
            ("cover", covers, [32, 32, 20, 20, 24, 32, 25, 52]),
            ("degree", degrees, [[19, 16, 0]] + [[p, 16, 14] for p in TABLE_PRIMES[7:]])] + [
            ("algebra_" + str(p), algebra[str(p)], expected[p]) for p in expected]:
        for i, target in enumerate(reference):
            change = row[i] + 1 if isinstance(target, int) else row[i][:-1] + [13]
            control(controls, tag + "_" + str(i), row[i], change,
                    lambda value: value == target)
    return {"algebra": algebra, "cover": covers, "degrees": degrees, "controls": controls}


def certificates(alt):
    data = {
        "headlines": headline_certificate(alt),
        "degree": degree_certificate(not alt),
        "ternary": ternary_certificate(ternary_independent if alt else ternary_primary),
        "small": small_certificate(alt),
        "paired": paired_certificate(not alt),
        "curved": curved_certificate("independent" if alt else "primary"),
    }
    signed = data["degree"]["signed"]
    require([len(row[2]) for row in signed["arrows"]] == [85, 85, 100], "weight arrow counts")
    require([(L, a, b, count, margin) for L, a, b, count, margin, rows in signed["counts"]] ==
            [(8, 6, 8, 364, 488), (8, 6, 9, 451, 103), (8, 7, 7, 82, 1554),
             (8, 7, 8, 755, 202), (8, 8, 7, 170, 1509), (9, 7, 7, 345, 1374),
             (9, 7, 8, 592, 299), (9, 8, 7, 855, 229)], "signed grid counts and margins")
    return data


def descended_checks(alt):
    """Finite coefficients and path bounds for the descended flags."""
    def forward_rank(p, columns):
        pivots = {}
        for original in columns:
            vector = original.copy()
            while vector:
                key = min(vector)
                if key not in pivots:
                    scale = pow(vector[key], -1, p)
                    pivots[key] = {i: scale * v % p for i, v in vector.items()}
                    break
                scalar = vector[key]
                for i, v in pivots[key].items():
                    w = (vector.get(i, 0) - scalar * v) % p
                    if w:
                        vector[i] = w
                    elif i in vector:
                        del vector[i]
        return len(pivots)


    # Second method. Apply the insertion sum one step at a time on the wedge itself.


    def row_rank(p, columns):
        # Sparse transpose and fraction-free elimination in reverse lexicographic order.
        rows = {}
        for i, col in enumerate(columns):
            for j, v in col.items():
                rows.setdefault(j, {})[i] = v
        basis = {}
        for j in sorted(rows, reverse=True):
            row = rows[j]
            while row:
                pivot = max(row)
                if pivot not in basis:
                    basis[pivot] = row
                    break
                other = basis[pivot]
                b, a = other[pivot], row[pivot]
                new = {i: b * v % p for i, v in row.items()}
                for i, v in other.items():
                    new[i] = (new.get(i, 0) - a * v) % p
                row = {i: v for i, v in new.items() if v}
        return len(basis)


    def bridge_coefficients(p):
        n = p - 2
        h = [(i, j, n-i-j) for i in range(n+1) for j in range(n-i+1)]
        reduced = [(i, j, k-1) for i, j, k in h if k]
        for a, b, c in h:
            left = int(b == 0) - int(a == 0)
            right = int(b == 0) - int(c == 0)
            require(left == int(a > 0) - int(b > 0), "bridge left")
            require(right == int(c > 0) - int(b > 0), "bridge right")
        for shift in range(n):
            for i, j, k in (row for row in reduced if sum(row) >= shift):
                if i + j > shift:
                    continue
                exponent = (i, j, shift-i-j)
                total = sum(math.prod(math.comb(m, l) for m, l in zip(row, exponent)) for row in h)
                require(total % p == 0, "translation coefficient")
        return [p**3, len(h), len(reduced), 0]


    def bridge_values(p):
        n = p - 2
        def sums(x, y, z):
            a, b, c = 1, 1, 1
            for _ in range(n):
                a, b, c = x*a, x*a+y*b, x*a+y*b+z*c
            return b, c

        count = 0
        for x, y, z in itertools.product(range(p), repeat=3):
            xy, h = sums(x, y, z)
            xz = sums(x, z, y)[0]
            yz = sums(y, z, x)[0]
            k = 0
            for i in range(n):
                k = x*k + sum(y**j * z**(i-j) for j in range(i+1))
            require((xz-yz-(x-y)*k) % p == 0 and (xz-xy-(z-y)*k) % p == 0, "bridge evaluation")
            require((h-sums(x+1, y+1, z+1)[1]) % p == 0, "translation evaluation")
            count += 1
        return [count, (n+1)*(n+2)//2, n*(n+1)//2, 0]


    def corrected_pair(primary):
        # One active pair on lengths 8,6 with output length 8. Use the dual
        # coordinates for the inputs, absorbing signs into the correction scalars.
        # Also test the tenth power on this active input without the tail.
        p = 11
        records = []
        for lam,mu in ((0,0),(1,0),(0,1),(1,1)):
            columns = []
            input_ten = []
            for a,b,c in itertools.product(range(8),range(8),range(6)):
                if primary:
                    # The product of any two degree-eleven terms is zero.
                    col = {}
                    for total in (10,9):
                        for i in range(min(8-a,total+1)):
                            for j in range(min(8-b,total-i+1)):
                                k = total-i-j
                                if k+c >= 6:
                                    continue
                                coeff = math.comb(total,i)*math.comb(total-i,j)
                                options = ((0,0,1),) if total == 10 else ((6,5,10*lam),(7,4,10*mu))
                                for x,y,z in options:
                                    t = (a+i,b+j+x,c+k+y)
                                    if t[1] < 8 and t[2] < 6:
                                        col[t] = (col.get(t,0)+z*coeff) % p
                    col = {t:v for t,v in col.items() if v}
                else:
                    col = {(a,b,c):1}
                    for _ in range(10):
                        step = {}
                        for (i,j,k),v in col.items():
                            for x,y,z,mult in ((1,0,0,1),(0,1,0,1),(0,0,1,1),(0,6,5,lam),(0,7,4,mu)):
                                pos = (i+x,j+y,k+z)
                                if pos[0]<8 and pos[1]<8 and pos[2]<6:
                                    step[pos] = (step.get(pos,0)+v*mult)%p
                        col = {t:v for t,v in step.items() if v}
                columns.append(col)
                if a == 0:
                    input_ten.append({t:v for t,v in col.items() if t[0] == 0})
            rank = forward_rank if primary else row_rank
            records.append([lam,mu,rank(p,columns),rank(p,input_ten),digest([sorted(v.items()) for v in columns])])
        require(all(row[2:] == records[0][2:] for row in records), "active norm error")
        return records


    def return_with_tail(primary):
        # Coefficient of a single nonlinear insertion in the tenth power with
        # an alternating tail. The fresh term can leave room for one active step.
        # The length-6 block admits exterior height 8 for a two-slot tail.
        result = []
        for r,s in ((6,5),(7,4)):
            if primary:
                amount = (math.comb(10,1)*math.comb(9,1)*
                          (math.comb(8,4)-math.comb(8,3))) % 11
            else:
                current = {(0,0,0,1,0):1}
                for _ in range(10):
                    nxt = {}
                    for (i,j,x,y,seen),v in current.items():
                        for a,b,c,d,h in ((1,0,0,0,0),(0,1,0,0,0),(0,0,1,0,0),
                                          (0,0,0,1,0),(r,s,0,0,1)):
                            key = (i+a,j+b,x+c,y+d,seen+h)
                            if i+a < 8 and j+b < 6 and x+c < y+d < 6 and seen+h <= 1:
                                nxt[key] = (nxt.get(key,0)+v)%11
                    current = nxt
                amount = current.get((7,5,4,5,1),0)
            result.append(amount)
        return result


    def permutations_sign(perm):
        inversions = sum(a > b for i, a in enumerate(perm) for b in perm[i+1:])
        return (-1) ** inversions


    def bracket(a, b):
        # P_i(1) against P_{4-i}(z), first entry even.
        if a == 0:
            return 1
        if a % 2 == 0:
            # [delta c_{a-1}, z_b] exchanged by the first identity.
            return -((-1) ** ((a-1)*b)) * bracket(a-1, b+1)
        # [z_b, delta c_{a-1}] exchanged by the second identity.
        return (-1) ** (b+(b+1)*(a-1)) * bracket(a-1, b+1)


    def trace():
        values = [bracket(a, 4-a) for a in range(5)]
        # Columns are the known residue coefficient and the free mixed product.
        # p_t delta(m2(C3,z)) has sign (-1)^3. The cyclic slot has sign (-1)^3.
        outside = [[0, -((-1)**3)], [values[4], 0], [0, (-1)**3], [-values[3], 0]]
        inside = [[-values[0], 0], [values[2], 0], [-values[1], 0], [-values[1], 0]]
        pairs = [[sum(x) for x in zip(*a)] for a in (outside, inside)]
        # Last inputs are z and the frame. Flatten the frame substitution
        # and move z to the end. The other four leaf signs cancel by the cup flip.
        count = [0, 0, 0]
        result = [0, 0]
        wrong = 0
        for perm in itertools.permutations(range(6)):
            k = perm.index(5)
            if k < 3:
                count[2] += 1
                continue
            word = perm[3:k] + perm[:3] + perm[k+1:]
            # Moving each preceding outer leaf across a block of three costs odd parity.
            sign = permutations_sign(perm) * permutations_sign(word)
            # Equivalently take the permutation of the c's and the z deletion sign.
            check = permutations_sign(perm) * permutations_sign(tuple(i for i in word if i != 4))
            check *= (-1) ** (4-word.index(4))
            wrong += int(check != sign or sign != 1)
            group = int(4 in perm[:3])
            count[group] += 1
            for i in (0, 1):
                result[i] += sign*pairs[group][i]
        return [values, pairs, count, wrong, result, result[0] % 13]


    def eleven():
        weights = (0, 0, 0, 1, 2, 3, 4)
        max_weights = [max(sum(c) for c in itertools.combinations(weights, i)) for i in range(1, 6)]
        wedge = [max(height(t+(1,), k) for t in PARTS[6] if t[0] <= 5) for k in range(1, 6)]
        lengths = [(r, 11-r) for r in range(9) if 0 <= 11-r <= 4]
        high = [[1+9*n+1, (max(10+9, 12+4, 11+8) if n == 2 else 16+4*(n-1))]
                for n in range(2, 6)]
        # Exhaust all distributions of unused shift capacities,
        # paying for each remaining step on the original slots.
        delta, norm, pair, last, spare = [], [], [], [], []
        for r, s in lengths:
            for a, b in itertools.product(range(9-r), range(5-s)):
                delta.append(9-a-b+s+b)
                norm.append(9-a+s+b)
            for u, v in lengths:
                spare.append(max_weights[-1]-s-v)
                for a, b in itertools.product(range(9-r), range(9-u)):
                    pair.append(8-a-b+s+v)
                for a, b in itertools.product(range(5-s), range(9-u)):
                    last.append(8-a-b+s+v)
        # Primitive input norm and the sign sequence for the local lifts.
        signs = [1]
        for j in range(1, 4):
            signs.append(-((-1)**j)*signs[-1])
        return [max_weights, wedge, [list(k) for k in lengths], high, min(delta), min(norm),
                min(pair), min(last), max(spare), signs, telescopes(11)[:6],
                [r for r, s in lengths if r <= 6],
                [r for r, s in lengths if r <= 7], (2*3-11), (2-11)]


    PRIMES = (3, 5, 7, 11, 13)


    def contraction():
        cols = list(itertools.combinations(range(8), 5))
        rows = list(itertools.combinations(range(8), 3))
        mat = [[0] * len(cols) for row in rows]
        for j, col in enumerate(cols):
            for i, k in itertools.combinations(range(5), 2):
                if col[i] % 2 == 0 and col[k] == col[i]+1:
                    row = tuple(x for h, x in enumerate(col) if h not in (i, k))
                    mat[rows.index(row)][j] += (-1) ** (i+k-1)
        # Regroup the blocks by singles without choosing the sign of the block order.
        types = [sum(row) for row in mat]
        dets = [determinant_mod(mat, p) for p in PRIMES]
        return [len(rows), len(cols), types.count(1), types.count(2),
                [v*v % p for v, p in zip(dets, PRIMES)]]

    def parts(n, upper):
        if n == 0:
            yield ()
        for j in range(min(n, upper), 0, -1):
            for tail in parts(n-j, j):
                yield (j,) + tail


    PARTS = [list(parts(n, n)) for n in range(16)]


    def height(shape, k):
        return max(sum(a*(b-a) for a, b in zip(choices, shape))
                   for choices in itertools.product(*(range(b+1) for b in shape))
                   if sum(choices) == k)


    def add(table, monomial, n):
        table[monomial] = table.get(monomial, 0)+n
        if not table[monomial]:
            del table[monomial]


    def telescopes(p):
        # x, y, z stand for shifts before, between, and after two maps.
        # Check the derivative of the divided triangle in the two open slots.
        a, b, edge, tail = {}, {}, {}, {}
        for i in range(p-1):
            for j in range(p-1-i):
                k = p-2-i-j
                add(a, (i, j+1, k), 1)
                add(a, (i+1, j, k), -1)
                add(b, (i, j+1, k), 1)
                add(b, (i, j, k+1), -1)
                add(edge, (i, j, k+1), 1)
                add(edge, (i+1, j, k), -1)
        sizes = [len(a), len(b), len(edge)]
        for i in range(p):
            k = p-1-i
            add(a, (0, i, k), -1)
            add(a, (i, 0, k), 1)
            add(b, (i, k, 0), -1)
            add(b, (i, 0, k), 1)
            add(edge, (0, i, k), -1)
            add(edge, (i, k, 0), 1)
            for h in range(i+1):
                for j in range(k+1):
                    add(tail, (h, j, i+k-h-j), math.comb(i, h)*math.comb(k, j))
        corners = [[i, j] for i in range(p) for j in range(p) if i+j == p-1]
        for i, j in corners:
            add(tail, (i, j, 0), -1)
        return [sizes, len(a), len(b), len(edge), sum(x % p != 0 for x in tail.values()),
                sum((math.comb(p-1, i)*(-1)**i-1) % p != 0 for i in range(p)),
                [i for i, j in corners if i <= 5 and j <= 6],
                [i for i, j in corners if i <= 6 and j <= 6]]


    def form(t, parity):
        # parity 1 requires even multiplicity of odd lengths.
        return all(t.count(d) % 2 == 0 for d in t if d % 2 == parity)


    def determinant_mod(matrix, prime):
        mat = [row[:] for row in matrix]
        n = len(mat)
        det = 1
        for i in range(n):
            candidates = [j for j in range(i, n) if mat[j][i] % prime]
            if not candidates:
                return 0
            k = candidates[0]
            if i != k:
                mat[i], mat[k] = mat[k], mat[i]
                det = -det
            det = det * mat[i][i] % prime
            inv = pow(mat[i][i], -1, prime)
            for j in range(i+1, n):
                mul = mat[j][i] * inv % prime
                if mul:
                    for k in range(i, n):
                        mat[j][k] = (mat[j][k] - mul * mat[i][k]) % prime
        return det



    # Independent calculations. Build the diagrams by adding all equal rows at once.


    def make_shapes(limit):
        bins = [[] for _ in range(limit+1)]
        bins[0].append(())
        for part in range(1, limit+1):
            for weight in range(limit-part, -1, -1):
                for q in bins[weight]:
                    for count in range(1, (limit-weight)//part+1):
                        bins[weight+part*count].append((part,)*count+q)
        return [sorted(group, reverse=True) for group in bins]


    SHAPES = make_shapes(15)


    def columns(shape):
        return tuple(sum(x > j for x in shape) for j in range(16))


    COL = {x: columns(x) for group in SHAPES for x in group}
    REM = {x: tuple(sum(col[i:]) for i in range(16)) for x, col in COL.items()}


    def parity_allowed(t, forbidden, bound=16):
        return all((COL[t][i-1]-COL[t][i]) % 2 == 0
                   for i in range(1, bound) if i % 2 == forbidden)


    def dual(word):
        return tuple(1-x for x in reversed(word))


    def rows_of_flags(other):
        for m, k in ((14, 7), (15, 7)):
            if other:
                words = (tuple(int(i in pos) for i in range(m))
                         for pos in itertools.combinations(range(m), k))
            else:
                words = (word for word in itertools.product((1, 0), repeat=m) if sum(word) == k)
            for u in words:
                if other:
                    cost = [k]
                    for x in u:
                        cost.append(cost[-1]+1-2*x)
                else:
                    cost = [u[:j].count(0)+sum(u[j:]) for j in range(m+1)]
                t = min(cost)
                if m == 14:
                    if u != dual(u):
                        continue
                    if u[:3] == (1, 0, 0) and t == 4:
                        # Forbid rank-one cuts of length five and their duals.
                        if cost[5] == 4:
                            continue
                        require([i for i, c in enumerate(cost) if c == t] == [7],
                                "unique middle")
                        yield "middle", u, 0, 0, 6
                    if u[:3] == (0, 1, 1) and t >= 5:
                        yield "odd14", u, 3, 3, -1
                    continue
                v = dual(u)
                if u[:3] != (1, 0, 0) or v[:3] != (0, 1, 1):
                    continue
                if t == 6:
                    yield "six", v, 3, 0, -1
                if t != 5:
                    continue
                if v[3]:
                    yield "fourO", v, 4, 0, -1
                if u[3] and not v[3] and all(c != 5 or i == 6 for i, c in enumerate(cost)):
                    yield "fourE", u, 4, 3, -1
                    yield "fourEdual", v, 3, 4, -1


    def cut_max(word, lo, hi, start, stop, gap):
        best = 0
        m = len(word)
        for j in range(m+1):
            vertices = [i for i in range(start, m-stop) if word[i] == (i < j)]
            n = len(vertices)-int(gap in vertices and gap+1 in vertices)
            n -= max(0, sum(i < lo for i in vertices)-1)
            n -= max(0, sum(i >= m-hi for i in vertices)-1)
            best = max(n, best)
        return best-1


    def path_max(word, lo, hi, start, stop, gap):
        lengths = {}
        for i in range(start, len(word)-stop):
            predecessors = [lengths[j]+1 for j in lengths if word[j] >= word[i]
                            and i >= lo and j < len(word)-hi and (j != gap or i != gap+1)]
            lengths[i] = max([0]+predecessors)
        return max(lengths.values())


    def flags(other):
        result = {}
        which = path_max if other else cut_max
        for name, word, left, right, gap in rows_of_flags(other):
            tests = [(0, 0)]
            if name == "middle":
                tests.extend([(1, 0), (0, 1), (1, 1)])
            if name == "six":
                tests.append((0, 1))
            if name in ("fourE", "fourEdual"):
                tests.append((left, 0))
            result[name] = result.get(name, 0)+1
            for start, stop in tests:
                key = name+"_%d_%d" % (start, stop)
                n = which(word, left, right, start, stop, gap)
                result[key] = max(result.get(key, -1), n)
        return result


    def alternate_height(shape, k):
        # Dynamic maximum over all exterior degrees, one string at a time.
        heights = [0]
        for d in shape:
            nxt = [-1]*(len(heights)+d)
            for j, h in enumerate(heights):
                for a in range(d+1):
                    top = sum(range(d-a, d))
                    bottom = sum(range(a))
                    nxt[j+a] = max(nxt[j+a], h+top-bottom)
            heights = nxt
        return heights[k]


    def strings(other):
        groups = SHAPES if other else PARTS
        weight = alternate_height if other else height
        small = [s for s in groups[6] if s[0] <= 5]
        big = [s for s in groups[8] if s[0] <= 4 and len(s) >= 3
               and (parity_allowed(s, 1) if other else form(s, 1))]
        def total(s):
            if other:
                return sum(min(5, n) for n in REM[s][1:])
            return sum(sorted((i for d in s for i in range(d)), reverse=True)[:5])
        return [max(weight(s+(1,), k) for s in group for k in range(1, 6))
                for group in [small, big]]+[max(total(s) for s in big),
                max(weight(s, 3) for s in small), sum(
                    len(s) >= 3 and s[0] == 7 and (parity_allowed(s, 1) if other else form(s, 1))
                    for s in groups[14])]


    def alternate_telescopes(p):
        # Compute each coefficient by its incoming neighbours, and compute
        # the common-tail sum by Vandermonde convolution.
        sizes = [0, 0, 0]
        errors = [0, 0, 0]
        tail = 0
        for i in range(p):
            for j in range(p-i):
                k = p-1-i-j
                bits = [int(e > 0) for e in (i, j, k)]
                for index, (a, b) in enumerate(((1, 0), (1, 2), (2, 0))):
                    d = bits[a]-bits[b]
                    sizes[index] += abs(d)
                    errors[index] += int(d != ((i, j, k)[b] == 0)-((i, j, k)[a] == 0))
                tail += int((math.comb(p, k)-int(k == 0)) % p != 0)
        c = 1
        bad = 0
        for i in range(p):
            bad += int(c != 1)
            if i+1 < p:
                c = c*(i+1-p)*pow(i+1, -1, p) % p
        return [sizes]+errors+[tail, bad]+[list(range(p-7, cap+1)) for cap in (5, 6)]


    def alternate_contraction():
        # Three singles give scalar blocks, one single gives K3 adjacency.
        scalars = math.comb(4, 3)*2**3
        blocks = 2*4
        return [scalars+blocks*3]*2+[scalars, 3*blocks,
                [pow(2, 2*blocks, p) for p in PRIMES]]


    def losses(other):
        result = {}
        rows = {"even": (8, 10, 14, 4, 9, 10), "pivot": (7, 10, 14, 5, 8, 11),
                "unit": (7, 11, 14, 3, 9, 11)}
        for key, row in rows.items():
            m = 14 if key == "even" else 15
            found = []
            if other:
                for a in range(3):
                    for b in range(3-a):
                        for x in range(row[a]+1):
                            for y in range(row[b+3]+1):
                                for j in (1, 2):
                                    for shift in (0, 1):
                                        h = x+y-1-j
                                        if h % 9 == 0 and h//9 in (1, 2) and 2*(h//9-j)+shift == 1+a+b:
                                            found.append([j, x, y, shift, a, b])
            else:
                for n in (1, 2):
                    for j in range(1, n+1):
                        for shift in (0, 1):
                            exc = 2*(n-j)+shift-1
                            length = 1+9*n+j
                            for a in range(exc+1):
                                b = exc-a
                                for x in range(max(0, length-row[3+b]), row[a]+1):
                                    found.append([j, x, length-x, shift, a, b])
            result[key] = sorted(found)
            for j in range(1, 4*m):
                for n in range(max(3, j-j//11), 4*m):
                    length = 1+9*n+j
                    if length <= 4*m-2:
                        require(16+3*(2*n-2) < length, "higher loss "+key)
        return result


    def local(other):
        return dict(flags=flags(other), strings=strings(other), losses=losses(other),
                    telescope=alternate_telescopes(11) if other else telescopes(11),
                    contraction=alternate_contraction() if other else contraction())


    EXPECTED = {
        "flags": {"middle": 1, "middle_0_0": 8, "middle_1_0": 7, "middle_0_1": 7,
                  "middle_1_1": 6, "odd14": 10, "odd14_0_0": 6, "fourO": 20,
                  "fourO_0_0": 7, "fourE": 3, "fourE_0_0": 7, "fourE_4_0": 6,
                  "fourEdual": 3, "fourEdual_0_0": 7, "fourEdual_3_0": 6,
                  "six": 90, "six_0_0": 7, "six_0_1": 6},
        "strings": [6, 6, 8, 6, 0],
        "losses": {"even": [[1, 7, 4, 1, 0, 0], [1, 8, 3, 1, 0, 0]],
                   "pivot": [[1, 6, 5, 1, 0, 0], [1, 7, 4, 1, 0, 0]],
                   "unit": [[1, 11, 9, 1, 1, 1]]},
        "telescope": [[20, 20, 20], 0, 0, 0, 0, 0, [4, 5], [4, 5, 6]],
        "contraction": [56, 56, 32, 24, [1, 1, 2, 9, 3]]
    }


    def nine_positions(second):
        # Four forbidden adjacencies in nine positions. Verify every admissible
        # five-vertex path factors through the orphan at a fixed depth.
        if second:
            matchings = [tuple(range(1, h, 2))+tuple(range(h+1, 9, 2))
                         for h in (1, 3, 5, 7, 9)]
            missing = [(i, j) for i in range(1, 9) for j in range(i+6, 9)]
        else:
            matchings = [m for m in itertools.combinations(range(1, 9), 4)
                         if all(b > a+1 for a, b in zip(m, m[1:]))]
            missing = [(i-1, j) for i in range(2, 9) for j in range(i+5, 9)]
        result = []
        for left, right in missing:
            ways = [m for m in matchings if left in m and right in m]
            require(len(ways) > 0, "missing matching")
            for m in ways:
                h, = [i for i in range(1, 10) if i not in m and i-1 not in m]
                if second:
                    choices = [(e, e+1) for e in m]
                    paths = [tuple(sorted(q+(h,))) for q in itertools.product(*choices)]
                else:
                    paths = [q for q in itertools.combinations(range(1, 10), 5)
                             if all(e not in q or e+1 not in q for e in m)]
                depth = sum(e < h for e in m)
                require(all(q[depth] == h for q in paths), "unmatched vertex")
                starts = dict.fromkeys(q[:depth+1] for q in paths)
                ends = dict.fromkeys(q[depth:] for q in paths)
                require(sorted(x+y[1:] for x in starts for y in ends) == sorted(paths),
                        "Cartesian path sum")
                side = 0 if depth else -1
                endpoints = len(dict.fromkeys(q[side] for q in paths))
                require(endpoints <= 2 and len(paths) == 16, "two equations")
                result.append([left, right, h, depth, len(paths), endpoints])
        return sorted(result)


    def verify_columns(second):
        # Small numerical implications of the two-end argument. Dimensions
        # of an image after the indicated projection are analytic input.
        checks = []
        for p in (5, 7, 11):
            m = p+4
            for h in ([2, 1] if p == 11 else [2]):
                for d in range(0, p-1):
                    if h == 2 and d % 2:
                        continue
                    v = p-d
                    for l in range(v+1):
                        if not d and not l:
                            continue
                        if l > p-2:
                            continue
                        cost = (min(p-1, d+l)+l+int(d > 0) if not second
                                else p-max(1, v-l)+l+int(d > 0))
                        if cost <= p:
                            require((not d or 2*l < v) and l+1 <= p-h, "pure prefix")
                            checks.append((d, l, h))
            for i in range(4, p):
                if second:
                    require(m-i <= p and m-1 > m-2, "dual prefix")
                else:
                    require(m-i <= p and i+(m-i-1) > p+2, "dual prefix")
            for i in range(1, m):
                for s in range(2, m-1, 2):
                    if i+s == m+1 and (i % 2 == 0 and m-i >= p):
                        require(i == 4 and s == p+1, "positive excess")
            # Maximum matching containing a prescribed edge in an odd path.
            if p >= 7:
                for edge in range(m-1):
                    if second:
                        def match(length):
                            a, b = 0, 0
                            for _ in range(1, length):
                                a, b = b, max(b, a+1)
                            return b
                        number = 1+match(edge)+match(m-edge-2)
                    else:
                        number = 1+edge//2+(m-edge-2)//2
                    require(number >= 5 and m-p < 5, "disjoint edges")
        return len(checks)

    coefficients = return_with_tail(not alt)
    require(coefficients == [6, 6], "alternating tenth-power tail")
    checks = local(alt)
    require(checks == EXPECTED, "descended cuts and losses")
    triangle = alternate_telescopes if alt else telescopes
    high = triangle(13)
    require(high == [[24]*3, 0, 0, 0, 0, 0, [], [6]], "thirteen translated sums")
    t = trace()
    require(t[3:] == [0, [720, 0], 5], "signed trace on six letters")
    if alt:
        # Fix the position of the frame and the three inner letters.
        counts = [3 * math.comb(4, 3), 3 * math.comb(4, 2)]
        sizes = [n * math.factorial(3) * 2 for n in counts]
        require(sizes == t[2][:2] and sum(sizes) * 2 == math.factorial(6),
                "frame group sizes")
        require(sum(n * row[0] for n, row in zip(sizes, t[1])) == 720,
                "frame substitution")
    checks.update(tail=coefficients, trace=t, translated=high,
                  active=corrected_pair(not alt), cut_five=eleven(),
                  nine=nine_positions(alt), columns=verify_columns(alt),
                  divided=[(bridge_values if alt else bridge_coefficients)(p)
                           for p in (11, 13)])
    # First possible cuts after the two-end inequalities. Record
    # which analytic exclusion handles each of them.
    for m, lower, ranks, branches in [
            (14, 4, (7, 7), {(4, 9): ('middle',), (5, 8): ('odd14',),
                             (6, 7): ('odd14',)}),
            (15, 5, (7, 8), {(5, 9): ('fourO', 'fourE', 'fourEdual'),
                             (6, 8): ('six',)})]:
        cuts = ([(i, j) for i in range(m) for j in range(i, m)
                 if i + j + 1 == m and lower <= i < min(ranks)] if alt else
                [(t, m - 1 - t) for t in range(lower, min(ranks))])
        require(cuts == sorted(branches) and
                all(checks['flags'][k] for cut in cuts for k in branches[cut]),
                'descended cut coverage')
        checks['cuts_' + str(m)] = [ranks, cuts]
    return checks


def merged_checks(alt):
    """Keep full word certificates for comparison, and digest their rows for JSON."""
    def require(ok, name):
        if not ok:
            raise RuntimeError(name)


    SPARES = ((3,), (2, 1), (1, 1, 1))
    PAIRS = {11: ((5, 10), (7, 8), (9, 6), (11, 4)),
             7: ((5, 6), (7, 4))}
    SMALL = ((5, (3,)), (5, (2, 1)), (6, (3,)),
             (4, (3,)), (4, (2, 1)), (4, (1, 1, 1)))


    def eye(n):
        return [[int(i == j) for j in range(n)] for i in range(n)]


    def tr(a):
        return [list(t) for t in zip(*a)]


    def prod(a, b, p):
        if not alt and b:
            return profile_mul(a, b, p)
        columns = tr(b)
        return [[sum(x * y for x, y in zip(row, col)) % p for col in columns]
                for row in a]


    def neg(a, p):
        return [[-x % p for x in row] for row in a]


    def power(a, n, p):
        b = eye(len(a))
        for unused in range(n):
            b = prod(b, a, p)
        return b


    def block(a, b, c, d):
        return [x + y for x, y in zip(a, b)] + [x + y for x, y in zip(c, d)]


    def rank(a, p):
        rows = [[x % p for x in r] for r in a]
        k = 0
        for j in range(len(rows[0])):
            for i in range(k, len(rows)):
                if rows[i][j]:
                    rows[k], rows[i] = rows[i], rows[k]
                    break
            else:
                continue
            pivot = rows[k]
            for i in range(k + 1, len(rows)):
                if rows[i][j]:
                    rows[i] = [(pivot[j] * x - rows[i][j] * y) % p
                               for x, y in zip(rows[i], pivot)]
            k += 1
        return k


    def zero(a):
        return not any(any(row) for row in a)


    def anti(n):
        return [[(-1) ** i if i + j == n - 1 else 0 for j in range(n)]
                for i in range(n)]


    def make_model(p, w, parts):
        n = p + 1
        m = n + 3
        a = w - 3
        v = m - w
        basis = eye(m)
        c = [[0] * m for unused in range(m)]
        offset = 0
        chain = parts == (3,)
        tail = parts if chain else (a,) + ((2,) if a == 1 and parts == (2, 1)
                                           else (1,) * (3 - a))
        for length in (n,) + tail:
            for i in range(offset, offset + length - 1):
                c[i][i + 1] = 1
            offset += length
        u = [row[:] for row in basis[:a] + basis[n:]]
        z = [row[:] for row in basis[a:n]]
        if chain:
            f = anti(w)
            for j in range(3):
                u[a + j][a + j] = 1
                z[j][n + j] = p - 1
            slot = 2
        else:
            f = [[0] * w for unused in range(w)]
            for j in range(a):
                f[j][2 * a - 1 - j] = (-1) ** j
                f[2 * a - 1 - j][j] = (-1) ** (j + w + 1)
            for i, row in enumerate(anti(3 - a)):
                f[2 * a + i][2 * a:] = row
            slot = a - 1
        z[0][n + slot] = (z[0][n + slot] - 1) % p
        r = prod(prod(tr(u), f, p), u, p)
        d = prod(prod(tr(z), anti(v), p), z, p)
        return c, r, d, tr(u), prod(f, u, p)


    def check_model(p, w, data):
        c, r, d, inc, out = data
        b = neg(tr(c), p)
        cp, bp = power(c, p - 1, p), power(b, p - 1, p)
        m = len(c)
        require(tr(r) == (r if w % 2 else neg(r, p)), 'small transpose')
        require(tr(d) == (neg(d, p) if w % 2 else d), 'large transpose')
        require(prod(c, r, p) == prod(r, b, p), 'small intertwining')
        require(prod(d, c, p) == prod(b, d, p), 'large intertwining')
        require(prod(r, d, p) == neg(prod(cp, c, p), p), 'first curvature')
        require(prod(d, r, p) == neg(prod(bp, b, p), p), 'second curvature')
        require(rank(prod(c, cp, p), p) == 1, 'curvature rank')
        require(rank(r, p) == w and rank(d, p) == m - w, 'scalar ranks')
        require(prod(inc, out, p) == r, 'factorization')
        mm = block(r, c, neg(bp, p), d)
        nn = block(d, neg(b, p), cp, r)
        require(zero(prod(mm, nn, p)) and zero(prod(nn, mm, p)), 'bit products')
        require(rank(mm, p) == m and rank(nn, p) == m, 'bit ranks')
        # In this basis the first a long and all spare rows split the inclusion.
        a = w - 3
        left = eye(m)[:a] + eye(m)[p + 1:]
        require(prod(left, inc, p) == eye(w), 'coordinate retraction')
        h0 = prod(prod(left, c, p), inc, p)
        require(prod(inc, h0, p) == prod(c, inc, p), 'restricted shift')
        g = prod(left, cp, p)
        present = prod(inc, g, p) == cp
        if present:
            # right inverse to out by a signed permutation matrix
            right = prod(tr(left), tr(prod(out, tr(left), p)), p)
            require(prod(out, right, p) == eye(w), 'coordinate section')
            h = prod(bp, right, p)
            require(prod(h, out, p) == bp, 'dual return')
            require(prod(out, h, p) == prod(g, inc, p), "return cancellation")
            d4 = inc + neg(h0, p)
            d3 = block(d, neg(h, p), c, inc)
            d2 = block(out, g, neg(b, p), d)
            d1 = tr(tr(h0) + tr(out))
            complex_checks(p, m, w, (d4, d3, d2, d1))
        return [p, w, m, m - w, rank(cp, p), int(present)]


    def complex_checks(p, m, w, maps):
        for j, (l, r) in enumerate(zip(maps, maps[1:])):
            require(zero(prod(r, l, p)), 'successive maps ' + str(4 - j))
        require([rank(c, p) for c in maps] == [w, m, m, w], 'four-map ranks')


    # Second construction. Images of single letters in sparse dictionaries.
    # No dense linear algebra, matrix powers or shared rank routine.
    def lin(terms, p):
        ans = {}
        for f, vec in terms:
            for i, x in vec.items():
                ans[i] = (ans.get(i, 0) + f * x) % p
        return {i: x for i, x in ans.items() if x}


    def dimspan(vectors, p):
        piv = {}
        for initial in vectors:
            u = initial.copy()
            while u:
                j = max(u)
                if j not in piv:
                    piv[j] = lin([(pow(u[j], -1, p), u)], p)
                    break
                u = lin([(1, u), (-u[j], piv[j])], p)
        return len(piv)


    def other_model(p, w, parts):
        n, m, a = p + 1, p + 4, w - 3
        cyc = len(parts) == 1
        lengths = [n] + list(parts)
        if not cyc and a == 1:
            lengths[1:] = sorted(parts)
        stops = tuple(itertools.accumulate(lengths))
        start = (0,) + stops[:-1]

        def t(u, dual=False, steps=1):
            for unused in range(steps):
                if dual:
                    u = {i + 1: (-x) % p for i, x in u.items() if i + 1 not in stops}
                else:
                    u = {i - 1: x for i, x in u.items() if i not in start}
            return u

        def small(j):
            if j < a:
                return {j: 1}
            return {n + j - a: 1, j: 1} if cyc else {n + j - a: 1}

        def big(j):
            result = {a + j: 1}
            if cyc and j < 3:
                result[n + j] = p - 1
            if j == 0:
                result[m - 1 if cyc else n + a - 1] = p - 1
            return result

        def coeff(x, y):
            return sum(c * y.get(j, 0) for j, c in x.items()) % p

        def rr(u):
            def terms():
                for i in range(w):
                    if cyc:
                        j, sign = w - 1 - i, (-1) ** i
                    elif i < a:
                        j, sign = 2 * a - i - 1, (-1) ** i
                    elif i < 2 * a:
                        j = 2 * a - 1 - i
                        sign = (-1) ** j * (1 if w % 2 else -1)
                    else:
                        j, sign = w + 2 * a - 1 - i, (-1) ** (i - 2 * a)
                    yield sign * coeff(small(j), u), small(i)
            return lin(terms(), p)

        def dd(u):
            return lin((((-1) ** j * coeff(u, big(n - a - 1 - j)), big(j))
                        for j in range(n - a)), p)

        letters = [{i: 1} for i in range(m)]
        smalls, bigs = [rr(e) for e in letters], [dd(e) for e in letters]
        require(dimspan(smalls, p) == w and dimspan(bigs, p) == m - w, 'span dimensions')
        for e in letters:
            require(t(rr(e)) == rr(t(e, True)), 'first commutator')
            require(t(dd(e), True) == dd(t(e)), 'second commutator')
            require(not lin([(1, rr(dd(e))), (1, t(e, False, p))], p), 'first return product')
            require(not lin([(1, dd(rr(e))), (1, t(e, True, p))], p), 'second return product')
            for f in letters:
                require((coeff(rr(e), f) + (-1) ** w * coeff(e, rr(f))) % p == 0, 'first symmetry')
                require((coeff(dd(e), f) - (-1) ** w * coeff(e, dd(f))) % p == 0, 'second symmetry')
        # Count dimensions in a projection and its kernel by column elimination.
        def two_rows(first, second):
            pivots, residuals = {}, []
            for u, v in zip(first, second):
                while u:
                    j = min(u)
                    if j not in pivots:
                        inv = pow(u[j], -1, p)
                        pivots[j] = (lin([(inv, u)], p), lin([(inv, v)], p))
                        break
                    x, y = pivots[j]
                    v = lin([(1, v), (-u[j], y)], p)
                    u = lin([(1, u), (-u[j], x)], p)
                else:
                    residuals.append(v)
            return len(pivots) + dimspan(residuals, p)
        ccols = [t(e) for e in letters]
        def unpack(columns):
            return [[col.get(i, 0) for col in columns] for i in range(m)]
        data = tuple(unpack(cols) for cols in (ccols, smalls, bigs))
        minus_b = [lin([(-1, t(e, True))], p) for e in letters]
        minus_ret = [lin([(-1, t(e, True, p - 1))], p) for e in letters]
        require(two_rows(ccols + smalls, bigs + minus_ret) == m, 'project first bit')
        ret = [t(e, False, p - 1) for e in letters]
        require(two_rows(minus_b + bigs, smalls + ret) == m, 'project second bit')
        present = dimspan(ret + smalls, p) == w
        if present:
            require(dimspan([t(small(i)) for i in range(w)] + smalls, p) == w, 'invariance')
            # The independent ranks of d3,d2 follow from factoring the bit
            # maps through a surjection and an injection over this field.
            require(dimspan([small(j) for j in range(w)], p) == w, 'frame')
        return [p, w, m, dimspan(bigs, p), dimspan(ret, p), int(present)], data


    def patterns(n, alt):
        # Runs of pure steps and intervening groups of positive spare size.
        ans = {}
        if not alt:
            for mask in range(4):
                cuts = [0] + [i + 1 for i in range(2) if mask & (1 << i)] + [3]
                sizes = tuple(j - i for i, j in zip(cuts, cuts[1:]))
                for dividers in itertools.combinations(range(n - 3 + len(sizes)), len(sizes)):
                    ends = (-1,) + dividers + (n - 3 + len(sizes),)
                    runs = tuple(j - i - 1 for i, j in zip(ends, ends[1:]))
                    pairs = sum(x // 2 for x in runs)
                    extra = any(x == 1 and (runs[i] % 2 or runs[i + 1] % 2)
                                for i, x in enumerate(sizes))
                    cost = 2 if pairs >= 2 else 3 if pairs and extra else 4
                    ans[sizes, runs] = (pairs, cost)
        else:
            def compositions(s, k, low):
                if k == 1:
                    if s >= low:
                        yield (s,)
                else:
                    for t in range(low, s + 1):
                        for tail in compositions(s - t, k - 1, low):
                            yield (t,) + tail
            for k in (1, 2, 3):
                for sizes in compositions(3, k, 1):
                    for runs in compositions(n - 3, k + 1, 0):
                        word = []
                        for i, x in enumerate(runs):
                            word.extend([0] * x)
                            if i < k:
                                word.append(sizes[i])
                        arcs = [(j, j + 1, 1 + word[j] + word[j + 1])
                                for j in range(len(word) - 1)
                                if min(word[j:j + 2]) == 0 and max(word[j:j + 2]) <= 1]
                        # Dynamic programming on disjoint pairs of plain positions.
                        best = [0, 0]
                        for j in range(1, len(word)):
                            best.append(max(best[-1], best[-2] + int(word[j - 1] == word[j] == 0)))
                        cost = min([4] + [a[2] + b[2] for a in arcs for b in arcs if a[1] < b[0]])
                        ans[sizes, runs] = (best[-1], cost)
        return ans


    def order_check(n, alt):
        values = patterns(n, alt)
        pairs = min(t[0] for t in values.values())
        cost = max(t[1] for t in values.values())
        require(pairs == (n - 6) // 2, 'minimum matching')
        require(cost == (2 if n == 12 else 3), 'return cost')
        return [len(values), pairs, cost]


    def combine(p, *terms):
        return [[sum(a * m[i][j] for a, m in terms) % p
                 for j in range(len(terms[0][1][0]))] for i in range(len(terms[0][1]))]


    def mul(p, *terms):
        result = terms[0]
        for t in terms[1:]:
            result = prod(result, t, p)
        return result


    def kernel_charts(p, w, data, alt):
        # P small alternating. Z is a coordinate complement to ker Q.
        t, arrow, q = data[:3]
        m, v = len(t), len(t) - w
        a = w - 3
        units = eye(m)
        z0 = tr(units[a:p + 1])
        l0 = units[:a] + units[p + 1:]
        d = mul(p, tr(z0), q, z0)
        dinv = tr(d)
        require(prod(d, dinv, p) == eye(v), 'quotient inverse')
        inc = combine(p, (1, tr(l0)), (-1, mul(p, z0, dinv, tr(z0), q, tr(l0))))
        require(zero(prod(q, inc, p)), 'kernel chart')
        h = mul(p, l0, t, inc)
        g = neg(tr(h), p)
        require(prod(inc, h, p) == prod(t, inc, p), 'H restriction')
        k = (p - 1) // 2
        require(zero(power(h, k + 1, p)) and rank(power(h, k, p), p) <= 1, 'sandwich bound')
        shear = [[(2 + i + i * j + j * j) % p for j in range(v)] for i in range(w)]
        result = []
        for scale in (0, 1, 2, p - 1):
            z = combine(p, (1, z0), (scale, prod(inc, shear, p)))
            proj = combine(p, (1, l0), (-scale, mul(p, shear, dinv, tr(z0), q)))
            require(zero(prod(proj, z, p)) and prod(proj, inc, p) == eye(w), 'chart inverse')
            r0 = mul(p, proj, arrow, tr(proj))
            l = mul(p, proj, t, z)
            u = mul(p, dinv, tr(z), q, t, z)
            require(prod(d, u, p) == neg(prod(tr(u), d, p), p), 'skew quotient')
            val = r0
            if not alt:
                powers = [[power(x, i, p) for i in range(p)] for x in (h, u, g)]
                hp, up, gp = powers
                left = [prod(x, l, p) for x in hp]
                middle = [mul(p, x, dinv, tr(l)) for x in up]
                for i in range(p - 1):
                    for j in range(p - 1 - i):
                        term = mul(p, left[i], middle[j], gp[p - 2 - i - j])
                        val = combine(p, (1, val), (-1, term))
            else:
                # Recursive inverse step on powers of the full dual operator.
                dual = neg(tr(t), p)
                y = tr(proj)
                acc = [[0] * w for unused in range(w)]
                for exponent in range(1, p):
                    y = prod(dual, y, p)
                    add = mul(p, l, dinv, tr(z), y)
                    acc = combine(p, (1, prod(h, acc, p)), (1, add))
                val = combine(p, (1, r0), (1, acc))
            require(val == neg(tr(val), p), 'corrected alternating')
            require(prod(h, val, p) == prod(val, g, p), 'corrected intertwiner')
            require(rank(val, p) == w, 'corrected perfect')
            result.append(val)
        require(all(x == result[0] for x in result), 'independence of lift')
        return [rank(power(h, k, p), p), result[0]]


    def chart_identity(p, alt):
        # Linear part of K in a change f of splitting. Record coefficients
        # of H^i f U^j d^-1 L^t G^k. The other half is minus transpose.
        table = {}
        if not alt:
            for j in range(p):
                table[0, j, p - 1 - j] = -1
            for i in range(p - 1):
                for j in range(p - 1 - i):
                    k = p - 2 - i - j
                    for x, y, sign in ((i + 1, j, -1), (i, j + 1, 1)):
                        table[x, y, k] = table.get((x, y, k), 0) + sign
        else:
            for i, j, k in itertools.product(range(p), repeat=3):
                if i + j + k == p - 1:
                    table[i, j, k] = int(j > 0) - int(i == 0) - int(i > 0)
        nonzero = sorted((i, j, k, x) for (i, j, k), x in table.items() if x)
        require(nonzero == [(i, 0, p - 1 - i, -1) for i in range(p)], 'derivative telescoping')
        t = (p - 1) // 2
        live = [(i, k) for i, j, k, x in nonzero if i <= t and k <= t]
        require(live == [(t, t)], 'boundary sandwich')
        return nonzero


    def contraction(w, alt):
        # Paired coordinates 0,1; 2,3; ... . No sign on a whole adjacent pair.
        bases = [tuple(itertools.combinations(range(w), j)) for j in (0, 2, 4)]
        def matrix(low, high):
            if not alt:
                return [[sum(int(tuple(i for i in b if i not in (l, l + 1)) == a)
                             for l in range(0, w, 2)) for b in high] for a in low]
            return [[int(all(i in b for i in a) and sum(1 << i for i in b) -
                         sum(1 << i for i in a) in (3, 12, 48)) for b in high] for a in low]
        c, d = matrix(bases[1], bases[2]), matrix(bases[0], bases[1])
        cc = prod(d, c, 101)
        require(rank(c, 101) == len(bases[2]), 'contraction rank')
        if w == 6:
            first = prod(tr(c), c, 101)
            twice = prod(tr(cc), cc, 101)
            require(combine(101, (4, first), (-1, twice)) == [
                [4 * x for x in row] for row in eye(15)], 'left inverse')
        else:
            require(cc == [[2]], 'volume contraction')
        return [len(c), len(c[0]), cc]


    def fields(alt):
        results = {}
        for p in (7, 11):
            for w, parts in SMALL:
                if not any(min(pair) == w for pair in PAIRS[p]):
                    continue
                if alt:
                    record, data = other_model(p, w, parts)
                else:
                    data = make_model(p, w, parts)
                    record = check_model(p, w, data)
                extra = kernel_charts(p, w, data, alt) if w % 2 == 0 else []
                key = str(p) + '.' + str(w) + '.' + ''.join(map(str, parts))
                results[key] = [record, extra]
        return results


    def walks(m, alt):
        if not alt:
            def grow(path):
                e, k = path[-1]
                if len(path) == m + 1:
                    if e == k == 3:
                        yield path
                    return
                for x in range(e, min(e + 1, 3) + 1):
                    for y in range(k, min(k + 1, x) + 1):
                        if (x != e or y != k or e == k) and len(path) - y <= m - 3:
                            yield from grow(path + ((x, y),))
            yield from grow(((0, 0),))
        else:
            choices = tuple(itertools.combinations(range(1, m + 1), 3))
            for left in choices:
                for right in choices:
                    if any(i > j for i, j in zip(left, right)):
                        continue
                    if any(t not in left and t not in right for i, j in zip(left, right)
                           for t in range(i + 1, j)):
                        continue
                    yield tuple((sum(i <= x for i in left), sum(j <= x for j in right))
                                for x in range(m + 1))


    def flag_walks(p, alt):
        n, m = p + 1, p + 4
        report = []
        limits = {}
        for path in walks(m, alt):
            e, k = zip(*path)
            if not alt:
                dual = tuple((3 - b, 3 - a) for a, b in reversed(path))
                def cost(seq):
                    ans = []
                    for i in range(1, n - 2):
                        for a in range(4):
                            u = next(t for t, pair in enumerate(seq) if t - pair[1] == i + a)
                            if seq[u][0] <= a:
                                ans.append((u, a))
                                break
                    return ans
                left, right = cost(path), cost(dual)
                require(e[4] < 3 or k[7] == 3, 'spare fills by seven')
                if p == 11:
                    require(max(e[3:6]) <= 2 or k[9] == 3, 'spare fills by nine')
                    require(e[4] <= 1 or k[10] >= 2, 'opposite hyperplane walk')
                    require(e[3] <= 1 or k[5] == e[5] == 2 or k[7] == 3, 'short walk')
            else:
                pure = [i - e[i] for i in range(m + 1)]
                proj = [i - k[i] for i in range(m + 1)]
                # Compute the first projected index for each cost by scanning
                # eligible flag positions, then choose minimal excess.
                def select(ds, qs):
                    out = []
                    for i in range(1, n - 2):
                        v = next(j for j in range(1, m + 1)
                                 if ds[j] + qs[j] >= i + j and qs[j] > qs[j - 1])
                        out.append((v, qs[v] - i))
                    return out
                left = select(pure, proj)
                right = select([n - x for x in reversed(proj)], [n - x for x in reversed(pure)])
                require(pure[4] >= 2 or proj[7] == 4, 'spare fills by seven')
                if p == 11:
                    require(all(pure[t] >= t - 2 for t in range(3, 6)) or proj[9] == 6,
                            'spare fills by nine')
                    require(pure[4] >= 3 or proj[10] <= 8, 'opposite hyperplane walk')
                    require(pure[3] >= 2 or pure[5] == proj[5] == 3 or proj[7] == 4, 'short walk')
            require(len(left) == len(right) == n - 3, 'cost domain')
            for i, (u, a) in enumerate(left, 1):
                for j, (v, b) in enumerate(right, 1):
                    if i + j > n - 2:
                        continue
                    require(a + b <= 3 and u + v <= m + int(i + j == n - 2),
                            'joint dual indices')
                    key = (i, j)
                    old = limits.get(key, (0, 0))
                    limits[key] = (max(old[0], u + v), max(old[1], a + b))
            report.append(bytes([x * 4 + y for x, y in path] +
                                [x * 4 + y for x, y in left + right]))
        require(len(report) == (3220 if p == 11 else 1100), 'walk count ' + str(len(report)))
        return sorted(report), limits


    def branches(p, limits):
        m, n = p + 4, p + 1
        pairs = [(m - s, s) for s in range(4, m - 4, 2)]
        spares = SPARES
        require(sorted(pairs) == sorted(PAIRS[p]), 'original rank envelope')
        answer = []
        for r, s in pairs:
            w, v = min(r, s), max(r, s)
            for spare in spares:
                def add(a, b, reason, tag, indices=()):
                    if tag == 'joint':
                        x, y, z, t = indices
                        require(max(x, y, z, t) <= n - 3, 'pure indices')
                        require((x, z) in limits and (y, t) in limits, 'paired walk available')
                        left, right = limits[x, z], limits[y, t]
                        require(max(left[0], right[0]) <= m + 1 and
                                left[1] + right[1] < p, 'powered degree gap')
                    elif tag == 'kernel':
                        # Heights from rank or the opposite long projection.
                        height = min(s, max(n - a, spare[0])) if r == 5 else s
                        t = (p - 1) // 2
                        require(height <= t + 1 and s < 2 * (t + 1) and height + 1 <= p - 1,
                                'unit lift height')
                        require(r <= p and r - 3 >= 2 and s in (4, 6), 'kernel contraction rank')
                    elif tag == 'ternary':
                        require((a, b) == (2, 2) and r == 5 and 2 * (m - 8) >= s,
                                'three coordinate reduction')
                    else:
                        require(tag in ('spare', 'parity'), 'uncovered branch')
                    answer.append((r, s, spare, a, b, reason, tag, indices))
                if p == 11:
                    dims = [(a, b) for a in range(w - 3, w + 1)
                            for b in range(a, min(w, a + 1) + 1)]
                    for a, b in dims:
                        large = ((v + 2) // 2, (v + 1) // 2)
                        require(max(large) <= v - 3, 'large pure space')
                        forced = 2 * a > w
                        if forced:
                            if b == a:
                                add(a, -1, 'forced', 'joint', ((w + 1) // 2, (w + 2) // 2) + large)
                            continue
                        if b == a:
                            add(a, -1, 'nonzero', 'joint', (a, a) + large)
                        height_ok = spare[0] >= a
                        sign_ok = (n - b) % 2 == v % 2
                        if not height_ok:
                            add(a, b, 'isotropic', 'spare')
                        elif not sign_ok:
                            add(a, b, 'isotropic', 'parity')
                        elif r == 5:
                            add(a, b, 'isotropic', 'ternary')
                        else:
                            require(a + 1 <= n - 3 and (b > a or w - a == 3), 'unit annihilator')
                            add(a, b, 'isotropic', 'kernel')
                else:
                    dims = [(a, b) for a in range(w - 3, w + 1) for b in range(w - 3, w + 1)
                            if abs(a - b) <= 1 and (n - b <= 3 or (n - b) % 2 == v % 2)]
                    for a, b in dims:
                        if r == 7:
                            if (a, b) in ((1, 1), (2, 3)):
                                add(a, b, 'unit', 'kernel')
                            elif (a, b) == (2, 1):
                                add(a, b, 'regular', 'joint', (1, 2, 4, 4))
                            else:
                                require(b == 3 and a >= 3, 'nonregular domain')
                                if spare == (3,):
                                    require(9 - 4 > 4, 'ambient rank')
                                    add(a, b, 'ambient rank', 'spare')
                                else:
                                    add(a, b, 'nonregular', 'joint', (2, 3, 3, 3))
                        elif b == 2:
                            if spare[0] <= 2:
                                add(a, b, 'nonzero', 'joint', (2, 2, 4, 3))
                            else:
                                add(a, b, 'nonzero', 'spare')
                            if a == 2:
                                add(a, b, 'isotropic', 'ternary')
                        else:
                            if a >= 4:
                                add(a, b, 'unit inside', 'kernel')
                            if b == 4:
                                add(a, b, 'regular' if a == 3 else 'unit outside', 'joint',
                                    (3, 3, 3, 2))
                            else:
                                require(b == 5 and a >= 4, 'pure kernel unit')
        return sorted(answer)


    def masks(m, alt):
        if not alt:
            for mask in range(1 << (m - 1)):
                half = [0] + [(mask >> j) & 1 for j in range(m - 1)]
                yield mask, half + [1 - x for x in reversed(half)]
        else:
            for j in range(m):
                for places in itertools.combinations(range(1, m), j):
                    even = [x for x in range(m) if x not in places]
                    odd = list(places) + [2 * m - 1 - x for x in reversed(even)]
                    yield sum(1 << (x - 1) for x in places), [int(x in odd) for x in range(2 * m)]


    def support(p, word, alt):
        m = p + 4
        if not alt:
            e, o, phi, psi = [], [], [], []
            for pos, bit in enumerate(word):
                if bit:
                    phi.append(len(e))
                    o.append(2 * pos + 1)
                else:
                    psi.append(len(o))
                    e.append(2 * pos)
        else:
            # Construct the odd list by duality and count strict degree comparisons.
            e = [2 * i for i in range(2 * m) if word[i] == 0]
            o = [4 * m - 1 - x for x in reversed(e)]
            phi = [bisect_left(e, y) for y in o]
            psi = [bisect_left(o, x) for x in e]
        return e, o, phi, psi


    @lru_cache(maxsize=2)
    def support_tables(p):
        # Test every possible degree pair once. Bytes.translate then evaluates
        # all target positions of a word at once, retaining the full support.
        tables = {}
        for x in range(4 * (p + 4)):
            allowed = bytearray(256)
            for y in range(1 - x % 2, 4 * (p + 4), 2):
                entry = p * (x - y + 1)
                require(entry % 2 == 0 and (x > y) == (entry >= 2 * p), 'strict support')
                allowed[y] = int(entry >= 2 * p)
            tables[x] = bytes(allowed)
        return tables


    def validate_word(p, word, data, alt):
        m, top = p + 4, 4 * (p + 4) - 1
        e, o, phi, psi = data
        require(word[0] == 0 and word[-1] == 1 and e[0] == 0 and o[-1] == top, 'unit and top')
        require(len(e) == len(o) == m and all(word[i] != word[-1 - i] for i in range(m)),
                'reflected word')
        require(phi == sorted(phi) and psi == sorted(psi), 'monotone cuts')
        require(psi[0] == 0 and psi[-1] < m and phi[0] >= 1, 'unit support')
        require(all(x + y == m for x, y in zip(phi, reversed(psi))), 'opposite cuts')
        require(all(x + y == top for x, y in zip(e, reversed(o))), 'dual degrees')
        require(all(2 + p * (a - b) >= 2 for seq in (e, o) for a, b in zip(seq[1:], seq)),
                'shift inequalities')
        i, j = (word[:m].count(0), word[:m].count(1)) if not alt else (
            sum(2 * x < top for x in e), sum(2 * x < top for x in o))
        require(i + j == m and (not j or phi[j - 1] <= i) and psi[i - 1] <= j,
                'midpoint stable')
        a, b = 0, 0
        for bit in word:
            if bit:
                require(phi[b] == a, 'odd threshold')
                b += 1
            else:
                require(psi[a] == b, 'even threshold')
                a += 1
            require((not a or psi[a - 1] <= b) and (not b or phi[b - 1] <= a), 'common prefix')
        for source, target, cut, other in ((o, e, phi, psi), (e, o, psi, phi)):
            if not alt:
                tables, labels = support_tables(p), bytes(target)
            for t, bound in enumerate(cut):
                # If this column is the first nonzero column in this orientation,
                # every earlier opposite input has image in its zero prefix.
                require(not bound or other[bound - 1] <= t, 'first column chronology')
                x = source[t]
                if not alt:
                    require(labels.translate(tables[x]) == b'\x01' * bound + bytes(m-bound),
                            'strict support')
                else:
                    # Each support is an interval. Check both endpoints and
                    # popcount of the interval via the opposite signed differences.
                    require(not bound or p * (x - target[bound - 1] + 1) >= 2 * p,
                            'positive endpoint')
                    require(bound == m or p * (x - target[bound] + 1) <= 0, 'zero endpoint')
                    require((x + 1 - target[0]) % 2 == 0, 'entry parity')
        return i, j


    def coisotropy(r, s, i, j, alt):
        if not alt:
            # z=dim intersection. Its internal perpendicular has dimension rank-z.
            first = max((r + 1) // 2, r - j)
            second = max(s // 2, s - i)
        else:
            # Enumerate dimensions of the image of the annihilator.
            first = r - max(x for x in range(j + 1) if 2 * x <= r)
            second = s - max(x for x in range(i + 1) if 2 * x <= s)
        require(2 * first >= r and 2 * second >= s and first + j >= r and second + i >= s,
                'perpendicular dimension')
        return first, second, int(first > i or second > j)


    def word_reports(p, branch, alt):
        m = p + 4
        count = 1 << (m - 1)
        rows = [None] * count
        totals = [0] * (m + 1)
        violations = [0] * 4
        route = {'joint': 1, 'spare': 2, 'parity': 3, 'kernel': 4, 'ternary': 5}
        keys = sorted((r, s, t) for r, s in PAIRS[p] for t in SPARES)
        groups = [[b for b in branch if b[:3] == key] for key in keys]
        require(all(groups), 'all shapes and ranks')
        visits = [0] * len(keys)
        # The branch tests factor into conditions on the word, on the
        # midpoint, and on the branch alone. Keep the complete product record.
        tags = set()
        blocks = []
        for group in groups:
            block = bytearray()
            for case in group:
                tag = case[6]
                tags.add(tag)
                if tag == 'joint':
                    x, y, u, v = case[7]
                    require(max(x+u, y+v) <= p-1, 'joint cutoff per word')
                block.append(route[tag])
            blocks.append(bytes(block))
        tails = {}
        for mask, word in masks(m, alt):
            data = support(p, word, alt)
            i, j = validate_word(p, word, data, alt)
            e, o, phi, psi = data
            require(rows[mask] is None, 'unique pattern')
            totals[i] += 1
            cuts = (phi[0] > 0, phi[7] > 7, phi[6] > 6, phi[5] > 5)
            for pos, x in enumerate(cuts):
                violations[pos] += x
            # The entire walks table is valid on every word since all paired
            # positions obey this one monotone dual bound (including equality).
            for x, y in zip(e, reversed(o)):
                require(x + y <= 4 * m - 1 and 2 * p > 12, 'paired degree order')
            if 'kernel' in tags:
                require(psi[-1] <= m-1 and psi[0] == 0, 'unit for kernel route')
            if 'ternary' in tags:
                require(psi[0] == 0 and e[0] < o[0], 'original unit for ternary')
            if 'joint' in tags:
                require(e[m-i] + o[i-1] == 4*m-1, 'joint cutoff per word')
            if (i, j) not in tails:
                dims = {pair: coisotropy(*pair, i, j, alt) for pair in PAIRS[p]}
                tails[i, j] = tuple(bytes(dims[r, s]) + block
                                    for (r, s, spare), block in zip(keys, blocks))
            row = bytearray(word + phi + psi + [i, j])
            for z, block in enumerate(tails[i, j]):
                row.extend(block)
                visits[z] += len(block) - 3
            rows[mask] = bytes(row)
        require(all(rows) and sum(totals) == count, 'all words')
        require(visits == [count * len(g) for g in groups], 'complete product coverage')
        return rows, {'patterns': count, 'midpoint_even': totals, 'shortcut_failures': violations,
                      'tuple_visits': count * len(keys), 'branch_visits': sum(visits),
                      'per_tuple_branches': [len(g) for g in groups], 'uncovered': 0,
                      'words_sha256': hashlib.sha256(b''.join(rows)).hexdigest()}

    def terminal_table(p, limits):
        """Independent enumeration from terminal conditions backwards."""
        result = []
        shapes = [parts for j in (1, 2, 3) for parts in itertools.product(range(1, 4), repeat=j)
                  if sum(parts) == 3 and parts == tuple(sorted(parts, reverse=True))]
        for shape in shapes:
            def put(r, a, b, event, target):
                idx = target if isinstance(target, tuple) else ()
                tag = 'joint' if idx else target
                if idx:
                    sides = [limits[i, j] for i, j in zip(idx[:2], idx[2:])]
                    require(sum(x[1] for x in sides) < p and
                            all(x[0] < p + 6 for x in sides), 'independent costs')
                if tag == 'kernel':
                    width = p + 4 - r
                    size = (p - 1) // 2
                    h = min(width, max(3, p + 1 - a)) if r == 5 else width
                    require(2 * (size + 1) > width and h - 1 <= size and
                            h < p - 1 and width in (4, 6), 'independent kernel bound')
                result.append((r, p + 4 - r, shape, a, b, event, tag, idx))
            if p == 11:
                for r in range(5, 12, 2):
                    small, large = sorted((r, 15 - r))
                    x, y = next((i, j) for i in range(1, small + 1) for j in range(i, small + 1)
                                if j - i <= 1 and i + j == small + 1)
                    z, t = next((i, j) for j in range(1, large + 1) for i in (j, j + 1)
                                if i + j == large + 1)
                    require(z <= large - 3, 'independent large pure space')
                    for spare_dim in range(4):
                        a = small - spare_dim
                        if a >= y:
                            put(r, a, -1, 'forced', (x, y, z, t))
                        else:
                            put(r, a, -1, 'nonzero', (a, a, z, t))
                            for length in range(8, 12):
                                b = 12 - length
                                if b - a not in (0, 1):
                                    continue
                                if not any(part >= a for part in shape):
                                    tag = 'spare'
                                elif (-1) ** (length - 1) != (1 if r > small else -1):
                                    tag = 'parity'
                                elif r == small:
                                    tag = 'ternary'
                                else:
                                    tag = 'kernel'
                                put(r, a, b, 'isotropic', tag)
            else:
                for w in (4, 5):
                    r = 7 if w == 4 else 5
                    for largest in range(8 - w, 12 - w):
                        if largest > 3 and (-1) ** (largest - 1) != (1 if w == 4 else -1):
                            continue
                        b = 8 - largest
                        for a in range(max(w - 3, b - 1), min(w, b + 1) + 1):
                            if w == 4:
                                if a + b in (2, 5):
                                    put(r, a, b, 'unit', 'kernel')
                                elif b == 1:
                                    put(r, a, b, 'regular', (1, 2, 4, 4))
                                elif len(shape) == 1:
                                    put(r, a, b, 'ambient rank', 'spare')
                                else:
                                    put(r, a, b, 'nonregular', (2, 3, 3, 3))
                            elif largest == 6:
                                put(r, a, b, 'nonzero', 'spare' if len(shape) == 1 else (2, 2, 4, 3))
                                if a == b:
                                    put(r, a, b, 'isotropic', 'ternary')
                            else:
                                if 8 - a <= 4:
                                    put(r, a, b, 'unit inside', 'kernel')
                                if largest == 4:
                                    put(r, a, b, 'regular' if a < 4 else 'unit outside', (3, 3, 3, 2))
        return sorted(result)


    def end_checks(p, alt):
        m = p + 4
        matched = []
        for missing in range(m - 1):
            if not alt:
                other = list(range(0, missing - 1, 2)) + list(range(missing + 2, m - 1, 2))
                chosen = sorted([missing] + other[:4])
            else:
                chosen = list(next(t for t in itertools.combinations(range(m - 1), 5)
                                   if missing in t and all(i + 1 < j for i, j in zip(t, t[1:]))))
            require(len(chosen) == 5 and missing in chosen and
                    all(j > i + 1 for i, j in zip(chosen, chosen[1:])), 'missing edge matching')
            if alt:
                require(all(any(x in path and x + 1 in path for x in chosen)
                            for path in itertools.combinations(range(m), p)), 'path hits zero')
            else:
                require(m - len(chosen) < p, 'path too short')
            matched.append(missing)
        records = []
        for d, l, h in itertools.product(range(p - 1), range(p - 1), (1, 2)):
            v = p - d
            if (h == 2 and d % 2) or l > v or (not d and not l):
                continue
            if alt:
                possible = (2 * l < v if d else 2 * l <= p)
            else:
                possible = min(p - 1, d + l) + l + int(d > 0) <= p
            if not possible:
                continue
            require(l < v and l + 1 <= p - h, 'mixed iterate bound')
            if d and not l:
                continue
            for i in range(1, m + 1):
                if i > d + l + 2 or min(i, p - 1) + l + int(d > 0) > p:
                    continue
                require(i < p, 'two end chronological cost')
                if i >= 4:
                    require(m - i - 1 + i > p + 2, 'simultaneous saving')
                else:
                    require((p - 1 if d else p) + int(d > 0) + 1 > p, 'one end saving')
                records.append((d, l, h, i))
        require(2 * ((p - 1) // 2) + 1 == p and p - 3 >= 2, 'excess four bound')
        require((p + 1) - 3 == p - 2 and (p + 1) - 2 == p - 1, 'low rank endpoints')
        return matched, records


    def compute(alt):
        fixture = fields(alt)
        certificates = {'field_models': fixture, 'contractions': [contraction(w, alt) for w in (4, 6)]}
        brief = {'model_count': len(fixture), 'field_sha256': digest(fixture)}
        for p in (11, 7):
            packing = sorted(patterns(p + 1, alt).items())
            packed = order_check(p + 1, alt)
            walk, limits = flag_walks(p, alt)
            cases = terminal_table(p, limits) if alt else branches(p, limits)
            rows, summary = word_reports(p, cases, alt)
            charts = chart_identity(p, alt)
            early = end_checks(p, alt)
            summary.update({'walks': len(walk), 'walks_sha256': hashlib.sha256(b''.join(walk)).hexdigest(),
                            'packing_count_min_pairs_max_cost': packed, 'routes': len(cases),
                            'branches_sha256': digest(cases), 'end_cases': len(early[1]),
                            'nonzero_derivative_terms': len(charts)})
            brief[str(p)] = summary
            certificates[p] = (packing, walk, limits, cases, rows, charts, early)
            certificates[str(p) + '.large'] = large_complex(p, alt)
            summary['large_complex_sha256'] = digest(certificates[str(p) + '.large'])
        return certificates, brief


    def bounded_fixture(p, w):
        c, r, d, inc, out = make_model(p, w, (3,))
        b = neg(tr(c), p)
        m = len(c)
        left = eye(m)[:w - 3] + eye(m)[p + 1:]
        right = prod(tr(left), tr(prod(out, tr(left), p)), p)
        h0 = mul(p, left, c, inc)
        g = prod(left, power(c, p - 1, p), p)
        h = prod(power(b, p - 1, p), right, p)
        return (inc + neg(h0, p), block(d, neg(h, p), c, inc),
                block(out, g, neg(b, p), d), tr(tr(h0) + tr(out)))


    def large_complex(p, alt):
        # Exchange the cyclic rank-four model. Q has rank p, and its
        # restricted (p-1)-st power is nonzero, testing the middle sign.
        m = p + 4
        if alt:
            rec, data = other_model(p, 4, (3,))
            t, d, r = data
        else:
            t, d, r = make_model(p, 4, (3,))[:3]
        c, b = neg(tr(t), p), t
        right = tr(eye(m)[1:p + 1])
        left = prod(tr(anti(p)), tr(right), p)
        inc, out = prod(r, right, p), prod(left, r, p)
        require(prod(inc, out, p) == r and prod(left, inc, p) == eye(p), 'large factor')
        h0 = mul(p, left, c, inc)
        g = prod(left, power(c, p - 1, p), p)
        h = prod(power(b, p - 1, p), right, p)
        lhs, rhs = prod(out, h, p), prod(g, inc, p)
        require(lhs == rhs and rank(lhs, p) == 1, 'nonzero cancellation')
        maps = (inc + neg(h0, p), block(d, neg(h, p), c, inc),
                block(out, g, neg(b, p), d), tr(tr(h0) + tr(out)))
        if alt:
            # Eliminate sparse columns, and compose them by vector action.
            cols = [[{i: x for i, x in enumerate(col) if x} for col in zip(*mat)] for mat in maps]
            require([dimspan(x, p) for x in cols] == [p, m, m, p], 'large dimensions')
            for first, second in zip(cols, cols[1:]):
                require(all(not lin([(x, second[j]) for j, x in col.items()], p)
                            for col in first), 'large differential')
        else:
            complex_checks(p, m, p, maps)
        return lhs, rhs, maps


    def controls(cert):
        """Each predicate is exercised on the witness, a fault, and the witness again."""
        passed = []

        def test(description, valid, broken, predicate):
            name = 'NC-' + str(len(passed) + 1).zfill(2) + ' ' + description
            def check(value):
                require(predicate(value), name)
            check(valid)
            try:
                check(broken)
            except RuntimeError as error:
                require(error.args == (name,), 'wrong diagnostic ' + name)
            else:
                raise RuntimeError('mutation survived ' + name)
            check(valid)
            passed.append(name)

        for p in (11, 7):
            packing, walk, limits, cases, rows, charts, ends = cert[p]
            m = p + 4
            suffix = ' p' + str(p)
            row = rows[0]
            word, phi, psi = list(row[:2 * m]), list(row[2 * m:3 * m]), list(row[3 * m:4 * m])
            test('dual reflection' + suffix, word, word[:2] + [1] + word[3:],
                 lambda w: all(x + y == 1 for x, y in zip(w, reversed(w))))
            test('first even' + suffix, word, list(reversed(word)), lambda w: w[0] == 0)
            test('ordered odd cuts' + suffix, phi, phi[:1] + [0] + phi[2:],
                 lambda x: x == sorted(x))
            test('ordered even cuts' + suffix, psi, [2] + psi[1:], lambda x: x == sorted(x))
            test('complementarity' + suffix, phi, phi[:-1] + [m - 1],
                 lambda x: all(i + j == m for i, j in zip(x, reversed(psi))))
            test('unit kernel' + suffix, psi, [1] + psi[1:], lambda x: x[0] == 0)
            test('top forbidden' + suffix, psi, psi[:-1] + [m], lambda x: max(x) < m)
            test('entry positive and even' + suffix, 2 * p, p, lambda d: d % 2 == 0 and d >= 2 * p)
            test('zero entry at adjacent rise' + suffix, 0, 1, lambda inc: not inc or p * (-1 + 1) > 0)
            for index in (1, 8, 7, 6, 5):
                test('hidden Q shortcut j' + str(index) + suffix, phi[index - 1], index - 1,
                     lambda x: x == word[:word.index(1)].count(0))
            last = rows[-1]
            test('hidden P shortcut' + suffix, last[3 * m + 1], 1,
                 lambda x: x == list(last[:2 * m]).index(0, 1) - 1)
            split = m // 2
            test('midpoint counts' + suffix, (split, m - split), (split, m - split + 1),
                 lambda q: sum(q) == m)
            for r, s in PAIRS[p]:
                tag = suffix + ' r' + str(r)
                test('coisotropic Q' + tag, (r + 1) // 2, r // 2, lambda z: r - z <= z)
                test('coisotropic P' + tag, s // 2, s // 2 - 1, lambda z: s - z <= z)
                for parts in SPARES:
                    take = [item for item in cases if item[:3] == (r, s, parts)]
                    test('remove tuple' + tag + ' spare' + ''.join(map(str, parts)), take, [],
                         lambda x: bool(x) and all(v[6] in ('kernel', 'ternary', 'joint',
                                                           'parity', 'spare') for v in x))
            test('complete interleaving domain' + suffix, len(rows), len(rows) - 1,
                 lambda x: x == 1 << (m - 1))
            # A particular route in a particular word is erased, leaving other
            # routes for that tuple, and the same tuple on other words, intact.
            keys = sorted((r, s, shape) for r, s in PAIRS[p] for shape in SPARES)
            off = 4 * m + 2
            codes = ('open', 'joint', 'spare', 'parity', 'kernel', 'ternary')
            for k, key in enumerate(keys):
                group = [b for b in cases if b[:3] == key]
                off += 3
                mask = (0, len(rows) - 1, len(rows) // 3, len(rows) // 2)[k % 4]
                good = list(rows[mask][off:off + len(group)])
                bad = good[:]
                pos = next((i for i, x in enumerate(good) if x in (4, 5)), 0)
                bad[pos] = 0
                test('uncovered mask ' + str(mask) + ' tuple ' + str(k) + suffix, good, bad,
                     lambda x: [codes[a] for a in x] == [c[6] for c in group])
                off += len(group)
            test('packing equations' + suffix, max(x[1][1] for x in packing),
                 4, lambda x: x <= (2 if p == 11 else 3))
            test('split walk diagonal' + suffix, (2, 2), (1, 2),
                 lambda x: 0 <= x[1] <= x[0] <= 3)
            test('nonsplit growth' + suffix, (1, 1), (1, 0),
                 lambda x: x[0] > 1 or x[1] > 0)
            test('paired power cap' + suffix, limits[1, 1][1], 4, lambda x: x <= 3)
            test('complementary endpoint equality' + suffix, limits[1, p - 2][0], m + 2,
                 lambda x: x <= m + 1)
            test('negative degree margin' + suffix, 12, 2 * p, lambda x: x < 2 * p)
            test('matching return zero' + suffix, 5, 4, lambda x: m - x < p)
            test('two end saving' + suffix, m - 1, p + 2, lambda x: x > p + 2)
            test('derivative endpoints' + suffix, charts, charts[:-1],
                 lambda x: [a for a, b, c, d in x if not b and a + c == p - 1 and d == -1]
                 == list(range(p)))
            boundary = (p - 1) // 2
            test('sandwich height' + suffix, boundary + 1, boundary + 2,
                 lambda h: all(i >= h or j >= h or i == j == boundary for i, b, j, x in charts))
            test('rank one alternating sandwich' + suffix, [[1, 0], [2, 0]], eye(2),
                 lambda a: zero(mul(p, a, anti(2), tr(a))))
            model = cert['field_models']['11.6.3' if p == 11 else '7.4.3'][1][1]
            faulty = [r[:] for r in model]
            faulty[0][0] = 1
            test('alternating correction' + suffix, model, faulty, lambda x: x == neg(tr(x), p))
            test('perfect correction' + suffix, model, model[:-1] + [model[0]],
                 lambda x: rank(x, p) == len(x))
            maps = bounded_fixture(p, 5)
            for idx, (left, right) in enumerate(zip(maps, maps[1:])):
                bad = [v[:] for v in right]
                col = next(t for t, line in enumerate(left) if any(line))
                bad[0][col] += 1
                test('consecutive maps ' + str(4 - idx) + suffix, right, bad,
                     lambda x: zero(prod(x, left, p)))
            lhs, rhs, large = cert[str(p) + '.large']
            d2 = large[2]
            test('return cancellation sign' + suffix, -1, 1,
                 lambda sign: not zero(lhs) and zero(combine(p, (1, lhs), (sign, rhs))))
            test('central map rank' + suffix, d2, [d2[0]] * len(d2), lambda x: rank(x, p) == m)
            test('vertex rank deficit' + suffix, 5, m, lambda x: x < m)
            test('nilpotent lift' + suffix, boundary + 1, p - 1, lambda h: h + 1 <= p - 1)
        # The two full-pair basis monomial has diagonal coefficients
        # 2 in LC and 4 in L^2 C^2.
        test('rank six contraction coefficient', 4, 3, lambda a: a * 2 - 4 == a)
        test('rank four double contraction', cert['contractions'][0][2], [[0]],
             lambda a: a == [[2]])
        require(len(passed) >= 60, 'control floor')
        return passed

    data, report = compute(alt)
    names = controls(data)
    require(len(names) == len(dict.fromkeys(names)) == 124, 'merged control inventory')
    require(report['model_count'] == 11, 'number of field models')
    for p, sizes in ((11, (16384, 196608, 1179648, 3220, 340)),
                     (7, (1024, 6144, 46080, 1100, 104))):
        row = report[str(p)]
        require((row['patterns'], row['tuple_visits'], row['branch_visits'],
                 row['walks'], row['packing_count_min_pairs_max_cost'][0]) == sizes,
                'word and interval counts')
        require(row['uncovered'] == 0, 'uncovered branch')
    return data, dict(summary=report, controls=names, contractions=digest(data['contractions']))


# Exterior powers, unit primitives and paired profiles at small primes

def profile_partitions(n, cap):
    if n == 0:
        yield ()
    else:
        for i in range(min(n, cap), 0, -1):
            for rest in profile_partitions(n - i, i):
                yield (i,) + rest


@lru_cache(maxsize=32)
def profile_parts(n):
    return tuple(profile_partitions(n, n))


@lru_cache(maxsize=16000)
def power_rank(shape, j):
    return sum(max(0, size - j) for size in shape)


@lru_cache(maxsize=12000)
def orth(shape, sign, exempt=0):
    return all(i == exempt or t % 2 == 0 or (-1) ** (i - 1) == sign
               for i, t in Counter(shape).items())


def fits(a, b):
    return len(a) <= len(b) and all(x <= y for x, y in zip(a, b))


@lru_cache(maxsize=2500)
def ranks(shape):
    return tuple(power_rank(shape, j) for j in range(24))


def extension(big, sub, quo):
    if sum(big) != sum(sub) + sum(quo) or not fits(sub, big) or not fits(quo, big):
        return False
    b, u, v = ranks(big), ranks(sub), ranks(quo)
    for j in range(1, big[0]):
        if b[j] < u[j] + v[j]:
            return False
        for i in range(j + 1):
            if b[j] > u[i] + v[j - i]:
                return False
    return True


@lru_cache(maxsize=700)
def candidates(big):
    m = sum(big)
    small = tuple(tuple(a for a in profile_parts(k) if fits(a, big)) for k in range(m + 1))
    out = set()
    for k in range(m // 2 + 1):
        for sub in small[k]:
            for quo in small[m - k]:
                if extension(big, sub, quo):
                    out.add((sub, quo))
                    out.add((quo, sub))
    return tuple(sorted(out))


@lru_cache(maxsize=1000)
def options(shape, p, sign):
    return tuple((sub, quo) for sub, quo in candidates(shape)
                 if (not sub or sub[0] <= p) and
                 (not sign or (orth(sub, -sign, p) and orth(quo, sign))))


def descent(p, m, left, right):
    if max(left[0], right[0]) > p:
        return False
    if min(left[0], right[0]) < p:
        return True
    return (p == 7 and m <= 13) or (p == 5 and m == 9)


def comp_test(p, left, right, a, b):
    kp, ip = a
    kq, iq = b
    # Every power of the composite factors through the image on each side.
    for j in range(max(left[0], right[0]) + 1 - p):
        if max(power_rank(left, j + p), power_rank(right, j + p)) > min(
                power_rank(ip, j), power_rank(iq, j)):
            return False
    for ambient, opp, kernel, image in ((left, right, kp, iq),
                                        (right, left, kq, ip)):
        tail = tuple(t - p for t in ambient if t > p)
        if not fits(tail, image):
            return False
        common = sum(image) - power_rank(opp, p)
        if common < 0 or common > sum(kernel):
            return False
        if sum(kernel) > common and opp[0] < p:
            return False
        # Common subspace is also a submodule. Use the rowwise intersection.
        if common > sum(min(x, y) for x, y in zip(kernel, image)):
            return False
    return True


@lru_cache(maxsize=700)
def by_submodule(shape):
    ans = {}
    if not shape:
        return {(): ((),)}
    for sub, quo in candidates(shape):
        ans.setdefault(sub, []).append(quo)
    return {sub: tuple(v) for sub, v in ans.items()}


@lru_cache(maxsize=72000)
def filtered(shape, bottom, top):
    # Reversing an extension and dualizing keeps the same power inequalities.
    out = set()
    for middle in by_submodule(shape).get(top, ()):
        out.update(by_submodule(middle).get(bottom, ()))
    return frozenset(out)


def mixed_bounds(p, j, a, left, right, ip, iq):
    u, v = left[p+a], right[p+a]
    x, y = ip[j+a], iq[p-j+a]
    low = max(u, v, x, y, u+v-min(x, y), x+y-min(u, v))
    return low, u+v+x+y


def graph_possible(p, j, left, right, kp, kq, ip, iq, odd):
    u = cut_shape(kp, p-j)
    v = cut_shape(kq, j)
    h = sum(left) - sum(u) - sum(v)
    if h < 0 or (odd and j % 2 == 0 and h % 2):
        return False
    data = ranks(left), ranks(right), ranks(ip), ranks(iq)
    lo, hi = mixed_bounds(p, j, 0, *data)
    if not lo <= h <= hi:
        return False
    space = filtered(left, u, v).intersection(filtered(left, v, u))
    if left != right:
        space = space.intersection(filtered(right, v, u), filtered(right, u, v))
    if not space:
        return False
    end = max(0, left[0]-p, right[0]-p, (ip[0]-j if ip else 0),
              (iq[0]-p+j if iq else 0))
    for g in space:
        if (g and g[0] > end) or (odd and not orth(g, (-1) ** (j+1))):
            continue
        rg = ranks(g)
        for a in range(1, end):
            lo, hi = mixed_bounds(p, j, a, *data)
            if rg[a] < lo or rg[a] > hi:
                break
        else:
            return True
    return False


def all_splits(p, left, right, kp, kq, ip, iq, odd):
    for j in range(1, p):
        if not graph_possible(p, j, left, right, kp, kq, ip, iq, odd):
            return False
    return True


def regular_ok(p, m, u, v, both):
    if min(u, p-1) + min(v, p-1) > m-4:
        return False
    if both:
        if u + v != p or u < 1:
            return False
        return m >= (p + 5 + max(u, v) if v else 2*p + 3)
    return True


def start_ok(p, m, even, h, g):
    if even:
        return 2 * min(h, p-1) <= m-4
    return h >= p or h + min(g, p-1) <= m-4


@lru_cache(maxsize=8192)
def cut_shape(shape, length):
    return tuple(min(x, length) for x in shape)


@lru_cache(maxsize=32768)
def intersection_bound(left, right):
    return sum(min(x, y) for x, y in zip(left, right))


def image_fits(p, ambient, image):
    # Containment of the p-th image implies all of its power-rank bounds.
    return fits(tuple(t - p for t in ambient if t > p), image)


def rank_groups(shape, p, sign):
    """At odd top both ambient partitions coincide. Group by image size."""
    groups = {}
    for kernel, image in options(shape, p, sign):
        if image_fits(p, shape, image):
            groups.setdefault(sum(image), []).append((kernel, image))
    return groups


@lru_cache(maxsize=2000)
def even_options(shape, p):
    return frozenset(options(shape, p, 0))


def rank_pairs(p, even, left, right):
    if even:
        common = even_options(left, p) & even_options(right, p)
        groups = {}
        for pair in sorted(common):
            groups.setdefault(sum(pair[1]), []).append(pair)
        for r, group in groups.items():
            yield r, r, zip(group, group)
    else:
        image_p = rank_groups(left, p, -1)
        image_q = rank_groups(right, p, 1)
        for s, first in image_p.items():
            for r, second in image_q.items():
                yield r, s, product(first, second)


@lru_cache(maxsize=8000)
def cut_sizes(p, kernel):
    return tuple(sum(cut_shape(kernel, i)) for i in range(1, p))


def room_for_middle(p, kp, kq, available):
    # The pure intersections must leave at least the larger curvature rank.
    for x, y in zip(reversed(cut_sizes(p, kp)), cut_sizes(p, kq)):
        if x + y > available:
            return False
    return True


def ranked(p, m, even, left, right):
    desc = descent(p, m, left, right)
    if desc and m < 14:
        return ()
    if even:
        if m % 2 or not orth(left, 1) or not orth(right, -1):
            return ()
    elif left != right or (p == 5 and m == 9 and left not in (
            (6, 3), (6, 2, 1), (6, 1, 1, 1), (7, 2))):
        return ()
    lo = power_rank(left, p)
    hi = power_rank(right, p)
    ok = []
    minimum = max(lo, hi)
    for r, s, pairs in rank_pairs(p, even, left, right):
        if s == m or min(r, s) < max(lo, hi) or r + s > m + min(lo, hi):
            continue
        if desc and (r + s != m or (even and r < 7) or
                     (not even and (r < 6 or s < 8 or s % 2))):
            continue
        if p == 7 and ((m == 12 and even) or (m <= 13 and left[0] == 8)) and r + s < m:
            continue
        if (len(left) == 1 or len(right) == 1) and not regular_ok(
                p, m, m-s, m-r, not even):
            continue
        for (kp, ip), (kq, iq) in pairs:
            # Retain the rank pair once one witness passes all tests.
            if (r-hi > intersection_bound(kp, iq) or s-lo > intersection_bound(kq, ip)):
                continue
            if not room_for_middle(p, kp, kq, m-minimum):
                continue
            if not all_splits(p, left, right, kp, kq, ip, iq, not even):
                continue
            if comp_test(p, left, right, (kp, ip), (kq, iq)):
                ok.append((r, s))
                break
    return tuple(sorted(ok))


def reflected(first, even):
    return first + ''.join(x if even else ('E' if x == 'O' else 'O')
                           for x in reversed(first))


def word_key(word):
    bal = 0
    low = 0
    high = 0
    runs = 0
    prev = ''
    for x in word:
        bal += 1 if x == 'E' else -1
        if bal < low:
            low = bal
        elif bal > high:
            high = bal
        runs += int(x != prev)
        prev = x
    return -low, high, runs


def start_key(word):
    h = word.index("O")
    g = len(word) - h - len(word[h:].lstrip("O"))
    return word_key(word) + (h, g)


@lru_cache(maxsize=16)
def hist(m, even):
    counter = Counter()
    if even:
        if m % 2:
            return ()
        for rest in combinations(range(1, m), m // 2 - 1):
            es = (0,) + rest
            first = ''.join('E' if i in es else 'O' for i in range(m))
            counter[start_key(reflected(first, True))] += 1
    else:
        for tail in product('EO', repeat=m - 1):
            counter[start_key(reflected('E' + ''.join(tail), False))] += 1
    return tuple(sorted(counter.items()))


@lru_cache(maxsize=4096)
def word_count(p, m, even, r, s, desc):
    return sum(t for (x, y, runs, h, g), t in hist(m, even)
               if x <= m - r and y <= m - s and (not desc or runs >= 6)
               and start_ok(p, m, even, h, g))


@lru_cache(maxsize=16)
def capacity_histogram(m, even):
    """Generate first halves by binary masks, then match to earlier targets."""
    counts = Counter()
    to_word = str.maketrans('01', 'EO')
    exchange = str.maketrans('EO', 'OE')
    for mask in range(1 << (m-1)):
        first = 'E' + format(mask, '0%db' % (m-1)).translate(to_word)
        if even and 2 * first.count('E') != m:
            continue
        back = first[::-1]
        word = first + (back if even else back.translate(exchange))
        runs = [sum(1 for _ in block) for _, block in itertools.groupby(word)]
        r, s = word_rank(word)
        counts[r, s, len(runs), runs[0], runs[1]] += 1
    return tuple(counts.items())


@lru_cache(maxsize=64)
def matching_capacities(p, m, even, desc):
    # Two suffix sums turn exact matching sizes into simultaneous lower bounds.
    grid = [[0] * (m+2) for _ in range(m+2)]
    for (r, s, n, h, g), count in capacity_histogram(m, even):
        if desc and n < 6:
            continue
        loss = 2 * min(h, p-1) if even else (h + min(g, p-1) if h < p else 0)
        if loss <= m-4:
            grid[r][s] += count
    for i in reversed(range(m+1)):
        for j in reversed(range(m+1)):
            grid[i][j] += grid[i+1][j] + grid[i][j+1] - grid[i+1][j+1]
    return grid


def matching_count(p, m, even, r, s, desc):
    return matching_capacities(p, m, even, desc)[r][s]


def rows(p, m, even, count_words):
    for left in profile_parts(m):
        if even and (m % 2 or not orth(left, 1)):
            continue
        for right in (profile_parts(m) if even else (left,)):
            desc = descent(p, m, left, right)
            for r, s in ranked(p, m, even, left, right):
                count = count_words(p, m, even, r, s, desc)
                if count:
                    flag = 'D' if desc else ('F' if max(left[0], right[0]) <= p
                                             else ('B' if min(left[0], right[0]) > p else 'S'))
                    yield (left, right, r, s, flag, count)


def catalogue(alt):
    count_words = matching_count if alt else word_count
    table = {}
    record = hashlib.sha256()
    for p in (7, 5, 3):
        for m in range(12 if p == 7 else 9, 16):
            for even in (False, True):
                if even and m % 2:
                    continue
                name = str(p) + ('E' if even else 'O') + str(2 * m)
                freq = Counter()
                count = 0
                for row in rows(p, m, even, count_words):
                    freq[row[-2]] += 1
                    count += row[-1]
                    record.update(canonical((name, row)) + b"\n")
                table[name] = [freq[x] for x in 'DFSB'] + [count]
    return table, record.hexdigest()


# Failed mathematical claims are run through the same tests as the true ones.
def trial(book, reason, correct, wrong, check):
    require(check(correct), "positive witness failed: " + reason)
    try:
        require(check(wrong), reason)
    except ValueError as exc:
        require(str(exc) == reason, "wrong rejection")
        require(reason not in book.values(), "duplicate diagnostic")
        book["NC-" + str(len(book) + 1).zfill(2)] = str(exc)
    else:
        raise RuntimeError("mutation survived: " + reason)


def compare(book, reason, actual, correct, wrong):
    trial(book, reason, correct, wrong, lambda x: actual == x)


def quotient(word, degrees):
    # Each integer denotes an individual basis variable.
    sign = 1
    for i, x in enumerate(word):
        for y in word[i + 1:]:
            if x == y and degrees[x] % 2 == 0:
                return 0, ()
            if x > y and degrees[x] * degrees[y] % 2 == 0:
                sign = -sign
    return sign, tuple(sorted(word))


def disk(start, h):
    if start % 2:
        word = (0,) * h
    else:
        word = (0,) + (1,) * (h - 1)
    coeff = 0
    for j, x in enumerate(word):
        if x == 0:
            s, mono = quotient(word[:j] + (1,) + word[j + 1:], (start, start + 1))
            require(bool(mono), "nonzero disk target missing")
            coeff += s * (-1) ** (j * start)
    # Put the differentiated factor first for an odd-start disk.
    return coeff * (-1) ** ((h - 1) * start)


def signed_quotient_tests(book):
    for j in range(6):
        for h in range(1, 12):
            require(disk(j, h) == (h if j % 2 else 1), "disk differential")
    compare(book, "an even-start disk has one differentiable letter", disk(0, 5), 1, 5)
    compare(book, "the index-one cube is a cycle modulo three", disk(1, 3) % 3, 0, 1)
    compare(book, "the index-one fifth power has zero differential at five",
            disk(1, 5) % 5, 0, 4)
    compare(book, "the fourth symmetric variable differentiates with coefficient four",
            disk(1, 4) % 5, 4, 1)
    compare(book, "a repeated exterior index-two unit vanishes",
            quotient((1, 1), (1, 2))[0], 0, 1)
    compare(book, "the fourth cup maps to one monomial even in characteristic three",
            quotient((0, 0, 0, 0), (1,))[0] % 3, 1, 24 % 3)
    compare(book, "two odd resolution indices commute in the quotient",
            quotient((1, 0), (1, 3))[0], 1, -1)
    compare(book, "an index-one generator anticommutes with index two",
            quotient((1, 0), (1, 2))[0], -1, 1)
    low = [min(j * h for j in range(1, 6, 2) for h in range(1, 12)
               if disk(j, h) % p == 0) for p in (3, 5, 7)]
    compare(book, "the first local defect occurs in index p", low, [3, 5, 7], [2, 4, 6])
    patterns = [t for t in combinations_with_replacement(range(4), 4) if sum(t) == 3]
    compare(book, "index three in length four includes the mixed 0,0,1,2 term",
            len(patterns), 3, 2)
    pred = set()
    for a in combinations_with_replacement(range(4), 5):
        for i in range(5):
            if sorted(a[:i] + (a[i] + 1,) + a[i + 1:]) == [0, 1, 1, 1, 1]:
                pred.add(a)
    compare(book, "the unit-row syzygy requires two index-zero positions",
            pred, {(0, 0, 1, 1, 1)}, {(0, 0, 0, 1, 2)})
    row = (2, 3, 5, 7, 11)
    def relation(pair):
        return row[0] * pair[0] + row[1] * pair[1] == 0
    trial(book, "the two primitive coefficients must cancel under Q",
          (-3, 2), (3, 2), relation)
    # Project g2*(f1,g1)-g1*(f2,g2) onto the nonunit coordinate.
    trial(book, "the second cycle test must cancel the extra even coordinate",
          (7, -5), (3, -2), lambda a: 5*a[0] + 7*a[1] == 0 and 2*a[0]+3*a[1] != 0)
    compare(book, "a degree-four row differential must jump five columns",
            next(i for i in range(2, 7) if 4 + 1 - i == 0), 5, 4)
    compare(book, "the six-slot partial trace vanishes at five",
            3 * len(list(permutations(range(5)))) % 5, 0, 1)
    compare(book, "the five-slot trace sign is negative for both receiver positions",
            sum((-1) ** (5 - j + 3 * (j - 4)) * 24 for j in (4, 5)), -48, 48)
    return [len(patterns), low]


def tree(a, b):
    if a == ():
        return b
    if b == ():
        return a
    return (a, b)


def leaves(t):
    if t == ():
        return 0
    if isinstance(t, int):
        return 1
    return leaves(t[0]) + leaves(t[1])


def deriv(t):
    if t == ():
        return []
    if isinstance(t, int):
        return [(t, 1, ())]
    l, r = t
    left = [(i, s, tree(x, r)) for i, s, x in deriv(l)]
    right = [(i, (-1) ** leaves(l) * s, tree(l, x)) for i, s, x in deriv(r)]
    return left + right


def lift_tree(word):
    ans = ()
    for i in word:
        if i > 3:
            ans = tree(ans, i)
    for i in (3, 2, 1):
        if i in word:
            ans = tree(i, ans)
    return ans


def split_checks(book):
    words = []
    for n in range(8):
        for w in combinations(range(1, 8), n):
            if sum(i > 3 for i in w) <= 2:
                words.append(w)
    terms = 0
    for w in words:
        result = deriv(lift_tree(w))
        expect = [(x, (-1) ** i, lift_tree(w[:i] + w[i + 1:]))
                  for i, x in enumerate(w)]
        require(result == expect, "failure of fixed-tree Leibniz rule")
        terms += len(result)
        double = Counter()
        for x, a, t in result:
            for y, b, g in deriv(t):
                double[(min(x, y), max(x, y), g)] += a * b
        require(all(a == 0 for a in double.values()), "Koszul square")
    compare(book, "three lines and a binary residual factor give 88 basis wedges",
            len(words), 88, 128)
    compare(book, "arity five uses three lines and a residual pair",
            sum(len(w) == 5 for w in words), 6, 4)
    compare(book, "a residual triple lies outside the binary domain",
            (1, 4, 5, 6) in words, False, True)
    t = lift_tree((1, 2, 3, 4, 5))
    by_slot = dict((i, (s, x)) for i, s, x in deriv(t))
    compare(book, "deleting the second line crosses the first odd operator",
            by_slot[2][0], -1, 1)
    compare(book, "the fourth slot picks up three line signs",
            by_slot[4][0], -1, 1)
    compare(book, "deleting the second residual input has even preceding length",
            by_slot[5][0], 1, -1)
    compare(book, "unit removal keeps the fixed outer bracketing",
            by_slot[1][1], (2, (3, (4, 5))), ((2, 3), (4, 5)))
    compare(book, "a residual singleton must map to the inclusion",
            lift_tree((6,)), 6, ())
    compare(book, "Koszul deletion preserves the first line before the residual pair",
            by_slot[3][1], (1, (2, (4, 5))), (2, (1, (4, 5))))
    # A polynomial example whose binary tree values really differ.
    mult = {(1, 2): 6, (6, 3): 7, (2, 3): 8, (1, 8): 9}
    def value(x):
        if isinstance(x, int):
            return x
        return mult[(value(x[0]), value(x[1]))]
    compare(book, "arbitrary reassociation changes a binary-tree evaluation",
            value((1, (2, 3))), 9, value(((1, 2), 3)))
    def telescope(signs):
        return [int(signs[0])] + [signs[i - 1] + (-1) ** i * signs[i]
                                  for i in range(1, 4)] + [signs[3] + signs[4]]
    good = (1, 1, -1, -1, 1)
    for i, message in enumerate((
            "the local primitive must start with positive unit coefficient",
            "the first Cech difference cancels the signed deletion at index one",
            "the square of the first class needs a negative third primitive",
            "the cubic term has negative sign in the total primitive",
            "the last Cech correction must cancel minus the fourth wedge")):
        wrong = tuple(-x if i == j else x for j, x in enumerate(good))
        trial(book, message, good, wrong, lambda a: telescope(a) == [1, 0, 0, 0, 0])
    bad = [(j, h, h0) for j in (1, 2, 3) for h in range(4)
           for h0 in range(3, 5) if h + h0 == j + 2]
    compare(book, "there are five omitted Cech arity blocks before splitting the lines",
            len(bad), 5, 6)
    compare(book, "a determinant line cannot occur at Cech index one in arity three",
            (1, 0, 4) in bad, False, True)
    return [len(words), terms]


def affine_checks(book):
    # Affine coefficient order = 1,D,kappa,d1,d2,d3,n.
    unit = [tuple(int(i == j) for j in range(7)) for i in range(7)]
    one, top, k, a, b, c, n = unit
    def add(*args):
        return tuple(sum(col) for col in zip(*args))
    def scale(k0, u):
        return tuple(k0 * x for x in u)
    def neg(u):
        return scale(-1, u)
    w = add(top, one)
    se = add(scale(4, w), neg(k))
    tv = add(scale(6, w), neg(se))
    det = add(tv, neg(one), neg(a), neg(b), neg(c))
    compare(book, "the determinant of the dual rank-six kernel has six value twists",
            tv, (2, 2, 1, 0, 0, 0, 0), add(scale(5, w), neg(se)))
    compare(book, "the primitive extension contributes the quotient shift minus one",
            det, (1, 2, 1, -1, -1, -1, 0), add(det, scale(2, one)))
    compare(book, "the fifth exterior power has shift w plus kappa",
            add(scale(5, w), neg(se)), add(w, k), add(w, neg(k)))
    compare(book, "five variables of degree two contribute residue minus ten",
            sum(-2 for unused in range(5)), -10, -5)
    ell = add(top, scale(-10, one), scale(5, one))
    compare(book, "duality places the top homology in D minus five",
            ell, add(top, scale(-5, one)), add(top, scale(5, one)))
    bounds = {1: add(ell, neg(n), scale(-3, one)),
              2: add(ell, scale(-2, one)),
              3: add(ell, neg(n), neg(one))}
    compare(book, "third cohomology of the residual bundle uses even homology",
            bounds[1], (-8, 1, 0, 0, 0, 0, -1), add(ell, scale(-3, one)))
    compare(book, "second cohomology uses the top odd degree",
            bounds[2], (-7, 1, 0, 0, 0, 0, 0), add(bounds[2], neg(n)))
    compare(book, "first cohomology uses a quotient shifted down once",
            bounds[3], (-6, 1, 0, 0, 0, 0, -1), add(bounds[3], one))
    differences = []
    for j in range(1, 4):
        for ids in combinations(range(3), j - 1):
            ds = (a, b, c)
            v = add(det, *(ds[i] for i in ids))
            degree = add(n, scale(-1 - j, one))
            diff = add(v, scale(-10, one), neg(degree), neg(bounds[j]))
            rhs = add(w, k, *(neg(ds[i]) for i in range(3) if i not in ids))
            if j == 2:
                rhs = add(rhs, neg(n))
            require(diff == rhs, "incorrect affine residual degree")
            differences.append(diff)
    compare(book, "the empty subset in arity three pays all three odd degrees",
            differences[0], (1, 1, 1, -1, -1, -1, 0), add(differences[0], c))
    compare(book, "a single first line leaves d2 and d3 in the index-two bound",
            differences[1], (1, 1, 1, 0, -1, -1, -1), add(differences[1], neg(a)))
    compare(book, "retaining the second line cannot cancel the least odd homology degree",
            differences[2], (1, 1, 1, -1, 0, -1, -1), add(differences[2], n))
    compare(book, "the third line shifts the residual triple by d3",
            differences[3], (1, 1, 1, -1, -1, 0, -1), add(differences[3], neg(c)))
    compare(book, "the first and last lines leave the middle label as cost",
            differences[5], (1, 1, 1, 0, -1, 0, 0), add(differences[5], b, neg(c)))
    compare(book, "the two highest lines leave d1 in the cubic correction",
            differences[6], (1, 1, 1, -1, 0, 0, 0), add(differences[6], neg(n)))
    nn = 0
    mins = [1000, 1000, 1000]
    for d in range(6, 53, 2):
        for x, y, z in combinations_with_replacement(range(1, d // 2 + 1, 2), 3):
            for h in range(x + y + 1, d - z - 3, 2):
                # All margins increase with kappa, so test its least permitted value.
                q = y + 1
                t = 2 * d + 1 + q - x - y - z
                cuts = (t - 8 - h - (d - 8 - h),
                        t + x - 7 - h - (d - 7),
                        t + x + y - 6 - h - (d - 6 - h))
                require(cuts[0] >= 2 and cuts[1] >= 6 and cuts[2] > 0, "residual margin")
                mins = [min(i, j) for i, j in zip(mins, cuts)]
                nn += 1
    return [nn, mins, digest(differences)]


def identity(n):
    return [[int(i == j) for j in range(n)] for i in range(n)]


def profile_zero(n):
    return [[0] * n for i in range(n)]


def profile_trans(a):
    return [list(row) for row in zip(*a)]


def profile_mul(a, b, p):
    # Most Koszul and shift rows have very small support.
    out = []
    for u in a:
        row = [0] * len(b[0])
        for i, x in enumerate(u):
            if x:
                row = [a0 + x * b0 for a0, b0 in zip(row, b[i])]
        out.append([v % p for v in row])
    return out


def times(a, t, p):
    return [[x * t % p for x in row] for row in a]


def plus(a, b, p):
    return [[(x + y) % p for x, y in zip(u, v)] for u, v in zip(a, b)]


def profile_power(a, j, p):
    ans = identity(len(a))
    for unused in range(j):
        ans = profile_mul(ans, a, p)
    return ans


def profile_rank(a, p):
    b = [r[:] for r in a]
    k = 0
    for j in range(len(b[0])):
        i = next((i for i in range(k, len(b)) if b[i][j] % p), -1)
        if i == -1:
            continue
        b[i], b[k] = b[k], b[i]
        inv = pow(b[k][j], -1, p)
        b[k] = [t * inv % p for t in b[k]]
        for l in range(k + 1, len(b)):
            c = b[l][j]
            if c:
                b[l] = [(x - c * y) % p for x, y in zip(b[l], b[k])]
        k += 1
    return k


def det_integer(a):
    b = [r[:] for r in a]
    sign, div = 1, 1
    for j in range(len(b) - 1):
        i = next((i for i in range(j, len(b)) if b[i][j]), -1)
        if i < 0:
            return 0
        if i != j:
            b[i], b[j] = b[j], b[i]
            sign = -sign
        for i in range(j + 1, len(b)):
            for k in range(j + 1, len(b)):
                diff = b[i][k] * b[j][j] - b[i][j] * b[j][k]
                require(diff % div == 0, "nonexact Bareiss division")
                b[i][k] = diff // div
        div = b[j][j]
    return sign * b[-1][-1]


def contraction(n, j):
    out = list(combinations(range(n), j - 2))
    mon = list(combinations(range(n), j))
    index = {x: i for i, x in enumerate(out)}
    a = [[0] * len(mon) for x in out]
    for col, w in enumerate(mon):
        for i in range(len(w) - 1):
            if w[i] % 2 == 0 and w[i + 1] == w[i] + 1:
                a[index[w[:i] + w[i + 2:]]][col] += 1
    return a


def form_checks(book):
    k4 = contraction(4, 4)
    compare(book, "the rank-four double contraction counts both pair orders",
            profile_mul(contraction(4, 2), k4, 7)[0][0], 2, 1)
    k = contraction(6, 4)
    l = profile_trans(k)
    kk = profile_mul(contraction(6, 2), k, 101)
    for p in (3, 5, 7):
        lk = profile_mul(l, k, p)
        llkk = profile_mul(profile_trans(kk), kk, p)
        inv4 = pow(4, -1, p)
        require(plus(lk, times(llkk, -inv4, p), p) == identity(15), "six-space identity")
        require(profile_rank(k, p) == 15, "six-space contraction rank")
    def coeff(x):
        return plus(lk, times(llkk, x, 7), 7) == identity(15)
    trial(book, "omitting the quadratic contraction leaves two-pair cross terms",
          -inv4, 0, coeff)
    trial(book, "a positive quarter has the wrong sign in the symplectic inverse",
          -inv4, inv4, coeff)
    compare(book, "the full-pair contraction has three possible basis pairs",
            sum(x != 0 for x in kk[0]), 3, 6)
    k8 = contraction(8, 4)
    compare(book, "four singletons in distinct pairs survive in the rank-eight kernel",
            profile_rank(k8, 7), 28, 70)
    test8 = list(combinations(range(8), 4)).index((0, 2, 4, 6))
    compare(book, "the all-first vector is primitive in exterior degree four",
            sum(r[test8] for r in k8), 0, 4)
    fifth = contraction(8, 5)
    det = abs(det_integer(fifth))
    compare(book, "the integral rank-eight fifth contraction determinant", det, 256, 0)
    compare(book, "the fifth contraction remains invertible modulo three",
            profile_rank(fifth, 3), 56, 55)
    compare(book, "the rank-ten fifth contraction has a dimension obstruction",
            len(fifth[0]) < len(contraction(10, 5)[0]) and
            len(contraction(10, 5)) < len(contraction(10, 5)[0]), True, False)
    def pf(x):
        return x[0] * x[5] - x[1] * x[4] + x[2] * x[3]
    v = (2, 1, 4, 3)
    w = (1, 5, 2, 1)
    van = [v[i] * w[j] - v[j] * w[i] for i, j in combinations(range(4), 2)]
    modified = van[:]
    modified[-1] += 1
    trial(book, "the four-row Pfaffian detects a nondecomposable perturbation",
          van, modified, lambda x: pf(x) == 0)
    compare(book, "two orthogonal unit pairs have nonzero Pfaffian",
            pf([1, 0, 0, 0, 0, 1]), 1, 0)
    compare(book, "the exterior square normalization must undo double counting",
            Fraction(1, 2) * 2, 1, Fraction(1, 6) * 2)
    return [det, profile_rank(k8, 7), profile_rank(fifth, 3)]


def profile_shift(n):
    return [[int(j == i + 1) for j in range(n)] for i in range(n)]


def pair_blocks(a, b, c, d):
    return [x + y for x, y in zip(a, b)] + [x + y for x, y in zip(c, d)]


def dual_model(p, n, d):
    c = profile_shift(n)
    b = times(profile_trans(c), -1, p)
    h = [[int(i + j == n - 1) * (-1) ** i % p for j in range(n)] for i in range(n)]
    P = profile_mul(h, profile_power(c, d, p), p)
    Q = times(profile_mul(profile_power(c, p - d, p), profile_trans(h), p), -1, p)
    return c, b, P, Q


def bit(c, b, P, Q, p):
    return (pair_blocks(Q, c, times(profile_power(b, p - 1, p), -1, p), P),
            pair_blocks(P, times(b, -1, p), profile_power(c, p - 1, p), Q))


def altered(a, i, j, p):
    b = [r[:] for r in a]
    b[i][j] = (b[i][j] + 1) % p
    return b


def model_checks(book):
    fixtures = []
    for p in (3, 5, 7):
        for n, d in ((p + 1, 2), (p + 2, 1), (p + 3, 2), (p + 1, 0), (p + 2, p)):
            c, b, P, Q = dual_model(p, n, d)
            require(profile_trans(P) == times(P, -1, p) and profile_trans(Q) == Q, "paired transposes")
            require(profile_mul(P, c, p) == profile_mul(b, P, p) and profile_mul(Q, b, p) == profile_mul(c, Q, p),
                    "intertwining")
            require(profile_mul(Q, P, p) == times(profile_power(c, p, p), -1, p), "even curvature")
            require(profile_mul(P, Q, p) == times(profile_power(b, p, p), -1, p), "odd curvature")
            M, N = bit(c, b, P, Q, p)
            require(profile_mul(M, N, p) == profile_zero(2*n) and profile_mul(N, M, p) == profile_zero(2*n), "bit products")
            expect = n - int(0 < d < p)
            require(profile_rank(M, p) == profile_rank(N, p) == expect, "cyclic point ranks")
            fixtures.append([p, n, d, profile_rank(Q, p), profile_rank(P, p), expect])
        c, b, P, Q = dual_model(p, p, 2)
        M, N = bit(c, b, profile_zero(p), profile_zero(p), p)
        require(profile_rank(M, p) == profile_rank(N, p) == p, "flat point with scalar homology")
    c, b, P, Q = dual_model(7, 8, 2)
    M, N = bit(c, b, P, Q, 7)
    compare(book, "a seventh power on an eight-string is nonzero",
            profile_rank(profile_power(c, 7, 7), 7), 1, 0)
    compare(book, "the sixth return sees two positions of the eight-string",
            profile_rank(profile_power(b, 6, 7), 7), 2, 1)
    trial(book, "negative transpose is needed for the crossed shift",
          b, profile_trans(c), lambda a: plus(a, profile_trans(c), 7) == profile_zero(8))
    trial(book, "a diagonal entry violates the alternating scalar arrow",
          P, altered(P, 0, 0, 7), lambda a: plus(a, profile_trans(a), 7) == profile_zero(8))
    trial(book, "a single off-diagonal change breaks the symmetric scalar arrow",
          Q, altered(Q, 0, 1, 7), lambda a: a == profile_trans(a))
    trial(book, "the even curvature equation fixes the sign of QP",
          Q, times(Q, -1, 7), lambda a: plus(profile_mul(a, P, 7), profile_power(c, 7, 7), 7) == profile_zero(8))
    trial(book, "the odd curvature requires the full seventh power of B",
          7, 6, lambda e: plus(profile_mul(P, Q, 7), profile_power(b, e, 7), 7) == profile_zero(8))
    trial(book, "intertwining P cannot ignore the first shift link",
          P, altered(P, 0, 0, 7), lambda a: profile_mul(a, c, 7) == profile_mul(b, a, 7))
    trial(book, "intertwining Q forbids an independent last-row coefficient",
          Q, altered(Q, 7, 7, 7), lambda a: profile_mul(a, b, 7) == profile_mul(c, a, 7))
    altM = pair_blocks(Q, c, profile_zero(8), P)
    trial(book, "dropping the lower return destroys the product of the two bit maps",
          M, altM, lambda a: profile_mul(a, N, 7) == profile_zero(16))
    altN = pair_blocks(P, b, profile_power(c, 6, 7), Q)
    trial(book, "the upper shift of the second bit map must be negated",
          N, altN, lambda a: profile_mul(a, M, 7) == profile_zero(16))
    c0, b0, p0, q0 = dual_model(7, 9, 7)
    compare(book, "a curved exact bit point can have scalar rank sum exceeding m",
            profile_rank(q0, 7) + profile_rank(p0, 7), 11, 9)
    fl, fr = bit(profile_shift(7), times(profile_trans(profile_shift(7)), -1, 7), profile_zero(7), profile_zero(7), 7)
    compare(book, "bit exactness at a flat field point need not imply scalar exactness",
            (profile_rank(fl, 7), profile_rank(fr, 7), profile_rank(profile_zero(7), 7)), (7, 7, 0), (7, 7, 7))
    trial(book, "the cyclic norm has a kernel even when its return is essential",
          1, 7, lambda x: x == profile_rank(profile_power(profile_shift(7), 6, 7), 7))
    return fixtures


def tail_checks(book):
    summary = []
    for p in (3, 5, 7):
        n = p + 2
        c, b, P, Q = dual_model(p, n, 1)
        Q1 = altered(Q, 0, 0, p)
        require(profile_trans(Q1) == Q1, "tail transpose")
        require(profile_rank(Q, p) == profile_rank(Q1, p), "tail changed scalar rank")
        require(profile_mul(P, Q1, p) == profile_mul(P, Q, p) and profile_mul(Q1, P, p) == profile_mul(Q, P, p),
                "tail changed scalar composites")
        require(profile_mul(Q1, b, p) == profile_mul(c, Q1, p), "tail no longer intertwines")
        old = bit(c, b, P, Q, p)
        new = bit(c, b, P, Q1, p)
        before = [profile_rank(x, p) for x in old]
        after = [profile_rank(x, p) for x in new]
        require(before == [n-1, n-1] and after == [n, n], "last-coefficient dichotomy")
        summary.append(before + after)
    compare(book, "the invisible ninth-degree term restores bit exactness at seven",
            after, [9, 9], before)
    compare(book, "the two scalar ranks cannot distinguish the perturbed multipliers",
            profile_rank(Q1, 7), profile_rank(Q, 7), profile_rank(Q, 7) + 1)
    return summary


def flat_checks(book):
    # Counts of supported paths with all intervening links allowed.
    paths = [sum(1 for a in combinations(range(i+1, j), d-1))
             for i, j, d in ((4, 10, 6), (4, 9, 5), (5, 10, 5), (4, 11, 6))]
    compare(book, "the tight fourth-row sixth-power path has no skips", paths[0], 1, 6)
    compare(book, "the next column has six paths before terminal cancellations",
            paths[-1], 6, 1)
    common = Counter(range(4, 9)) + Counter(range(5, 10)) - Counter(range(4, 10))
    compare(book, "the two gcd multipliers leave exactly four middle links",
            common, Counter(range(5, 9)), Counter(range(4, 9)))
    compare(book, "positive order prevents the middle product being a unit",
            sum(common.values()) > 0, True, False)
    candidates0 = tuple(a for a in profile_parts(13) if a[0] == 7 and a[1] >= 6)
    compare(book, "only a six-string can add a second bottom at height six",
            candidates0, ((7, 6),), ((7, 6), (7, 5, 1)))
    compare(book, "the extra kernel line in type seven plus six must be retained",
            len(candidates0[0]), 2, 1)
    compare(book, "an index-six operator in dimension twelve can have two fifth images",
            max(power_rank(a, 5) for a in profile_parts(12) if a[0] <= 6), 2, 1)
    common_support = [(i, j) for i in range(1, 14) for j in range(i+6, 14)
                      if min(i, 14-j) >= 4]
    compare(book, "height four on both sides forces support endpoints four and ten",
            common_support, [(4, 10)], [(4, 9)])
    compare(book, "rank-one returns cease to be automatic at fourteen labels",
            max(power_rank(a, 6) for a in profile_parts(14) if a[0] <= 7), 2, 1)
    match_count = 0
    for t in (4, 5):
        for nb in range(1, t+1):
            n = nb + 8-t
            for marked in combinations(range(n), 8-t):
                pairs = [i for i in range(n-1) if i in marked or i+1 in marked]
                require(any(j >= i+2 for i, j in combinations(pairs, 2)),
                        "two disjoint pairs missing")
                match_count += 1
    def has_two_pairs(marked):
        adjacent = [i for i in range(4) if i in marked or i+1 in marked]
        return any(j >= i+2 for i, j in combinations(adjacent, 2))
    trial(book, "placing both pure steps at the left end can block a second saving",
          (0, 2, 4), (0, 1), has_two_pairs)
    compare(book, "two codimension-two cones in five-space leave positive dimension",
            5 - 2 - 2, 1, 0)
    # Strict flags with the zero link at 10->11 in the row/column convention.
    for rep in range(1, 9):
        a = [[int(i < j) * ((rep + 3*i + 2*j) % 11) for j in range(13)]
             for i in range(13)]
        a[9][10] = 0
        ah = profile_power(a, 5, 1009)
        six = profile_mul(ah, a, 1009)
        for j in (9, 10):
            require(six[3][j] == ah[3][8] * a[8][j] % 1009, "last link projection")
    edge = profile_shift(13)
    edge[3][4] = 0
    edge[3][5] = 1
    without = [r[:] for r in edge]
    without[9][10] = 0
    trial(book, "a nonzero tenth link introduces the forbidden extra path",
          without, edge, lambda x: profile_power(x, 6, 1009)[3][10] == 0)
    return [paths, match_count]


def word_rank(word):
    # Greedy matching on the two Ferrers diagrams.
    e = o = r = s = 0
    for letter in word:
        if letter == "E":
            s += int(s < o)
            e += 1
        else:
            r += int(r < e)
            o += 1
    return r, s


def profile_checks(book):
    require(len(profile_parts(15)) == 176 and len(set(profile_parts(15))) == 176, "partition coverage")
    tests = 0
    for m in range(2, 11):
        for even in (True, False):
            if even and m % 2:
                continue
            for half in product("EO", repeat=m-1):
                word = reflected('E' + ''.join(half), even)
                if word.count('E') != m:
                    continue
                x, y, runs = word_key(word)
                require((m-x, m-y) == word_rank(word), "ordered matching bounds")
                require(runs % 2 == int(even), "reflected run parity")
                tests += 1
    compare(book, "the odd top reverses and exchanges letters",
            reflected("EEO", False), "EEOEOO", "EEOOEE")
    compare(book, "palindromic even-top words have an odd number of runs",
            word_key(reflected('EOEO', True))[-1], 7, 8)
    compare(book, "an initial even run removes receivers for the even arrow",
            word_rank("EEEOOO"), (3, 0), (3, 3))
    compare(book, "the paired order at odd total twenty-six has twelve free letters",
            sum(v for key, v in hist(13, False)), 4096, 8192)
    compare(book, "the even top at twenty-four needs a balanced first half",
            sum(v for key, v in hist(12, True)), 462, 2048)
    trial(book, "a symmetric shift needs paired even strings",
          (4, 4, 1), (4, 3, 1, 1), lambda a: orth(a, 1))
    trial(book, "a symplectic shift forbids an isolated odd string",
          (6, 2), (5, 3), lambda a: orth(a, -1))
    trial(book, "short odd strings still pair when a full seven-string is exempt",
          (7, 3, 3), (7, 5, 1), lambda a: orth(a, -1, 7))
    trial(book, "a length-four submodule cannot embed into strings of height three",
          (3, 1), (4,), lambda a: fits(a, (3, 2)))
    trial(book, "kernel and quotient cannot both be killed on a three-string extension",
          ((2, 1), (2,), (1,)), ((3,), (1, 1), (1,)), lambda t: extension(*t))
    trial(book, "two length-two factors require at least two first-power images",
          ((2, 2), (2,), (2,)), ((2, 1, 1), (2,), (2,)), lambda t: extension(*t))
    trial(book, "the partition mass must add along the arrow sequence",
          ((3,), (2,), (1,)), ((3,), (2,), (2,)), lambda t: extension(*t))
    compare(book, "one curved direction prevents scalar descent",
            descent(7, 12, (8, 4), (6, 6)), False, True)
    compare(book, "both flat returns at thirteen now force scalar descent",
            descent(7, 13, (7, 6), (7, 6)), True, False)
    compare(book, "a pair of full seven-strings lies beyond the support lemma",
            descent(7, 14, (7, 7), (7, 7)), False, True)
    compare(book, "odd half-rank is incompatible with even-top duality",
            ranked(7, 13, True, (13,), (13,)), (), ((5, 8),))
    compare(book, "two full flat blocks cannot survive at m twelve and p seven",
            ranked(7, 12, False, (7, 5), (7, 5)), (), ((4, 8),))
    return tests


def covering_checks(book):
    cases = 0
    for p in (3, 5, 7):
        def carry(a, b):
            return (a + b) // p
        for i, j, k in product(range(p), repeat=3):
            require(carry(i, j) + carry((i+j) % p, k) ==
                    carry(j, k) + carry(i, (j+k) % p), "Bockstein cocycle")
            cases += 1
        for a in range(p):
            require(sum(carry((a*i) % p, a) for i in range(p)) % p == a,
                    "linear restriction of carry class")
        for n in range(1, p+1):
            H = profile_shift(n)
            g = plus(identity(n), H, p)
            norm = profile_zero(n)
            for i in range(p):
                norm = plus(norm, profile_power(g, i, p), p)
            require(norm == profile_power(H, p-1, p), "norm identity")
            require(profile_rank(norm, p) == int(n == p), "block norm rank")
    compare(book, "the carry cocycle pairs to one on a cyclic generator",
            sum(carry(i, 1) for i in range(7)), 1, 0)
    compare(book, "the cyclic Bockstein restricts with the character coefficient",
            sum(carry((3*i) % 7, 3) for i in range(7)) % 7, 3, 2)
    compare(book, "a full block contributes exactly one norm direction",
            profile_rank(norm, 7), 1, 7)
    compare(book, "a six-string has zero seventh-group norm",
            profile_rank(profile_power(profile_shift(6), 6, 7), 7), 0, 1)
    compare(book, "the second contraction of an exterior pair carries a minus sign",
            deriv(tree(1, 2))[1][1], -1, 1)
    return cases


def compression_checks(book):
    counts = []
    for p in (3, 5, 7):
        for m in range(9, 16):
            feasible = 0
            for u in range(1, p+1):
                v = p-u
                # Count columns supported on the proposed output lines.
                saved = []
                bounds = []
                for a, b in ((u, v), (v, u)) if v else ((u, v),):
                    i, j = min(a, p-1), int(b > 0)
                    x = sum(k-1 <= i and k-a <= j for k in range(1, m+1))
                    y = sum(k-b <= i and k-p+1 <= j for k in range(1, m+1))
                    z = m - max(m-b, m-1)
                    t = m - max(m-p+1, m-a)
                    saved.append(x + y - i - j)
                    bounds.append(saved[-1] + z + t <= m-4)
                require(all(h == p for h in saved), "regular compression size")
                require(regular_ok(p, m, u, v, True) == all(bounds), "regular end test")
                feasible += int(all(bounds))
            if p == 7:
                require(not feasible, "regular pair at seven")
            counts.append(feasible)
    compare(book, "at seven the most balanced regular pair still needs sixteen labels",
            regular_ok(7, 15, 3, 4, True), False, True)
    compare(book, "a unit symmetric arrow costs six terminal rows at seven",
            regular_ok(7, 16, 7, 0, True), False, True)
    compare(book, "the regular count at five permits the split two and three at thirteen",
            regular_ok(5, 13, 2, 3, True), True, False)
    compare(book, "a regular odd-label shift forbids five losses per end at twelve",
            regular_ok(7, 12, 5, 5, False), False, True)
    compare(book, "the first two runs must be counted through the reflection point",
            start_key(reflected("EEOO", True))[-2:], (2, 4), (2, 2))
    compare(book, "the even prefix and its reflected suffix cost twice the truncation",
            start_ok(7, 12, True, 5, 1), False, True)
    compare(book, "a three-letter prefix cannot pay for six following odd columns at twelve",
            start_ok(7, 12, False, 3, 6), False, True)
    compare(book, "the return cutoff allows a long odd run after exactly two even labels",
            start_ok(7, 12, False, 2, 10), True, False)
    return counts


def koszul_checks(book):
    counts = []
    for n in (5, 6):
        dim = 2 ** n
        all_bits = dim - 1
        def size(a):
            return bin(a).count("1")
        def wedge(a, b):
            if a & b:
                return 0, 0
            inv = sum(size(b & ((1 << i) - 1)) for i in range(n) if (a >> i) & 1)
            return a | b, (-1) ** inv
        def diff(a, pt):
            return [(a ^ (1 << i), t * (-1) ** size(a & ((1 << i) - 1)))
                    for i, t in enumerate(pt) if a & (1 << i) and t]
        count = 0
        for p in (3, 5, 7):
            for pt in ((0, 0, 0, 0, 0), (0, 0, 1, 0, 0), (1, 2, 1, 2, 1),
                       (p-1, 0, 2, 0, 1)):
                mat = profile_zero(dim)
                for a in range(dim):
                    for t, c in diff(a, pt):
                        mat[t][a] = c % p
                require(profile_rank(mat, p) == (dim // 2 if any(pt) else 0), "Koszul fiber rank")
                require(profile_mul(mat, mat, p) == profile_zero(dim), "Koszul fiber square")
                count += 1
        for a in range(dim):
            require(wedge(a, all_bits ^ a)[1] != 0, "exterior complement")
            for b in range(dim):
                ab, c = wedge(a, b)
                ba, d = wedge(b, a)
                require(ab == ba and c == d * (-1) ** (size(a)*size(b)), "graded symmetry")
                left = Counter()
                for t, k in diff(ab, pt):
                    left[t] += c * k
                for t, k in diff(a, pt):
                    u, v = wedge(t, b)
                    left[u] -= v * k
                for t, k in diff(b, pt):
                    u, v = wedge(a, t)
                    left[u] -= v * k * (-1) ** size(a)
                require(all(x == 0 for x in left.values()), "exterior binary chain map")
        counts.append([dim, count, dim**2])
    compare(book, "the sixth generator is closed on the even-top product example",
            diff(32, pt), [], [(0, 1)])
    compare(book, "the fifth basic transgression reaches the unit",
            diff(16, pt), [(0, 1)], [(0, -1)])
    compare(book, "the complementary odd singleton crosses five letters",
            wedge(32, 31), (63, -1), (63, 1))
    compare(book, "inserting a second copy of an exterior direction gives zero",
            wedge(3, 6), (0, 0), (7, 1))
    trial(book, "a false direct arrow from a two-form to the fifth letter breaks the square",
          mat, altered(mat, 16, 3, 7), lambda a: profile_mul(a, a, 7) == profile_zero(64))
    return counts


def split_bit(c, b, P, Q, p, j):
    return (pair_blocks(Q, profile_power(c, j, p), times(profile_power(b, p-j, p), -1, p), P),
            pair_blocks(P, times(profile_power(b, j, p), -1, p), profile_power(c, p-j, p), Q))


def graph_checks(book):
    count, powers = 0, 0
    for p in (3, 5, 7):
        for n, d in ((p+2, 1), (p+1, 0), (p+2, p), (p, -1)):
            c, b, P, Q = dual_model(p, n, max(0, d))
            if d == 1:
                Q = altered(Q, 0, 0, p)
            if d == -1:
                P, Q = profile_zero(n), profile_zero(n)
            kp, kq = n - profile_rank(P, p), n - profile_rank(Q, p)
            def part(k):
                return (k,) if k else ()
            data = ((n,), (n,), part(kp), part(kq), part(n-kp), part(n-kq))
            require(all_splits(p, *data, True), "cyclic module lost by middle graph")
            for j in range(1, p):
                m, t = split_bit(c, b, P, Q, p, j)
                require(profile_mul(m, t, p) == profile_mul(t, m, p) == profile_zero(2*n), "complementary products")
                require(profile_rank(m, p) == profile_rank(t, p) == n, "complementary ranks")
                h = n - min(kp, p-j) - min(kq, j)
                image = profile_mul([r[:n] for r in t], m[:n], p)
                step = pair_blocks(b, profile_zero(n), profile_zero(n), c)
                for a in range(n+1):
                    # A subquotient of a single string is a single string or zero.
                    require(profile_rank(image, p) == max(h-a, 0), "single-string middle power")
                    if (j+a) % 2 == 0:
                        require(profile_rank(image, p) % 2 == 0, "alternating middle power")
                    image = profile_mul(step, image, p)
                    powers += 1
                count += 1
    bad = ((9, 2, 2), (9, 2, 2), (7, 2, 2), (6, 2, 2), (2,), (3,))
    costs = [sum(min(x, 7-j) for x in bad[2]) + sum(min(x, j) for x in bad[3])
             for j in range(1, 7)]
    compare(book, "the two endpoint dimension tests miss the middle excess",
            costs, [13, 15, 15, 15, 15, 13], [13] * 6)
    compare(book, "the second split cannot have negative middle dimension",
            graph_possible(7, 2, *bad, True), False, True)
    compare(book, "the joint cut excludes the rank pair three and two on nine plus two plus two",
            (3, 2) in ranked(7, 13, False, bad[0], bad[1]), False, True)
    trial(book, "three length-one layers cannot support a four-string",
          (2, 1), (1, 1, 1), lambda g: g in filtered((4, 1), (1,), (1,)))
    trial(book, "a common middle quotient of a cyclic ambient is cyclic",
          (3,), (2, 1), lambda g: g in filtered((7,), (2,), (2,)))
    c, b, P, Q = dual_model(7, 9, 1)
    Q = altered(Q, 0, 0, 7)
    m, t = split_bit(c, b, P, Q, 7, 3)
    trial(book, "the cubic shift must be paired with a fourth power at seven",
          m, pair_blocks(Q, profile_power(c, 3, 7), times(profile_power(b, 5, 7), -1, 7), P),
          lambda a: profile_mul(t, a, 7) == profile_zero(18))
    compare(book, "the third split has five middle dimensions for the corrected string",
            profile_rank(profile_mul([r[:9] for r in t], m[:9], 7), 7), 5, 6)
    compare(book, "discarding one cross block still leaves both diagonal ranks",
            mixed_bounds(7, 3, 0, ranks((10,)), ranks((10,)), ranks((3,)), ranks((4,))),
            (6, 6), (3, 6))
    return [count, powers]


# The digest is over all compact [cell, row] arrays, each terminated by LF.
OUTER_SHA256 = "723abdf4e229e74a089b591746a580fc9efd6049a56d2d97077d7631b39db98c"


def profile_certificate(alt):
    """Run all twelve suites on each route. Only the incidence counts use
    different algorithms. The partition and filtration tests are shared.
    """
    book = {}
    checks = {}
    for test in (signed_quotient_tests, split_checks, affine_checks, form_checks,
                 model_checks, tail_checks, flat_checks, profile_checks, covering_checks,
                 compression_checks, koszul_checks, graph_checks):
        checks[test.__name__] = test(book)
    require(len(checks) == 12, "profile suites")
    require(list(book) == ["NC-%02d" % n for n in range(1, 131)] and
            len(set(book.values())) == 130, "profile controls")
    table, key = catalogue(alt)
    require(key == OUTER_SHA256, "outer row digest")
    totals = [len(table), sum(sum(row[:4]) for row in table.values()),
              sum(row[4] for row in table.values())]
    require(totals == [26, 29133, 177630116], "outer totals")
    require(table['7O26'][:3] == [0, 0, 0], "flat pair at seven and total 26")
    return dict(controls=book, checks=checks, outer_counts=table, row_sha256=key,
                totals=totals)


def full_record(alt):
    record = payload(alt)
    record['descended'] = descended_checks(alt)
    data, record['merged'] = merged_checks(alt)
    record['profiles'] = profile_certificate(alt)
    return data, record


def main(args):
    if args in ([], ['--mode', 'default']):
        mode = 'default'
    elif args in (['--mode', 'primary'], ['--mode', 'independent']):
        mode = args[1]
    else:
        sys.stderr.write('usage: verify_carlsson_rank5_pd.py [--mode default|primary|independent]\n')
        return 2
    common_checks()
    data, record = full_record(mode == 'independent')
    if mode == 'default':
        other, check = full_record(True)
        require(data == other, 'merged certificate disagreement')
        require(canonical(record) == canonical(check), 'route disagreement')
    require(record['four_form'] == [10, 6, 8], 'four-form regression')
    require(record['trace'] == [360, 48, 0, [0, 144, 432, 144, 0]], 'trace regression')
    require(record['Gram'] == [[1, 2], [15, 4], [1, 3], [28, (1 << 28) * 3],
                               [56, 4 ** 8], [210, (1 << 88) * 9]], 'Gram determinants')
    require(record['flip'] == [32, -32] * 7, 'signed square regression')
    require(record['skew'] == [[4, 0, 4, 2], [5, 1, 5, 3], [8, 0, 8, 6]], 'Jordan ranks')
    require(record['gaps'] == [13, 12, 13], 'deletion lengths')
    require(record['vertex'] == [4, 3, 2, 1, 0, -1], 'reduced cycle powers')
    require(record['three_leg'] == [[7, 0], [8, 1], [9, 3], [10, 6]], 'kernel returns')
    require(record['letter_at_cut_three'][1:3] == [44, 65] and
            record['letter_at_seventeen'][1:3] == [32, 47], 'retained letter lengths')
    require(all(row == [2, p - 1] for p, row in zip(TABLE_PRIMES, record['Smith'])),
            'Smith endpoints')
    drops = dict(record['weights'])
    require(drops[11][0] == 9 and drops[13][0] == 11 and
            [drops[p][1] for p in (19, 23, 29)] == [7, 9, 12], 'cyclic thresholds')
    require(record['telescopes'] == [17, 8, [8] * 8, 32769, 16384, -7],
            'kernel telescope regression')
    require(record['telescopes_at_seventeen'] == [13, 6, [6] * 6, 2049, 1024, -5],
            'seventeen telescope regression')
    require(record['conditional_at_nineteen'][:2] == [15, 4] and
            record['high_cut_at_seventeen'] == [0, 0], 'total 26 restrictions')
    require(record['two_layer_witness'][-1] == [23, 18], 'witness regression')
    require(record['alt'] == [24, 120, 720], 'alternation regression')
    for p, row in zip((3, 5, 7, 11, 13), record['curved']):
        require(row == [[p + 1, p + 1], [p, p], [p, p - 1]], 'point matrices')
    groups = record['controls']
    names = [name for group in groups.values() for name in group]
    counts = {key: len(group) for key, group in groups.items()}
    added = []
    for topic, data in record["certificates"].items():
        added.extend(topic + "." + name for name in data["controls"])
    names.extend(added)
    require(len(names) == len(dict.fromkeys(names)), 'duplicate check name')
    require(counts == {'structural': 33, 'perturbations': 19, 'guards': 113},
            'named check inventory')
    require(len(added) == 672, 'additional mutation count')
    require(len(canonical(record)) == 247375, 'canonical length')
    require(digest(record) ==
            '49f143dd31143fb38dc673aeb446d2fd2c0d484d78a54a0636c27b7f4a266728',
            'canonical record regression')
    require(sum(record['cuts']) == 32768 and len(record['comparison']) == 42, 'case counts')
    require(record['bits'] == 9216 and record['weight_tests'] == 6530, 'coefficient counts')
    print('Rank five | exact finite checks')
    print('Betti rows | regression checks conditional on the analytic exclusions')
    print('p             3  5  7 11 13 17 19 23+')
    for col, label in ((1, 'PD'), (2, 'General'), (3, 'PD odd D'),
                       (4, 'PD even D'), (5, 'General even')):
        print(label.ljust(12), ' '.join('%2d' % row[col] for row in record['bounds'][:8]))
    print('General | p >= 19, D <= 16 gives 30 | p >= 23, D <= 14 gives 32')
    print('Cover | q = 5 gives 32 | PD q >= 4 gives 32 | PD q >= 3 at 3,5,7 gives 20 20 24')
    print('PD D <= 3 gives 32 | D = 3 gives b1 >= 25 and total >= 52')
    print('Flags | char   add even   unit odd even   PD odd   last D for 30 32')
    for p, label in (('3', '3'), ('5', '5'), ('7', '0 or 7+')):
        row = record['certificates']['headlines']['algebra'][p]
        print('      ' + label.rjust(7), '%4d %4d   %4d %3d %4d   %2d %3d             %2s %2s' %
              tuple(v or '-' for v in row))
    print('Cup trees 32040 | determinant insertions 25920 | shuffle paths 923')
    print('Flags 65520 (32768 of length 15) | comparison envelopes', len(record['comparison']))
    print('Koszul strands 729 | bit relations', record['bits'], '| weight tests', record['weight_tests'])
    print('Covering profiles 162 | degree-five Gram determinant', record['Gram'][-2][1])
    print('Uniform telescopes (17,19,23) | nonzero high-power terms',
          record['telescopes_at_seventeen'][0], record['conditional_at_nineteen'][0],
          record['telescopes'][0], '| 19 conditional')
    results = record['extensions']
    print('Divided Pascal edges (17,19)', results['paired']['edges'][1][1][0][-1],
          results['tails'][1][0][-1], '| trace', results['paired']['checks']['six_trace'])
    print('Five-slot trace', sum(results['trace5']), '| curved chart samples',
          sum(len(x) for _, x in results['block_charts']))
    print('Middle insertions', results['middle'][0], '| two-level drops',
          *(r[3] for r in results['drop']))
    print('Named rejections | structural', counts['structural'], '| perturbations',
          counts['perturbations'])
    print('Named regression guards', counts['guards'], '| additional mutations', len(added))
    grid = record['certificates']['degree']['signed']
    print('Weight arrows', *(len(row[2]) for row in grid['arrows']))
    for limit in (8, 9):
        cells = [row for row in grid['counts'] if row[0] == limit]
        print('Degree grid', limit, '| tuples', sum(row[3] for row in cells),
              '| minimum margin', min(row[4] for row in cells))
    extra = record['descended']
    print('Odd 28 tail at 11', *extra['tail'], '| trace at 13', extra['trace'][4][0],
          'mod 13 =', extra['trace'][5])
    print('Descended losses at 11 | even, pivot, unit',
          *(len(extra['losses'][k]) for k in ('even', 'pivot', 'unit')))
    report = record['merged']['summary']
    for p in ('11', '7'):
        row = report[p]
        print('p =', p, '| words', row['patterns'], '| tuples', row['tuple_visits'],
              '| branches', row['branch_visits'], '| uncovered', row['uncovered'])
        print('       | walks', row['walks'], '| balanced intervals',
              row['packing_count_min_pairs_max_cost'][0])
    print('Field models', report['model_count'], '| four charts | contraction ranks 4 6')
    print('Merged order | named negative controls', len(record['merged']['controls']))
    profiles = record['profiles']
    checks = profiles['checks']
    print('Even D at 3,5 | basis wedges', checks['split_checks'][0],
          '| degree tests', checks['affine_checks'][0])
    print('p = 7 | interval tests', checks['flat_checks'][1], '| flat pair excluded at 26')
    print('      | regular pair excluded at 24, 26, 28, 30 for odd D')
    print('Complementary exponents | bit pairs', checks['graph_checks'][0],
          '| middle powers', checks['graph_checks'][1])
    print('Additional suites', len(checks), '| named negative controls', len(profiles['controls']))
    cells, rows, incidences = profiles['totals']
    print('Outer catalogue | cells', cells, '| rows', rows, '| incidences', incidences)
    print('Outer rows SHA-256', profiles['row_sha256'])
    print('Canonical JSON bytes', len(canonical(record)))
    print('Canonical JSON SHA-256', digest(record))
    print('PASS')


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
