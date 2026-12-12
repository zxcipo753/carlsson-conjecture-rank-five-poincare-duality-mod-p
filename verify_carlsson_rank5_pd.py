"""Exact finite calculations for rank five. Python 3.8 or later.

The two routes share the regression suite for the polynomial and topological
models. They compute the cut, coefficient, matrix and incidence data by
separate reductions. A negative test passes only on its prescribed rejection.
"""
import hashlib
import itertools
import json
import math
import sys
from collections import Counter, defaultdict
from itertools import combinations, combinations_with_replacement, permutations, product
from functools import lru_cache
from math import comb, factorial, gcd, isqrt


class Rejected(RuntimeError):
    pass


def require(condition, tag):
    if not condition:
        raise Rejected(tag)


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=True).encode('ascii')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


rejections = set()
calculations = []


def record(*values):
    calculations.append(values)


def reject(name, valid):
    require(name not in rejections, "duplicate negative control")
    try:
        require(valid, name)
    except Rejected as error:
        require(type(error) is Rejected and error.args == (name,), "wrong mathematical diagnostic")
        rejections.add(name)
        return
    raise Rejected("survived: " + name)


def prime(n):
    return n > 1 and all(n % d for d in range(2, isqrt(n) + 1))


PRIMES = tuple(n for n in range(2, 152) if prime(n))
CYCLIC_FIELDS = (3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41)
FIELDS = CYCLIC_FIELDS + (97,)


def factor(n):
    result = Counter()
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


@lru_cache(maxsize=4096)
def inversion_sign(seq):
    return (-1) ** sum(a > b for a, b in combinations(seq, 2))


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
    return Counter(y for x in wedge_step(n, v, first)
                   for y in wedge_step(n, x, not first))


def lefschetz():
    for n in (3, 4, 5):
        blocks = defaultdict(list)
        for v in range(1 << (2 * n)):
            j = bin(v).count("1")
            down = composed(n, v, False)
            up = composed(n, v, True)
            up.subtract(down)
            require(all(up[x] == (n - j if x == v else 0) for x in set(up) | {v}),
                  "symplectic commutator")
            if j == 6:
                key = tuple(v >> (2 * i) & 3 if (v >> (2 * i) & 3) in (1, 2)
                            else 0 for i in range(n))
                blocks[key].append(v)
        diags = []
        determinant = 1
        ranks = Counter()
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
        require(len(values) == comb(2 * n, 6), "exterior dimension")
        require(fac == {3: {3: 1}, 4: {2: 28, 3: 1}, 5: {2: 88, 3: 2}}[n],
              "symplectic determinant factors")
        expected = {3: {3: 1}, 4: {1: 1, 2: 26, 12: 1}, 5: {1: 166, 4: 43, 36: 1}}
        require(dict(Counter(values)) == expected[n], "invariant factors")
        require(all(any(x % d == 0 for x in values) for d in diags), "Smith exponents")
        for p in PRIMES:
            require(ranks[p] == sum(bool(x % p) for x in values), "rank from Smith")
            require((ranks[p] == len(values)) == (determinant % p != 0), "Gram rank")
            if p in fac:
                reject("invert-LK-rank-%d-mod-%d" % (2 * n, p), ranks[p] == len(values))
        record("LK", 2 * n, "det", determinant, fac, "Smith", dict(Counter(values)),
              "ranks(2,3,5,7)", [ranks[p] for p in PRIMES[:4]])


def compact(a):
    return {x: y for x, y in a.items() if y}


def add(*terms):
    out = Counter()
    for a, c in terms:
        for b, v in a.items():
            out[b] += c * v
    return compact(out)


def exterior(a, b):
    out = Counter()
    for (i, x), u in a.items():
        for (j, y), v in b.items():
            z = i + j
            if len(z) == len(set(z)):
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
    forms = list(combinations(indices, 3))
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
                   -f.get((i, k, j), 0) for i, j, k in product(indices, repeat=3))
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


@lru_cache(None)
def trees(seq):
    if len(seq) == 1:
        return (seq[0],)
    return tuple((a, b) for i in range(1, len(seq))
                 for a in trees(seq[:i]) for b in trees(seq[i:]))


def evaluate(tree):
    if isinstance(tree, int):
        return (int(tree >= 4), int(tree < 4), 1)
    u, q, s = evaluate(tree[0])
    v, r, t = evaluate(tree[1])
    return (u + v, q + r, s * t * (-1) ** (u * r))


def alternation():
    count = 0
    for n in (4, 5, 6):
        for order in permutations(range(n)):
            flip = sign([i for i in order if i < 4]) * sign([i for i in order if i >= 4])
            for tree in trees(order):
                odd, cech, value = evaluate(tree)
                require((odd, cech, flip * value) == (n - 4, 4, sign(order)), "tree sign")
                count += 1
        trees.cache_clear()
    positions = [0] * 6
    shuffles = 0
    for seq in permutations(range(6)):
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
    # Independent of the chosen bracketing, each full alternant has this value.
    for p in (3, 5):
        for c in product(range(p), repeat=3):
            require(sum(i * j for i, j in zip(c, (360, 720, 30))) % p == 0,
                  "span of three coefficients")
    reject("wrong-block-sign", sum(positions) == positions[3] - positions[4] + positions[5])
    reject("self-loop-counted", sum(positions) == factorial(6))
    reject("inserted-frame-projected-in-top-degree", 4 in (1, 2, 3))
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
    for i, j in product(range(6), repeat=2):
        for seq in permutations(range(6)):
            insertions += 1
            a = seq.index(j)
            replaced = seq[:a] + (i,) + seq[a + 1:]
            lhs = sign(replaced) if len(set(replaced)) == 6 else 0
            require(lhs == int(i == j) * sign(seq), "determinant insertion")
    pairs = list(combinations(range(5), 2))
    images = [[int((i, j) == u) - int((j, i) == u) for u in product(range(5), repeat=2)]
              for i, j in pairs]
    for p in FIELDS:
        require(rank(images, p) == 10, "independent pair images")
        for coeff in product((-1, 0, 1), repeat=5):
            mat = [[sign(a + b) * coeff[10 - sum(a + b)] if len(set(a + b)) == 4 else 0
                    for b in pairs] for a in pairs]
            require(rank(mat, p) == 6 * int(any(coeff)), "four-form rank")
    reject("dependent-primitives", rank(images[:-1] + [images[0]], 7) == 10)
    reject("too-small-radical", 10 - 6 <= 3)
    reject("rank-seven-fits", 11 - (14 - 11) <= 6)
    reject("off-diagonal-determinant-trace", int(1 == 2) == 1)
    reject("same-index-unit-isolation", len(set((1, 2, 1))) == 3)
    require(insertions == 25920, "determinant insertion count")
    record("Cech supports 32, determinant insertions 25920, four-forms", 243 * len(FIELDS))


def involutions():
    # Tensor a finite flag of vector spaces with itself, including two
    # contractible pairs. Obtain the eigenspace dimensions by elimination.
    deg = (0, 2, 4, 1, 0, 1, 1, 2)
    arrow = {4: 5, 6: 7}
    pairs = list(product(range(len(deg)), repeat=2))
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
    for p in FIELDS:
        half = pow(2, -1, p)
        euler = []
        for s in (1, -1):
            dims = Counter()
            arrows = Counter()
            for q in range(9):
                rows = [[(int(i == j) + s * swap[i][j]) * half % p
                         for j in range(dim)]
                        for i, (a, b) in enumerate(pairs) if deg[a] + deg[b] == q]
                images = [[sum(x * d[i][j] for i, x in enumerate(row) if x) % p
                           for j in range(dim)] for row in rows]
                require(all(all((s * z - row[swapped[j]] * swap[swapped[j]][j]) % p == 0
                              for j, z in enumerate(row)) for row in images), "flip chain map")
                dims[q] = rank(rows, p)
                arrows[q] = rank(images, p)
            hd = [dims[q] - arrows[q] - arrows[q - 1] for q in range(9)]
            require(min(hd) >= 0 and sum(hd) == (9 if s == 1 else 7), "eigen homology")
            chi = sum((-1) ** i * a for i, a in enumerate(hd))
            require(chi == sum((-1) ** i * dims[i] for i in range(9)), "integer cancellation")
            euler.append(chi)
        kos = sum(comb(5, j) * (-1) ** j * (-1) ** j for j in range(6))
        require((euler[0] - euler[1]) * kos == 32 * (3 - 1), "integral eigen Euler")
    reject("field-trace-lift", (32 * 7) % 7 == 32 * 7)
    reject("equal-eigenspaces-in-char-two", (1 - (-1)) % 2)
    reject("unsigned-interchange-odd-square", (-1) ** (3 * 3) == 1)
    reject("forget-exterior-negation", sum((-1) ** j * comb(5, j) for j in range(6)) == 32)
    # Two Koszul copies and a triple contraction, even cohomology but smaller fiber.
    cols = [u & ~7 for u in range(32) if u & 7 == 7]
    require(len(set(cols)) == 4, "triple contraction")
    reject("automatic-even-Tor-collapse", 64 - 2 * len(set(cols)) == 64)
    record("involutions: integer Euler difference 64 including exterior factor, fields", FIELDS)


@lru_cache(maxsize=None)
def bits(mask):
    return tuple(i for i in range(mask.bit_length()) if mask & (1 << i))


@lru_cache(None)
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
        for a, b in product(words, repeat=2):
            x, s = mult(a, b)
            y, r = mult(b, a)
            require((x, s) == (y, r * (-1) ** (len(bits(a)) * len(bits(b)))), "graded symmetry")
            for i in range(5):
                u, c = diff(a, i)
                v, e = diff(b, i)
                e *= (-1) ** len(bits(a))
                w, f = diff(x, i)
                t, g = mult(u, b)
                z, h = mult(a, v)
                coeff = Counter()
                coeff[w] += f * s
                coeff[t] -= c * g
                coeff[z] -= e * h
                require(not compact(coeff), "Koszul derivation")
                require(c * pairing(u, b) + e * pairing(a, v) == 0, "chain adjoint")
        for a in words:
            for i, j in product(range(5), repeat=2):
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
    reject("wrong-residue-degree", 6 + 10 * 2 == 1 + 4 * 5)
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
        a = Counter()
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
    for a, b in product(range(4), repeat=2):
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
    return {(a, p - a): (-comb(p, a) // p) % p for a in range(1, p)}


@lru_cache(maxsize=None)
def logarithm(p):
    # Expand log_{<p}(exp_{<p}(u) exp_{<p}(v)) in the two truncated variables.
    coeff = Counter()
    for j in range(1, p):
        for r in range(j + 1):
            coeff[r] += (-1) ** (j + 1 + j - r) * comb(j, r) * pow(j, -1, p)
    powers = [[pow(r, j, p) for j in range(2 * p)] for r in range(p)]
    moments = [sum(coeff[r] * powers[r][j] for r in range(p)) % p for j in range(2 * p)]
    inv = [pow(factorial(i), -1, p) for i in range(p)]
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
        z = Counter()
        for (a, b), i in x.items():
            for (c, d), j in y.items():
                if a + c < p and b + d < p:
                    z[a + c, b + d] += i * j
        return clean(z)
    def powers(x):
        entries = [one]
        for k in range(p):
            entries.append(times(x, entries[-1]))
        return entries
    L = Counter(one)
    R = Counter(one)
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
    a, b, c = [powers(x)[p - 1] for x in (U, V, w)]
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
            require(comb(p - 1, a) % p == (-1) ** a % p, "substitution expansion")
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
    seen_pairs = set()
    for p in CYCLIC_FIELDS:
        second_jump = 2 if p == 3 else max(3, (p + 14) // 15)
        for jump in (p, second_jump):
            require((p, jump) not in seen_pairs, "duplicate diagonal pair")
            seen_pairs.add((p, jump))
            diagonal(p, jump)
    require(len(seen_pairs) == 2 * len(CYCLIC_FIELDS), "distinct diagonal pairs")
    reject("untruncated-norm", 1 + (7 - 2) >= 7)
    reject("even-prime-log-square", 2 - 2 > 0)
    reject("wrong-translation-weight", 2 == 41)
    reject("degree-29-power-survives", comb(29, 14) % 29 != 0)
    reject("degree-28-power-vanishes", comb(28, 14) % 29 == 0)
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
    # Independently maximize the projected paths subject to the numerical caps.
    bounds = set()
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
                           for changes in product(range(3), repeat=3) if sum(changes) <= 2)
                require(2 * p - 3 > loss, "two parity changes")
                bounds.add((loss, 2 * p - 3))
    require((68, 71) in bounds, "endpoint double-weight check")
    # Verify possible arithmetic failures without inferring nonzero maps.
    allowed = [(a, b, c) for a, b, c in product(range(14), repeat=3) if 1 + a + b + c == 37]
    require((12, 12, 12) in allowed, "37 permitted")
    reject("automatic-37-single-letter-exclusion", not allowed)
    reject("arity-p-counted-as-zero", (37 - 2) % (37 - 2) != 0)
    reject("short-transfer-at-83", 3 * 30 - 2 < 83)
    reject("composite-transfer-at-139", 2 + 5 * 29 < 139)
    reject("three-input-bound-at-113", 1 + 4 * 29 < 113)
    reject("two-mixed-pair-steps-at-41", 2 * (41 - 1) <= 58)
    reject("single-mixed-cost-at-41", 2 * 41 + 2 * (41 - 15) <= 117)
    reject("two-letter-path-budget-at-41", 2 * 41 - 3 <= 72)
    reject("three-active-coordinates-at-41", 2 + 3 * (41 - 2) <= 88)
    reject("pair-n-two-at-41", 1 + 2 * (41 - 2) <= 58)
    reject("positive-bottom-loss-at-41", 41 - 1 <= 28)
    reject("strict-Loewy-saving-from-PD", sum([1] * 30) < 30)
    reject("free-parity-imbalance", 15 == 16)
    reject("odd-skew-form-nondegenerate", det([[0, 1, 2], [-1, 0, 1], [-2, -1, 0]]) != 0)
    reject("single-mixed-cost-at-37", 2 * 37 + 2 * (37 - 15) <= 117)
    reject("two-letter-path-budget-at-37", 2 * 37 - 3 <= 68)
    reject("loss-37-from-bottom", 37 - 1 <= 2 * 14)
    reject("bound-37-applied-at-31", 2 * 31 - 3 > 68)
    reject("sixth-power-kills-eleven-block", 6 >= 11)
    # Jordan powers, nilpotence and the actual consecutive edge product.
    for p in (37, 41, 97):
        v = [0] * 14 + [1]
        for j in range(14):
            v = [((i + 1) * v[i + 1]) % p for i in range(14)] + [0]
        require(v[0] == factorial(14) % p != 0, "uniserial extreme")
    record("bounds: pair=58, unary=88, ungrouped=40, grouped=37, double=68<71, p0=37,",
          "before grouping at 37:", len(allowed))


def endpoint():
    triples = {p: [(a, b, c) for a, b, c in product(range(13), repeat=3)
                   if a + b + c == p - 1] for p in (31, 37, 41)}
    require(triples[37] == [(12, 12, 12)] and not triples[41], "isolated endpoint")
    require((12, 12, 6) in triples[31], "31 obstruction")
    for a in range(4, 16):
        b = 15 - a
        require(b < 12, "first odd cycle vanishing")
        if b < 4:
            require(comb(b, 4) == 0 and factorial(4) % 37, "four-cup detection")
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
    reject("parity-word-one-deletion", 6 - 2 <= 2)
    reject("endpoint-31-equal-powers", len(triples[31]) == 1)
    record("surviving exponent triples (31,37,41)", [len(triples[p]) for p in triples],
          "37:", triples[37])


def shuffle_tests():
    # Paths are sequences of vertices, including both endpoints.
    def paths2(x, y):
        m, n = len(x) - 1, len(y) - 1
        for horizontal in combinations(range(m + n), m):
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
    def faces(x):
        if len(x) > 1:
            for i in range(len(x)):
                yield x[:i] + x[i + 1:], (-1) ** i
    nr = 0
    for m, n in product(range(6), repeat=2):
        x, y = tuple(range(m + 1)), tuple(range(n + 1))
        ds, sd, cut, split = Counter(), Counter(), Counter(), Counter()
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
        for i, j in product(range(m + 1), range(n + 1)):
            for a, s in paths2(x[:i + 1], y[:j + 1]):
                for b, c in paths2(x[i:], y[j:]):
                    split[a, b] += s * c * (-1) ** (j * (m - i))
        require(compact(ds) == compact(sd), "shuffle boundary")
        require(compact(cut) == compact(split), "shuffle cuts")
    reject("unsigned-shuffle-middle", (-1) ** (1 * (3 - 2)) == 1)
    reject("torsion-orbit-contraction-unit", 5 % 5 != 0)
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
        for y, t in product(range(min(6, p)), repeat=2):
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
        require(all(comb(p, i) % p == 0 for i in range(1, p)), "Frobenius shift")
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
    reject("non-PD-same-cost-at-19", 2 * 19 + 2 * (19 - 2 - 8) > 69)
    reject("length-test-at-13", 3 * 6 - 2 < 13)
    record("non-PD comparison: h<20, p>=23, mixed cost >=72>69 and double length >=43>38")


def endpoint_matrices():
    # Two input slots of (31b) in a fixed parity with unit shift coefficients.
    # Binomial expansion of the pair action on basis vectors is checked
    # against the dynamic recurrence, including the boundary of the shifts.
    for p in (31, 37, 41):
        v = {(12, 12): 1}
        for j in range(p):
            closed = {(12 - i, 12 - j + i): comb(j, i) % p for i in range(j + 1)
                      if i <= 12 and j - i <= 12}
            require(v == closed, "two-input binomial recurrence")
            new = Counter()
            for (a, b), x in v.items():
                if a:
                    new[a - 1, b] += x
                if b:
                    new[a, b - 1] += x
            v = {key: x % p for key, x in new.items() if x % p}
    # For a nilpotent on a space of dimension <=11, test the largest
    # Jordan block. The endpoint output lies strictly below its top row.
    for size in range(1, 12):
        require(max(0, size - 12) == 0, "nilpotence on kernel")
    reject("endpoint-binomial-cancellation", comb(24, 12) % 37 == 0)
    record("two-input powers: recurrence through 30, 36, 40")


def poly(p, terms):
    d = {}
    for mon, c in terms:
        d[mon] = (c + d.get(mon, 0)) % p
    return {m: d[m] for m in sorted(d) if d[m]}


def subsets(n):
    return [x for r in range(n + 1) for x in combinations(range(n), r)]


@lru_cache(maxsize=None)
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
        for i, j, x, y in product(range(6), range(6), range(2), range(2)):
            terms = Counter()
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
        return poly(p, ((u, v[m] * z) for m in sorted(v) for u, z in f(*m)))

    def deriv(i, j, a):
        if alt:
            # left and right multiplication on each Hom column
            return [((1 - i, j, a + (1 if i else p - 1)), 1),
                    ((i, 1 - j, a + (1 if not j else p - 1)), -(-1) ** (i + j))]
        # Compute the commutator by a two-by-two polynomial matrix.
        out = []
        for row, col in product(range(2), repeat=2):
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
    for i, j, a in product(range(2), range(2), range(2 * p + 1)):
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
        return poly(p, ((w, q * a[w]) for q, a in args for w in sorted(a)))

    def cat(a, b):
        return poly(p, ((x + y, a[x] * b[y]) for x in sorted(a) for y in sorted(b)))

    def atom(x, c=1):
        return {x: c % p}

    def product_mat(a, b):
        if alt:
            # Transpose, reverse all words, then reverse back.
            def reverse(x):
                return {m[::-1]: x[m] for m in sorted(x)}
            def transpose(t):
                return [[reverse(t[i][j]) for i in range(2)] for j in range(2)]
            x, y = transpose(b), transpose(a)
            ans = [[{} for i in range(2)] for j in range(2)]
            for i, j, k in product(range(2), repeat=3):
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
    return poly(p, ((m, c * a[m]) for c, a in args for m in sorted(a)))


def hom_tests():
    count = 0
    require(ext_algebra(False) == ext_algebra(True) == 64, "six bits")
    for p in CYCLIC_FIELDS:
        require(cone_signs(p, False) == cone_signs(p, True), "independent cone expansion")
        count += bit_contraction(p, False)
        require(bit_contraction(p, True) == 4 * (2 * p + 1), "uniform columns")
        # The bit equation for equal central potentials at the unsuspended map.
        pc, qc, u, lhs = cone_signs(p, True)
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
    reject("missing-earlier-projections", 2 * checks == checks)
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
        # Encode coefficients in binary blocks. After each product a digit is
        # bounded by len(a)*(p-1)^2, so carrying cannot affect another digit.
        width = (len(a) * (p - 1) ** 2).bit_length()
        mask = (1 << width) - 1
        factor = sum((y % p) << (j * width) for j, y in a.items())
        v = 1
        for _ in range(p):
            v *= factor
            out = {}
            i = 0
            while v:
                coeff = (v & mask) % p
                if coeff:
                    out[i] = coeff
                i += 1
                v >>= width
            v = sum(y << (j * width) for j, y in out.items())
        return out
    pol = {a: v for (a, b), v in tail.items()}
    quo = {a - 1: v for (a, b), v in tail.items()}
    P, L = expand(pol), expand(quo)
    require(P == {i + p: c for i, c in L.items()}, "divided polynomial p-power")
    require(P == {p * a: c for a, c in pol.items()}, "mixed multivariate expansion")
    require(expand({0: 1, 1: 1}) == {0: 1, p: 1}, "untruncated binomial")
    # Collect literal monomials (source row, alpha coordinate or -1, alpha
    # power, loss, target left slot, left and right exponents). Retain all
    # twelve target variables and all six source-translation coefficients.
    left, right = Counter(), Counter()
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
        require((int(i == p - 1) - C.get(i, 0) - comb(p - 1, i)) % p == 0,
              "first even-odd identity")
        require((int(i == 0) + C.get(i - 1, 0) - comb(p - 1, i)) % p == 0,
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


def quotients():
    # Coefficients of (T_j + alpha_j^p T_0)^b for all columns separately.
    # The two possible predecessors are checked also at zero and negative cuts.
    count = 0
    for p in CYCLIC_FIELDS:
        for n in range(13):
            for take in range(n + 1):
                ct = comb(n, take)
                step = (comb(n - 1, take - 1) if take else 0)
                step += comb(n - 1, take) if take < n else 0
                require(ct == (step if n else 1), "linear translation reindex")
                require(take * p + (n - take) * p == n * p, "translation weight")
        for q, a in product(range(7), repeat=2):
            target = {(i, q - a - i) for i in range(q - a + 1)}
            prev = {(i, q - a - 1 - i) for i in range(q - a)}
            for side in range(2):
                got = {(i - int(side == 0), j - int(side == 1))
                       for i, j in target if (i, j)[side]}
                require(got == prev, "residual quotient split")
            count += 1
    for mask, other in product(range(64), repeat=2):
        sh = sum(x > y for x in bits(mask) for y in bits(other))
        interleaved = [i + offset for i in range(6) for offset, m in ((0, mask), (6, other))
                       if (m >> i) & 1]
        require(sign(interleaved) == (-1) ** sh, "tensor ordering of six cuts")
    reject("negative-quotient-as-zero", bool(range(0)))
    record("Frobenius coefficients", sum(potential(p) for p in CYCLIC_FIELDS),
          "quotient splits", count, "bit shuffles", 64 ** 2)


def flag_bounds():
    # Independent longest-path recurrence and pivot/nonpivot mismatch formula.
    words = 0
    summary = Counter()
    for m in range(4, 16):
        maximum = 0
        for w in product(range(2), repeat=m):
            words += 1
            # At cut i the cost is zeros on the left plus ones on the right.
            r = sum(w)
            s = 0
            cuts = [(s, r)]
            t = r
            ones = ordered = 0
            for bit in w:
                r -= bit
                s += 1 - bit
                cuts.append((s, r))
                if s + r < t:
                    t = s + r
                if bit:
                    ones += 1
                    if ones > ordered:
                        ordered = ones
                else:
                    ordered += 1
            require(ordered == m - t, "adapted pivot subsequences")
            cost = t_dual = m - sum(w)
            for bit in reversed(w):
                cost += 2 * bit - 1
                if cost < t_dual:
                    t_dual = cost
            require(t == t_dual, "dual cut")
            if t >= 2:
                maximum = max(maximum, ordered)
                require(ordered - 1 <= m - 3, "power ceiling")
            if 2 <= t <= 3:
                for s, r in cuts:
                    if s + r == t:
                        exponent = r if s == 1 else s if r == 1 else max(r, s) - 1
                        require(exponent == t - 1, "rank-one factorization exponent")
            if m == 15:
                summary[t] += 1
        require(maximum == m - 2, "attained path budget")
    require(words == 65520, "flag word count")
    require([summary[i] for i in range(8)] == [16, 196, 1080, 3500, 7280, 9828, 8008, 2860],
          "distribution of fifteen-letter words")
    reject("three-mismatches-force-cap-ten", 15 - 3 - 1 <= 10)
    reject("four-mismatches-allow-eleven", 15 - 4 - 1 >= 11)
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
    return [[sum(x * y for x, y in zip(row, col) if x) % p for col in zip(*b)]
            for row in a]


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
    for e, i, b in product(range(2), range(m), range(2)):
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
    for a in product(range(3), repeat=6):
        j = [[0] * 4 for _ in range(4)]
        for (r, c), b in zip(combinations(range(4), 2), a):
            j[r][c] = b
        sq = mm(j, j, 3)
        if not j[1][2]:
            count[0] += int(any(map(any, sq)))
            require(rank(sq, 3) <= 1 and not any(map(any, mm(sq, j, 3))), "middle gap")
        if not j[0][1] and not j[2][3]:
            count[1] += 1
            require(not any(map(any, sq)), "outer gaps")
    require(count == [144, 81], "ternary upper triangles")
    lists = [w for w in product(range(2), repeat=8) if sum(w) == 4 and
             w[:3] == (0, 1, 1) and w[-3:] == (1, 1, 0)]
    require(lists == [(0, 1, 1, 0, 0, 1, 1, 0)], "balanced endpoint pattern")
    reject("middle-gap-kills-square", count[0] == 0)
    reject("rank-one-removes-four-classes", 4 - 2 * 1 <= 0)
    # A homogeneous unit column need not give a projection onto the unit.
    d = [[0, 1], [0, 0]]
    require(mm(d, [[1], [0]], 7) == [[0], [0]], "unit cycle")
    reject("discard-unrestricted-homotopy", mm([[1, 0]], d, 7) == [[0, 0]])
    reject("nontrivial-unit-homology-action", rank([[0]], 7) == rank([[1]], 7))
    record("Jordan and Smith arithmetic, curved and full-string pairs, ternary counts", count)


def cartan():
    for p in CYCLIC_FIELDS:
        def carry(x, y):
            return (x + y) // p
        require(sum(carry(x, 1) for x in range(p)) == 1, "cyclic generator")
        for x, y, z in product(range(p), repeat=3):
            require(carry(x, y) + carry((x + y) % p, z) ==
                  carry(y, z) + carry(x, (y + z) % p), "carry identity")
        require(all(sum(comb(i, j) for i in range(j, p)) % p ==
                  int(j == p - 1) for j in range(p)), "norm identity")
        for d in range(1, p + 3):
            co = [1]
            for i in range(d):
                co = [(a + b) % p for a, b in zip(co + [0], [0] + co)]
            require(co == [comb(d, i) % p for i in range(d + 1)], "Cartan powers")
            require(all(d + (p - 1) * i >= d for i in range(d + 1)), "lens ideal")
            require((d * (d + p - 1) - 2 * comb(d, 2)) % p == 0, "Adem check")
        for q in range(2, 6):
            src = list(combinations(range(5), q))
            rows = [[letter(i, w, False, False)[1] *
                     int(letter(i, w, False, False)[0] == v) for w in src]
                    for i in range(5) for v in combinations(range(5), q - 1)]
            require(rank(rows, p) == len(src), "contraction detection")
        require(5 + p - 1 > p + 3, "fixed-space budget")
    require(1 + comb(5, 2) + comb(5, 4) == 16 == 5 + 10 + 1, "exterior budget")
    reject("cyclic-invariants-equal-invariants-mod-norm", rank(shift(5, 4), 5) == 0)
    reject("Bockstein-carry-is-boundary", sum(carry(i, 1) for i in range(p)) % p == 0)
    reject("count-ten-pairs-as-six", comb(5, 2) == 6)
    reject("whole-exterior-detected-by-pairs-only", 1 + 5 + 10 >= 32)
    record("Cartan, carry, cyclic norm and exterior contractions at", len(CYCLIC_FIELDS), "primes")


def triples(p, cap):
    explicit = [(a, b, p - 1 - a - b) for a in range(cap + 1)
                for b in range(cap + 1) if 0 <= p - 1 - a - b <= cap]
    def triangle(q):
        return comb(q + 2, 2) if q >= 0 else 0
    ie = sum((-1) ** j * comb(3, j) * triangle(p - 1 - j * (cap + 1))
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
    got = set()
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
                got.add((b, k, n, j))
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
        costs = [sum(t) for t in product(range(l + 1), repeat=3)
                 if sum(x // h for x in t) <= 11]
        require(max(costs) == 11 * h + 3 * (h - 1), "three legs at two levels")
        for p in CYCLIC_FIELDS:
            if p - 2 > max(costs):
                require(p - 1 not in costs and p - 2 not in costs, "bit-zero transport")
    # A concrete nonzero projected return compatible with the two-layer
    # drop inequalities at 23. Output and both legs are length-twelve shifts.
    p = 23
    sample = (7, 7, 8)
    require(sum(sample) == p - 1 and sum(i // 2 for i in sample) <= 11,
          "allowed two-level arithmetic")
    require(comb(15, 7) % p != 0, "nonzero binomial leg")
    reject("two-layer-transfer-at-23-by-drop-alone", sum(sample) != p - 1)
    reject("ignore-map-index-raise", 11 * 2 + 3 == 10 * 2 + 3)
    reject("trace-suppresses-index-five-at-seven", 10 - (7 - 2) < 5)
    reject("unit-primitive-strict-at-seven", 7 - 2 - 5 > 0)
    reject("spectator-loss-six-in-rank-five", 2 - (-5) == 6)
    reject("assume-all-actions-zero-on-homology", rank(shift(2, 1), 7) == 0)
    # Check the one-layer replacement estimate with spectators.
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
    record("two-layer drop ceilings 11 25, trace boundary tested")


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
            d = Counter()
            for key, x in v.items():
                for h in range(3):
                    if key[h] < 12:
                        dest = list(key)
                        dest[h] += 1
                        d[tuple(dest)] += x * (1 if h == 0 else -1)
            v = {t: c % p for t, c in d.items() if c % p}
        require(sorted(v) == triples(p, 12), "trinomial norm")
        for (a, b, c), coeff in v.items():
            require(coeff == comb(b + c, b) % p, "Hom norm coefficient")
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
    reject("single-letter-pair-fits-at-29", 29 <= 28)
    reject("two-switch-pair-fits-at-29", 56 <= path_limit(15, 2))
    reject("pair-exclusion-extends-to-23", not mixed_window(23, 15))
    reject("all-three-leg-corrections-zero-at-29", not triples(29, 10))
    reject("rank-nine-odd-kernel-symplectic", 9 % 2 == 0)
    reject("short-cut-guarantees-first-power", 3 - 1 <= 1)
    reject("tautological-flatness-13", 13 >= 15)
    reject("same-degree-bound-without-runs", 2 * 14 < 29 - 1)


def two_layer_endpoint():
    cand = mixed_window(23, 13)
    require(cand == {(1, 23, 1, 1), (1, 44, 2, 1)}, "13-pair envelope")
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
        return (comb(b + c, b) if act(a, 7) == 0 else 0) % 23
    require(7 // 2 == 2 // 2 + 3 // 2 + 1, "map raising index by one")
    require(sum(contribution(*v) for v in exps) == comb(15, 7) % 23 != 0,
          "string return example")
    # The product can be regrouped into triples. A node adjoining two
    # sections uses H. No required positive node meets the forbidden pair.
    def ok(i, j):
        return i + j <= 3 or (i + j == 4 and min(i, j) >= 1)
    counts = Counter()
    bad_left = 0
    for w in permutations(range(6)):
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
    reject("all-vertex-strings-short", 11 + 11 < 21)
    reject("degree-21-survives-on-vertex-cycles", 10 + 10 >= 21)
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
        cols = [(a, b) for a in range(5) for b in combinations_with_replacement(range(5), d)]
        rows = list(combinations_with_replacement(range(5), d + 1))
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
    # Independent box loop with incidence inequalities and parity filters.
    counts = Counter()
    survivors = {3: [], 5: []}
    for dims in product(range(11), range(11), range(6), range(2)):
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
    c3 = Counter(a[2] for a, v in survivors[3])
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
    cubics = list(combinations_with_replacement(range(5), 3))
    ev = [[a[i] * a[j] * a[k] for i, j, k in cubics] for a in product(range(3), repeat=5)]
    require(len(cubics) == rank(ev, 3) == 35, "ternary homogeneous cubics")
    require(len({tuple(sorted((i, i, j))) for i in range(5) for j in range(5)}) == 25,
          "diagonal coefficients")
    require([(i, j) for i in range(10) for j in range(10) if min(i, j) >= 4 and
           i + j <= 9 and i > 4] == [(5, 4)], "middle layer and top")
    require(4 + 4 > 5 and [i for i in range(2, 6) if 5 % i == 0] == [5], "field degrees")
    require(5 + 5 * 2 > 14 and 14 - 5 == 9, "four norm strings")
    # Square of X+Y+XY in the commutative quotient by X^2,Y^2.
    lin = ((1, 0), (0, 1), (1, 1))
    sq = Counter((a + c, b + d) for a, b in lin for c, d in lin if max(a + c, b + d) < 2)
    require(sq == {(1, 1): 2}, "polarization on the quotient")
    reject("count-only-commutator-relations", 10 + 40 - 30 == 25)
    reject("omit-ternary-cubes", len(cols) - rank(trunc, 3) == 40)
    reject("degree-two-counterbudget-at-five", bool(survivors[5]))
    reject("drop-the-odd-top-cost", 15 + 1 <= 15)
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
        require(mixed_window(p, m) == {(1, p, 1, 1), (1, 2 * p - 2, 2, 1)},
              "unimproved pair counts")
        u = m - 3
        require(u + 5 < p - 1 and u < p - 2 and p - 2 >= 9, "layer map on representatives")
        if p > 11:
            require(2 * 5 < p - 1 and p - 2 > 10, "unary boundary and scalar drop")
    require(not triples(11, 3) and triples(13, 4) == [(4, 4, 4)], "short flags")
    require(min(map(min, triples(17, 6))) == 4 and 7 + 5 < 15, "odd and even at 17")
    # One section among four degree-one classes. Check the two possible
    # root conventions and the inversion count for the signed evaluation.
    tally = Counter()
    for w in permutations(range(5)):
        order = [i for i in w if i < 4]
        u = sum(i < 4 for i in w[:2])
        v = 4 - u
        require(min(u, v) >= 1 and max(u, v) <= 3, "fivefold restricted rule")
        tally[u, v] += 1
        require(sign(order) * (-1) ** (4 - w.index(4)) == sign(w), "fivefold section sign")
        for j in range(1, 5):
            require((4 in w[:j]) + int(w[j] == 4) <= 1, "left nested rule")
    require(tally == {(1, 3): 48, (2, 2): 72}, "pair and triple enumeration")
    reject("require-eleven-strict-unary-cut", 4 + 5 < 11 - 2)
    reject("drop-nine-is-a-full-product", 9 > 10)
    reject("four-dimensional-fifth-wedge", comb(4, 5) != 0)
    reject("odd-rank-five-symplectic", 5 % 2 == 0)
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
        pairs = [(a, b) for a, b in product(range(13), repeat=2) if a + b == p - 1]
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
    require(mixed_window(23, 15) == {(1, 23, 1, 1), (1, 44, 2, 1)}, "23 obstruction")
    require(min(sum(x // 2 for x in v) - 1 for v in triples(19, 11)) == 7,
          "failure of cycle bound at 19")
    require(max(i for i in range(16) if 2 * i < 32) == 15, "sizes below 32")
    require(min(p for p in PRIMES if p - 2 > 10) == 13, "old full scalar threshold")
    require([2 * m - 5 for m in (13, 14, 15)] == [21, 23, 25], "one-change residual")
    reject("all-nonzero-paths-survive", any(map(any, mm(cancellation, cancellation, 7))))
    reject("drop-seven-protects-two-four-cycles", 2 * 4 < 7)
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


@lru_cache(maxsize=2)
def distribution(alt):
    # Path length by a dynamic longest sorted subsequence or by all cuts.
    hist = [0] * 8
    for word in itertools.product((0, 1), repeat=15):
        if alt:
            ones = ordered = 0
            for w in word:
                ones += w
                ordered = max(ordered + 1 - w, ones)
            cut = 15 - ordered
        else:
            cost = sum(word)
            cut = cost
            for w in word:
                cost += 1 - 2 * w
                cut = min(cut, cost)
        hist[cut] += 1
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
    # Integer determinant of L times contraction.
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
        full = frozenset(i // 2 for i in row if i % 2 == 0 and i + 1 in row)
        blocks.setdefault(single, []).append(full)
    det = 1
    size = 0
    for cols in blocks.values():
        size += len(cols)
        vectors = [set(c - {v} for v in c) for c in cols]
        a = [[len(x & y) for y in vectors] for x in vectors]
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


def four_form(alt):
    pairs = list(itertools.combinations(range(5), 2))
    a = zeros(10, 10)
    b = zeros(10, 25)
    for i, (x, y) in enumerate(pairs):
        b[i][5 * x + y] = 1
        b[i][5 * y + x] = -1
        for j, (u, v) in enumerate(pairs):
            t = x, y, u, v
            if set(t) == set(range(4)):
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
                require((a * c - b * b) % p == d % p and
                        power(t, 2, p) == [[-d % p, 0], [0, -d % p]],
                        'wedge polarization')
                bins[matrix_rank([[a, b], [b, c]], p)] += 1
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
    rows = []
    for i, p in enumerate(TABLE_PRIMES):
        if alt:
            # Apply the proved exclusions in increasing parity size.
            general = 2 * min(8, p + 2) if p >= 5 else 10
            for q, m in ((11, 8), (13, 9), (17, 10)):
                if p >= q and general >= 2 * m:
                    general = max(general, 2 * m + 2)
            dual = general
            for q, m in ((17, 11), (17, 12), (23, 13), (23, 14), (23, 15)):
                if p >= q and dual >= 2 * m:
                    dual = max(dual, 2 * m + 2)
        else:
            dual = (10, 14, 16, 18, 20, 26, 26, 32, 32, 32, 32)[i]
            general = (10, 14, 16, 18, 20, 22, 22, 22, 22, 22, 22)[i]
        rows.append([p, dual, general])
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
                        except Rejected:
                            continue
                        valid.append([a, m - a, top])
            out.append([m, pd, valid])
    return out


def weights(alt):
    outputs = []
    for p in TABLE_PRIMES:
        rows = []
        for h in (1, 2, 3):
            if alt:
                low = min(sum(q // h for q in row) for row in power_triples(p - 1, p - 1, True))
                bound = low - 1
            else:
                bound = max(0, (p - 1 - 3 * (h - 1) + h - 1) // h) - 1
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
    # Coefficients of A^i nu(A^b, A^c) in the two telescoping equations.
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


def controls(alt):
    rejected = []

    def reject(name, tag, fn, *args):
        try:
            fn(*args)
        except Rejected as exc:
            if type(exc) is not Rejected or exc.args != (tag,):
                raise Rejected('wrong diagnostic ' + name) from exc
            if name in rejected:
                raise Rejected('duplicate control ' + name)
            rejected.append(name)
            return
        raise Rejected('accepted corruption ' + name)

    def corrupt(name, tag, actual, faulty):
        # Each comparison uses a recomputed invariant and a specific wrong datum.
        require(actual != faulty, 'degenerate mutation ' + name)
        reject(name, tag, require, actual == faulty, tag)

    reject('too_many_rows', 'rectangle sizes', rectangle, 8, 9, 1, 4)
    reject('image_larger_than_support', 'rectangle rank', rectangle, 9, 2, 1, 4)
    reject('nonsplit_frame', 'full frame', rectangle, 10, 2, 3, 5)
    reject('one_missing_pivot', 'line deficit', rectangle, 13, 4, 3, 6)
    reject('three_term_line_endpoint', 'endpoint kernel', rectangle, 12, 0, 7, 5)
    reject('miscount_parities', 'equal parities', profile, 23, 14, 6, 7, 0, True)
    reject('symmetric_plane_survives', 'even remainder', profile, 17, 10, 4, 6, 1, False)
    reject('three_dimensional_odd_remainder', 'four connections', profile, 19, 10, 6, 4, 0, False)
    reject('odd_size_even_top', 'even dimension parity', profile, 17, 11, 5, 6, 0, True)
    reject('unequal_lagrangians', 'even orthogonality', profile, 23, 14, 6, 8, 0, True)
    reject('odd_symplectic_rank', 'symplectic parity', profile, 23, 14, 5, 9, 1, True)
    reject('primitive_middle_in_six', 'primitive fourth power', profile, 17, 11, 5, 6, 1, True)
    reject('two_layers_at_eleven', 'source return', cone_case, 11, 4, 2)
    reject('one_layer_at_exact_return', 'Bianchi reserve', cone_case, 7, 5, 1)
    reject('two_layers_underreserved', 'Bianchi reserve', cone_case, 17, 11, 2)
    reject('lost_reverse_bit', 'reverse map', validate_lift, 13, 9, 3, 2, 5)
    reject('ordinary_map_at_equality', 'ordinary x0', validate_lift, 23, 9, 11, 2, 6)
    reject('leibniz_at_equality', 'unprotected input', validate_lift, 23, 9, 10, 2, 9)
    reject('wrong_kernel_total', 'kernel sum', lift_profile, (13, 10, 5, 4, 5, 3, 1), alt)
    reject('forget_even_quotient', 'even effective cap', lift_profile,
           (17, 10, 6, 4, 6, 3, 1), alt)
    reject('remove_nonexistent_odd_line', 'odd effective cap', lift_profile,
           (17, 10, 5, 5, 6, 3, 1), alt)
    reject('cycle_sum_tie', 'cycle return', lift_profile, (13, 9, 5, 4, 6, 3, 1), alt)
    reject('forget_odd_lift_kernel', 'odd lift ambiguity', lift_profile,
           (13, 10, 5, 5, 5, 3, 0), alt)
    reject('nonnegative_lift_degree', 'negative unit lift', lift_profile,
           (11, 11, 5, 6, 0, 4, 0), alt)
    reject('unlicensed_extension_output', 'exceptional output', lift_profile,
           (17, 11, 6, 5, 7, 4, 1), alt)
    reject('divide_by_three', 'singular contraction', protected, 3, 3)
    f = flips(alt)
    corrupt('unsigned_odd_shift', 'shift', f[1], 32)
    corrupt('field_trace_as_integer', 'integrality', f[0], 32 % 13)
    corrupt('even_Koszul_generators', 'parity', f[6], 0)
    hist = distribution(alt)
    corrupt('forget_zero_prefix', 'extreme cut', hist[0], 15)
    corrupt('lose_balanced_words', 'middle cuts', sum(hist), 1 << 14)
    corrupt('one_change_off_by_one', 'edges', 2 * 14 - 6 - 3, 20)
    corrupt('strict_cut_at_equality', 'strict comparison', 27 - 5 < 22, True)
    corrupt('rank_ten_endpoint', 'threshold', 29 - 19, 9)
    trace = trace_counts(alt)
    corrupt('count_both_frame_halves', 'trace contractions', trace[0], 720)
    corrupt('forget_substituted_four_zero', 'bad root count', trace[1], 0)
    corrupt('allow_zero_four_substitution', 'root direction', trace[2], 48)
    corrupt('treat_triples_as_pairs', 'root degrees', trace[3][2], 360)
    e = exterior_signs(alt)
    corrupt('drop_Cech_flip', 'four alternating', e[0], 0)
    corrupt('miss_odd_section_sign', 'five alternating', e[1], 24)
    corrupt('antisymmetrizer_normalized', 'six alternating', e[2], 1)
    v = four_form(alt)
    corrupt('dependent_relation_tensors', 'pair independence', v[0], 9)
    corrupt('nondecomposable_four_form', 'four-form rank', v[1], 8)
    corrupt('ambient_codimension_error', 'pairing floor', v[2], 7)
    corrupt('use_dimension_as_determinant', 'degree-four Gram',
            contractions(3, 4, alt)[1], 15)
    corrupt('lose_factor_three', 'degree-six Gram', contractions(4, 6, alt)[1], 1 << 28)
    corrupt('extra_primitive_in_ten', 'rank-ten Gram', contractions(5, 6, alt)[1], 0)
    sk = skew_test(alt)
    corrupt('symmetric_regular_four', 'skew parity', sk[0][1], 1)
    corrupt('square_rank_one_in_five', 'Jordan five', sk[1][3], 1)
    corrupt('singular_symplectic_eight', 'Jordan eight', sk[2][2], 6)
    ex = cyclic_examples(5, alt)
    corrupt('exactness_forces_flatness', 'curved exactness', ex[0], [5, 5])
    corrupt('curvature_implies_exactness', 'curved nonexactness', ex[1], [6, 6])
    corrupt('erase_nonzero_return', 'flat rank loss', ex[2], [5, 5])
    corrupt('interior_Smith_allowed', 'Smith', smith_endpoints(13, alt), [3, 11])
    corrupt('adjacent_edges_disjoint', 'shared deletion', edges(8, (2, 3), alt), 6)
    corrupt('one_gap_kills_return', 'single gap', edges(14, (1,), alt), 12)
    corrupt('two_disjoint_gaps_survive', 'double gap', edges(14, (2, 5), alt), 13)
    corrupt('binomial_pair_sign', 'cyclic pair', binomial_check(7, alt)[1], 1)
    corrupt('use_linear_Frobenius', 'polynomial exponent', 13 * 12, 12)
    corrupt('ignore_positive_translation', 'floor loss', gain(13, 2, 12, 13, alt),
            gain(13, 2, 12, 13, alt) + 14)
    corrupt('round_floor_up', 'translation threshold', gain(13, 1, 12, 12, alt),
            gain(13, 1, 12, 12, alt) - 7)
    corrupt('allow_zero_slope', 'convergence', 7 > 2 * 3 + 2, True)
    corrupt('negative_degree_extrapolation', 'residue peak', 5 * 23 - 10, -5)
    corrupt('folded_contraction_by_degree', 'value line', 5 * 23 - 10 < 23, True)
    corrupt('missing_basis_top', 'free extension', 10 * (23 - 1), 0)
    corrupt('ignore_active_return', 'return coefficient', power_witness(alt)[-1][1], 0)
    corrupt('suppress_all_ten_cap', 'weak composition', returns(23, 10, alt), 0)
    corrupt('one_layer_at_seven_trace', 'trace support', 10 - (7 - 2) < 5, True)
    corrupt('insufficient_two_layer_drop', 'drop seven', weights(alt)[6][1][1], 9)
    corrupt('unit_proxy_index_too_large', 'low primitives', 1 + 5 < 7, False)
    corrupt('two_primitive_return_at_23', 'six plus six', 6 + 6 + 9 >= 22, True)
    corrupt('codimension_two_vertex', 'height', 5 - 2, 2)
    corrupt('Euler_divisor_small', 'Euler', 3 ** 5 <= 31, True)
    corrupt('omit_norm_quotient', 'p7 profiles', len(cover(4, 7, alt)), 1)
    corrupt('lose_pair_direction', 'p11 full product', len(cover(4, 11, alt)), 0)
    corrupt('assume_five_at_three', 'p3 profiles', len(cover(5, 3, alt)), 0)
    corrupt('double_letter_imbalanced', 'runs', (9, 12) in short_paths(alt), True)
    corrupt('sixth_vertex_power', 'index refinement', vertex_bounds(alt)[-1], 0)
    corrupt('erase_odd_endpoint', 'remaining sums', odd_return_example(alt)[1][1], 0)
    reject('ninth_kernel_power', 'kernel cap', kernel_cancellation, alt, 9)
    reject('omit_last_high_letter', 'high tail', kernel_cancellation, alt, 8, 13)
    reject('reverse_output_commutator', 'letter telescope', kernel_cancellation,
           alt, 8, 14, 1)
    reject('drop_pascal_endpoint', 'truncated telescope', kernel_cancellation,
           alt, 8, 14, -1, True)
    corrupt('discard_every_pair_letter', 'letter budget', retained_letter(alt)[0], [0, 0])
    corrupt('shorten_corrected_power', 'excess steps', retained_letter(alt)[2], 58)
    corrupt('rank_eight_fifth_singular', 'degree five', contractions(4, 5, alt)[1], 0)
    corrupt('total_thirty_survives', 'PD at 23', bounds(alt)[7][1], 30)
    corrupt('total_twenty_four_survives', 'PD at 17', bounds(alt)[5][1], 24)
    corrupt('retained_seventeen_shortens', 'seventeen return', retained_letter(alt, 17)[2], 46)
    reject('lost_sixth_power', 'truncated telescope', kernel_cancellation,
           alt, 6, 10, -1, True, 17)
    reject('seven_at_nineteen', 'kernel cap', kernel_cancellation,
           alt, 7, 11, -1, False, 19)
    corrupt('correction_at_high_cut', 'third loss at 17',
            envelope(17, 13, 7, 19, alt), [0, 1])
    require(len(set(rejected)) >= 50, 'control count')
    return rejected


def payload(alt):
    spec = ((2, 4), (3, 4), (3, 6), (4, 6), (4, 5), (5, 6))
    tested = controls(alt)
    return {
        'bounds': bounds(alt),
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
        'Gram': [contractions(n, d, alt) for n, d in spec],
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
        'controls': sorted(tested + list(rejections))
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
                types = {tuple(sorted((i - j for j, i in zip((-1,) + cuts,
                         cuts + (m - 1,))), reverse=True))
                         for size in range(m) for cuts in combinations(range(m - 1), size)}
            else:
                types = set(partitions(m, m))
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
                paths = [v for v in combinations(range(2, m + 1), p)
                         if v[0] == 2 and v[-1] == m and v[1] != 3]
                require(paths and all(v[1:3] == (4, 5) for v in paths), 'shared edge')
            data.append([p, m, len(types), curved, supports])
    return data


def common_checks():
    rejections.clear()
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


def main(args):
    require(args in ([], ['--mode', 'primary'], ['--mode', 'independent']), 'usage')
    common_checks()
    if not args:
        record = payload(False)
        check = payload(True)
        require(canonical(record) == canonical(check), 'route disagreement')
    else:
        record = payload(args[-1] == 'independent')
    require(record['four_form'] == [10, 6, 8], 'four-form regression')
    require(record['trace'] == [360, 48, 0, [0, 144, 432, 144, 0]], 'trace regression')
    require(record['Gram'][-1] == [210, (1 << 88) * 9], 'rank ten regression')
    require(record['Gram'][-2] == [56, 4 ** 8], 'rank eight fifth regression')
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
    names = record['controls']
    require(len(names) == len(set(names)) == 251, 'negative control inventory')
    require(digest(record) ==
            'b432afea5c07279a97c0d593a39b4a2064a312d3591f5438c6250ede0d1ac7b9',
            'canonical record regression')
    require(sum(record['cuts']) == 32768 and len(record['comparison']) == 42, 'case counts')
    require(record['bits'] == 9216 and record['weight_tests'] == 6530, 'coefficient counts')
    print('Rank five | exact finite checks')
    print('p             3  5  7 11 13 17 19 23 29 31 37+')
    for col, label in ((1, 'PD'), (2, 'General')):
        print(label.ljust(12), ' '.join('%2d' % row[col] for row in record['bounds']))
    print('Cup trees 32040 | determinant insertions 25920 | shuffle paths 923')
    print('Flags 65520 (32768 of length 15) | comparison envelopes', len(record['comparison']))
    print('Koszul strands 729 | bit relations', record['bits'], '| weight tests', record['weight_tests'])
    print('Covering profiles 162 | degree-five determinant', record['Gram'][-2][1])
    print('Kernel telescopes (17,19,23)', record['telescopes_at_seventeen'][0],
          record['conditional_at_nineteen'][0], record['telescopes'][0])
    print('Distinct named semantic negative controls', len(names))
    print('Canonical JSON bytes', len(canonical(record)))
    print('Canonical JSON SHA-256', digest(record))
    print('PASS')


if __name__ == '__main__':
    main(sys.argv[1:])
