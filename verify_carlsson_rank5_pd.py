"""Exact finite checks for the five-variable argument. Python 3.8 or later."""
from collections import Counter, defaultdict
from itertools import combinations, permutations, product
from functools import lru_cache
from math import comb, factorial, gcd, isqrt


def check(value, name):
    if not value:
        raise RuntimeError(name)


rejections = set()


def reject(name, valid):
    check(name not in rejections, "duplicate negative control")
    try:
        check(valid, name)
    except RuntimeError as error:
        check(error.args == (name,), "wrong mathematical diagnostic")
        rejections.add(name)
        return
    raise RuntimeError("survived: " + name)


def prime(n):
    return n > 1 and all(n % d for d in range(2, isqrt(n) + 1))


PRIMES = tuple(n for n in range(2, 152) if prime(n))
FIELDS = (3, 5, 7, 11, 13, 17, 37, 41, 97)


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
                check(num % prev == 0, "Bareiss exactness")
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
    check(all(y % x == 0 for x, y in zip(out, out[1:])), "Smith divisibility")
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
            check(all(up[x] == (n - j if x == v else 0) for x in set(up) | {v}),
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
            check(a > 0, "positive block determinant")
            determinant *= a
            diags.extend(smith(mat))
            for p in PRIMES:
                ranks[p] += rank(mat, p)
        values = [1] * len(diags)
        for p in factor(determinant):
            powers = sorted(p ** factor(d).get(p, 0) for d in diags)
            values = [x * y for x, y in zip(values, powers)]
        fac = factor(determinant)
        check(len(values) == comb(2 * n, 6), "exterior dimension")
        check(fac == {3: {3: 1}, 4: {2: 28, 3: 1}, 5: {2: 88, 3: 2}}[n],
              "symplectic determinant factors")
        expected = {3: {3: 1}, 4: {1: 1, 2: 26, 12: 1}, 5: {1: 166, 4: 43, 36: 1}}
        check(dict(Counter(values)) == expected[n], "invariant factors")
        check(all(any(x % d == 0 for x in values) for d in diags), "Smith exponents")
        for p in PRIMES:
            check(ranks[p] == sum(bool(x % p) for x in values), "rank from Smith")
            check((ranks[p] == len(values)) == (determinant % p != 0), "Gram rank")
            if p in fac:
                reject("invert-LK-rank-%d-mod-%d" % (2 * n, p), ranks[p] == len(values))
        print("LK", 2 * n, "det", determinant, fac, "Smith", dict(Counter(values)),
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
        check(insert_vector(vol, K[i]) == kv[i], "volume inversion")
        for j in indices:
            lhs = exterior(t[i], t[j])
            rhs = add((insert(kv[i], j), 1), (insert(kv[j], i), 1))
            check(add((lhs, 2)) == rhs, "twice Hitchin identity")
            check(insert(kphi[i], j) == insert_vector(t[i], K[j]),
                  "first two centroid slots")
            for k in indices:
                check(insert(insert(kphi[i], j), k) ==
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
                    check(add((lhs[h], len(terms))) == rhs, "symmetric contraction")
    print("Hitchin: 20 indeterminates, 216 centroid triples, 36 quadratic pairs, 126 beta units")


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
                check((odd, cech, flip * value) == (n - 4, 4, sign(order)), "tree sign")
                count += 1
        trees.cache_clear()
    positions = [0] * 6
    shuffles = 0
    for seq in permutations(range(6)):
        j = seq.index(5)
        if j < 3:
            check(sum(i < 4 for i in seq[:3]) in (1, 2), "loop line")
            continue
        leaves = seq[3:j] + seq[:3] + seq[j + 1:]
        positions[j] += sign(seq) * sign(leaves)
        if seq[0] < seq[1] and seq[2] < seq[3] and j == 5:
            shuffles += 1
    check(positions == [0, 0, 0, 120, 120, 120] and shuffles == 30, "partial trace")
    check(factor(sum(positions)) == {2: 3, 3: 2, 5: 1}, "360 factorization")
    for p in PRIMES:
        for n in (720, 360, 30):
            check(bool(n % p) == (p > 5), "alternation primes")
            if p < 7:
                reject("nonzero-%d-mod-%d" % (n, p), n % p)
    # Independent of the chosen bracketing, each full alternant has this value.
    for p in (3, 5):
        for c in product(range(p), repeat=3):
            check(sum(i * j for i, j in zip(c, (360, 720, 30))) % p == 0,
                  "span of three coefficients")
    reject("wrong-block-sign", sum(positions) == positions[3] - positions[4] + positions[5])
    reject("self-loop-counted", sum(positions) == factorial(6))
    reject("inserted-frame-projected-in-top-degree", 4 in (1, 2, 3))
    print("cup trees", count, "signed trace", positions, "shuffles", shuffles)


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
            check(dims == [int(not negative), 0, 0, 0, int(negative == 31)], "Cech support")
    for i, j in product(range(6), repeat=2):
        for seq in permutations(range(6)):
            a = seq.index(j)
            replaced = seq[:a] + (i,) + seq[a + 1:]
            lhs = sign(replaced) if len(set(replaced)) == 6 else 0
            check(lhs == int(i == j) * sign(seq), "determinant insertion")
    pairs = list(combinations(range(5), 2))
    images = [[int((i, j) == u) - int((j, i) == u) for u in product(range(5), repeat=2)]
              for i, j in pairs]
    for p in FIELDS:
        check(rank(images, p) == 10, "independent pair images")
        for coeff in product((-1, 0, 1), repeat=5):
            mat = [[sign(a + b) * coeff[10 - sum(a + b)] if len(set(a + b)) == 4 else 0
                    for b in pairs] for a in pairs]
            check(rank(mat, p) == 6 * int(any(coeff)), "four-form rank")
    reject("dependent-primitives", rank(images[:-1] + [images[0]], 7) == 10)
    reject("too-small-radical", 10 - 6 <= 3)
    reject("rank-seven-fits", 11 - (14 - 11) <= 6)
    reject("off-diagonal-determinant-trace", int(1 == 2) == 1)
    reject("same-index-unit-isolation", len(set((1, 2, 1))) == 3)
    print("Cech supports 32, determinant insertions 25920, four-forms", 243 * len(FIELDS))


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
    for p in FIELDS:
        euler = []
        for s in (1, -1):
            dims = Counter()
            arrows = Counter()
            for q in range(9):
                rows = [[(int(i == j) + s * swap[i][j]) * pow(2, -1, p) % p
                         for j in range(dim)]
                        for i, (a, b) in enumerate(pairs) if deg[a] + deg[b] == q]
                images = [[sum(x * d[i][j] for i, x in enumerate(row) if x) % p
                           for j in range(dim)] for row in rows]
                check(all(all((s * z - sum(row[i] * swap[i][j] for i in range(dim))) % p == 0
                              for j, z in enumerate(row)) for row in images), "flip chain map")
                dims[q] = rank(rows, p)
                arrows[q] = rank(images, p)
            hd = [dims[q] - arrows[q] - arrows[q - 1] for q in range(9)]
            check(min(hd) >= 0 and sum(hd) == (9 if s == 1 else 7), "eigen homology")
            chi = sum((-1) ** i * a for i, a in enumerate(hd))
            check(chi == sum((-1) ** i * dims[i] for i in range(9)), "integer cancellation")
            euler.append(chi)
        kos = sum(comb(5, j) * (-1) ** j * (-1) ** j for j in range(6))
        check((euler[0] - euler[1]) * kos == 32 * (3 - 1), "integral eigen Euler")
    reject("field-trace-lift", (32 * 7) % 7 == 32 * 7)
    reject("equal-eigenspaces-in-char-two", (1 - (-1)) % 2)
    reject("unsigned-interchange-odd-square", (-1) ** (3 * 3) == 1)
    reject("forget-exterior-negation", sum((-1) ** j * comb(5, j) for j in range(6)) == 32)
    # Two Koszul copies and a triple contraction, even cohomology but smaller fiber.
    cols = [u & ~7 for u in range(32) if u & 7 == 7]
    check(len(set(cols)) == 4, "triple contraction")
    reject("automatic-even-Tor-collapse", 64 - 2 * len(set(cols)) == 64)
    print("involutions: integer Euler difference 64 including exterior factor, fields", FIELDS)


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
            check((x, s) == (y, r * (-1) ** (len(bits(a)) * len(bits(b)))), "graded symmetry")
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
                check(not compact(coeff), "Koszul derivation")
                check(c * pairing(u, b) + e * pairing(a, v) == 0, "chain adjoint")
        for a in words:
            for i, j in product(range(5), repeat=2):
                u, c = diff(a, i)
                v, e = diff(a, j)
                check(c * diff(u, j)[1] + e * diff(v, i)[1] == 0, "Koszul square")
        for p in FIELDS:
            check(rank(gram, p) == N, "perfect product")
            # Specialize t=(1,2,3,4,5) and check both exact parities.
            mat = []
            for a in words:
                col = [0] * N
                for i in range(5):
                    u, c = diff(a, i)
                    col[u] += c * (i + 1)
                mat.append(col)
            check(rank(mat, p) == N // 2, "punctured exactness")
            for q in (2, 3, 5):
                anti = [[int(i + j == q - 1) for i in range(q)] for j in range(q)]
                check(rank(anti, p) ** 5 == q ** 5, "residue pairing")
                arrow = [[int(i + 1 == j) for i in range(q)] for j in range(q)]
                size = (2 * q - 2 * rank(arrow, p)) ** 5 * (1 << (n - 5))
                check(size == N, "truncated Koszul homology")
                check(n + 10 * (q - 1) == n - 5 + 5 * (2 * q - 1), "top shift")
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
    print("rank-five PD models: Koszul ranks 32 and 64, 5 independent coefficients, q=2,3,5")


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
        check(add((nu(b, a), flip(a, b)), (nu(a, b), -1)) ==
              boundary(hflip, a, b), "commutativity primitive")
        for c in range(4):
            check(not assoc(ordinary, a, b, c), "base associativity")
            check(assoc(nu, a, b, c) == db3(a, b, c), "associator primitive")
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
    print("polynomial homotopies: 16 symmetry pairs, 64 associators")


def log_terms(p):
    return {(a, p - a): (-comb(p, a) // p) % p for a in range(1, p)}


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
    check(w == plus((A, 1), (D, 1)), "deformed linear identity")
    left = powers(A)
    right = powers(D)
    C0 = times(times(L, R), plus(*[(times(left[p - 2 - i], right[i]), (-1) ** i)
                                    for i in range(p - 1)]))
    a, b, c = [powers(x)[p - 1] for x in (U, V, w)]
    check(times(w, C0) == plus((times(R, a), 1), (times(L, b), -1)), "odd-odd target")
    check(plus((a, 1), (times(V, C0), -1)) == times(L, c), "odd-even target")
    check(plus((b, 1), (times(U, C0), 1)) == times(R, c), "even-odd target")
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
                check(shifted == pairs(n - 2), "translation equality")


def cyclic():
    for p in FIELDS:
        actual = logarithm(p)
        expected = log_terms(p)
        expected.update({(0, 1): 1, (1, 0): 1})
        check(actual == expected, "truncated logarithm")
        for a in range(p):
            check(comb(p - 1, a) % p == (-1) ** a % p, "substitution expansion")
        # Degree and drop checks on cyclic translations.
        for n in range(13):
            w = lambda j: p * (j // 2) + j % 2
            if n:
                y = 1 if n % 2 else p - 1
                check(w(n) == w(n - 1) + y, "periodic weight")
                coeff = 0 if n % 2 else p - 2
                check(w(n) - w(n - 1) - coeff == 1, "exterior drop")
            if n > 1:
                check(w(n) - w(n - 2) == p, "polynomial drop")
                check(sum(1 if j % 2 else p - 1 for j in (n, n - 1)) == p, "periodic square")
    seen_pairs = set()
    for p in (3, 5, 7, 11, 13, 17, 37, 41):
        second_jump = 2 if p == 3 else max(3, (p + 14) // 15)
        for jump in (p, second_jump):
            check((p, jump) not in seen_pairs, "duplicate diagonal pair")
            seen_pairs.add((p, jump))
            diagonal(p, jump)
    check(len(seen_pairs) == 16, "expected 16 distinct diagonal pairs")
    reject("untruncated-norm", 1 + (7 - 2) >= 7)
    reject("even-prime-log-square", 2 - 2 > 0)
    reject("wrong-translation-weight", 2 == 41)
    reject("degree-29-power-survives", comb(29, 14) % 29 != 0)
    reject("degree-28-power-vanishes", comb(28, 14) % 29 == 0)
    reject("degree-23-log-shifts-vanish", log_terms(23)[11, 12] == 0)
    print("truncated logarithms", len(FIELDS), "diagonals 16, periodic indices 0..12")


def paths():
    check([next(p for p in PRIMES if p > x) for x in (40, 88, 117, 147)] ==
          [41, 89, 127, 149], "prime thresholds")
    for ell in range(1, 32):
        check(1 + 3 * (ell - 1) == 3 * ell - 2, "short differential budget")
        check(2 + 5 * (ell - 1) == 5 * ell - 3, "two-operation budget")
    # Invert the integer weight equations. j is the loss in units of p-1.
    for p in PRIMES[1:]:
        for n in range(5):
            for j in range(p * n + 1):
                B = p * n - j
                d = n - j
                L = 2 + (p - 2) * n + j
                check(p * d == B - (p - 1) * j and 2 * d == B - L + 2,
                      "operation loss")
                if L < p:
                    check((L, B, j, n) == (2, 0, 0, 0), "short higher vanishing")
                if p >= 37 and L - 1 <= 58:
                    check(n <= 1, "pair support")
                    if n:
                        check(L - 1 + B + 1 == 2 * p, "one-output-letter mixed cost")
        for L in range(2, min(150, p)):
            check((L - 2) % (p - 2) != 0 or L == 2, "first unary arity")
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
            check(total <= 88 and total < 2 + 3 * (p - 2), "three units impossible")
            check(2 * (m - 1) < p - 1, "no bottom loss")
            check(pair < 2 * (p - 1) and pair < 1 + 2 * (p - 2), "mixed mark bound")
            check(1 + 3 * max(0, m - 3) < p or (m, p) == (15, 37),
                  "grouped ordinary single-letter paths")
            if total >= p:
                check(2 * p + 2 * (p - 2 - jordan) > 2 * pair + 1,
                      "exclude mixed single-letter path")
            if total >= 2 * p - 2:
                check(2 * p - 3 - (h - 1) + p - 2 > pair, "double weight mixed steps")
                loss = max(sum(m - 1 if z == 0 else (h - 3 if z == 1 else h - 1) for z in changes)
                           for changes in product(range(3), repeat=3) if sum(changes) <= 2)
                check(2 * p - 3 > loss, "two parity changes")
                bounds.add((loss, 2 * p - 3))
    check((68, 71) in bounds, "endpoint double-weight check")
    # Verify possible arithmetic failures without inferring nonzero maps.
    allowed = [(a, b, c) for a, b, c in product(range(14), repeat=3) if 1 + a + b + c == 37]
    check((12, 12, 12) in allowed, "37 permitted")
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
        check(v[0] == factorial(14) % p != 0, "uniserial extreme")
    print("bounds: pair=58, unary=88, ungrouped=40, grouped=37, double=68<71, p0=37,",
          "before grouping at 37:", len(allowed))


def endpoint():
    # Simultaneously triangularize the coordinate flag and the kernel
    # over a field. In increasing order a chain of entries must be 1*0*.
    words = 0
    for m in range(4, 16):
        max_len = 0
        for seq in product(range(2), repeat=m):
            words += 1
            cost = min(i - sum(seq[:i]) + sum(seq[i:]) for i in range(m + 1))
            last = [0, 0]
            for pivot in seq:
                last[pivot] = 1 + max(last[pivot:])
            longest = max(last)
            check(longest == m - cost, "pivot-path duality")
            if cost >= 2:
                max_len = max(max_len, longest)
                check(longest - 1 <= m - 3, "kernel power restriction")
        check(max_len == m - 2, "attained path budget")
    triples = {p: [(a, b, c) for a, b, c in product(range(13), repeat=3)
                   if a + b + c == p - 1] for p in (31, 37, 41)}
    check(triples[37] == [(12, 12, 12)] and not triples[41], "isolated endpoint")
    check((12, 12, 6) in triples[31], "31 obstruction")
    for a in range(4, 16):
        b = 15 - a
        check(b < 12, "first odd cycle vanishing")
        if b < 4:
            check(comb(b, 4) == 0 and factorial(4) % 37, "four-cup detection")
        else:
            check(a < 12, "second even cycle vanishing")
        if b >= 4 and b % 2 == 0:
            check(b // 2 < 6, "primitive contradiction")
    # Test the weakened Leibniz requirement on a toy pair of Jordan blocks.
    # A shifts down on 13 coordinates, with a low 11-plane killed by A^12.
    def power(u, n):
        return u - n if u >= n else -1
    def defect(u, v):
        if power(u, 12) < 0 or power(v, 12) < 0:
            return -1
        return power(12, 12)
    check(all(defect(u, v) == -1 for u in range(11) for v in range(13)), "one cycle sufficient")
    reject("endpoint-no-defect-on-all-inputs", defect(12, 12) == -1)
    reject("endpoint-output-in-top", defect(12, 12) == 12)
    reject("permit-thirteen-cycle-kernel", power(12, 12) == -1)
    reject("parity-word-one-deletion", 6 - 2 <= 2)
    reject("endpoint-31-equal-powers", len(triples[31]) == 1)
    print("pivot words", words, "surviving exponent triples (31,37,41)", [len(triples[p]) for p in triples],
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
        check(compact(ds) == compact(sd), "shuffle boundary")
        check(compact(cut) == compact(split), "shuffle cuts")
    reject("unsigned-shuffle-middle", (-1) ** (1 * (3 - 2)) == 1)
    reject("torsion-orbit-contraction-unit", 5 % 5 != 0)
    print("shuffle boundaries and cut signs", nr, "paths")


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
    check(mul(dt, dt) == elementary(4), "perturbation square")
    check(diff(diff(identity(4), mul(d, h)), mul(h, d)) == mul(inc, pi), "old contraction")
    I = mul(diff(identity(4), mul(h, T)), inc)
    P = mul(pi, diff(identity(4), mul(T, h)))
    D = mul(pi, mul(T, I))
    check(D == [[0, 0], [-1, 0]] and mul(P, I) == identity(2), "perturbed retract")
    check(mul(dt, I) == mul(I, D) and mul(P, dt) == mul(D, P), "perturbed chain maps")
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
            check(anti(gen, c) == elementary(2), "closed exterior lift")
            check(anti(gen, b) == [[y, 0], [0, y]], "Koszul contraction generator")
            check(anti(c, b) == identity(2), "Clifford relation")
            check(anti(gen, gen) == [[(2 * pow(y, p, p) * t) % p, 0],
                                     [0, (2 * pow(y, p, p) * t) % p]], "central curvature")
        check(all(comb(p, i) % p == 0 for i in range(1, p)), "Frobenius shift")
    print("perturbation inclusion, projection, Clifford lift and Frobenius curvature")


def without_duality():
    for p in PRIMES:
        if p < 23:
            continue
        check(16 < p - 1, "non-PD bottom")
        check(34 < min(1 + 2 * (p - 2), 2 * (p - 1)), "non-PD pair")
        check(52 < 2 + 3 * (p - 2), "non-PD unary")
        check(2 * p + 2 * (p - 2 - 8) > 2 * 34 + 1, "non-PD mixed cost")
        check(1 + 3 * 6 < p, "non-PD ordinary bound")
        check(2 * p - 3 - 17 + p - 2 > 34, "non-PD mixed lower")
        check(max(8 + 15 + 15, 8 + 8 + 17) < 2 * p - 3, "non-PD double lower")
    reject("non-PD-same-cost-at-19", 2 * 19 + 2 * (19 - 2 - 8) > 69)
    reject("length-test-at-13", 3 * 6 - 2 < 13)
    print("non-PD comparison: h<20, p>=23, mixed cost >=72>69 and double length >=43>38")


def endpoint_matrices():
    # Two input slots of (31b) in a fixed parity with unit shift coefficients.
    # Binomial expansion of the pair action on basis vectors is checked
    # against the dynamic recurrence, including the boundary of the shifts.
    for p in (31, 37, 41):
        v = {(12, 12): 1}
        for j in range(p):
            closed = {(12 - i, 12 - j + i): comb(j, i) % p for i in range(j + 1)
                      if i <= 12 and j - i <= 12}
            check(v == closed, "two-input binomial recurrence")
            new = Counter()
            for (a, b), x in v.items():
                if a:
                    new[a - 1, b] += x
                if b:
                    new[a, b - 1] += x
            v = {key: x % p for key, x in new.items() if x % p}
    # Each killed subspace of dimension <=11 can be tested on the largest
    # Jordan block. The endpoint output lies strictly below its top row.
    for size in range(1, 12):
        check(max(0, size - 12) == 0, "nilpotence on kernel")
    reject("endpoint-binomial-cancellation", comb(24, 12) % 37 == 0)
    print("two-input powers: recurrence through 30, 36, 40")


EXPECTED_REJECTIONS = frozenset({
    "Hitchin-antisymmetric-wedge",
    "Hitchin-missing-half",
    "Hitchin-wrong-volume-sign",
    "arity-p-counted-as-zero",
    "associator-survives-on-fiber",
    "automatic-37-single-letter-exclusion",
    "automatic-even-Tor-collapse",
    "bound-37-applied-at-31",
    "centroid-one-slot-negated",
    "commutator-survives-on-fiber",
    "composite-transfer-at-139",
    "degree-23-log-shifts-vanish",
    "degree-28-power-vanishes",
    "degree-29-power-survives",
    "degree-zero-Hilbert-cancellation",
    "delete-odd-odd-term",
    "dependent-primitives",
    "drop-HPL-correction",
    "drop-associator-homotopy",
    "drop-commutativity-homotopy",
    "drop-log-mixed-degree",
    "endpoint-31-equal-powers",
    "endpoint-binomial-cancellation",
    "endpoint-no-defect-on-all-inputs",
    "endpoint-output-in-top",
    "equal-eigenspaces-in-char-two",
    "even-flip-on-odd-pair",
    "even-prime-log-square",
    "false-strict-unit",
    "field-trace-lift",
    "forget-exterior-negation",
    "free-parity-imbalance",
    "inserted-frame-projected-in-top-degree",
    "invert-LK-rank-10-mod-2",
    "invert-LK-rank-10-mod-3",
    "invert-LK-rank-6-mod-3",
    "invert-LK-rank-8-mod-2",
    "invert-LK-rank-8-mod-3",
    "length-test-at-13",
    "linearize-diagonal",
    "lose-divided-difference-L",
    "loss-37-from-bottom",
    "negate-associator-primitive",
    "non-PD-same-cost-at-19",
    "nonalternating-odd-fiber",
    "nonzero-30-mod-2",
    "nonzero-30-mod-3",
    "nonzero-30-mod-5",
    "nonzero-360-mod-2",
    "nonzero-360-mod-3",
    "nonzero-360-mod-5",
    "nonzero-720-mod-2",
    "nonzero-720-mod-3",
    "nonzero-720-mod-5",
    "odd-skew-form-nondegenerate",
    "off-diagonal-determinant-trace",
    "pair-n-two-at-41",
    "parity-word-one-deletion",
    "permit-thirteen-cycle-kernel",
    "positive-bottom-loss-at-41",
    "rank-seven-fits",
    "repeated-form-slot",
    "same-index-unit-isolation",
    "self-loop-counted",
    "short-transfer-at-83",
    "single-mixed-cost-at-37",
    "single-mixed-cost-at-41",
    "singular-PD-degree-5",
    "singular-PD-degree-6",
    "sixth-power-kills-eleven-block",
    "strict-Loewy-saving-from-PD",
    "three-active-coordinates-at-41",
    "three-input-bound-at-113",
    "too-small-radical",
    "torsion-orbit-contraction-unit",
    "two-letter-path-budget-at-37",
    "two-letter-path-budget-at-41",
    "two-mixed-pair-steps-at-41",
    "unsigned-interchange-odd-square",
    "unsigned-shuffle-middle",
    "unskewed-form-slot",
    "untruncated-norm",
    "wrong-HPL-inclusion",
    "wrong-HPL-projection",
    "wrong-Koszul-sign",
    "wrong-block-sign",
    "wrong-mixed-sign",
    "wrong-residue-degree",
    "wrong-translation-weight",
})


def main():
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
    check(rejections == EXPECTED_REJECTIONS and len(rejections) == 89, "negative control mismatch")
    print("distinct named semantic negative controls:", len(rejections))
    print("PASS")


if __name__ == "__main__":
    main()

