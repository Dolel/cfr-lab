"""cfr-lab solvers — tabular CFR family and Monte Carlo CFR on the games.py interface.

Variants (wiki: cfr-variants-comparison):
  cfr   : vanilla CFR, alternating updates, uniform averaging
  cfr+  : regret-matching+ (cumulative regrets clipped at 0 after each pass), average weight t**avg_power
  lcfr  : linear CFR (regrets and average contributions weighted by t)
  dcfr  : discounted CFR (alpha, beta, gamma)
  es    : external-sampling MCCFR      os : outcome-sampling MCCFR (epsilon exploration)
All solvers count node visits ("nodes touched") so methods can be compared fairly.
"""
import random
from .games import CHANCE


def regret_matching(r):
    pos = [x if x > 0 else 0.0 for x in r]
    s = sum(pos)
    n = len(r)
    return [x / s for x in pos] if s > 0 else [1.0 / n] * n


class Tabular:
    def __init__(self, game, variant="cfr+", avg_power=1, alpha=1.5, beta=0.0, gamma=2.0):
        self.g, self.v = game, variant
        self.avg_power, self.a, self.b, self.c = avg_power, alpha, beta, gamma
        self.R, self.S = {}, {}
        self.owner = {}
        self.nodes = 0
        self.t = 0

    # ---------------------------------------------------------------- strategies
    def _tables(self, I, n):
        r = self.R.get(I)
        if r is None:
            r = [0.0] * n; self.R[I] = r; self.S[I] = [0.0] * n
        return r

    def current(self):
        return {I: regret_matching(r) for I, r in self.R.items()}

    def average(self):
        out = {}
        for I, s in self.S.items():
            tot = sum(s)
            out[I] = [x / tot for x in s] if tot > 0 else [1.0 / len(s)] * len(s)
        return out

    # ---------------------------------------------------------------- one pass
    def _weight(self, t):
        if self.v == "cfr+": return float(t) ** self.avg_power
        if self.v == "lcfr": return float(t)
        return 1.0                                                   # cfr; dcfr discounts S instead

    def _cfr(self, h, i, pi_i, pi_o, w, delta):
        g = self.g
        self.nodes += 1
        if g.is_terminal(h): return g.utility(h, i)
        p = g.player(h)
        if p == CHANCE:
            return sum(q * self._cfr(h + (o,), i, pi_i, pi_o * q, w, delta) for o, q in g.chance_outcomes(h))
        A = g.actions(h); I = g.infoset(h)
        self.owner[I] = p
        sigma = regret_matching(self._tables(I, len(A)))
        v_a = [0.0] * len(A)
        v = 0.0
        for k, a in enumerate(A):
            # no pruning: off-path information sets still need their average-strategy updates
            if p == i:
                v_a[k] = self._cfr(h + (a,), i, pi_i * sigma[k], pi_o, w, delta)
            else:
                v_a[k] = self._cfr(h + (a,), i, pi_i, pi_o * sigma[k], w, delta)
            v += sigma[k] * v_a[k]
        if p == i:
            d = delta.get(I)
            if d is None: d = [0.0] * len(A); delta[I] = d
            S = self.S[I]
            for k in range(len(A)):
                d[k] += pi_o * (v_a[k] - v)
                S[k] += w * pi_i * sigma[k]
        return v

    def iterate(self):
        self.t += 1
        t = self.t
        for i in (0, 1):
            delta = {}
            w = self._weight(t)
            self._cfr(self.g.initial(), i, 1.0, 1.0, w, delta)
            for I, d in delta.items():
                r = self.R[I]
                if self.v == "lcfr":
                    for k in range(len(r)): r[k] += t * d[k]
                else:
                    for k in range(len(r)): r[k] += d[k]
                if self.v == "cfr+":
                    for k in range(len(r)):
                        if r[k] < 0: r[k] = 0.0
            if self.v == "dcfr":
                pa = t ** self.a / (t ** self.a + 1)
                pb = t ** self.b / (t ** self.b + 1)
                pg = (t / (t + 1)) ** self.c
                for I, r in self.R.items():
                    if self.owner.get(I) != i: continue
                    for k in range(len(r)): r[k] *= pa if r[k] > 0 else pb
                    s = self.S[I]
                    for k in range(len(s)): s[k] *= pg

    def run(self, T, callback=None, every=None):
        for _ in range(T):
            self.iterate()
            if callback and every and self.t in every: callback(self)
        return self.average()


class MCCFR(Tabular):
    """External (scheme='es') or outcome (scheme='os') sampling MCCFR (Lanctot et al. 2009)."""
    def __init__(self, game, scheme="es", eps=0.6, seed=0):
        super().__init__(game, "cfr")
        self.scheme, self.eps = scheme, eps
        self.rng = random.Random(seed)

    def _pick(self, probs):
        r, acc = self.rng.random(), 0.0
        for k, p in enumerate(probs):
            acc += p
            if r < acc: return k
        return len(probs) - 1

    def _es(self, h, i):
        g = self.g
        self.nodes += 1
        if g.is_terminal(h): return g.utility(h, i)
        p = g.player(h)
        if p == CHANCE:
            outs = g.chance_outcomes(h)
            return self._es(h + (outs[self._pick([q for _, q in outs])][0],), i)
        A = g.actions(h); I = g.infoset(h)
        self.owner[I] = p
        sigma = regret_matching(self._tables(I, len(A)))
        if p != i:
            S = self.S[I]
            for k in range(len(A)): S[k] += sigma[k]
            return self._es(h + (A[self._pick(sigma)],), i)
        v_a = [self._es(h + (a,), i) for a in A]
        v = sum(s * x for s, x in zip(sigma, v_a))
        R = self.R[I]
        for k in range(len(A)): R[k] += v_a[k] - v
        return v

    def _os(self, h, i, pi_i, pi_o, s):
        g = self.g
        self.nodes += 1
        if g.is_terminal(h): return g.utility(h, i) / s, 1.0
        p = g.player(h)
        if p == CHANCE:
            outs = g.chance_outcomes(h)
            k = self._pick([q for _, q in outs]); o, q = outs[k]
            return self._os(h + (o,), i, pi_i, pi_o * q, s * q)
        A = g.actions(h); I = g.infoset(h); n = len(A)
        self.owner[I] = p
        sigma = regret_matching(self._tables(I, n))
        probs = [self.eps / n + (1 - self.eps) * x for x in sigma] if p == i else sigma
        k = self._pick(probs)
        if p == i:
            u, tail = self._os(h + (A[k],), i, pi_i * sigma[k], pi_o, s * probs[k])
            W = u * pi_o
            R = self.R[I]
            for j in range(n):
                R[j] += W * tail * (1 - sigma[k]) if j == k else -W * tail * sigma[k]
        else:
            u, tail = self._os(h + (A[k],), i, pi_i, pi_o * sigma[k], s * probs[k])
            S = self.S[I]
            for j in range(n): S[j] += pi_o / s * sigma[j]
        return u, tail * sigma[k]

    def iterate(self):
        self.t += 1
        for i in (0, 1):
            if self.scheme == "es": self._es(self.g.initial(), i)
            else: self._os(self.g.initial(), i, 1.0, 1.0, 1.0)
