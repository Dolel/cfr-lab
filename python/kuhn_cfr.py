"""cfr-lab / Experiment 6a — Python twin of luau/kuhn_cfr.luau (same algorithm, same structure).

CFR+ on Kuhn poker: vanilla traversal over the 6 deals, alternating updates, regrets buffered per
pass and clipped after it (RM+), linear averaging. Also provides exact exploitability (NashConv)
and the game value of an average strategy, used to check the Luau output.

Usage:
  python -I kuhn_cfr.py run <iterations>          -> timing + strategy (same format as Luau)
  python -I kuhn_cfr.py check <strategy_file>     -> NashConv and P1 value of a STRAT dump
"""
import sys, time, itertools

RANK = {"J": 0, "Q": 1, "K": 2}
DEALS = [(a, b) for a, b in itertools.permutations("JQK", 2)]
TERMINAL = {"pp", "bb", "bp", "pbb", "pbp"}


def utility0(h, c0, c1):
    win = 1 if RANK[c0] > RANK[c1] else -1
    if h == "pp": return win
    if h in ("bb", "pbb"): return 2 * win
    if h == "bp": return 1
    return -1  # pbp


def train(T):
    R, S = {}, {}

    def strategy(I):
        r = R.setdefault(I, [0.0, 0.0]); S.setdefault(I, [0.0, 0.0])
        a, b = max(r[0], 0.0), max(r[1], 0.0)
        s = a + b
        return (a / s, b / s) if s > 0 else (0.5, 0.5)

    def cfr(c0, c1, h, i, pi_i, pi_o, t, delta):
        if h in TERMINAL:
            u = utility0(h, c0, c1)
            return u if i == 0 else -u
        p = len(h) % 2
        I = (c0 if p == 0 else c1) + h
        sp, sb = strategy(I)
        if p == i:
            vp = cfr(c0, c1, h + "p", i, pi_i * sp, pi_o, t, delta)
            vb = cfr(c0, c1, h + "b", i, pi_i * sb, pi_o, t, delta)
        else:
            vp = cfr(c0, c1, h + "p", i, pi_i, pi_o * sp, t, delta)
            vb = cfr(c0, c1, h + "b", i, pi_i, pi_o * sb, t, delta)
        v = sp * vp + sb * vb
        if p == i:
            d = delta.setdefault(I, [0.0, 0.0])
            d[0] += pi_o * (vp - v); d[1] += pi_o * (vb - v)
            s = S[I]; s[0] += t * pi_i * sp; s[1] += t * pi_i * sb
        return v

    t0 = time.process_time()
    for t in range(1, T + 1):
        for i in (0, 1):
            delta = {}
            for c0, c1 in DEALS:
                cfr(c0, c1, "", i, 1.0, 1 / 6, t, delta)
            for I, d in delta.items():
                r = R[I]; r[0] = max(r[0] + d[0], 0.0); r[1] = max(r[1] + d[1], 0.0)
    elapsed = time.process_time() - t0
    avg = {I: (s[0] / sum(s), s[1] / sum(s)) for I, s in S.items() if sum(s) > 0}
    return elapsed, avg


def value(avg, h="", c0=None, c1=None):
    """P1 expected value of the profile `avg` (both players' average strategies)."""
    if c0 is None:
        return sum(value(avg, "", a, b) for a, b in DEALS) / 6
    if h in TERMINAL: return utility0(h, c0, c1)
    p = len(h) % 2
    sp, sb = avg.get((c0 if p == 0 else c1) + h, (0.5, 0.5))
    return sp * value(avg, h + "p", c0, c1) + sb * value(avg, h + "b", c0, c1)


def best_response_value(avg, i):
    """Exact best-response value for player i against the other player's `avg` (per information set)."""
    infos = {}

    def collect(h, c0, c1, reach):
        if h in TERMINAL: return
        p = len(h) % 2
        I = (c0 if p == 0 else c1) + h
        if p == i:
            infos.setdefault(I, []).append((h, c0, c1, reach))
            collect(h + "p", c0, c1, reach); collect(h + "b", c0, c1, reach)
        else:
            sp, sb = avg.get(I, (0.5, 0.5))
            collect(h + "p", c0, c1, reach * sp); collect(h + "b", c0, c1, reach * sb)

    for c0, c1 in DEALS: collect("", c0, c1, 1 / 6)
    choice = {}

    def val(h, c0, c1):  # value for player i below h, given BR choices for deeper infosets
        if h in TERMINAL:
            u = utility0(h, c0, c1); return u if i == 0 else -u
        p = len(h) % 2
        I = (c0 if p == 0 else c1) + h
        if p == i:
            if I not in choice:
                best = max(("p", "b"), key=lambda a: sum(r * val(hh + a, x, y) for hh, x, y, r in infos[I]))
                choice[I] = best
            return val(h + choice[I], c0, c1)
        sp, sb = avg.get(I, (0.5, 0.5))
        return sp * val(h + "p", c0, c1) + sb * val(h + "b", c0, c1)

    return sum(val("", a, b) for a, b in DEALS) / 6


def nash_conv(avg):
    return best_response_value(avg, 0) + best_response_value(avg, 1)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        T = int(sys.argv[2])
        el, avg = train(T)
        print(f"ITER {T} SECONDS {el:.4f} PER_ITER_US {el / T * 1e6:.2f}")
        for I, (a, b) in sorted(avg.items()): print(f"STRAT {I} {a:.6f} {b:.6f}")
    elif sys.argv[1] == "check":
        avg = {}
        for line in open(sys.argv[2]):
            if line.startswith("STRAT"):
                _, I, a, b = line.split(); avg[I] = (float(a), float(b))
        print(f"NASHCONV {nash_conv(avg):.6f} VALUE_P1 {value(avg):.6f} (theory -1/18 = {-1/18:.6f})")
