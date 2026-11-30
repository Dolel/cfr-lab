"""Experiment 1 — vanilla CFR convergence on the toy game, Kuhn poker and Dice Duel (4 sides).

Hypothesis (sources): the average strategy converges to equilibrium at least as fast as O(1/sqrt(T));
the current strategy does not converge. Protocol: vanilla CFR (alternating updates), NashConv of
average and current strategies at T = 2^k; log-log slope fitted on the second half of the
checkpoints; recovered equilibrium quantities. Deterministic (no randomness).
Usage: python -I experiments/exp01_convergence.py <out.json>
"""
import json, math, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfrlab.games import OneCardBluff, Kuhn, DiceDuel
from cfrlab.solvers import Tabular
from cfrlab.evaluate import nash_conv, expected_value

PLAN = [(OneCardBluff(), 14), (Kuhn(), 14), (DiceDuel(4), 12)]


def slope(points):
    xs = [math.log(t) for t, _ in points]; ys = [math.log(max(e, 1e-15)) for _, e in points]
    n = len(xs); mx, my = sum(xs) / n, sum(ys) / n
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sum((x - mx) ** 2 for x in xs)


def main(out):
    results = {}
    for g, kmax in PLAN:
        s = Tabular(g, "cfr")
        rows = []
        t0 = time.process_time()
        checkpoints = {2 ** k for k in range(0, kmax + 1)}
        while s.t < 2 ** kmax:
            s.iterate()
            if s.t in checkpoints:
                avg, cur = s.average(), s.current()
                rows.append({"T": s.t, "nashconv_avg": nash_conv(g, avg), "nashconv_cur": nash_conv(g, cur),
                             "cpu_s": time.process_time() - t0, "nodes": s.nodes})
                print(g.name, rows[-1], flush=True)
        half = [r for r in rows if r["T"] >= 2 ** (kmax // 2)]
        avg = s.average()
        res = {"rows": rows,
               "slope_avg": slope([(r["T"], r["nashconv_avg"]) for r in half]),
               "slope_cur": slope([(r["T"], r["nashconv_cur"]) for r in half]),
               "value_p1": expected_value(g, avg, avg)}
        if g.name == "bluff": res["bluff_L"] = avg["L"][0]; res["call_b"] = avg["b"][0]
        results[g.name] = res
        print(g.name, "slopes", res["slope_avg"], res["slope_cur"], "value", res["value_p1"], flush=True)
    json.dump(results, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
