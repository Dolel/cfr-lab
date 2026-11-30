"""Experiment 2 — CFR vs CFR+ (avg weight t and t^2) vs LCFR vs DCFR vs ES-/OS-MCCFR.

Hypotheses (sources): CFR+ and DCFR beat CFR per iteration; MCCFR wins per node/second as games
grow; no sampling scheme dominates. Protocol: equal budgets of nodes touched; NashConv of the
average strategy at node checkpoints 2^k; MCCFR over 5 seeds (mean, min, max).
Usage: python -I experiments/exp02_variants.py <game: kuhn|dice4|dice6> <out.json> [jobs]
"""
import json, os, sys, time
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfrlab.games import Kuhn, DiceDuel
from cfrlab.solvers import Tabular, MCCFR
from cfrlab.evaluate import nash_conv

GAMES = {"kuhn": (Kuhn, {}, 21), "dice4": (DiceDuel, {"sides": 4}, 24), "dice6": (DiceDuel, {"sides": 6}, 25)}
METHODS = {
    "kuhn": ["cfr", "cfr+", "cfr+t2", "lcfr", "dcfr", "es", "os0.1", "os0.3", "os0.6"],
    "dice4": ["cfr", "cfr+", "cfr+t2", "lcfr", "dcfr", "es", "os0.1", "os0.3", "os0.6"],
    "dice6": ["cfr+", "dcfr", "es"],
}
SEEDS = {"kuhn": 5, "dice4": 5, "dice6": 1}


def make(game, method, seed):
    if method == "cfr+t2": return Tabular(game, "cfr+", avg_power=2)
    if method == "es": return MCCFR(game, "es", seed=seed)
    if method.startswith("os"): return MCCFR(game, "os", eps=float(method[2:]), seed=seed)
    return Tabular(game, method)


def run_one(args):
    gname, method, seed = args
    cls, kw, kmax = GAMES[gname]
    game = cls(**kw)
    s = make(game, method, seed)
    rows, nxt = [], 2 ** 14
    t0 = time.process_time()
    while s.nodes < 2 ** kmax:
        s.iterate()
        if s.nodes >= nxt:
            rows.append({"nodes": s.nodes, "iters": s.t, "cpu_s": time.process_time() - t0,
                         "nashconv": nash_conv(game, s.average())})
            while nxt <= s.nodes: nxt *= 2
    return {"game": gname, "method": method, "seed": seed, "rows": rows}


def main(gname, out, jobs):
    tasks = []
    for m in METHODS[gname]:
        seeds = range(SEEDS[gname]) if (m == "es" or m.startswith("os")) else [0]
        tasks += [(gname, m, sd) for sd in seeds]
    with Pool(jobs) as pool:
        res = pool.map(run_one, tasks, chunksize=1)
    for r in res:
        last = r["rows"][-1]
        print(r["method"], r["seed"], "final nodes", last["nodes"], "iters", last["iters"],
              "nashconv", round(last["nashconv"], 6), "cpu", round(last["cpu_s"], 1), flush=True)
    json.dump(res, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
