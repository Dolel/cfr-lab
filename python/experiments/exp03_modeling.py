"""Experiment 3 — identifying an opponent's tendencies in Dice Duel (4 sides).

Hypotheses: an equilibrium-anchored Dirichlet model estimates the opponent better than raw
frequencies with few games; naive repeated significance tests inflate false alarms against an
equilibrium player, a union-bound ("anytime") test does not; real deviations are detected within a
few hundred games. The bot plays the equilibrium and alternates seats; dice are revealed after each
game, so every opponent decision is attributable to its information set (no censoring in this game).
Usage: python -I experiments/exp03_modeling.py <out.json>
"""
import json, os, random, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfrlab.games import DiceDuel, CHANCE
from cfrlab.adapt import (solve, all_infosets, play, decisions_of, profile, DirichletModel, DeviationTests)
from cfrlab.evaluate import as_fn

PROFILES = ["equilibrium", "doubter", "credulous", "bluffer", "honest", "random"]
SIZES = [25, 50, 100, 200, 400, 800, 1600]


def opp_reach(game, bot, opp_fn):
    """Probability that the opponent faces each of its information sets (bot alternates seats)."""
    w = {}
    for seat in (0, 1):
        fs = [as_fn(bot), opp_fn] if seat == 0 else [opp_fn, as_fn(bot)]
        opp = 1 - seat

        def walk(h, pr):
            if game.is_terminal(h) or pr == 0: return
            p = game.player(h)
            if p == CHANCE:
                for o, q in game.chance_outcomes(h): walk(h + (o,), pr * q)
                return
            A = game.actions(h); I = game.infoset(h)
            sig = fs[p](I, A)
            if p == opp: w[I] = w.get(I, 0.0) + 0.5 * pr
            for k, a in enumerate(A):
                if sig[k] > 0: walk(h + (a,), pr * sig[k])
        walk(game.initial(), 1.0)
    return w


def model_error(model_fn, true_fn, weights, infos):
    tot = sum(weights.values())
    err = 0.0
    for I, wt in weights.items():
        A = infos[I][1]
        err += wt * sum(abs(x - y) for x, y in zip(model_fn(I, A), true_fn(I, A)))
    return err / tot


def main(out):
    g = DiceDuel(4)
    eq = solve(g, 400)
    infos = all_infosets(g)
    uniform = {I: [1.0 / len(A)] * len(A) for I, (p, A) in infos.items()}
    res = {"estimation": [], "detection": []}
    # --- estimation error (10 seeds)
    for prof in PROFILES:
        fn = profile(g, eq, prof)
        weights = opp_reach(g, eq, fn)
        for seed in range(10):
            rng = random.Random(1000 + seed)
            models = {"raw": DirichletModel(uniform, N=1e-9), "uniform-prior": DirichletModel(uniform, N=2.0),
                      "eq-prior-N2": DirichletModel(eq, N=2.0), "eq-prior-N5": DirichletModel(eq, N=5.0),
                      "eq-prior-N20": DirichletModel(eq, N=20.0)}
            played = 0
            for n in SIZES:
                while played < n:
                    seat = played % 2
                    h, _ = play(g, as_fn(eq), fn, rng) if seat == 0 else play(g, fn, as_fn(eq), rng)
                    for I, k in decisions_of(g, h, 1 - seat):
                        for m in models.values(): m.observe(I, k, len(infos[I][1]))
                    played += 1
                for name, m in models.items():
                    res["estimation"].append({"profile": prof, "seed": seed, "games": n, "estimator": name,
                                              "l1": model_error(m.as_fn(), fn, weights, infos)})
        print("estimation done", prof, flush=True)
    # --- detection: checks every 25 games up to 1600 (K = 64), 100 seeds per profile
    for prof in PROFILES:
        fn = profile(g, eq, prof)
        for seed in range(100):
            rng = random.Random(5000 + seed)
            tests = DeviationTests(g, eq, alpha=0.05, K=64)
            first = {"naive": None, "anytime": None}
            for n in range(1, 1601):
                seat = (n - 1) % 2
                h, _ = play(g, as_fn(eq), fn, rng) if seat == 0 else play(g, fn, as_fn(eq), rng)
                for I, k in decisions_of(g, h, 1 - seat):
                    tests.observe(I, infos[I][1], k)
                if n % 25 == 0:
                    for mode in first:
                        if first[mode] is None and tests.flagged(anytime=(mode == "anytime")):
                            first[mode] = n
            res["detection"].append({"profile": prof, "seed": seed, "first_naive": first["naive"],
                                     "first_anytime": first["anytime"]})
        print("detection done", prof, flush=True)
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main(sys.argv[1])
