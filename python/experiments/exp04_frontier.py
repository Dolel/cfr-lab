"""Experiment 4 — equilibrium + learned opponent model: gain vs exploitability frontier.

Hypothesis (revised H2): with a model LEARNED from n games, restricted responses (RNR, DBR) dominate
the best response and a linear blend on the gain-exploitability plane; DBR handles small n best.
Protocol: Dice Duel 3 sides (main grid) and 4 sides (check); the bot plays the equilibrium for n
games (alternating seats) to learn an equilibrium-anchored Dirichlet model (N = 5); then each method
builds a strategy; we compute its TRUE expected gain against the real profile and its exact
exploitability (both averaged over seats). Oracle = best response to the true profile.
Usage: python -I experiments/exp04_frontier.py <sides> <out.json> [jobs]
"""
import json, os, random, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfrlab.games import DiceDuel
from cfrlab.adapt import (solve, all_infosets, play, decisions_of, profile, DirichletModel, blend,
                          seat_values, bot_exploitability, restricted_response, data_biased_response,
                          best_response_both)
from cfrlab.evaluate import as_fn, expected_value

PROFILES = ["doubter", "credulous", "bluffer", "honest", "random"]


def job(args):
    sides, prof, n, seed, eq = args
    g = DiceDuel(sides)
    infos = all_infosets(g)
    v0 = expected_value(g, eq, eq, 0)
    fn = profile(g, eq, prof)
    rng = random.Random(100 * seed + n)
    model = DirichletModel(eq, N=5.0)
    for k in range(n):
        seat = k % 2
        h, _ = play(g, as_fn(eq), fn, rng) if seat == 0 else play(g, fn, as_fn(eq), rng)
        for I, a in decisions_of(g, h, 1 - seat): model.observe(I, a, len(infos[I][1]))
    m = model.as_fn()
    br = best_response_both(g, m)
    cands = {"equilibrium": eq, "best-response": br, "blend-0.5": blend(eq, br, 0.5)}
    for p in (0.25, 0.5, 0.75): cands[f"rnr-{p}"] = restricted_response(g, m, p)
    cands["dbr-s10"] = data_biased_response(g, model, 10.0)
    if n == max(NS[sides]) and seed == 0: cands["oracle-br"] = best_response_both(g, fn)
    rows = []
    for name, s in cands.items():
        rows.append({"sides": sides, "profile": prof, "games": n, "seed": seed, "method": name,
                     "gain": seat_values(g, s, fn), "exploitability": bot_exploitability(g, s, v0)})
    return rows


NS = {3: [30, 100, 300, 1000], 4: [1000]}
SEEDS = {3: 3, 4: 1}
PROF = {3: PROFILES, 4: ["doubter", "bluffer"]}


def main(sides, out, jobs):
    g = DiceDuel(sides)
    eq = solve(g, 400)
    tasks = [(sides, p, n, sd, eq) for p in PROF[sides] for n in NS[sides] for sd in range(SEEDS[sides])]
    with Pool(jobs) as pool:
        res = [r for rows in pool.imap_unordered(job, tasks) for r in rows]
    json.dump(res, open(out, "w"))
    print("rows", len(res))


if __name__ == "__main__":
    main(int(sys.argv[1]), sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 2)
