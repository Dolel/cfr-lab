"""Experiment 5b — difficulty mode with the fixes suggested by Experiment 5 (wider strength family
down to an anti-best-response, result-based hardening, discounted model). Same opponents, game,
match length and seeds as the difficulty part of Experiment 5.
Usage: python -I experiments/exp05b_difficulty_v2.py <out.json> [jobs]
"""
import json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cfrlab.adapt import DifficultyAgentV2, run_match
from exp05_dynamic import setup, make_opp, N_GAMES, EVERY, SEEDS

LAM = float(os.environ.get("LAM", "0.8"))
OPPS = ["equilibrium", "credulous", "random", "adaptive-br", "sandbagger"]


def job(args):
    opp_name, seed = args
    g, eq, infos, uniform, v0, fns = setup()
    bot = DifficultyAgentV2(g, eq, uniform, target=-0.2, every=EVERY, lam=LAM)
    curve = run_match(g, bot, make_opp(opp_name, g, eq, fns), N_GAMES, seed=7000 + seed, record_every=EVERY)
    print(opp_name, seed, "mean", round(sum(x for _, x in curve) / len(curve), 3), "w", bot.w, flush=True)
    return {"bot": "difficulty-v2", "lam": LAM, "opp": opp_name, "seed": seed, "curve": curve, "final_w": bot.w}


if __name__ == "__main__":
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 2) as pool:
        res = list(pool.imap_unordered(job, [(o, s) for o in OPPS for s in range(SEEDS)]))
    json.dump(res, open(sys.argv[1], "w"))
