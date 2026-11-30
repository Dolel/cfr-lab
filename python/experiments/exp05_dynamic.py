"""Experiment 5 — robustness over a panel of player profiles, in long matches, in both modes.

Bots ("max" mode): equilibrium, best-response (to the learned model), DBR, CS-RNR (confirmed
deviations, stepped trust, certificate eps_max = 0.05 per game), portfolio + Exp3.
Bots ("difficulty" mode): target bot payoff -0.2 per game (human wins ~60%), symmetric vs
asymmetric easing. Opponents: static profiles, adaptive best response (knows the bot's current
strategy every 100 games), drifting (doubter <-> credulous every 500 games), teach-then-exploit
(credulous for 1000 games, then adaptive BR), sandbagger (random for 1000 games, then adaptive BR).
Game: Dice Duel 3 sides; 2000 games per match; models and re-solves every 100 games; 2 seeds.
Usage: python -I experiments/exp05_dynamic.py <out.json> [jobs]
"""
import json, os, sys
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfrlab.games import DiceDuel
from cfrlab.adapt import (solve, all_infosets, profile, materialize, EquilibriumAgent, BRAgent, DBRAgent,
                          CSRNRAgent, PortfolioAgent, DifficultyAgent, StaticOpponent, AdaptiveOpponent,
                          SwitchingOpponent, DriftingOpponent, run_match, restricted_response)
from cfrlab.evaluate import expected_value

N_GAMES, EVERY, SEEDS = 2000, 100, 2
STATIC = ["equilibrium", "doubter", "credulous", "bluffer", "honest", "random"]


def setup():
    g = DiceDuel(3)
    eq = solve(g, 400)
    infos = all_infosets(g)
    uniform = {I: [1.0 / len(A)] * len(A) for I, (p, A) in infos.items()}
    v0 = expected_value(g, eq, eq, 0)
    fns = {p: profile(g, eq, p) for p in STATIC}
    return g, eq, infos, uniform, v0, fns


def make_bot(name, g, eq, uniform, v0, fns, seed):
    if name == "equilibrium": return EquilibriumAgent(g, eq)
    if name == "best-response": return BRAgent(g, eq, every=EVERY)
    if name == "dbr": return DBRAgent(g, eq, every=EVERY)
    if name == "cs-rnr": return CSRNRAgent(g, eq, v0, eps_max=0.05, every=EVERY)
    if name == "portfolio-exp3":
        arms = [eq] + [restricted_response(g, fns[p], 0.5) for p in ("doubter", "credulous", "bluffer", "honest")]
        return PortfolioAgent(g, eq, arms, gamma=0.1, seed=seed)
    if name == "difficulty-sym": return DifficultyAgent(g, eq, uniform, target=-0.2, asymmetric=False, every=EVERY)
    if name == "difficulty-asym": return DifficultyAgent(g, eq, uniform, target=-0.2, asymmetric=True, every=EVERY)


def make_opp(name, g, eq, fns):
    if name in fns: return StaticOpponent(fns[name], name)
    if name == "adaptive-br": return AdaptiveOpponent(g, eq, every=EVERY)
    if name == "drifting": return DriftingOpponent([fns["doubter"], fns["credulous"]], 500)
    if name == "teach-then-exploit": return SwitchingOpponent(g, fns["credulous"], "br", 1000, name, EVERY)
    if name == "sandbagger": return SwitchingOpponent(g, fns["random"], "br", 1000, name, EVERY)


MAX_BOTS = ["equilibrium", "best-response", "dbr", "cs-rnr", "portfolio-exp3"]
MAX_OPPS = STATIC + ["adaptive-br", "drifting", "teach-then-exploit"]
DIFF_BOTS = ["difficulty-sym", "difficulty-asym"]
DIFF_OPPS = ["equilibrium", "credulous", "random", "adaptive-br", "sandbagger"]


def job(args):
    bot_name, opp_name, seed = args
    g, eq, infos, uniform, v0, fns = setup()
    bot = make_bot(bot_name, g, eq, uniform, v0, fns, seed)
    opp = make_opp(opp_name, g, eq, fns)
    curve = run_match(g, bot, opp, N_GAMES, seed=7000 + seed, record_every=EVERY)
    extra = {}
    if isinstance(bot, CSRNRAgent): extra["levels"] = bot.log
    if isinstance(bot, DifficultyAgent): extra["final_w"] = bot.w
    print(bot_name, opp_name, seed, "mean", round(sum(x for _, x in curve) / len(curve), 3), flush=True)
    return {"bot": bot_name, "opp": opp_name, "seed": seed, "curve": curve, **extra}


def main(out, jobs):
    tasks = [(b, o, s) for b in MAX_BOTS for o in MAX_OPPS for s in range(SEEDS)]
    tasks += [(b, o, s) for b in DIFF_BOTS for o in DIFF_OPPS for s in range(SEEDS)]
    with Pool(jobs) as pool:
        res = list(pool.imap_unordered(job, tasks))
    json.dump(res, open(out, "w"))


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 2)
