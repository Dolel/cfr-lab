"""cfr-lab core tests. Run: python -I tests/test_core.py   (from cfr-lab/python)"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfrlab.games import OneCardBluff, Kuhn, DiceDuel, RestrictedGame, DBRGame, CHANCE
from cfrlab.solvers import Tabular, MCCFR
from cfrlab.evaluate import nash_conv, expected_value, best_response, count_infosets


def close(a, b, tol): assert abs(a - b) <= tol, (a, b)


def test_toy_analytic_equilibrium():
    g = OneCardBluff()
    eq = {"H": [1.0, 0.0], "L": [1 / 3, 2 / 3], "b": [2 / 3, 1 / 3]}
    close(nash_conv(g, eq), 0.0, 1e-12)
    close(expected_value(g, eq, eq), 1 / 3, 1e-12)


def test_kuhn_value_and_convergence():
    g = Kuhn()
    st = Tabular(g, "cfr+").run(1500)
    assert nash_conv(g, st) < 1e-3
    close(expected_value(g, st, st), -1 / 18, 1e-3)


def test_dice_rules():
    g = DiceDuel(4)
    # P1 claims "one 3" (index 2), P2 doubts. Dice (3, 1): claim true -> doubter (P2) loses.
    h = ((3, 1), 2, "D")
    assert g.is_terminal(h) and g.utility(h, 0) == 1 and g.utility(h, 1) == -1
    # P1 claims "two 4s" (index 7), P2 doubts. Dice (4, 2): false -> claimant P1 loses.
    h = ((4, 2), 7, "D")
    assert g.utility(h, 0) == -1
    # P1 "one 2" (1), P2 "two 2s" (5), P1 doubts. Dice (2, 2): true -> doubter P1 loses.
    h = ((2, 2), 1, 5, "D")
    assert g.utility(h, 0) == -1 and g.utility(h, 1) == 1
    # opening must be a claim; after the top claim only "D" remains
    assert "D" not in g.actions(((1, 1),))
    assert g.actions(((1, 1), 7)) == ("D",)


def test_dice_infoset_hides_opponent_die():
    g = DiceDuel(4)
    assert g.infoset(((2, 1), 3)) == g.infoset(((4, 1), 3))        # P2 to act: own die 1, P1's die hidden
    assert g.infoset(((2, 1),)) != g.infoset(((3, 1),))            # P1 sees own die


def test_restricted_responses():
    g = OneCardBluff()
    fold = lambda I, A: [0.0, 1.0]
    # p = 0: restricted response is an equilibrium
    st = Tabular(RestrictedGame(g, 1, fold, 0.0), "cfr+").run(2000)
    s0 = {I: s for I, s in st.items() if not I.startswith("free:")}
    close(s0["L"][0], 1 / 3, 0.01)
    # p = 0.5 > 1/3: always bluff (closed form threshold p* = 1/3)
    st = Tabular(RestrictedGame(g, 1, fold, 0.5), "cfr+").run(2000)
    close(st["L"][0], 1.0, 0.01)
    # DBR with zero confidence everywhere = equilibrium
    st = Tabular(DBRGame(g, 1, fold, lambda I: 0.0), "cfr+").run(2000)
    close(st["L"][0], 1 / 3, 0.01)
    # DBR with full confidence = best response (always bluff with Low)
    st = Tabular(DBRGame(g, 1, fold, lambda I: 1.0), "cfr+").run(2000)
    close(st["L"][0], 1.0, 0.01)


def test_variants_and_mccfr_converge():
    g = Kuhn()
    for v in ("cfr", "lcfr", "dcfr"):
        assert nash_conv(g, Tabular(g, v).run(1500)) < 5e-3, v
    assert nash_conv(g, Tabular(g, "cfr+", avg_power=2).run(1500)) < 5e-3
    assert nash_conv(g, MCCFR(g, "es", seed=1).run(20000)) < 2e-2
    assert nash_conv(g, MCCFR(g, "os", seed=1).run(100000)) < 3e-2


def test_best_response_is_exact_on_toy():
    g = OneCardBluff()
    calls = {"b": [1.0, 0.0]}                                      # P2 always calls
    v, br = best_response(g, 0, calls)
    close(v, 0.5, 1e-12)                                           # never bluff: 1/2 (2 - 1)
    assert br["L"] == [0.0, 1.0]


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f(); print("ok", name)
