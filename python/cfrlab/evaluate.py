"""cfr-lab evaluation — exact best responses, NashConv, expected values (wiki: exploitability).

Strategies are dicts {infoset: [probabilities]} or callables f(I, actions) -> probabilities.
Missing information sets default to uniform.
"""
from .games import CHANCE


def as_fn(strat):
    if callable(strat): return strat
    return lambda I, A: strat.get(I) or [1.0 / len(A)] * len(A)


def expected_value(game, s0, s1, i=0):
    """Expected utility of player i when player 0 plays s0 and player 1 plays s1."""
    f = (as_fn(s0), as_fn(s1))
    memo = {}

    def val(h):
        if game.is_terminal(h): return game.utility(h, i)
        p = game.player(h)
        if p == CHANCE: return sum(q * val(h + (o,)) for o, q in game.chance_outcomes(h))
        A = game.actions(h)
        sig = f[p](game.infoset(h), A)
        return sum(sig[k] * val(h + (a,)) for k, a in enumerate(A) if sig[k] > 0)
    return val(game.initial())


def best_response(game, i, strat_other):
    """Exact best response of player i to the other player's strategy (perfect-recall games).
    Returns (value for i, best-response strategy dict). One collection pass + one memoized pass."""
    other = as_fn(strat_other)
    infos = {}                                                        # I -> [(h, reach of others)]

    def collect(h, reach):
        if game.is_terminal(h): return
        p = game.player(h)
        if p == CHANCE:
            for o, q in game.chance_outcomes(h): collect(h + (o,), reach * q)
            return
        A = game.actions(h)
        if p == i:
            infos.setdefault(game.infoset(h), []).append((h, reach))
            for a in A: collect(h + (a,), reach)
        else:
            sig = other(game.infoset(h), A)
            for k, a in enumerate(A):
                if sig[k] > 0: collect(h + (a,), reach * sig[k])
    collect(game.initial(), 1.0)

    choice, memo = {}, {}

    def val(h):                                                       # value for i below h
        if h in memo: return memo[h]
        if game.is_terminal(h): r = game.utility(h, i)
        else:
            p = game.player(h)
            if p == CHANCE:
                r = sum(q * val(h + (o,)) for o, q in game.chance_outcomes(h))
            elif p == i:
                I = game.infoset(h)
                if I not in choice:
                    A = game.actions(h)
                    scores = [sum(reach * val(hh + (a,)) for hh, reach in infos.get(I, [(h, 1.0)])) for a in A]
                    choice[I] = max(range(len(A)), key=lambda k: scores[k])
                r = val(h + (game.actions(h)[choice[I]],))
            else:
                A = game.actions(h)
                sig = other(game.infoset(h), A)
                r = sum(sig[k] * val(h + (a,)) for k, a in enumerate(A) if sig[k] > 0)
        memo[h] = r
        return r

    v = val(game.initial())
    strat = {}
    for I, k in choice.items():
        n = len(game.actions(infos[I][0][0]))
        strat[I] = [1.0 if j == k else 0.0 for j in range(n)]
    return v, strat


def nash_conv(game, strat0, strat1=None):
    """NashConv = BR value of P1 vs strat1 + BR value of P2 vs strat0 (zero-sum: 0 iff equilibrium).
    With one argument, the same dict is used for both players."""
    strat1 = strat0 if strat1 is None else strat1
    return best_response(game, 0, strat1)[0] + best_response(game, 1, strat0)[0]


def exploitability_of(game, strat, player, value):
    """How much worse than the game value `value` (for P1) player `player`'s strategy can be made:
    P1: value - min over P2 ; P2: max over P1 - value."""
    if player == 0:
        return value + best_response(game, 1, strat)[0]          # value - (-br1)
    return best_response(game, 0, strat)[0] - value


def count_infosets(game):
    seen = {0: set(), 1: set()}; nodes = [0]

    def walk(h):
        nodes[0] += 1
        if game.is_terminal(h): return
        p = game.player(h)
        if p == CHANCE:
            for o, _ in game.chance_outcomes(h): walk(h + (o,))
            return
        seen[p].add(game.infoset(h))
        for a in game.actions(h): walk(h + (a,))
    walk(game.initial())
    return len(seen[0]), len(seen[1]), nodes[0]
