"""cfr-lab games — one six-function interface for every game (see wiki: game-tree-representation).

Interface: initial(), is_terminal(h), player(h) (0, 1 or CHANCE), chance_outcomes(h) -> [(o, p)],
actions(h), infoset(h) -> str key, utility(h, i). Histories are tuples.
"""
CHANCE = "c"


class OneCardBluff:
    """Toy game. P1 gets High/Low; bets or checks; P2 (blind) calls or folds after a bet.
    Equilibrium: bluff Low 1/3, call 2/3, value +1/3 for P1."""
    name = "bluff"

    def initial(self): return ()
    def is_terminal(self, h): return (len(h) == 2 and h[1] == "k") or len(h) == 3
    def player(self, h): return CHANCE if len(h) == 0 else (0 if len(h) == 1 else 1)
    def chance_outcomes(self, h): return [("H", 0.5), ("L", 0.5)]
    def actions(self, h): return ("b", "k") if len(h) == 1 else ("c", "f")
    def infoset(self, h): return h[0] if len(h) == 1 else "b"

    def utility(self, h, i):
        win = 1 if h[0] == "H" else -1
        u0 = win if h[1] == "k" else (1 if h[2] == "f" else 2 * win)
        return u0 if i == 0 else -u0


class Kuhn:
    """Kuhn poker (3 cards, ante 1, one bet of 1). Value for P1: -1/18."""
    name = "kuhn"
    RANK = {"J": 0, "Q": 1, "K": 2}
    TERM = {"pp", "bb", "bp", "pbb", "pbp"}

    def initial(self): return ()
    def is_terminal(self, h): return len(h) > 0 and "".join(h[1:]) in self.TERM
    def player(self, h): return CHANCE if len(h) == 0 else (len(h) - 1) % 2
    def chance_outcomes(self, h):
        return [((a, b), 1 / 6) for a in "JQK" for b in "JQK" if a != b]
    def actions(self, h): return ("p", "b")
    def infoset(self, h): return h[0][(len(h) - 1) % 2] + "".join(h[1:])

    def utility(self, h, i):
        s = "".join(h[1:]); c0, c1 = h[0]
        win = 1 if self.RANK[c0] > self.RANK[c1] else -1
        u0 = {"pp": win, "bb": 2 * win, "pbb": 2 * win, "bp": 1, "pbp": -1}[s]
        return u0 if i == 0 else -u0


class DiceDuel:
    """Dice Duel — the standalone phase-4 prototype game (a Dudo / Liar's-dice duel without wilds).

    Each player rolls one private s-sided die. Players alternate; P1 must open with a claim.
    A claim (q, r) means "among BOTH dice, at least q show r" (q in {1, 2}, r in 1..s).
    Claims must strictly increase in the order index = (q-1)*s + (r-1). Instead of claiming, the
    player to act may doubt ("D"). On a doubt both dice are revealed: if the last claim is true the
    doubter loses, otherwise the claimant loses. Payoff +1 / -1. After the highest claim the next
    player must doubt.
    Histories: (deal, a1, a2, ...) with deal = (d0, d1) and actions = claim index (int) or "D".
    Information set key: "<own die>|<claim indices separated by '.'>".
    """
    def __init__(self, sides=4):
        self.s = sides
        self.name = f"dice{sides}"
        self.n_claims = 2 * sides

    def claim(self, k): return (k // self.s + 1, k % self.s + 1)    # (quantity, rank)

    def initial(self): return ()
    def is_terminal(self, h): return len(h) > 0 and h[-1] == "D"
    def player(self, h): return CHANCE if len(h) == 0 else (len(h) - 1) % 2

    def chance_outcomes(self, h):
        p = 1 / (self.s * self.s)
        return [((a, b), p) for a in range(1, self.s + 1) for b in range(1, self.s + 1)]

    def actions(self, h):
        if len(h) == 1:
            return tuple(range(self.n_claims))                       # opening claim, no doubt
        last = h[-1]
        return tuple(range(last + 1, self.n_claims)) + ("D",)

    def infoset(self, h):
        own = h[0][(len(h) - 1) % 2]
        return f"{own}|" + ".".join(str(a) for a in h[1:])

    def utility(self, h, i):
        d0, d1 = h[0]
        q, r = self.claim(h[-2])
        true = (d0 == r) + (d1 == r) >= q
        doubter = (len(h) - 2) % 2                                   # player who played "D"
        claimant = 1 - doubter
        winner = claimant if true else doubter
        return 1 if winner == i else -1


class RestrictedGame:
    """Restricted Nash response game (Johanson, Zinkevich & Bowling 2007).

    A hidden chance node at the root picks "fix" with probability p: the modelled opponent (player
    `opp`) must then follow `model`; otherwise ("free") it plays anything. The exploiter cannot see
    the mode. model(I, actions) -> list of probabilities.
    """
    def __init__(self, game, opp, model, p):
        self.g, self.opp, self.model, self.p = game, opp, model, p
        self.name = f"{game.name}-rnr"

    def initial(self): return ()
    def is_terminal(self, h): return len(h) > 1 and self.g.is_terminal(h[1:])

    def player(self, h):
        if len(h) == 0: return CHANCE
        pl = self.g.player(h[1:])
        if pl == self.opp and h[0] == "fix": return CHANCE
        return pl

    def chance_outcomes(self, h):
        if len(h) == 0:
            if self.p >= 1: return [("fix", 1.0)]
            if self.p <= 0: return [("free", 1.0)]
            return [("fix", self.p), ("free", 1 - self.p)]
        gh = h[1:]
        if self.g.player(gh) == CHANCE: return self.g.chance_outcomes(gh)
        I = self.g.infoset(gh); A = self.g.actions(gh)
        return [(a, q) for a, q in zip(A, self.model(I, A)) if q > 0]

    def actions(self, h): return self.g.actions(h[1:])

    def infoset(self, h):
        gh = h[1:]
        I = self.g.infoset(gh)
        return ("free:" + I) if self.g.player(gh) == self.opp else I

    def utility(self, h, i): return self.g.utility(h[1:], i)


class DBRGame:
    """DBR: at each opponent information set I, the opponent follows the model with probability
    conf(I) (hidden from the exploiter) and plays freely otherwise. Encoded by an explicit chance
    node before each opponent decision."""
    def __init__(self, game, opp, model, conf):
        self.g, self.opp, self.model, self.conf = game, opp, model, conf
        self.name = f"{game.name}-dbr"

    def initial(self): return ()

    def is_terminal(self, h): return self.g.is_terminal(self._gh(h))

    def _gh(self, h):
        # remove the per-decision mode markers ("~fix"/"~free") to recover the base history
        return tuple(x for x in h if not (isinstance(x, str) and x.startswith("~")))

    def player(self, h):
        gh = self._gh(h)
        pl = self.g.player(gh)
        if pl == self.opp:
            if not h or not (isinstance(h[-1], str) and h[-1].startswith("~")):
                return CHANCE                          # mode coin for this decision
            if h[-1] == "~fix": return CHANCE          # model acts
        return pl

    def chance_outcomes(self, h):
        gh = self._gh(h)
        pl = self.g.player(gh)
        if pl == CHANCE: return self.g.chance_outcomes(gh)
        I = self.g.infoset(gh); A = self.g.actions(gh)
        if not h or not (isinstance(h[-1], str) and h[-1].startswith("~")):
            c = self.conf(I)
            if c >= 1: return [("~fix", 1.0)]
            if c <= 0: return [("~free", 1.0)]
            return [("~fix", c), ("~free", 1 - c)]
        return [(a, q) for a, q in zip(A, self.model(I, A)) if q > 0]

    def actions(self, h): return self.g.actions(self._gh(h))

    def infoset(self, h):
        gh = self._gh(h)
        I = self.g.infoset(gh)
        return ("free:" + I) if self.g.player(gh) == self.opp else I

    def utility(self, h, i): return self.g.utility(self._gh(h), i)
