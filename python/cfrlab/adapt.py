"""cfr-lab adaptation layer — player profiles, opponent model, confidence tests, adaptive agents,
difficulty controller (wiki: adaptive-agent-architecture, opponent-modeling, opponent-exploitation,
difficulty-adjustment). Written for DiceDuel (dice are revealed at the end of every game, so the
opponent's information set at each of its decisions is known after the game).

Conventions: a strategy is a dict {infoset: probs} covering BOTH seats (DiceDuel keys are distinct
per seat). The bot alternates seats: even games as player 0, odd games as player 1.
"""
import math, random
from .games import CHANCE, RestrictedGame, DBRGame
from .solvers import Tabular
from .evaluate import best_response, expected_value, as_fn


# ------------------------------------------------------------------ basics
def solve(game, T=200):
    return Tabular(game, "cfr+").run(T)


def all_infosets(game):
    """{infoset: (owner, actions)} for every reachable information set."""
    out = {}

    def walk(h):
        if game.is_terminal(h): return
        p = game.player(h)
        if p == CHANCE:
            for o, _ in game.chance_outcomes(h): walk(h + (o,))
            return
        out.setdefault(game.infoset(h), (p, game.actions(h)))
        for a in game.actions(h): walk(h + (a,))
    walk(game.initial())
    return out


def play(game, f0, f1, rng):
    """Sample one game; returns (history, utility for player 0)."""
    h, fs = game.initial(), (f0, f1)
    while not game.is_terminal(h):
        p = game.player(h)
        if p == CHANCE:
            outs = game.chance_outcomes(h)
            r, acc = rng.random(), 0.0
            for o, q in outs:
                acc += q
                if r < acc: break
            h = h + (o,)
            continue
        A = game.actions(h)
        probs = fs[p](game.infoset(h), A)
        r, acc, k = rng.random(), 0.0, len(A) - 1
        for j, q in enumerate(probs):
            acc += q
            if r < acc: k = j; break
        h = h + (A[k],)
    return h, game.utility(h, 0)


def decisions_of(game, h, player):
    """[(infoset, action index)] of `player` along a finished history (full information after reveal)."""
    out = []
    for n in range(1, len(h)):
        prefix = h[:n]
        if game.player(prefix) == player:
            A = game.actions(prefix)
            out.append((game.infoset(prefix), A.index(h[n])))
    return out


def blend(s1, s2, w):
    """Per-infoset mix (1-w)*s1 + w*s2 (NOT reach-correct; used only where stated)."""
    keys = set(s1) | set(s2)
    out = {}
    for I in keys:
        a = s1.get(I); b = s2.get(I)
        if a is None: out[I] = b; continue
        if b is None: out[I] = a; continue
        out[I] = [(1 - w) * x + w * y for x, y in zip(a, b)]
    return out


def seat_values(game, bot, opp):
    """Bot's expected payoff per game averaged over the two seats."""
    return 0.5 * (expected_value(game, bot, opp, 0) + expected_value(game, opp, bot, 1))


def bot_exploitability(game, bot, v0):
    """Average over seats of how much a best-responding opponent drives the bot below the value."""
    as0 = v0 + best_response(game, 1, bot)[0]          # v0 - (P1's BR forces u0 = -br1)
    as1 = best_response(game, 0, bot)[0] - v0          # P0's BR value above v0
    return 0.5 * (as0 + as1)


# ------------------------------------------------------------------ player profiles (DiceDuel)
def profile(game, eq, kind):
    """Behavioural profiles defined as distortions of the equilibrium `eq` (both seats)."""
    def own(I): return int(I.split("|")[0])

    def fn(I, A):
        base = list(eq.get(I) or [1.0 / len(A)] * len(A))
        if kind == "equilibrium" or len(A) == 1: return base
        if kind == "random": return [1.0 / len(A)] * len(A)
        if kind in ("doubter", "credulous") and "D" in A:
            d = A.index("D"); pd = base[d]
            new = pd + 0.5 * (1 - pd) if kind == "doubter" else 0.25 * pd
            rest = 1 - pd
            out = [(x * (1 - new) / rest if rest > 0 else (1 - new) / (len(A) - 1)) for x in base]
            out[d] = new
            return out
        if kind in ("bluffer", "honest"):
            mult = 3.0 if kind == "bluffer" else 0.25
            w = [x * (mult if (a != "D" and game.claim(a)[1] != own(I)) else 1.0) for x, a in zip(base, A)]
            raise_mass_old = sum(x for x, a in zip(base, A) if a != "D")
            raise_mass_new = sum(x for x, a in zip(w, A) if a != "D")
            if raise_mass_new <= 0: return base
            return [x * raise_mass_old / raise_mass_new if a != "D" else x for x, a in zip(w, A)]
        return base
    return fn


def materialize(game, fn, infos):
    return {I: fn(I, A) for I, (p, A) in infos.items()}


# ------------------------------------------------------------------ opponent model
class DirichletModel:
    """Counts per information set with an equilibrium-anchored Dirichlet prior (N * eq), optional
    discount lam (counts *= lam at each update)."""
    def __init__(self, eq, N=5.0, lam=1.0):
        self.eq, self.N, self.lam = eq, N, lam
        self.n = {}

    def observe(self, I, k, nA):
        c = self.n.get(I)
        if c is None: c = [0.0] * nA; self.n[I] = c
        c[k] += 1

    def decay(self):
        if self.lam < 1:
            for c in self.n.values():
                for j in range(len(c)): c[j] *= self.lam

    def probs(self, I, A):
        prior = self.eq.get(I) or [1.0 / len(A)] * len(A)
        c = self.n.get(I)
        if c is None: return list(prior)
        tot = sum(c) + self.N
        return [(x + self.N * p) / tot for x, p in zip(c, prior)]

    def count(self, I): return sum(self.n.get(I, []))

    def as_fn(self): return lambda I, A: self.probs(I, A)


# ------------------------------------------------------------------ deviation tests (pooled, binary)
def pool_of(I):
    """Pool = (seat, number of claims so far capped at 3). Seat parity from the claim count."""
    hist = I.split("|")[1]
    nclaims = 0 if hist == "" else len(hist.split("."))
    seat = nclaims % 2
    return (seat, min(nclaims, 3))


class DeviationTests:
    """Two binary statistics per pool, compared with what the equilibrium would do at the SAME
    observed information sets: (1) doubt when doubt is available; (2) a raise that names a rank
    different from one's own die ("bluff-raise"). D_n = sum(x_t - e_t) is a martingale with
    increments in [-1, 1] under H0 (opponent plays eq). Naive test: |D_n| > sqrt(2 n log(2/alpha))
    at every check. Anytime test: union bound over the K planned checks,
    |D_n| > sqrt(2 n log(2 K / alpha))."""
    def __init__(self, game, eq, alpha=0.05, K=40):
        self.g, self.eq, self.alpha, self.K = game, eq, alpha, K
        self.stats = {}                                              # (pool, test) -> [D, n]

    def observe(self, I, A, k):
        own = int(I.split("|")[0])
        e = self.eq.get(I) or [1.0 / len(A)] * len(A)
        if "D" in A:
            d = A.index("D")
            self._add((pool_of(I), "doubt"), (1.0 if k == d else 0.0) - e[d])
        raises = [j for j, a in enumerate(A) if a != "D"]
        pr = sum(e[j] for j in raises)
        if A[k] != "D" and pr > 0:
            eb = sum(e[j] for j in raises if self.g.claim(A[j])[1] != own) / pr
            x = 1.0 if self.g.claim(A[k])[1] != own else 0.0
            self._add((pool_of(I), "bluff"), x - eb)

    def _add(self, key, inc):
        s = self.stats.setdefault(key, [0.0, 0])
        s[0] += inc; s[1] += 1

    def flagged(self, anytime=True, margin=0.0):
        out = []
        for key, (D, n) in self.stats.items():
            if n == 0: continue
            thr = math.sqrt(2 * n * math.log((2 * self.K if anytime else 2) / self.alpha))
            if abs(D) > thr + margin * n: out.append(key)
        return out


# ------------------------------------------------------------------ responses
def restricted_response(game, model_fn, p, T=150):
    """RNR for both seats: solve with opp = 1 (bot as P0) and opp = 0 (bot as P1); merge."""
    s = {}
    for opp in (1, 0):
        st = solve(RestrictedGame(game, opp, model_fn, p), T)
        bot_seat = 1 - opp
        for I, pr in st.items():
            if not I.startswith("free:"): s[I] = pr
    return s


def data_biased_response(game, model, s_conf=10.0, T=150):
    conf = lambda I: model.count(I) / (s_conf + model.count(I))
    s = {}
    for opp in (1, 0):
        st = solve(DBRGame(game, opp, model.as_fn(), conf), T)
        for I, pr in st.items():
            if not I.startswith("free:"): s[I] = pr
    return s


def best_response_both(game, model_fn):
    s = {}
    for seat in (0, 1):
        s.update(best_response(game, seat, model_fn)[1])
    return s


# ------------------------------------------------------------------ agents
class Agent:
    name = "agent"
    def __init__(self, game, eq): self.g, self.eq, self.strategy = game, eq, dict(eq)
    def act_fn(self): return as_fn(self.strategy)
    def observe_game(self, h, bot_seat): pass
    def maybe_update(self, games_played): pass


class EquilibriumAgent(Agent):
    name = "equilibrium"


class ModelAgent(Agent):
    """Base for agents that keep a Dirichlet model of the opponent's decisions."""
    def __init__(self, game, eq, N=5.0, lam=1.0, every=100):
        super().__init__(game, eq)
        self.model = DirichletModel(eq, N, lam)
        self.every = every

    def observe_game(self, h, bot_seat):
        for I, k in decisions_of(self.g, h, 1 - bot_seat):
            self.model.observe(I, k, len(self._actions(I)))

    def _actions(self, I):
        if not hasattr(self, "_infos"): self._infos = all_infosets(self.g)
        return self._infos[I][1]

    def maybe_update(self, games_played):
        if games_played % self.every == 0:
            self.model.decay()
            self.update()


class BRAgent(ModelAgent):
    name = "best-response"
    def update(self): self.strategy = best_response_both(self.g, self.model.as_fn())


class DBRAgent(ModelAgent):
    name = "dbr"
    def update(self): self.strategy = data_biased_response(self.g, self.model)


class CSRNRAgent(ModelAgent):
    """Confirmed deviations -> RNR with a stepped trust level and an exploitability certificate."""
    name = "cs-rnr"
    LEVELS = [0.0, 0.25, 0.5, 0.75]

    def __init__(self, game, eq, v0, eps_max=0.05, **kw):
        super().__init__(game, eq, **kw)
        self.tests = DeviationTests(game, eq)
        self.v0, self.eps_max, self.level = v0, eps_max, 0
        self.log = []

    def observe_game(self, h, bot_seat):
        for I, k in decisions_of(self.g, h, 1 - bot_seat):
            A = self._actions(I)
            self.model.observe(I, k, len(A))
            self.tests.observe(I, A, k)

    def update(self):
        if not self.tests.flagged(anytime=True):
            self.level = 0; self.strategy = dict(self.eq); self.log.append((0, 0.0)); return
        target = min(self.level + 1, len(self.LEVELS) - 1)
        while target > 0:
            cand = restricted_response(self.g, self.model.as_fn(), self.LEVELS[target])
            cert = bot_exploitability(self.g, cand, self.v0)
            if cert <= self.eps_max:
                self.level, self.strategy = target, cand
                self.log.append((target, cert)); return
            target -= 1
        self.level, self.strategy = 0, dict(self.eq); self.log.append((0, 0.0))


class PortfolioAgent(Agent):
    """Exp3 over a fixed portfolio of strategies, one arm per game (Bard et al. use Exp4 with
    off-policy evaluation; this simpler on-policy Exp3 is an engineering stand-in)."""
    name = "portfolio-exp3"

    def __init__(self, game, eq, arms, gamma=0.1, seed=0):
        super().__init__(game, eq)
        self.arms, self.gamma = arms, gamma
        self.w = [1.0] * len(arms)
        self.rng = random.Random(seed)
        self._choose()

    def _probs(self):
        W = sum(self.w); K = len(self.w)
        return [(1 - self.gamma) * x / W + self.gamma / K for x in self.w]

    def _choose(self):
        p = self._probs(); r, acc = self.rng.random(), 0.0
        for k, q in enumerate(p):
            acc += q
            if r < acc: break
        self.k, self.pk = k, p[k]
        self.strategy = self.arms[k]

    def reward(self, u):                                             # u in [-1, 1] for the bot
        x = (u + 1) / 2
        self.w[self.k] *= math.exp(self.gamma * x / (self.pk * len(self.w)))
        m = max(self.w); self.w = [v / m for v in self.w]
        self._choose()


class DifficultyAgent(ModelAgent):
    """Targets a bot expected payoff (e.g. 0 = the human wins half the games) by choosing w in a
    family 'blend(eq, uniform, w)' using the payoff PREDICTED against the opponent model.
    Asymmetric option: easing (w up) is limited to step_down per update, hardening is immediate."""
    name = "difficulty"

    def __init__(self, game, eq, uniform, target=0.0, asymmetric=False, step_down=0.1, **kw):
        super().__init__(game, eq, **kw)
        self.uniform, self.target, self.asym, self.step_down = uniform, target, asymmetric, step_down
        self.w = 0.0
        self.grid = [i / 20 for i in range(21)]

    def update(self):
        m = self.model.as_fn()
        preds = [(w, seat_values(self.g, blend(self.eq, self.uniform, w), m)) for w in self.grid]
        best = min(preds, key=lambda x: abs(x[1] - self.target))[0]
        if self.asym and best > self.w: best = min(best, self.w + self.step_down)
        self.w = best
        self.strategy = blend(self.eq, self.uniform, self.w)


class NegatedGame:
    """Same game with utilities negated (used to compute a deliberately losing response)."""
    def __init__(self, g): self.g = g; self.name = g.name + "-neg"
    def __getattr__(self, k): return getattr(self.g, k)
    def utility(self, h, i): return -self.g.utility(h, i)


def anti_best_response_both(game, model_fn):
    """Strategy minimizing the bot's payoff against the model, for both seats."""
    neg = NegatedGame(game)
    s = {}
    for seat in (0, 1):
        s.update(best_response(neg, seat, model_fn)[1])
    return s


class DifficultyAgentV2(ModelAgent):
    """Difficulty mode with the three fixes suggested by Experiment 5:
    (1) wider strength family: w in [0, 2] — eq -> uniform (w <= 1), uniform -> anti-best-response
        to the model (1 < w <= 2), so the bot can lose against weak players too;
    (2) result-based hardening: if the realized bot payoff over the last window is below
        target - margin, w drops by `harden` at once (whatever the model predicts);
    (3) discounted model (lam < 1) to notice style changes faster.
    Easing (w up) is limited to step_down per update."""
    name = "difficulty-v2"

    def __init__(self, game, eq, uniform, target=-0.2, step_down=0.1, harden=0.4, margin=0.15, lam=0.8, **kw):
        super().__init__(game, eq, lam=lam, **kw)
        self.uniform, self.target, self.step_down, self.harden, self.margin = uniform, target, step_down, harden, margin
        self.w = 0.0
        self.window = []
        self.grid = [i / 10 for i in range(21)]

    def reward(self, u): self.window.append(u)

    def family(self, w, anti):
        if w <= 1: return blend(self.eq, self.uniform, w)
        return blend(self.uniform, anti, w - 1)

    def update(self):
        m = self.model.as_fn()
        anti = anti_best_response_both(self.g, m)
        realized = sum(self.window) / len(self.window) if self.window else None
        self.window = []
        if realized is not None and realized < self.target - self.margin:
            self.w = max(0.0, self.w - self.harden)                       # bot losing too much: harden now
        else:
            preds = [(w, seat_values(self.g, self.family(w, anti), m)) for w in self.grid]
            best = min(preds, key=lambda x: abs(x[1] - self.target))[0]
            if best > self.w: best = min(best, self.w + self.step_down)  # ease slowly
            self.w = best
        self.strategy = self.family(self.w, anti)


# ------------------------------------------------------------------ dynamic opponents
class StaticOpponent:
    def __init__(self, fn, name): self.fn, self.name = fn, name
    def act_fn(self, games_played, bot): return self.fn


class AdaptiveOpponent:
    """Strongest adversary: every `every` games, best-responds to the bot's CURRENT strategy."""
    name = "adaptive-br"
    def __init__(self, game, eq, every=100, start=None):
        self.g, self.every, self.cur = game, every, start or eq
        self.start_fn = None
    def act_fn(self, games_played, bot):
        if games_played % self.every == 0:
            self.cur = best_response_both(self.g, as_fn(bot.strategy))
        return as_fn(self.cur)


class SwitchingOpponent:
    """Plays `first` for T0 games, then `then` (a static fn or 'br' = adaptive best response)."""
    def __init__(self, game, first, then, T0, name, every=100):
        self.g, self.first, self.then, self.T0, self.name, self.every = game, first, then, T0, name, every
        self.cur = None
    def act_fn(self, games_played, bot):
        if games_played < self.T0: return self.first
        if self.then != "br": return self.then
        if self.cur is None or (games_played - self.T0) % self.every == 0:
            self.cur = best_response_both(self.g, as_fn(bot.strategy))
        return as_fn(self.cur)


class DriftingOpponent:
    """Cycles through static profiles, switching every `period` games."""
    def __init__(self, fns, period, name="drifting"):
        self.fns, self.period, self.name = fns, period, name
    def act_fn(self, games_played, bot): return self.fns[(games_played // self.period) % len(self.fns)]


def run_match(game, bot, opp, n_games, seed, record_every=100):
    """Bot alternates seats. Returns list of (games, mean bot payoff over the window)."""
    rng = random.Random(seed)
    window, out = [], []
    for g in range(n_games):
        bot.maybe_update(g) if g > 0 else None
        seat = g % 2
        of = opp.act_fn(g, bot)
        bf = bot.act_fn()
        h, u0 = play(game, bf, of, rng) if seat == 0 else play(game, of, bf, rng)
        u = u0 if seat == 0 else -u0
        bot.observe_game(h, seat)
        if hasattr(bot, "reward"): bot.reward(u)
        window.append(u)
        if (g + 1) % record_every == 0:
            out.append((g + 1, sum(window) / len(window))); window = []
    return out
