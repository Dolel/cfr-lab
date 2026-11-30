--!strict
-- Adaptive Dice Duel bot (ModuleScript). Two modes (user, 2026-10-12: both objectives):
--  "max":        confirmed deviations -> restricted Nash response with stepped trust levels,
--                deployed only if its exact exploitability certificate <= epsMax (CS-RNR style);
--                otherwise the equilibrium.
--  "difficulty": chooses w in blend(eq, uniform, w) so that the PREDICTED bot payoff against the
--                player's model is closest to `target`; easing is rate-limited (asymmetric).
-- Dependencies are injected: Bot.new(game, Solver, OpponentModel, eq, opts).

local Bot = {}
Bot.__index = Bot

local LEVELS = { 0, 0.25, 0.5, 0.75 }

function Bot.new(game: any, Solver: any, OpponentModel: any, eq: { [string]: { number } }, opts: any?)
	local o = opts or {}
	local self = setmetatable({
		game = game, Solver = Solver, eq = eq,
		mode = o.mode or "max", epsMax = o.epsMax or 0.05, target = o.target or 0,
		solveIters = o.solveIters or 100, stepDown = o.stepDown or 0.1,
		yieldFn = o.yieldFn, rng = o.rng or Random.new(),
		model = OpponentModel.new(eq, o.N or 5, o.lambda or (if o.mode == "difficulty" then 0.95 else 1)),
		strategy = eq, level = 1, w = 0, log = {}, window = {},
		harden = o.harden or 0.4, margin = o.margin or 0.15,
	}, Bot)
	self.v0 = Solver.expectedValue0(game, Solver.fnOf(eq), Solver.fnOf(eq))
	return self
end

function Bot.chooseAction(self: any, ownDie: number, claims: { number }): number
	local acts = self.game:actions(claims)
	local key = self.game:key(ownDie, claims)
	local probs = self.strategy[key] or self.eq[key]
	if probs == nil then return acts[self.rng:NextInteger(1, #acts)] end
	local r, acc = self.rng:NextNumber(), 0
	for k = 1, #acts do
		acc += probs[k]
		if r < acc then return acts[k] end
	end
	return acts[#acts]
end

-- after a finished game: dice and the full claim list (+ final doubt); botSeat 0 or 1
function Bot.observeGame(self: any, d0: number, d1: number, claims: { number }, botSeat: number)
	local game = self.game
	local opp = 1 - botSeat
	local prefix = {}
	for idx = 1, #claims + 1 do
		local pl = (idx - 1) % 2
		local acts = game:actions(prefix)
		local a = claims[idx] or -1                               -- the final action is the doubt
		if pl == opp then
			local key = game:key(if pl == 0 then d0 else d1, prefix)
			local k = table.find(acts, a) :: number
			self.model:observe(game, key, acts, k)
		end
		if a == -1 then break end
		table.insert(prefix, a)
	end
end

local function blendUniform(eq: { [string]: { number } }, w: number): { [string]: { number } }
	local out = {}
	for key, p in eq do
		local n = #p
		local q = table.create(n, 0)
		for k = 1, n do q[k] = (1 - w) * p[k] + w / n end
		out[key] = q
	end
	return out
end

-- realized payoff of the bot for one finished game (+1 / -1); used by the difficulty mode
function Bot.recordResult(self: any, u: number)
	table.insert(self.window, u)
end

local function blendTables(a: { [string]: { number } }, b: { [string]: { number } }, w: number): { [string]: { number } }
	local out = {}
	for key, p in a do
		local q = b[key]
		if q == nil then out[key] = p else
			local r = table.create(#p, 0)
			for k = 1, #p do r[k] = (1 - w) * p[k] + w * q[k] end
			out[key] = r
		end
	end
	return out
end

-- call between games (e.g. every 100 games or at the end of a session)
function Bot.update(self: any)
	local S, game = self.Solver, self.game
	self.model:decay()
	if self.mode == "difficulty" then
		-- strength family w in [0, 2]: eq -> uniform (w <= 1), uniform -> anti-best-response (w > 1);
		-- harden at once when realized results are far below target; ease by at most stepDown.
		local mfn = self.model:fn()
		local uniform = blendUniform(self.eq, 1)
		local anti = S.antiBestResponse(game, mfn)
		local function family(w: number)
			if w <= 1 then return blendUniform(self.eq, w) end
			return blendTables(uniform, anti, w - 1)
		end
		local realized = nil
		if #self.window > 0 then
			local s = 0
			for _, u in self.window do s += u end
			realized = s / #self.window
		end
		self.window = {}
		if realized ~= nil and realized < self.target - self.margin then
			self.w = math.max(0, self.w - self.harden)
		else
			local bestW, bestErr = self.w, math.huge
			for i = 0, 20 do
				local w = i / 10
				local sf = S.fnOf(family(w))
				local pred = 0.5 * (S.expectedValue0(game, sf, mfn) - S.expectedValue0(game, mfn, sf))
				local err = math.abs(pred - self.target)
				if err < bestErr then bestW, bestErr = w, err end
				if self.yieldFn then self.yieldFn() end
			end
			if bestW > self.w then bestW = math.min(bestW, self.w + self.stepDown) end -- ease slowly
			self.w = bestW
		end
		self.strategy = family(self.w)
		table.insert(self.log, { "w", self.w })
		return
	end
	-- "max" mode
	if #self.model:flagged() == 0 then
		self.level, self.strategy = 1, self.eq
		table.insert(self.log, { 0, 0 })
		return
	end
	local target = math.min(self.level + 1, #LEVELS)
	while target > 1 do
		local cand = S.restrictedResponse(game, self.model:fn(), LEVELS[target], self.solveIters, self.yieldFn)
		local cert = S.exploitability(game, S.fnOf(cand), self.v0)
		if cert <= self.epsMax then
			self.level, self.strategy = target, cand
			table.insert(self.log, { LEVELS[target], cert })
			return
		end
		target -= 1
	end
	self.level, self.strategy = 1, self.eq
	table.insert(self.log, { 0, 0 })
end

return Bot
