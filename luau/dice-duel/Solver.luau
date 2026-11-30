--!strict
-- Dice Duel solvers in plain Luau (ModuleScript): DCFR (3/2, 0, 2) equilibrium, restricted Nash
-- response (RNR) against an opponent model, exact best-response value (for certificates) and
-- expected values. Mirrors cfrlab/solvers.py and cfrlab/evaluate.py.
-- Strategies are tables { [key] = { probs aligned with game:actions(claims) } }.
-- `yieldFn` (optional) is called every few thousand nodes so host code can yield (e.g. task.wait()).

local Solver = {}

type Strategy = { [string]: { number } }
type ModelFn = (key: string, nActions: number) -> { number }

local function regretMatching(r: { number }): { number }
	local n, s = #r, 0
	local out = table.create(n, 0)
	for k = 1, n do
		if r[k] > 0 then out[k] = r[k]; s += r[k] end
	end
	if s > 0 then
		for k = 1, n do out[k] /= s end
	else
		for k = 1, n do out[k] = 1 / n end
	end
	return out
end
Solver.regretMatching = regretMatching

local function copyAppend(claims: { number }, c: number): { number }
	local n = #claims
	local out = table.create(n + 1)
	table.move(claims, 1, n, 1, out)
	out[n + 1] = c
	return out
end

local function uniformFn(_key: string, n: number): { number }
	local u = table.create(n, 1 / n)
	return u
end

-- Generic DCFR over Dice Duel. If opts.model is given, solves the RNR game: a hidden coin picks
-- "fix" with probability opts.p, in which case player opts.opp follows the model; the free
-- opponent's keys are prefixed "free:". Returns the average strategy (both seats / exploiter).
function Solver.dcfr(game: any, iterations: number, opts: { model: ModelFn?, p: number?, opp: number?, yieldFn: (() -> ())?, alpha: number?, beta: number?, gamma: number? }?): (Strategy, { nodes: number })
	local o = opts or {}
	local model, p, opp = o.model, o.p or 0, o.opp or -1
	local alpha, beta, gamma = o.alpha or 1.5, o.beta or 0, o.gamma or 2
	local yieldFn = o.yieldFn
	local R: { [string]: { number } } = {}
	local S: { [string]: { number } } = {}
	local owner: { [string]: number } = {}
	local delta: { [string]: { number } } = {}
	local stats = { nodes = 0 }
	local sides = game.sides
	local pd = 1 / (sides * sides)

	local function tables(key: string, n: number, pl: number): { number }
		local r = R[key]
		if r == nil then
			r = table.create(n, 0); R[key] = r; S[key] = table.create(n, 0); owner[key] = pl
		end
		return r
	end

	-- returns value for player i
	local function cfr(d0: number, d1: number, claims: { number }, fixed: boolean, i: number, pi_i: number, pi_o: number): number
		stats.nodes += 1
		if yieldFn and stats.nodes % 20000 == 0 then yieldFn() end
		local pl = game:toAct(claims)
		local acts = game:actions(claims)
		local n = #acts
		local own = if pl == 0 then d0 else d1
		local key = game:key(own, claims)
		if pl == opp then
			if fixed then
				-- model acts as chance
				local probs = (model :: ModelFn)(key, n)
				local v = 0
				for k = 1, n do
					local q = probs[k]
					if q > 0 then
						local a = acts[k]
						local val
						if a == -1 then
							local u0 = game:doubtPayoff0(d0, d1, claims)
							val = if i == 0 then u0 else -u0
						else
							val = cfr(d0, d1, copyAppend(claims, a), fixed, i, pi_i, pi_o * q)
						end
						v += q * val
					end
				end
				return v
			end
			key = "free:" .. key
		end
		local sigma = regretMatching(tables(key, n, pl))
		local va = table.create(n, 0)
		local v = 0
		for k = 1, n do
			local a = acts[k]
			local val
			if a == -1 then
				local u0 = game:doubtPayoff0(d0, d1, claims)
				val = if i == 0 then u0 else -u0
			elseif pl == i then
				val = cfr(d0, d1, copyAppend(claims, a), fixed, i, pi_i * sigma[k], pi_o)
			else
				val = cfr(d0, d1, copyAppend(claims, a), fixed, i, pi_i, pi_o * sigma[k])
			end
			va[k] = val
			v += sigma[k] * val
		end
		if pl == i then
			local d = delta[key]
			if d == nil then d = table.create(n, 0); delta[key] = d end
			local s = S[key]
			for k = 1, n do
				d[k] += pi_o * (va[k] - v)
				s[k] += pi_i * sigma[k]
			end
		end
		return v
	end

	for t = 1, iterations do
		for i = 0, 1 do
			delta = {}
			for d0 = 1, sides do
				for d1 = 1, sides do
					if model and p > 0 then
						cfr(d0, d1, {}, true, i, 1, pd * p)
					end
					if not model or p < 1 then
						cfr(d0, d1, {}, false, i, 1, pd * (if model then 1 - p else 1))
					end
				end
			end
			for key, d in delta do
				local r = R[key]
				for k = 1, #r do r[k] += d[k] end
			end
			-- DCFR discounts on the updated player's tables
			local pa = t ^ alpha / (t ^ alpha + 1)
			local pb = t ^ beta / (t ^ beta + 1)
			local pg = (t / (t + 1)) ^ gamma
			for key, r in R do
				if owner[key] == i then
					for k = 1, #r do r[k] *= if r[k] > 0 then pa else pb end
					local s = S[key]
					for k = 1, #s do s[k] *= pg end
				end
			end
		end
	end

	local avg: Strategy = {}
	for key, s in S do
		local tot = 0
		for k = 1, #s do tot += s[k] end
		local out = table.create(#s, 0)
		for k = 1, #s do out[k] = if tot > 0 then s[k] / tot else 1 / #s end
		avg[key] = out
	end
	return avg, stats
end

local function fnOf(strategy: Strategy): ModelFn
	return function(key: string, n: number): { number }
		return strategy[key] or uniformFn(key, n)
	end
end
Solver.fnOf = fnOf

-- expected payoff of player 0 when player 0 uses f0 and player 1 uses f1
function Solver.expectedValue0(game: any, f0: ModelFn, f1: ModelFn): number
	local sides = game.sides
	local function val(d0: number, d1: number, claims: { number }): number
		local pl = game:toAct(claims)
		local acts = game:actions(claims)
		local probs = (if pl == 0 then f0 else f1)(game:key(if pl == 0 then d0 else d1, claims), #acts)
		local v = 0
		for k = 1, #acts do
			local q = probs[k]
			if q > 0 then
				local a = acts[k]
				if a == -1 then v += q * game:doubtPayoff0(d0, d1, claims)
				else v += q * val(d0, d1, copyAppend(claims, a)) end
			end
		end
		return v
	end
	local tot = 0
	for d0 = 1, sides do
		for d1 = 1, sides do tot += val(d0, d1, {}) end
	end
	return tot / (sides * sides)
end

-- exact best response of player `br` against fOther (perfect recall, per information set).
-- sign = 1 maximizes br's payoff; sign = -1 MINIMIZES it (a deliberately losing response, used by
-- the difficulty mode). Returns (br's value, pure strategy table for br's information sets).
function Solver.bestResponse(game: any, br: number, fOther: ModelFn, sign: number?): (number, Strategy)
	local sg = sign or 1
	local sides = game.sides
	local pd = 1 / (sides * sides)
	-- pass 1: histories of each br information set with the reach of chance and the other player
	local infos: { [string]: { { any } } } = {}
	local function collect(d0: number, d1: number, claims: { number }, reach: number)
		local pl = game:toAct(claims)
		local acts = game:actions(claims)
		local key = game:key(if pl == 0 then d0 else d1, claims)
		if pl == br then
			local lst = infos[key]
			if lst == nil then lst = {}; infos[key] = lst end
			table.insert(lst, { d0, d1, claims, reach })
			for _, a in acts do
				if a ~= -1 then collect(d0, d1, copyAppend(claims, a), reach) end
			end
		else
			local probs = fOther(key, #acts)
			for k, a in acts do
				if a ~= -1 and probs[k] > 0 then collect(d0, d1, copyAppend(claims, a), reach * probs[k]) end
			end
		end
	end
	for d0 = 1, sides do
		for d1 = 1, sides do collect(d0, d1, {}, pd) end
	end
	local choice: { [string]: number } = {}
	local nActs: { [string]: number } = {}
	local memo: { [string]: number } = {}
	local val: (number, number, { number }) -> number
	local function valAfter(d0: number, d1: number, claims: { number }, a: number): number
		if a == -1 then
			local u0 = game:doubtPayoff0(d0, d1, claims)
			return if br == 0 then u0 else -u0
		end
		return val(d0, d1, copyAppend(claims, a))
	end
	val = function(d0: number, d1: number, claims: { number }): number
		local hk = d0 .. "," .. d1 .. "|" .. table.concat(claims, ".")
		local m = memo[hk]
		if m ~= nil then return m end
		local pl = game:toAct(claims)
		local acts = game:actions(claims)
		local key = game:key(if pl == 0 then d0 else d1, claims)
		local r
		if pl == br then
			local c = choice[key]
			if c == nil then
				local best, bestK = -math.huge, 1
				local lst = infos[key] or { { d0, d1, claims, 1 } }
				for k, a in acts do
					local sc = 0
					for _, hrec in lst do sc += hrec[4] * valAfter(hrec[1], hrec[2], hrec[3], a) end
					sc *= sg
					if sc > best then best, bestK = sc, k end
				end
				choice[key] = bestK
				nActs[key] = #acts
				c = bestK
			end
			r = valAfter(d0, d1, claims, acts[c :: number])
		else
			local probs = fOther(key, #acts)
			r = 0
			for k, a in acts do
				if probs[k] > 0 then r += probs[k] * valAfter(d0, d1, claims, a) end
			end
		end
		memo[hk] = r
		return r
	end
	local tot = 0
	for d0 = 1, sides do
		for d1 = 1, sides do tot += val(d0, d1, {}) end
	end
	local strat: Strategy = {}
	for key, c in choice do
		local probs = table.create(nActs[key], 0)
		probs[c] = 1
		strat[key] = probs
	end
	return tot / (sides * sides), strat
end

function Solver.bestResponseValue(game: any, br: number, fOther: ModelFn): number
	local v = Solver.bestResponse(game, br, fOther, 1)
	return v
end

-- both seats, merged: a deliberately LOSING response to the model (difficulty mode)
function Solver.antiBestResponse(game: any, model: ModelFn): Strategy
	local out: Strategy = {}
	for _, seat in { 0, 1 } do
		local _, st = Solver.bestResponse(game, seat, model, -1)
		for key, probs in st do out[key] = probs end
	end
	return out
end

-- average over seats of how far a best responder can push the bot below the game value v0
function Solver.exploitability(game: any, bot: ModelFn, v0: number): number
	local as0 = v0 + Solver.bestResponseValue(game, 1, bot)
	local as1 = Solver.bestResponseValue(game, 0, bot) - v0
	return 0.5 * (as0 + as1)
end

-- RNR for both seats, merged (bot strategy only)
function Solver.restrictedResponse(game: any, model: ModelFn, p: number, iterations: number, yieldFn: (() -> ())?): Strategy
	local out: Strategy = {}
	for _, opp in { 1, 0 } do
		local st = Solver.dcfr(game, iterations, { model = model, p = p, opp = opp, yieldFn = yieldFn })
		for key, probs in st do
			if string.sub(key, 1, 5) ~= "free:" then
				-- keep only the exploiter's seat (keys of the other seat come from the other solve)
				local nclaims = if string.sub(key, -1) == "|" then 0 else #string.split(string.split(key, "|")[2], ".")
				if nclaims % 2 == 1 - opp then out[key] = probs end
			end
		end
	end
	return out
end

return Solver
