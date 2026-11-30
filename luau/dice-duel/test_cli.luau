--!strict
-- Standalone Luau test + benchmark of the Dice Duel bot modules (no Roblox API).
-- Usage (from this folder): luau [--codegen] test_cli.luau -a <sides> <iters>
-- Prints STRAT lines (for the Python cross-check), timings and simulated match results.

local DiceDuel = require("./DiceDuel")
local Solver = require("./Solver")
local OpponentModel = require("./OpponentModel")
local Bot = require("./Bot")

local args = { ... }
local sides = tonumber(args[1]) or 3
local iters = tonumber(args[2]) or 200

-- tiny RNG shim with Roblox's Random interface (xorshift-ish LCG, deterministic)
local function makeRng(seed: number)
	local state = seed
	local rng = {}
	function rng.NextNumber(_self): number
		state = (state * 1103515245 + 12345) % 2147483648
		return state / 2147483648
	end
	function rng.NextInteger(self, a: number, b: number): number
		return a + math.floor(self:NextNumber() * (b - a + 1))
	end
	return rng
end

local game = DiceDuel.new(sides)

local t0 = os.clock()
local eq, stats = Solver.dcfr(game, iters)
local tSolve = os.clock() - t0
local nkeys = 0
for _ in eq do nkeys += 1 end
local eqFn = Solver.fnOf(eq)
local v0 = Solver.expectedValue0(game, eqFn, eqFn)
t0 = os.clock()
local expl = Solver.exploitability(game, eqFn, v0)
local tBR = os.clock() - t0
print(string.format("SOLVE sides=%d iters=%d keys=%d nodes=%d seconds=%.3f v0=%.6f expl=%.2e br_seconds=%.3f",
	sides, iters, nkeys, stats.nodes, tSolve, v0, expl, tBR))
for key, p in eq do
	local parts = {}
	for k = 1, #p do parts[k] = string.format("%.6f", p[k]) end
	print("STRAT " .. key .. " " .. table.concat(parts, " "))
end

-- profiles (distortions of the equilibrium), as in cfrlab/adapt.py
local function credulous(key: string, n: number): { number }
	local base = eqFn(key, n)
	local acts = n
	-- doubt is the last action whenever available (claims non-empty)
	local hist = string.split(key, "|")[2]
	if hist == "" or n == 1 then return base end
	local pd = base[n]
	local new = 0.25 * pd
	local rest = 1 - pd
	local out = table.create(n, 0)
	for k = 1, n - 1 do out[k] = if rest > 0 then base[k] * (1 - new) / rest else (1 - new) / (n - 1) end
	out[n] = new
	return out
end

-- RNR timing + certificate against the credulous profile
t0 = os.clock()
local rnr = Solver.restrictedResponse(game, credulous, 0.5, math.max(50, math.floor(iters / 2)))
local tRNR = os.clock() - t0
local rnrFn = Solver.fnOf(rnr)
local gainEq = 0.5 * (Solver.expectedValue0(game, eqFn, credulous) - Solver.expectedValue0(game, credulous, eqFn))
local gainRNR = 0.5 * (Solver.expectedValue0(game, rnrFn, credulous) - Solver.expectedValue0(game, credulous, rnrFn))
print(string.format("RNR p=0.5 vs credulous: seconds=%.3f gain_eq=%.4f gain_rnr=%.4f cert=%.4f",
	tRNR, gainEq, gainRNR, Solver.exploitability(game, rnrFn, v0)))

-- simulated matches: bot (alternating seats) vs a profile
local function playMatch(bot: any, oppFn: (string, number) -> { number }, nGames: number, every: number, rng: any): { number }
	local windows, sum = {}, 0
	for g = 1, nGames do
		local botSeat = (g - 1) % 2
		local d0, d1 = rng:NextInteger(1, sides), rng:NextInteger(1, sides)
		local claims = {}
		local payoff0
		while true do
			local pl = #claims % 2
			local a
			if pl == botSeat then
				a = bot:chooseAction(if pl == 0 then d0 else d1, claims)
			else
				local acts = game:actions(claims)
				local probs = oppFn(game:key(if pl == 0 then d0 else d1, claims), #acts)
				local r, acc = rng:NextNumber(), 0
				a = acts[#acts]
				for k = 1, #acts do
					acc += probs[k]
					if r < acc then a = acts[k]; break end
				end
			end
			if a == -1 then payoff0 = game:doubtPayoff0(d0, d1, claims); break end
			table.insert(claims, a)
		end
		bot:observeGame(d0, d1, claims, botSeat)
		bot:recordResult(if botSeat == 0 then payoff0 else -payoff0)
		sum += if botSeat == 0 then payoff0 else -payoff0
		if g % every == 0 then
			table.insert(windows, sum / every); sum = 0
			bot:update()
		end
	end
	return windows
end

local function fmt(w: { number }): string
	local p = {}
	for i, x in w do p[i] = string.format("%.2f", x) end
	return table.concat(p, " ")
end

t0 = os.clock()
local maxBot = Bot.new(game, Solver, OpponentModel, eq, { mode = "max", epsMax = 0.05, solveIters = math.max(50, math.floor(iters / 2)), rng = makeRng(7) })
local w1 = playMatch(maxBot, credulous, 800, 100, makeRng(11))
print(string.format("MATCH max-mode vs credulous (800 games, update/100): windows=[%s] seconds=%.2f", fmt(w1), os.clock() - t0))
local lv = {}
for i, e in maxBot.log do lv[i] = string.format("%s@%.4f", tostring(e[1]), e[2]) end
print("  levels/certificates: " .. table.concat(lv, " "))

t0 = os.clock()
local diffBot = Bot.new(game, Solver, OpponentModel, eq, { mode = "difficulty", target = -0.2, rng = makeRng(8) })
local w2 = playMatch(diffBot, eqFn, 800, 100, makeRng(12))
print(string.format("MATCH difficulty(target -0.2) vs equilibrium player: windows=[%s] final_w=%.2f seconds=%.2f", fmt(w2), diffBot.w, os.clock() - t0))

local function randomFn(_key: string, n: number): { number } return table.create(n, 1 / n) end
t0 = os.clock()
local diffBot2 = Bot.new(game, Solver, OpponentModel, eq, { mode = "difficulty", target = -0.2, rng = makeRng(9) })
local w3 = playMatch(diffBot2, randomFn, 1500, 100, makeRng(13))
print(string.format("MATCH difficulty(target -0.2) vs random player: windows=[%s] final_w=%.2f seconds=%.2f", fmt(w3), diffBot2.w, os.clock() - t0))

-- model serialization size (what a DataStore entry would hold)
local nNumbers = 0
for _, c in maxBot.model:serialize().counts do nNumbers += #c end
print(string.format("MODEL counts stored: %d numbers in %d keys", nNumbers, (function() local n = 0; for _ in maxBot.model.counts do n += 1 end; return n end)()))
