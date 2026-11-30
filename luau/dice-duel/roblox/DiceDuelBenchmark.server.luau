--!nonstrict
-- Experiment 6b harness — run inside Roblox (Studio, then a live server). Disabled by default:
-- set Enabled = true on this Script, run, and copy the "[6b]" lines from the Output window.
-- Measures: equilibrium solve, exact best response, RNR re-solve (time-sliced), per-decision lookup,
-- opponent-model update, and a DataStore round trip of a serialized model (published place with
-- "Enable Studio Access to API Services" on). Uses the same ModuleScripts as DiceDuelServer.

local ServerScriptService = game:GetService("ServerScriptService")
local DataStoreService = game:GetService("DataStoreService")
local folder = ServerScriptService:WaitForChild("DiceDuel")
local DiceDuel = require(folder.DiceDuel)
local Solver = require(folder.Solver)
local OpponentModel = require(folder.OpponentModel)

local function log(fmt, ...) print("[6b] " .. string.format(fmt, ...)) end

for _, sides in { 3, 4 } do
	local g = DiceDuel.new(sides)
	local t0 = os.clock()
	local eq, stats = Solver.dcfr(g, 200)                     -- no yields: pure CPU time
	log("sides=%d dcfr200 cpu=%.3fs nodes=%d", sides, os.clock() - t0, stats.nodes)
	local f = Solver.fnOf(eq)
	local v0 = Solver.expectedValue0(g, f, f)
	t0 = os.clock()
	local expl = Solver.exploitability(g, f, v0)
	log("sides=%d exact-BR certificate cpu=%.3fs expl=%.2e v0=%.5f", sides, os.clock() - t0, expl, v0)
	-- time-sliced RNR re-solve vs a crude "never doubts early" model, with yields every 20k nodes
	local model = function(key, n)
		local base = f(key, n)
		local hist = string.split(key, "|")[2]
		if hist == "" or n == 1 then return base end
		local out = table.create(n, 0.75 / (n - 1))
		out[n] = 0.25
		return out
	end
	t0 = os.clock()
	local rnr = Solver.restrictedResponse(g, model, 0.5, 100, function() task.wait() end)
	log("sides=%d RNR(p=0.5,100 it) wall=%.3fs (time-sliced)", sides, os.clock() - t0)
	-- per-decision lookup + sampling
	local rng = Random.new(1)
	local keys = {}
	for k in eq do table.insert(keys, k) end
	t0 = os.clock()
	local n = 200000
	for i = 1, n do
		local p = eq[keys[(i % #keys) + 1]]
		local r, acc = rng:NextNumber(), 0
		for j = 1, #p do acc += p[j]; if r < acc then break end end
	end
	log("sides=%d lookup+sample %.1f ns/decision", sides, (os.clock() - t0) / n * 1e9)
	-- opponent model update
	local m = OpponentModel.new(eq, 5, 1)
	t0 = os.clock()
	for i = 1, 100000 do
		local key = keys[(i % #keys) + 1]
		local acts = g:actions(string.split(key, "|")[2] == "" and {} or (function()
			local c = {}
			for _, s in string.split(string.split(key, "|")[2], ".") do table.insert(c, tonumber(s)) end
			return c
		end)())
		m:observe(g, key, acts, 1)
	end
	log("sides=%d model observe %.1f µs/decision (incl. key parsing)", sides, (os.clock() - t0) / 100000 * 1e6)
	-- DataStore round trip (fails gracefully when API access is off)
	local ok, err = pcall(function()
		local store = DataStoreService:GetDataStore("DiceDuelBench_v1")
		local t1 = os.clock()
		store:SetAsync("bench_" .. sides, m:serialize())
		local t2 = os.clock()
		local back = store:GetAsync("bench_" .. sides)
		log("sides=%d DataStore set=%.0f ms get=%.0f ms keys_back=%d", sides, (t2 - t1) * 1000, (os.clock() - t2) * 1000,
			(function() local c = 0; for _ in back.counts do c += 1 end; return c end)())
	end)
	if not ok then log("DataStore test skipped: %s", tostring(err)) end
	task.wait()
end
log("done")
