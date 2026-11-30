--!strict
-- Opponent model + deviation tests (ModuleScript). Mirrors cfrlab/adapt.py:
-- DirichletModel (counts per information set, prior = N * equilibrium, optional discount) and
-- DeviationTests (pooled doubt-rate and bluff-raise-rate statistics vs the equilibrium at the same
-- observed information sets; union-bound "anytime" Hoeffding threshold).
-- Serializable to a plain table for DataStore (a few hundred numbers per player).

local OpponentModel = {}
OpponentModel.__index = OpponentModel

type Strategy = { [string]: { number } }

function OpponentModel.new(eq: Strategy, N: number?, lambda: number?)
	return setmetatable({ eq = eq, N = N or 5, lambda = lambda or 1, counts = {} :: { [string]: { number } },
		tests = {} :: { [string]: { number } } }, OpponentModel)
end

function OpponentModel.probs(self: any, key: string, n: number): { number }
	local prior = self.eq[key]
	local c = self.counts[key]
	local out = table.create(n, 0)
	if c == nil then
		for k = 1, n do out[k] = if prior then prior[k] else 1 / n end
		return out
	end
	local tot = self.N
	for k = 1, n do tot += c[k] end
	for k = 1, n do out[k] = (c[k] + self.N * (if prior then prior[k] else 1 / n)) / tot end
	return out
end

function OpponentModel.fn(self: any): (string, number) -> { number }
	return function(key: string, n: number) return self:probs(key, n) end
end

function OpponentModel.count(self: any, key: string): number
	local c = self.counts[key]
	if c == nil then return 0 end
	local s = 0
	for _, x in c do s += x end
	return s
end

local function poolOf(key: string): string
	local hist = string.split(key, "|")[2]
	local nclaims = if hist == "" then 0 else #string.split(hist, ".")
	return tostring(nclaims % 2) .. ":" .. tostring(math.min(nclaims, 3))
end

local function addStat(self: any, name: string, inc: number)
	local s = self.tests[name]
	if s == nil then s = { 0, 0 }; self.tests[name] = s end
	s[1] += inc; s[2] += 1
end

-- record one opponent decision: key, legal actions, chosen index (1-based), game for claim decoding
function OpponentModel.observe(self: any, game: any, key: string, acts: { number }, k: number)
	local n = #acts
	local c = self.counts[key]
	if c == nil then c = table.create(n, 0); self.counts[key] = c end
	c[k] += 1
	-- deviation statistics
	local e = self.eq[key]
	if e == nil then return end
	local own = tonumber(string.split(key, "|")[1]) :: number
	local pool = poolOf(key)
	if acts[n] == -1 then
		addStat(self, pool .. ":doubt", (if acts[k] == -1 then 1 else 0) - e[n])
	end
	if acts[k] ~= -1 then
		local pr, pb = 0, 0
		for j = 1, n do
			if acts[j] ~= -1 then
				pr += e[j]
				local _, r = game:claim(acts[j])
				if r ~= own then pb += e[j] end
			end
		end
		if pr > 0 then
			local _, rk = game:claim(acts[k])
			addStat(self, pool .. ":bluff", (if rk ~= own then 1 else 0) - pb / pr)
		end
	end
end

function OpponentModel.decay(self: any)
	if self.lambda >= 1 then return end
	for _, c in self.counts do
		for k = 1, #c do c[k] *= self.lambda end
	end
end

-- names of statistics whose drift exceeds the anytime threshold (alpha, K planned checks)
function OpponentModel.flagged(self: any, alpha: number?, K: number?): { string }
	local a, k = alpha or 0.05, K or 40
	local out = {}
	for name, s in self.tests do
		local thr = math.sqrt(2 * s[2] * math.log(2 * k / a))
		if s[2] > 0 and math.abs(s[1]) > thr then table.insert(out, name) end
	end
	return out
end

function OpponentModel.serialize(self: any): { counts: { [string]: { number } }, tests: { [string]: { number } } }
	return { counts = self.counts, tests = self.tests }
end

function OpponentModel.load(self: any, data: any)
	if type(data) == "table" then
		self.counts = data.counts or {}
		self.tests = data.tests or {}
		self:decay()
	end
end

return OpponentModel
