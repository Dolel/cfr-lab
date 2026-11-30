--!strict
-- cfr-lab / Experiment 6a — CFR+ on Kuhn poker in plain Luau (no engine API).
-- Vanilla traversal over the 6 deals, alternating updates, regrets buffered per pass and
-- clipped after it (RM+), linear averaging (weight t). Prints timing and the average strategy
-- as "key p_pass p_bet" lines so Python can compute its exploitability.
-- Usage: luau [--codegen] kuhn_cfr.luau -a <iterations>

local T = tonumber((...)) or 2000
local CARDS = { "J", "Q", "K" }
local RANK = { J = 0, Q = 1, K = 2 }

local R: { [string]: { number } } = {}
local S: { [string]: { number } } = {}
local delta: { [string]: { number } } = {}

local function terminal(h: string): boolean
	return h == "pp" or h == "bb" or h == "bp" or h == "pbb" or h == "pbp"
end

local function utility0(h: string, c0: string, c1: string): number
	local win = if RANK[c0] > RANK[c1] then 1 else -1
	if h == "pp" then return win end
	if h == "bb" or h == "pbb" then return 2 * win end
	if h == "bp" then return 1 end
	return -1 -- "pbp"
end

local function strategy(I: string): { number }
	local r = R[I]
	if r == nil then
		r = { 0, 0 }; R[I] = r; S[I] = { 0, 0 }
	end
	local a, b = math.max(r[1], 0), math.max(r[2], 0)
	local s = a + b
	if s > 0 then return { a / s, b / s } end
	return { 0.5, 0.5 }
end

-- returns value for player i
local function cfr(c0: string, c1: string, h: string, i: number, pi_i: number, pi_o: number, t: number): number
	if terminal(h) then
		local u = utility0(h, c0, c1)
		return if i == 0 then u else -u
	end
	local p = #h % 2
	local I = (if p == 0 then c0 else c1) .. h
	local sigma = strategy(I)
	local vp, vb
	if p == i then
		vp = cfr(c0, c1, h .. "p", i, pi_i * sigma[1], pi_o, t)
		vb = cfr(c0, c1, h .. "b", i, pi_i * sigma[2], pi_o, t)
	else
		vp = cfr(c0, c1, h .. "p", i, pi_i, pi_o * sigma[1], t)
		vb = cfr(c0, c1, h .. "b", i, pi_i, pi_o * sigma[2], t)
	end
	local v = sigma[1] * vp + sigma[2] * vb
	if p == i then
		local d = delta[I]
		if d == nil then d = { 0, 0 }; delta[I] = d end
		d[1] += pi_o * (vp - v)
		d[2] += pi_o * (vb - v)
		local s = S[I]
		s[1] += t * pi_i * sigma[1]
		s[2] += t * pi_i * sigma[2]
	end
	return v
end

local t0 = os.clock()
for t = 1, T do
	for i = 0, 1 do
		delta = {}
		for _, a in CARDS do
			for _, b in CARDS do
				if a ~= b then cfr(a, b, "", i, 1, 1 / 6, t) end
			end
		end
		for I, d in delta do
			local r = R[I]
			r[1] = math.max(r[1] + d[1], 0)
			r[2] = math.max(r[2] + d[2], 0)
		end
	end
end
local elapsed = os.clock() - t0
print(string.format("ITER %d SECONDS %.4f PER_ITER_US %.2f", T, elapsed, elapsed / T * 1e6))
for I, s in S do
	local tot = s[1] + s[2]
	if tot > 0 then print(string.format("STRAT %s %.6f %.6f", I, s[1] / tot, s[2] / tot)) end
end
