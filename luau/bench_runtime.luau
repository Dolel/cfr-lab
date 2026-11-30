--!strict
-- cfr-lab / Experiment 6a — run-time operations a Roblox bot server would perform, in plain Luau.
-- Each test prints: NAME ops seconds ns_per_op [extra].
-- Usage: luau [--codegen] bench_runtime.luau

local function report(name: string, n: number, sec: number, extra: string?)
	print(string.format("%-28s ops=%-9d sec=%.4f ns/op=%.1f %s", name, n, sec, sec / n * 1e9, extra or ""))
end

local function kb(): number return collectgarbage("count") end

math.randomseed(12345)

-- 1. Strategy lookup in a string-keyed table (100k information sets, 4 actions) + sampling an action
do
	collectgarbage("collect"); local m0 = kb()
	local N, A = 100000, 4
	local tbl: { [string]: { number } } = {}
	for k = 1, N do
		local p = { math.random(), math.random(), math.random(), math.random() }
		local s = p[1] + p[2] + p[3] + p[4]
		for j = 1, A do p[j] /= s end
		tbl["I" .. k] = p
	end
	collectgarbage("collect"); local m1 = kb()
	local keys = table.create(1000)
	for j = 1, 1000 do keys[j] = "I" .. math.random(1, N) end
	local n, acc = 1000000, 0
	local t0 = os.clock()
	for j = 1, n do
		local p = tbl[keys[(j % 1000) + 1]]
		local r, c, a = math.random(), 0, A
		for k = 1, A do c += p[k]; if r < c then a = k; break end end
		acc += a
	end
	report("lookup_string_table", n, os.clock() - t0, string.format("mem_MB=%.1f (100k x 4)", (m1 - m0) / 1024))
end

-- 2. Same with a flat f32 buffer (1M information sets x 4 actions = 16 MB) indexed by integer
do
	local N, A = 1000000, 4
	local b = buffer.create(N * A * 4)
	for k = 0, N * A - 1 do buffer.writef32(b, k * 4, 0.25) end
	local n, acc = 1000000, 0
	local t0 = os.clock()
	for j = 1, n do
		local base = (math.random(0, N - 1) * A) * 4
		local r, c, a = math.random(), 0, A
		for k = 0, A - 1 do
			c += buffer.readf32(b, base + k * 4)
			if r < c then a = k + 1; break end
		end
		acc += a
	end
	report("lookup_f32_buffer", n, os.clock() - t0, string.format("buffer_MB=%.1f (1M x 4)", buffer.len(b) / 1048576))
end

-- 3. Dirichlet opponent model: observe + posterior probabilities (4 actions)
do
	local alpha = { 1.25, 1.25, 1.25, 1.25 }
	local counts: { [number]: { number } } = {}
	for k = 1, 1000 do counts[k] = { 0, 0, 0, 0 } end
	local n, acc = 1000000, 0
	local t0 = os.clock()
	for j = 1, n do
		local c = counts[(j % 1000) + 1]
		local a = math.random(1, 4)
		c[a] += 1
		local tot = alpha[1] + alpha[2] + alpha[3] + alpha[4] + c[1] + c[2] + c[3] + c[4]
		acc += (c[a] + alpha[a]) / tot
	end
	report("dirichlet_update_probs", n, os.clock() - t0)
end

-- 4. Small MLP forward pass 32 -> 128 -> 128 -> 4 (ReLU), weights in flat arrays (~21k params)
do
	local sizes = { 32, 128, 128, 4 }
	local W: { { number } }, B: { { number } } = {}, {}
	local params = 0
	for l = 1, 3 do
		local nin, nout = sizes[l], sizes[l + 1]
		local w = table.create(nin * nout)
		for k = 1, nin * nout do w[k] = (math.random() - 0.5) * 0.1 end
		local bb = table.create(nout, 0)
		W[l], B[l] = w, bb
		params += nin * nout + nout
	end
	local x = table.create(32)
	for k = 1, 32 do x[k] = math.random() end
	local function forward(inp: { number }): { number }
		local cur = inp
		for l = 1, 3 do
			local nin, nout = sizes[l], sizes[l + 1]
			local w, bb = W[l], B[l]
			local out = table.create(nout)
			for o = 1, nout do
				local s = bb[o]
				local base = (o - 1) * nin
				for i = 1, nin do s += w[base + i] * cur[i] end
				out[o] = if l < 3 and s < 0 then 0 else s
			end
			cur = out
		end
		return cur
	end
	local n = 20000
	local t0 = os.clock()
	local acc = 0
	for j = 1, n do acc += forward(x)[1] end
	report("mlp_forward_21k_params", n, os.clock() - t0, string.format("params=%d", params))
end
