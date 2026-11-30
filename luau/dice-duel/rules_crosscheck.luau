--!strict
-- Prints random Dice Duel games and their payoff for player 0, for cross-checking against Python.
-- Usage: luau rules_crosscheck.luau -a <sides> <n>   then: python -I ../../python/tests/check_rules_dump.py <dump>
local DiceDuel = require("./DiceDuel")
local args = { ... }
local sides, n = tonumber(args[1]) or 4, tonumber(args[2]) or 2000
local g = DiceDuel.new(sides)
local seed = 12345
local function rnd(): number
	seed = (seed * 1103515245 + 12345) % 2147483648
	return seed / 2147483648
end
for _ = 1, n do
	local d0, d1 = 1 + math.floor(rnd() * sides), 1 + math.floor(rnd() * sides)
	local claims = {}
	while true do
		local acts = g:actions(claims)
		local a = acts[1 + math.floor(rnd() * #acts)]
		if a == -1 then break end
		table.insert(claims, a)
	end
	print(string.format("GAME %d %d %s %d", d0, d1, table.concat(claims, "."), g:doubtPayoff0(d0, d1, claims)))
end
