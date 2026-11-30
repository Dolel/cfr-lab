--!strict
-- Dice Duel rules (ModuleScript). Same game as cfrlab/games.py DiceDuel:
-- each player rolls one private die with `sides` faces; players alternate strictly increasing
-- claims "at least q of BOTH dice show r" (q in {1,2}); claim index c = (q-1)*sides + (r-1);
-- player 0 must open with a claim; instead of claiming one may doubt (action DOUBT = -1);
-- on a doubt the dice are revealed: a true claim makes the doubter lose, a false one the claimant.
-- Payoff +1 / -1. Information-set key: "<own die>|<claim indices joined by '.'>" (as in Python).

local DiceDuel = {}
DiceDuel.__index = DiceDuel
DiceDuel.DOUBT = -1

export type Game = typeof(setmetatable({} :: { sides: number, nClaims: number }, DiceDuel))

function DiceDuel.new(sides: number): Game
	return setmetatable({ sides = sides, nClaims = 2 * sides }, DiceDuel)
end

function DiceDuel.claim(self: Game, c: number): (number, number)
	return math.floor(c / self.sides) + 1, (c % self.sides) + 1
end

-- legal actions after `claims` (array of claim indices); opening has no doubt
function DiceDuel.actions(self: Game, claims: { number }): { number }
	local out = {}
	local n = #claims
	local from = if n == 0 then 0 else claims[n] + 1
	for c = from, self.nClaims - 1 do
		table.insert(out, c)
	end
	if n > 0 then table.insert(out, DiceDuel.DOUBT) end
	return out
end

function DiceDuel.toAct(_self: Game, claims: { number }): number
	return #claims % 2 -- player 0 opens
end

function DiceDuel.key(_self: Game, ownDie: number, claims: { number }): string
	return tostring(ownDie) .. "|" .. table.concat(claims, ".")
end

-- outcome when the player to act doubts: returns payoff for player 0
function DiceDuel.doubtPayoff0(self: Game, d0: number, d1: number, claims: { number }): number
	local q, r = self:claim(claims[#claims])
	local count = (if d0 == r then 1 else 0) + (if d1 == r then 1 else 0)
	local doubter = #claims % 2
	local winner = if count >= q then 1 - doubter else doubter
	return if winner == 0 then 1 else -1
end

function DiceDuel.actionLabel(self: Game, a: number): string
	if a == DiceDuel.DOUBT then return "Doubt" end
	local q, r = self:claim(a)
	return string.format("%d x %d", q, r)
end

return DiceDuel
