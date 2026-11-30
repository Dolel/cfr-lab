"""Cross-check Luau Dice Duel rules against Python: python -I tests/check_rules_dump.py <sides> <dump>"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from cfrlab.games import DiceDuel
g = DiceDuel(int(sys.argv[1])); bad = n = 0
for line in open(sys.argv[2]):
    if not line.startswith("GAME"): continue
    _, d0, d1, cl, u = line.split() if len(line.split()) == 5 else (line.split()[:3] + [""] + line.split()[3:])
    claims = [int(x) for x in cl.split(".")] if cl else []
    h = ((int(d0), int(d1)),) + tuple(claims) + ("D",)
    for k in range(1, len(h)):                     # every action must be legal in Python too
        assert h[k] in g.actions(h[:k]), (line, k)
    n += 1; bad += g.utility(h, 0) != int(u)
print(f"{n} games, {bad} payoff mismatches")
