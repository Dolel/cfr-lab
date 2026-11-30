# Dice Duel bot — installation in Roblox Studio and Experiment 6b protocol

Standalone prototype (no link with any existing game). Everything runs on the server; the client only
sends intents. Estimated time: about 30 minutes.

## 1. Install (empty Baseplate place)
1. In **ServerScriptService**, create a **Folder** named `DiceDuel`. Inside it, create five
   **ModuleScripts** named exactly `DiceDuel`, `Solver`, `OpponentModel`, `Bot` and `EquilibriumS4`.
   Paste the contents of the files with the same names (`../DiceDuel.luau`, `../Solver.luau`,
   `../OpponentModel.luau`, `../Bot.luau`, `../EquilibriumS4.luau`).
2. In **ServerScriptService**, create a **Script** `DiceDuelServer` and paste `DiceDuelServer.server.luau`.
3. In **StarterPlayer → StarterPlayerScripts**, create a **LocalScript** `DiceDuelClient` and paste
   `DiceDuelClient.client.luau`.
4. Optional (Experiment 6b): in **ServerScriptService**, create a **Script** `DiceDuelBenchmark`, paste
   `DiceDuelBenchmark.server.luau`, and set **Enabled = false** until step 4.
5. For DataStore persistence in Studio: publish the place, then *Game Settings → Security → Enable
   Studio Access to API Services*.

## 2. Play test (≈ 10 min)
1. Press **Play**. Output should show `[DiceDuel] equilibrium loaded from module in … s`.
2. Click **Play: max mode** and play about 60 games. Try a recognisable habit, e.g. *never doubt*
   unless the claim is obviously false. The bot's update after game 50 prints
   `[DiceDuel] <name> update (max) in … s`.
3. Restart with **Play: difficulty (-0.2)**. The bot aims to lose 0.2 points per game on average
   (about 60% wins for you).
4. Stop. Output prints the mean bot decision time.

## 3. What to report (copy from Output)
- Every line starting with `[DiceDuel]`.
- Any error message (with the script name and line).
- Your impression: did the bot seem to adapt in max mode? Was difficulty mode noticeably easier?

## 4. Experiment 6b measurements (≈ 10 min)
1. Enable `DiceDuelBenchmark` and press **Run** (server only) or Play.
2. Copy every line starting with `[6b]`. It covers solve time, exact best response, time-sliced RNR
   re-solve, ns per decision, model update time and the DataStore round trip.
3. Optional, on a **live server**: publish, join from the Roblox app, open the developer console (F9) →
   Server log, and copy the `[6b]` lines again (real server hardware).

## 5. Known limits of this prototype
- The model is saved every 20 games and on leaving; DataStore budget: 60 + 40 × players requests/min.
- Re-solves (max mode) are time-sliced with `task.wait()` every 20,000 nodes. On Dice Duel 4 they took
  ≈ 4 s CPU in standalone Luau (VM, contended); expect a few seconds of wall time on a server.
- No UI polish, no anti-spam rate limit beyond turn and legality checks.
