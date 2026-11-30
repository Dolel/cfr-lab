--!nonstrict
-- Dice Duel — minimal test client (place in StarterPlayer/StarterPlayerScripts).
-- Builds a plain ScreenGui in code: mode buttons, your die, the claim history, one button per legal
-- action, last result and running score. For testing the bot only; no styling.

local Players = game:GetService("Players")
local ReplicatedStorage = game:GetService("ReplicatedStorage")
local remote = ReplicatedStorage:WaitForChild("DiceDuelRemote")
local player = Players.LocalPlayer

local gui = Instance.new("ScreenGui")
gui.Name = "DiceDuelTest"
gui.ResetOnSpawn = false
gui.Parent = player:WaitForChild("PlayerGui")

local frame = Instance.new("Frame")
frame.Size = UDim2.fromOffset(420, 460)
frame.Position = UDim2.fromOffset(20, 80)
frame.BackgroundColor3 = Color3.fromRGB(30, 30, 36)
frame.Parent = gui

local function label(y, h, text)
	local l = Instance.new("TextLabel")
	l.Size = UDim2.fromOffset(400, h)
	l.Position = UDim2.fromOffset(10, y)
	l.BackgroundTransparency = 1
	l.TextColor3 = Color3.new(1, 1, 1)
	l.TextXAlignment = Enum.TextXAlignment.Left
	l.TextWrapped = true
	l.Font = Enum.Font.Gotham
	l.TextSize = 16
	l.Text = text
	l.Parent = frame
	return l
end

local function button(parent, x, y, w, text, onClick)
	local b = Instance.new("TextButton")
	b.Size = UDim2.fromOffset(w, 30)
	b.Position = UDim2.fromOffset(x, y)
	b.BackgroundColor3 = Color3.fromRGB(70, 90, 140)
	b.TextColor3 = Color3.new(1, 1, 1)
	b.Font = Enum.Font.GothamBold
	b.TextSize = 14
	b.Text = text
	b.Parent = parent
	b.MouseButton1Click:Connect(onClick)
	return b
end

button(frame, 10, 10, 195, "Play: max mode", function() remote:FireServer("start", "max") end)
button(frame, 215, 10, 195, "Play: difficulty (-0.2)", function() remote:FireServer("start", "difficulty", -0.2) end)
local info = label(50, 50, "Choose a mode to start.")
local history = label(100, 60, "")
local result = label(370, 80, "")

local actionsFrame = Instance.new("Frame")
actionsFrame.Size = UDim2.fromOffset(400, 200)
actionsFrame.Position = UDim2.fromOffset(10, 165)
actionsFrame.BackgroundTransparency = 1
actionsFrame.Parent = frame

local function clearActions()
	for _, c in actionsFrame:GetChildren() do c:Destroy() end
end

remote.OnClientEvent:Connect(function(kind, data)
	if kind == "state" then
		info.Text = string.format("Your die: %d   |   mode: %s   |   score: %+d over %d games",
			data.die, data.mode, data.score, data.games)
		history.Text = "Claims: " .. (if #data.claims > 0 then table.concat(data.claims, "  →  ") else "(none yet)")
		clearActions()
		if data.yourTurn then
			for i, text in data.legal do
				local col, row = (i - 1) % 4, math.floor((i - 1) / 4)
				button(actionsFrame, col * 100, row * 36, 95, text, function()
					clearActions()
					remote:FireServer("act", i)
				end)
			end
		end
	elseif kind == "result" then
		result.Text = string.format("Last game: %s doubted \"%s\". Bot die %d, your die %d → %s won.  Score %+d / %d games",
			data.doubter, data.lastClaim, data.botDie, data.yourDie, data.winner, data.score, data.games)
	end
end)
