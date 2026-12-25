--[[
  FPV Audio Mux — Universal Open-Source EdgeTX Flight Audio Telemetry Logger
  File: /SCRIPTS/FUNCTIONS/fpvmux.lua  (<= 6 chars required by EdgeTX Function Scripts)

  Compatibility:
    - EdgeTX 2.8+ / 2.9 / 2.10 / 2.11+ (both B&W LCD and ColorLCD radios)
    - Works with ANY channel order (AETR / TAER / etc.) by reading standard
      stick sources ("thr", "rud", "ele", "ail") instead of hard-coded ch1..ch4.
    - Auto-detects optional telemetry sensors (RxBt/Cell, Curr, FM) — never
      errors when a sensor is absent or on non-telemetry receivers.
    - Note: the `fm` column comes from EdgeTX `getFlightMode()` (radio model
      flight mode index), NOT Betaflight flight controller ANGLE/ACRO mode.
    - Buffered SD writes (~33 Hz / 30 ms) to minimize SD card wear & stutter.

  How to install (on any EdgeTX radio):
    1. Copy this file to SD card: /SCRIPTS/FUNCTIONS/fpvmux.lua
    2. In Model -> Special Functions, add a row:
         Switch: ON (or your ARM switch directly if ARM_SOURCE = nil below)
         Action: Lua Script
         Param:  fpvmux
         Enable: [x]
    3. Logs are saved automatically under /LOGS/YYYYMMDD_HHMMSS_FPV.log
       (auto-suffixed _01, _02 on same-second restarts) whenever armed,
       and closed cleanly upon disarm.

  License: MIT (part of FPV Audio Mux)
]]

--------------------------------------------------------------------------------
-- User Configuration (10-second setup; defaults work out-of-the-box for ELRS)
--------------------------------------------------------------------------------
-- Channel/source used to detect armed state.
-- Set to nil to record unconditionally whenever the Special Function switch is ON.
local ARM_SOURCE = "ch5"

-- Threshold in EdgeTX raw units (-1024 .. +1024).
-- 200 works both for standard ELRS CH5 (+1000) and half-offset setups (+512).
local ARM_THRESHOLD = 200

-- Sampling period in EdgeTX ticks (1 tick = 10 ms).
-- 3 ticks = 30 ms (~33.3 Hz), 5 ticks = 50 ms (20 Hz).
local SAMPLE_INTERVAL_TICKS = 3

-- Number of lines buffered in RAM before flushing to SD card.
local FLUSH_BATCH_LINES = 20

-- Minimum ticks after disarm before closing file (avoids splitting on brief switch glitches).
local DISARM_GRACE_TICKS = 50  -- 0.50 s

-- Telemetry sensor names to probe automatically (first available wins).
local VBAT_SENSORS = { "RxBt", "VFAS", "Cell", "Batt" }
local CURR_SENSORS = { "Curr" }
--------------------------------------------------------------------------------

local logFile = nil
local isLogging = false
local startTick = 0
local lastSampleTick = 0
local disarmSinceTick = 0
local lineBuf = {}
local bufCount = 0

-- Resolved source IDs (cached once in init for minimal CPU load)
local idThr, idRud, idEle, idAil = nil, nil, nil, nil
local idArm = nil
local idVbat = nil
local idCurr = nil

local function resolveFieldId(name)
  if not name or not getFieldInfo then
    return nil
  end
  local info = getFieldInfo(name)
  if info and info.id then
    return info.id
  end
  return nil
end

local function resolveFirstAvailable(candidates)
  for i = 1, #candidates do
    local id = resolveFieldId(candidates[i])
    if id then
      return id
    end
  end
  return nil
end

local function readSource(id, fallbackName)
  if id then
    local v = getValue(id)
    if type(v) == "number" then
      return v
    end
  elseif fallbackName then
    local v = getValue(fallbackName)
    if type(v) == "number" then
      return v
    end
  end
  return 0
end

local function readOptionalTelemetry(id)
  if not id then
    return ""
  end
  local v = getValue(id)
  if type(v) == "number" and v > 0.01 then
    return string.format("%.2f", v)
  end
  return ""
end

local function isArmedNow()
  if ARM_SOURCE == nil then
    return true
  end
  local v = readSource(idArm, ARM_SOURCE)
  return v > ARM_THRESHOLD
end

local function flushBuffer()
  if logFile and bufCount > 0 then
    io.write(logFile, table.concat(lineBuf, "\n") .. "\n")
    lineBuf = {}
    bufCount = 0
  end
end

local function closeLog()
  if logFile then
    flushBuffer()
    io.close(logFile)
    logFile = nil
  end
  isLogging = false
  disarmSinceTick = 0
  lineBuf = {}
  bufCount = 0
end

local function fileExists(path)
  local probe = io.open(path, "r")
  if probe then
    io.close(probe)
    return true
  end
  return false
end

local function pickUniqueLogPath(dt)
  local base = string.format(
    "/LOGS/%04d%02d%02d_%02d%02d%02d",
    dt.year or 2026,
    dt.mon or 1,
    dt.day or 1,
    dt.hour or 0,
    dt.min or 0,
    dt.sec or 0
  )
  local cand = base .. "_FPV.log"
  if not fileExists(cand) then
    return cand
  end
  for seq = 1, 99 do
    cand = string.format("%s_%02d_FPV.log", base, seq)
    if not fileExists(cand) then
      return cand
    end
  end
  return nil
end

local function openNewLog(nowTick)
  local dt = getDateTime()
  local fname = pickUniqueLogPath(dt)
  if not fname then
    return false
  end
  local f = io.open(fname, "w")
  if not f then
    return false
  end
  logFile = f
  startTick = nowTick
  lastSampleTick = nowTick - SAMPLE_INTERVAL_TICKS
  disarmSinceTick = 0
  lineBuf = {
    "# FPVMUX_LOG v1",
    "# columns: t,thr,yaw,pitch,roll,vbat,curr,fm",
  }
  bufCount = 2
  isLogging = true
  return true
end

local function getFlightModeIndex()
  if getFlightMode then
    local fm = getFlightMode()
    if type(fm) == "number" then
      return fm
    end
  end
  return 0
end

local function init()
  idThr = resolveFieldId("thr")
  idRud = resolveFieldId("rud")
  idEle = resolveFieldId("ele")
  idAil = resolveFieldId("ail")
  if ARM_SOURCE then
    idArm = resolveFieldId(ARM_SOURCE)
  end
  idVbat = resolveFirstAvailable(VBAT_SENSORS)
  idCurr = resolveFirstAvailable(CURR_SENSORS)
end

local function run()
  local now = getTime()
  local armed = isArmedNow()

  if armed then
    disarmSinceTick = 0
    if not isLogging then
      -- Re-probe telemetry sensors right before arming (sensors may appear after RX link-up)
      if not idVbat then idVbat = resolveFirstAvailable(VBAT_SENSORS) end
      if not idCurr then idCurr = resolveFirstAvailable(CURR_SENSORS) end
      if not openNewLog(now) then
        return
      end
    end
  else
    if isLogging then
      if disarmSinceTick == 0 then
        disarmSinceTick = now
      elseif (now - disarmSinceTick) >= DISARM_GRACE_TICKS then
        closeLog()
        return
      end
    else
      return
    end
  end

  if (now - lastSampleTick) < SAMPLE_INTERVAL_TICKS then
    return
  end
  lastSampleTick = now

  local elapsed = (now - startTick) / 100.0
  local thr = math.floor(readSource(idThr, "thr") + 0.5)
  local yaw = math.floor(readSource(idRud, "rud") + 0.5)
  local pit = math.floor(readSource(idEle, "ele") + 0.5)
  local rol = math.floor(readSource(idAil, "ail") + 0.5)
  local vbatStr = readOptionalTelemetry(idVbat)
  local currStr = readOptionalTelemetry(idCurr)
  local fm = getFlightModeIndex()

  bufCount = bufCount + 1
  lineBuf[bufCount] = string.format(
    "%.2f,%d,%d,%d,%d,%s,%s,%d",
    elapsed, thr, yaw, pit, rol, vbatStr, currStr, fm
  )

  if bufCount >= FLUSH_BATCH_LINES then
    flushBuffer()
  end
end

local function bg()
  -- Ensure file is cleanly closed if Special Function switch is turned off
  if isLogging then
    closeLog()
  end
end

return { init = init, run = run, background = bg }
