/** Reads the frame rate and the shader counts from the log. */

import { updateTopbarLiveChip } from '../app/chrome'
import { state } from '../app/state'
import type { LogLine, ProcessKind } from '../data/types'
import { updateHeroLiveReadout, updateShaderDrawer } from '../pages/play'

let shaderPipelineSum = 0

// Only show paths observed in the current game session. A queue can be
// available while the title submits no work to it.
export const runtime = { workers: 0, async: 'waiting', direct: false, ahead: false }

function observeRuntime(text: string): void {
  const workers = text.match(/Tequila runtime workers=([5-8])\b/)
  if (workers) runtime.workers = Number(workers[1])
  if (text.includes('Tequila runtime async_work=disabled')) runtime.async = 'off'
  if (text.includes('Tequila runtime async_work=observed')) runtime.async = 'active'
  if (text.includes('title queue calls run in order on larp-submit-ahead')) runtime.ahead = true
  if (/LARP_(HEAP|OBJECT)_DIRECT=1.*?\b(?!0+(?:\.0+)? %)[0-9.]+ % in place/.test(text)) runtime.direct = true
}

export function resetLiveMetrics(kind: ProcessKind): void {
  Object.assign(runtime, { workers: 0, async: 'waiting', direct: false, ahead: false })
  state.telemetry = { startedAt: Date.now(), fps: null, frameMs: null }
  if (kind === 'shaders') {
    state.shaderStats = { translated: null, total: null, cached: null, pipelines: null }
    shaderPipelineSum = 0
  }
}

export function ingestLogMetrics(line: LogLine): void {
  const text = line.text
  if (state.process?.active && state.process.kind === 'play') {
    observeRuntime(text)
    const fpsMatch = text.match(/\b(\d+(?:\.\d+)?)\s*fps(?:,\s*(\d+(?:\.\d+)?)\s*ms\/frame)?/i)
    if (fpsMatch) {
      const fps = Number.parseFloat(fpsMatch[1])
      if (Number.isFinite(fps)) state.telemetry.fps = fps
      if (fpsMatch[2]) {
        const ms = Number.parseFloat(fpsMatch[2])
        if (Number.isFinite(ms)) state.telemetry.frameMs = ms
      }
      updateHeroLiveReadout()
      updateTopbarLiveChip()
    }
  }

  if (state.process?.active && state.process.kind === 'shaders') {
    let changed = false
    const prog = text.match(/PROGRESS\s+(\d+)\/(\d+)/i)
    if (prog) {
      state.shaderStats.translated = Number.parseInt(prog[1], 10)
      state.shaderStats.total = Number.parseInt(prog[2], 10)
      changed = true
    }
    const progs = text.match(/programs\s+(\d+)\s+translated\s+of\s+(\d+)/i)
    if (progs) {
      state.shaderStats.translated = Number.parseInt(progs[1], 10)
      state.shaderStats.total = Number.parseInt(progs[2], 10)
      changed = true
    }
    const cachedKv = text.match(/(?:cached|cache\s*hits?)[=:\s]+(\d+)/i)
    if (cachedKv) {
      state.shaderStats.cached = Number.parseInt(cachedKv[1], 10)
      changed = true
    } else {
      const dups = text.match(/containers\s+\d+\s+\((\d+)\s+duplicates?\s+skipped\)/i)
      if (dups) {
        state.shaderStats.cached = Number.parseInt(dups[1], 10)
        changed = true
      }
    }
    const pipeKv = text.match(/pipelines[=:\s]+(\d+)/i)
    if (pipeKv) {
      state.shaderStats.pipelines = Number.parseInt(pipeKv[1], 10)
      changed = true
    } else {
      const dxilPipe = text.match(/(\d+)\s+pipelines\b/i)
      if (dxilPipe) {
        shaderPipelineSum += Number.parseInt(dxilPipe[1], 10)
        state.shaderStats.pipelines = shaderPipelineSum
        changed = true
      }
    }
    if (changed) updateShaderDrawer()
  }
}
