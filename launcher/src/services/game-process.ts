/** Starts and stops the game. */

import { invoke } from '@tauri-apps/api/core'
import { updateChrome } from '../app/chrome'
import { setNotice } from '../app/notice'
import { isBusyProcess } from '../app/selectors'
import { state } from '../app/state'
import type { ProcessKind } from '../data/types'
import { flushSettingWrites } from './config'
import { resetLiveMetrics } from './live-metrics'

export async function launchProcess(kind: ProcessKind): Promise<void> {
  if (isBusyProcess() || state.runtimeBusy) return
  if (kind === 'play' && !state.ready) return
  state.starting = true
  resetLiveMetrics(kind)
  updateChrome()
  setNotice()

  try {
    await flushSettingWrites()
    await Promise.all([state.configQueue, state.settingsQueue])
    await invoke<void>('start_process', { config: state.config, kind, changes: {} })
  } catch (error) {
    state.telemetry.startedAt = null
    setNotice(error, true)
  } finally {
    state.starting = false
    updateChrome()
  }
}

export async function stopProcess(): Promise<void> {
  if (state.stopping || !state.process?.active) return
  state.stopping = true
  updateChrome()
  try {
    await invoke<void>('stop_process')
  } catch (error) {
    state.stopping = false
    setNotice(error, true)
    updateChrome()
  }
}
