/** Loads, follows and saves the controller bindings. */

import { invoke } from '@tauri-apps/api/core'
import { setNotice } from '../app/notice'
import { state } from '../app/state'
import { placeKey } from '../data/keys'
import type { Bindings, BindingsPayload } from '../data/types'
import { drawSettingsTabContent } from '../pages/settings'
import { flashSaved, updateSyncPill } from './config'

/** What the file held when it was last read or written: a save writes only what differs from it. */
let bindingsBase: Bindings | undefined

export function takeBindings(payload: BindingsPayload): void {
  state.bindingsState = payload.bindings
  bindingsBase = structuredClone(payload.bindings)
  state.bindingsPath = payload.path
  state.bindingsExists = payload.exists
  state.bindingsError = undefined
}

/** What the game's own menu changed, for a page that may be open: nothing is drawn again without a change. */
export async function followBindings(): Promise<void> {
  const before = JSON.stringify(state.bindingsState)
  const idle = () => !state.bindingsLoading && !state.capturingBind && !state.savingCount && !state.bindingsSaveTimer && JSON.stringify(state.bindingsState) === before
  if (!state.bindingsState || !idle()) return
  const { bindings, dataDir } = state.config.paths
  try {
    const payload = await invoke<BindingsPayload>('load_bindings', { bindingsPath: bindings, dataDir })
    if (!idle() || bindings !== state.config.paths.bindings || dataDir !== state.config.paths.dataDir) return
    takeBindings(payload)
    if (JSON.stringify(state.bindingsState) === before) return
  } catch (error) {
    if (!idle()) return
    state.bindingsState = undefined
    state.bindingsError = error instanceof Error ? error.message : String(error)
  }
  if (state.tab === 'Settings' && state.settingsTab === 'keybinds') drawSettingsTabContent()
}

export async function refreshBindings(notify = false): Promise<void> {
  state.bindingsLoading = true
  state.bindingsError = undefined
  try {
    const payload = await invoke<BindingsPayload>('load_bindings', {
      bindingsPath: state.config.paths.bindings,
      dataDir: state.config.paths.dataDir,
    })
    takeBindings(payload)
    if (notify) setNotice('Reloaded bindings.ini from disk.')
  } catch (error) {
    state.bindingsState = undefined
    state.bindingsError = error instanceof Error ? error.message : String(error)
    if (notify) setNotice(error, true)
  } finally {
    state.bindingsLoading = false
    if (state.tab === 'Settings' && state.settingsTab === 'keybinds') drawSettingsTabContent()
  }
}

export function persistBindings(label = 'Saved'): Promise<void> {
  window.clearTimeout(state.bindingsSaveTimer)
  state.bindingsSaveTimer = undefined
  // One at a time: each save starts from what the one before it wrote.
  state.bindingsQueue = state.bindingsQueue.then(() => writeBindings(label))
  return state.bindingsQueue
}

async function writeBindings(label: string): Promise<void> {
  if (!state.bindingsState || !bindingsBase) return
  state.savingCount++
  updateSyncPill()
  const sent = structuredClone(state.bindingsState)
  try {
    const payload = await invoke<BindingsPayload>('save_bindings', {
      bindingsPath: state.config.paths.bindings,
      dataDir: state.config.paths.dataDir,
      base: bindingsBase,
      bindings: sent,
    })
    if (JSON.stringify(state.bindingsState) === JSON.stringify(sent)) {
      takeBindings(payload)
      const shown = JSON.stringify(payload.bindings) === JSON.stringify(sent)
      if (!shown && state.tab === 'Settings' && state.settingsTab === 'keybinds' && !state.capturingBind) drawSettingsTabContent()
    } else {
      // Changed again meanwhile: the next save has only that left to write.
      bindingsBase = sent
    }
    if (!state.config.paths.bindings && payload.path) {
      state.config.paths.bindings = payload.path
      await invoke<void>('save_config', { config: state.config })
    }
    flashSaved(label)
  } catch (error) {
    setNotice(error, true)
  } finally {
    state.savingCount = Math.max(0, state.savingCount - 1)
    updateSyncPill()
  }
}

export function scheduleBindingsSave(label = 'Saved', delay = 180): void {
  window.clearTimeout(state.bindingsSaveTimer)
  state.bindingsSaveTimer = window.setTimeout(() => {
    void persistBindings(label)
  }, delay)
}

export function fillRange(range: HTMLInputElement): void {
  const [value, min, max] = [range.value, range.min, range.max].map(Number.parseFloat)
  range.style.setProperty('--fill', `${Math.max(0, Math.min(100, ((value - min) / (max - min)) * 100))}%`)
}

export function commitCapturedKey(token: string): void {
  if (!state.capturingBind || !state.bindingsState) return
  const { action, index } = state.capturingBind
  state.capturingBind = null
  state.bindingsState.keys[action] = placeKey(state.bindingsState.keys[action] ?? [], index, token)
  drawSettingsTabContent()
  void persistBindings('Keybind saved')
}
