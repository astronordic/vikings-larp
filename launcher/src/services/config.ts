/** Saves the configuration and the title settings. */

import { invoke } from '@tauri-apps/api/core'
import { updateChrome } from '../app/chrome'
import { setNotice } from '../app/notice'
import { settingValue } from '../app/selectors'
import { state } from '../app/state'
import type { Values } from '../data/types'
import { translateString } from '../i18n/i18n'
import { refreshSettingsViewPreservingFocus } from '../pages/settings'
import { el, esc } from '../ui/dom'
import { formatChoiceLabel } from '../ui/format'
import { presetDisabled } from './presets'
import { refreshSettings } from './readiness'

let settingFlushTimer: number | undefined

let saveFlashText = ''

let saveFlashTimer: number | undefined

let colorSaveTimer: number | undefined

export function flashSaved(label: string): void {
  saveFlashText = label
  window.clearTimeout(saveFlashTimer)
  updateSyncPill()
  saveFlashTimer = window.setTimeout(() => {
    saveFlashText = ''
    updateSyncPill()
  }, 2400)
}

export function updateSyncPill(): void {
  const pill = el('settings-sync-pill')
  if (!pill) return
  if (state.savingCount > 0) {
    pill.classList.add('is-busy')
    pill.innerHTML = `<span class="dot live"></span><span>Saving…</span>`
  } else if (saveFlashText) {
    pill.classList.remove('is-busy')
    pill.innerHTML = `<span class="dot ok"></span><span>${esc(saveFlashText)}</span>`
  } else {
    pill.classList.remove('is-busy')
    pill.innerHTML = `<span class="dot ok"></span><span>Auto-saved</span>`
  }
  pill.classList.toggle('is-flash', state.savingCount === 0 && !!saveFlashText)
  pill.title = 'Changes save automatically'
}

export function saveConfig(flashLabel?: string): Promise<void> {
  const snapshot = structuredClone(state.config)
  state.savingCount++
  updateSyncPill()
  const write = state.configQueue.then(() => invoke<void>('save_config', { config: snapshot }))
  state.configQueue = write
    .then(() => {
      if (flashLabel) flashSaved(`Saved · ${translateString(flashLabel)}`)
    })
    .catch(error => setNotice(error, true))
    .finally(() => {
      state.savingCount = Math.max(0, state.savingCount - 1)
      updateSyncPill()
    })
  return write
}

// Carry failures through the current batch so a preset never replaces unsaved edits.
export function queueSettingsWrite(write: (previousSaved: boolean) => Promise<void>): Promise<boolean> {
  state.savingCount++
  state.settingsRequest++
  updateSyncPill()
  const queued = state.settingsQueue
    .then(async previousSaved => {
      await write(previousSaved)
      return previousSaved
    })
    .catch(error => {
      setNotice(error, true)
      return false
    })
    .then(saved => {
      state.savingCount--
      updateSyncPill()
      if (state.settingsQueue === queued) {
        state.settingsQueue = Promise.resolve(true)
        if (!saved) void refreshSettings()
      }
      return saved
    })
  state.settingsQueue = queued
  return queued
}

export function flushSettingWrites(flashLabel?: string): Promise<boolean> {
  window.clearTimeout(settingFlushTimer)
  settingFlushTimer = undefined
  const batch = { ...state.pendingSettingWrites }
  const keys = Object.keys(batch)
  if (!keys.length) return state.settingsQueue
  state.pendingSettingWrites = {}

  if (!state.config.paths.dataDir) {
    setNotice('Configure Data Directory in Settings → Game & Paths to save settings.ini.', true)
    return Promise.resolve(false)
  }

  const dataDir = state.config.paths.dataDir
  return queueSettingsWrite(async () => {
    state.values = await invoke<Values>('save_settings', { dataDir, changes: batch })
    if (flashLabel) flashSaved(`Saved · ${translateString(flashLabel)}`)
  })
}

export function saveTitleSetting(key: string, nextValue: string, label?: string, debounceMs = 0): void {
  if (nextValue === 'default') delete state.values[key]
  else state.values[key] = nextValue
  state.pendingSettingWrites[key] = nextValue

  // Beer RR runs on DLSS Ray Reconstruction: one click turns on all three. Without either of
  // the two it does nothing, so turning one off turns Beer RR off as well.
  if (key === 'beer_rr' && nextValue === 'on') {
    const up = settingValue('upscaler')
    if (up !== 'default' && up !== 'dlss') state.values.upscaler = state.pendingSettingWrites.upscaler = 'dlss'
    state.values.ray_reconstruction = state.pendingSettingWrites.ray_reconstruction = 'on'
  } else if (
    settingValue('beer_rr') === 'on' &&
    ((key === 'ray_reconstruction' && nextValue !== 'on') ||
      (key === 'upscaler' && nextValue !== 'default' && nextValue !== 'dlss'))
  ) {
    state.values.beer_rr = state.pendingSettingWrites.beer_rr = 'off'
  }

  const readable = label ?? state.definitions.get(key)?.label ?? key
  const valLabel = nextValue === 'default' ? 'Auto' : formatChoiceLabel(nextValue)
  const flashMsg = `${translateString(readable)}: ${translateString(valLabel)}`

  if (debounceMs > 0) {
    window.clearTimeout(settingFlushTimer)
    settingFlushTimer = window.setTimeout(() => {
      void flushSettingWrites(flashMsg)
    }, debounceMs)
  } else {
    void flushSettingWrites(flashMsg)
  }
}

export function scheduleColorSave(): void {
  window.clearTimeout(colorSaveTimer)
  colorSaveTimer = window.setTimeout(() => {
    void saveConfig().catch(() => undefined)
  }, 220)
}

export async function replaceSettings(command: 'apply_ps5_pro_preset' | 'apply_console_preset' | 'restore_settings_backup', target?: string): Promise<boolean> {
  if (presetDisabled()) return false
  const dataDir = state.config.paths.dataDir
  const applying = command !== 'restore_settings_backup'
  const focusId = document.querySelector<HTMLButtonElement>('.share-settings button:focus')?.id
  state.presetBusy = true
  updateChrome()
  void flushSettingWrites()
  const done = await queueSettingsWrite(async previousSaved => {
    if (!previousSaved) return
    state.values = await invoke<Values>(command, target ? { dataDir, console: target } : { dataDir })
    state.hasSettingsBackup = applying
    setNotice(command === 'apply_console_preset'
      ? (target === 'series-x'
        ? 'Series X Preset applied (previous settings backed up to settings-old.ini)'
        : 'Series S Preset applied (previous settings backed up to settings-old.ini)')
      : applying
        ? 'PS5 Pro Preset applied (previous settings backed up to settings-old.ini)'
        : 'Previous settings.ini restored')
  })
  state.presetBusy = false
  updateChrome()
  refreshSettingsViewPreservingFocus()
  if (focusId && document.activeElement === document.body) {
    el(focusId)?.focus({ preventScroll: true })
  }
  return done
}
