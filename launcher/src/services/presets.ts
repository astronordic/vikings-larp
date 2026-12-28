/** Presets, and settings shared as a file. */

import { invoke } from '@tauri-apps/api/core'
import { open, save } from '@tauri-apps/plugin-dialog'
import { updateChrome } from '../app/chrome'
import { setNotice } from '../app/notice'
import { isBusyProcess } from '../app/selectors'
import { state } from '../app/state'
import type { Config } from '../app/state'
import { advancedEngineFields, advancedOverrideFields, graphicsTabFields, postfxFields, upscalingTabFields, worldFields } from '../data/controls'
import type { LaunchOptions } from '../data/controls'
import type { BindingsPayload, Values } from '../data/types'
import { updateQuickGraphics } from '../pages/quick-graphics'
import { drawSettingsTabContent, refreshSettingsViewPreservingFocus } from '../pages/settings'
import { takeBindings } from './bindings'
import { flashSaved, flushSettingWrites, queueSettingsWrite, saveConfig, updateSyncPill } from './config'

export function presetDisabled(): boolean {
  return !state.config.paths.dataDir || isBusyProcess() || state.presetBusy
}

export function presetActive(presetValues: Values | null): boolean {
  if (!presetValues) return false
  const preset = Object.entries(presetValues)
  // A PS5 Pro file from before Beer RR has no line for it: that is off.
  return preset.length > 0 && preset.every(([key, value]) =>
    state.values[key] === value || (key === 'beer_rr' && value === 'off' && (state.values[key] ?? 'default') === 'default'))
}

type ImportedSettings = { config: Config; values: Values; launchCount: number; settingsCount: number; tequila: string }

export async function loadPs5PresetValues(): Promise<void> {
  if (state.ps5PresetValues) return
  try {
    state.ps5PresetValues = await invoke<Values>('ps5_pro_preset_values')
    updateQuickGraphics()
  } catch {
    state.ps5PresetValues = null
  }
}

export async function exportSettings(): Promise<void> {
  if (presetDisabled()) return
  const now = new Date()
  const date = new Date(now.getTime() - now.getTimezoneOffset() * 60_000).toISOString().slice(0, 10)
  const path = await save({
    title: 'Export settings',
    defaultPath: `vikings-larp-settings-${date}.json`,
    filters: [{ name: 'vikings-larp settings', extensions: ['json'] }],
  })
  if (!path) return
  await flushSettingWrites()
  await state.configQueue.catch(() => undefined)
  try {
    await invoke<void>('export_settings', { path, dataDir: state.config.paths.dataDir, launch: state.config.launch })
    setNotice(`Settings exported to ${path}`)
  } catch (error) {
    setNotice(error, true)
  }
}

export async function importSettings(): Promise<void> {
  if (presetDisabled()) return
  const chosen = await open({
    title: 'Import settings',
    multiple: false,
    directory: false,
    filters: [{ name: 'vikings-larp settings', extensions: ['json'] }],
  })
  if (typeof chosen !== 'string') return
  const dataDir = state.config.paths.dataDir
  state.presetBusy = true
  updateChrome()
  void flushSettingWrites()
  await state.configQueue.catch(() => undefined)
  await queueSettingsWrite(async previousSaved => {
    if (!previousSaved) return
    const result = await invoke<ImportedSettings>('import_settings', { path: chosen, dataDir, config: state.config })
    state.config.launch = result.config.launch
    state.values = result.values
    state.hasSettingsBackup = true
    setNotice(`Imported ${result.settingsCount} graphics settings and ${result.launchCount} launch options. Your previous settings were backed up.`)
  })
  state.presetBusy = false
  updateChrome()
  refreshSettingsViewPreservingFocus()
}

export function applyBestPreset(): void {
  state.config.launch.useMfgUnlocker = true
  void saveConfig('MFG-Unlocker: On').catch(() => undefined)
  state.pendingSettingWrites.upscaler = 'dlss'
  state.pendingSettingWrites.upscaler_mode = 'quality'
  state.pendingSettingWrites.frame_generation = '2x'
  state.pendingSettingWrites.reflex = 'on'
  state.values.upscaler = 'dlss'
  state.values.upscaler_mode = 'quality'
  state.values.frame_generation = '2x'
  state.values.reflex = 'on'
  void flushSettingWrites('DLSS Quality + DLSS FG 2× + Reflex')
  refreshSettingsViewPreservingFocus()
}

export async function resetActiveSettingsTab(): Promise<void> {
  if (state.settingsTab === 'keybinds') {
    state.capturingBind = null
    state.savingCount++
    updateSyncPill()
    try {
      const payload = await invoke<BindingsPayload>('reset_bindings', {
        bindingsPath: state.config.paths.bindings,
        dataDir: state.config.paths.dataDir,
      })
      takeBindings(payload)
      if (!state.config.paths.bindings && payload.path) {
        state.config.paths.bindings = payload.path
        await invoke<void>('save_config', { config: state.config })
      }
      drawSettingsTabContent()
      flashSaved('Keybinds reset')
    } catch (error) {
      setNotice(error, true)
    } finally {
      state.savingCount = Math.max(0, state.savingCount - 1)
      updateSyncPill()
    }
    return
  }

  const resetKeys = (keys: string[]) => {
    let launchChanged = false
    for (const key of keys) {
      if (key === 'resolution') {
        state.config.launch.resolution = state.boot.defaultLaunch.resolution
        launchChanged = true
        continue
      }
      const def = state.definitions.get(key)
      if (def && !def.launchOnly) {
        delete state.values[key]
        state.pendingSettingWrites[key] = 'default'
      } else if (key in state.boot.defaultLaunch) {
        Object.assign(state.config.launch, { [key]: state.boot.defaultLaunch[key as keyof LaunchOptions] })
        launchChanged = true
      }
    }
    return launchChanged
  }

  let launchChanged = false
  let tabLabel = ''
  if (state.settingsTab === 'graphics') {
    tabLabel = 'Graphics'
    launchChanged = resetKeys([...graphicsTabFields, ...postfxFields, ...worldFields])
  } else if (state.settingsTab === 'upscaling') {
    tabLabel = 'Upscaling & Frame Gen'
    launchChanged = resetKeys(upscalingTabFields)
  } else if (state.settingsTab === 'advanced') {
    tabLabel = 'Advanced'
    const allAdv = [
      ...advancedEngineFields,
      ...advancedOverrideFields,
      ...[...state.definitions.values()].filter(d => d.advanced).map(d => d.key),
    ]
    launchChanged = resetKeys(allAdv)
  }

  drawSettingsTabContent()
  if (launchChanged) await saveConfig(`${tabLabel} reset`)
  await flushSettingWrites(`${tabLabel} reset`)
}

/** Mirrors `pcsetup::recommended_preset` (Rust): console and texture detail by VRAM. */
export function recommendedPreset(): { console: string; texture: string } | null {
  const gb = (state.hardware?.vramBytes ?? 0) / 2 ** 30
  if (gb <= 0) return null
  if (gb < 7) return { console: 'series-s', texture: '2 levels down' }
  if (gb < 11) return { console: 'series-s', texture: 'default' }
  return null
}
