/** Checks the folders and reads the settings again. */

import { invoke } from '@tauri-apps/api/core'
import { open } from '@tauri-apps/plugin-dialog'
import { updateChrome } from '../app/chrome'
import { renderPane } from '../app/navigation'
import { setNotice } from '../app/notice'
import { state } from '../app/state'
import { pathFields } from '../data/controls'
import type { Paths, Values } from '../data/types'
import { refreshMods } from '../pages/mods'
import { updateFactsBar } from '../pages/play'
import { drawSettingsTabContent, refreshSettingsViewPreservingFocus } from '../pages/settings'
import { el } from '../ui/dom'
import { persistBindings, refreshBindings } from './bindings'
import { flushSettingWrites, saveConfig } from './config'
import { refreshRuntimes } from './runtimes'

export async function refreshReady(): Promise<void> {
  const allKeys: (keyof Paths)[] = ['gameDir', 'larpExe', 'dataDir', 'cacheDir', 'bindings', 'shaderReplace']
  const requiredKeys: (keyof Paths)[] = ['gameDir', 'larpExe', 'dataDir', 'cacheDir']
  const snapshot = allKeys.map(k => state.config.paths[k])

  const results = await Promise.allSettled(
    allKeys.map((key, i) => invoke<void>('check_path', { key, path: snapshot[i] })),
  )

  if (allKeys.some((k, i) => state.config.paths[k] !== snapshot[i])) return

  const wasReady = state.ready
  allKeys.forEach((key, i) => {
    const field = pathFields.find(f => f.key === key)!
    const raw = snapshot[i]
    const res = results[i]
    if (res.status === 'fulfilled') {
      if (field.optional && !raw) {
        state.pathStates[key] = { state: 'optional', detail: key === 'shaderReplace' ? 'Auto' : 'Optional' }
      } else {
        state.pathStates[key] = { state: 'ok', detail: field.optional ? 'Active' : 'Ready' }
      }
    } else {
      const reason = String(res.reason ?? 'Invalid path')
      state.pathStates[key] = {
        state: raw ? 'error' : 'missing',
        detail: raw ? reason : 'Not set',
      }
    }
  })

  state.ready = requiredKeys.every(k => state.pathStates[k].state === 'ok')
  if (state.tab === 'Play' && (wasReady !== state.ready || !state.ready)) {
    renderPane()
  } else if (state.tab === 'Play') {
    updateFactsBar()
    updateChrome()
  } else if (state.tab === 'Settings' && (state.settingsTab === 'game' || state.settingsTab === 'advanced')) {
    drawSettingsTabContent()
    updateChrome()
  } else {
    updateChrome()
  }
}

export async function refreshSettings(report = false): Promise<void> {
  if (state.savingCount > 0 || Object.keys(state.pendingSettingWrites).length > 0 || !state.config.paths.dataDir) return
  const request = ++state.settingsRequest
  const dataDir = state.config.paths.dataDir
  const [snapshot, backup] = await Promise.allSettled([
    invoke<Values>('load_settings', { dataDir }),
    invoke<boolean>('has_settings_backup', { dataDir }),
  ])
  if (request !== state.settingsRequest || dataDir !== state.config.paths.dataDir) return
  const changed = snapshot.status === 'fulfilled' && JSON.stringify(snapshot.value) !== JSON.stringify(state.values)
  const backupChanged = backup.status === 'fulfilled' && backup.value !== state.hasSettingsBackup
  if (snapshot.status === 'fulfilled') state.values = snapshot.value
  if (backup.status === 'fulfilled') state.hasSettingsBackup = backup.value
  if (changed || (backupChanged && state.tab === 'Settings' && state.settingsTab === 'graphics')) {
    refreshSettingsViewPreservingFocus()
  }
  if (report) {
    if (snapshot.status === 'rejected') setNotice(snapshot.reason, true)
    else if (backup.status === 'rejected') setNotice(backup.reason, true)
    else setNotice('Reloaded settings.ini from disk.')
  }
}

export async function changePath(key: keyof Paths | 'mfgUnlocker', value: string): Promise<void> {
  const previous = key === 'mfgUnlocker' ? state.config.launch.mfgUnlocker : state.config.paths[key]
  if (value === previous) return
  const input = el<HTMLInputElement>('path-' + key)
  try {
    await invoke<void>('check_path', { key, path: value })
    if (key === 'dataDir') await flushSettingWrites()
    // The controls beside the saves, or in the file chosen until now, before the page turns to another one.
    if (state.bindingsSaveTimer) void persistBindings()
    await state.bindingsQueue
    if (key === 'mfgUnlocker') state.config.launch.mfgUnlocker = value
    else state.config.paths[key] = value
    if (input) input.value = input.title = value
    setNotice()
    await saveConfig(key === 'mfgUnlocker' ? 'Custom MFG DLL' : pathFields.find(f => f.key === key)?.label)

    if (key === 'dataDir') {
      state.settingsRequest++
      state.values = {}
      state.hasSettingsBackup = false
      await refreshSettings()
      if (previous) {
        setNotice(`Data folder changed. Existing saves in "${previous}" were not moved — use PC Setup → Import Saves if you want to copy them here.`)
      }
    }
    if (key === 'bindings' || key === 'dataDir') {
      state.bindingsState = undefined
      await refreshBindings()
    }
    if (key === 'larpExe') {
      state.packages = []
      state.runtimesChecked = false
      state.runtimeRequest++
      void refreshRuntimes(state.tab === 'Runtimes')
      state.modList = undefined
      state.modsError = undefined
      state.modReplace = undefined
      state.modsRequest++
      if (state.tab === 'Mods') void refreshMods()
    }
    if (state.tab === 'Settings') drawSettingsTabContent()
    await refreshReady()
  } catch (error) {
    if (input && (key === 'mfgUnlocker' ? state.config.launch.mfgUnlocker : state.config.paths[key]) === previous) {
      input.value = previous
    }
    setNotice(error, true)
  }
}

export async function pickPath(key: keyof Paths | 'mfgUnlocker'): Promise<void> {
  const field = pathFields.find(f => f.key === key)
  const ext = key === 'mfgUnlocker' ? 'dll' : field?.ext
  const current = key === 'mfgUnlocker' ? state.config.launch.mfgUnlocker : state.config.paths[key]
  const chosen = await open({
    title: 'Select ' + (field?.label ?? 'MFG-Unlocker DLL'),
    directory: !ext,
    multiple: false,
    defaultPath: current || undefined,
    filters: ext ? [{ name: ext.toUpperCase() + ' files', extensions: [ext] }] : undefined,
  })
  if (typeof chosen === 'string') await changePath(key, chosen)
}
