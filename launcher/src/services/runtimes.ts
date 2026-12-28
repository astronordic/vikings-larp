/** Checks and installs the runtime files. */

import { invoke } from '@tauri-apps/api/core'
import { open } from '@tauri-apps/plugin-dialog'
import { updateChrome } from '../app/chrome'
import { renderPane } from '../app/navigation'
import { setNotice } from '../app/notice'
import { isBusyProcess, larpRootDir } from '../app/selectors'
import { state } from '../app/state'
import type { Package } from '../data/types'
import { updateFactsBar } from '../pages/play'
import { updateQuickGraphics } from '../pages/quick-graphics'
import { drawRuntimeProgress } from '../pages/runtimes'
import { drawSettingsTabContent } from '../pages/settings'

export function runtimeFolderFor(pkg: Package): string {
  const root = larpRootDir()
  if (!root) return ''
  return pkg.folder ? `${root}\\${pkg.folder}` : root
}

// Both NR variants are explicit installs. A missing optional package is normal.
export function standardRuntimes(): Package[] {
  return state.packages.filter(pkg => pkg.id !== 'dlss-nr' && pkg.id !== 'dlss-nr-compat')
}

export async function refreshRuntimes(rerender = true): Promise<void> {
  const request = ++state.runtimeRequest
  state.runtimeLoading = true
  if (rerender && state.tab === 'Runtimes') renderPane()
  try {
    const next = await invoke<Package[]>('runtime_status', { larpExe: state.config.paths.larpExe })
    if (request === state.runtimeRequest) {
      state.packages = next
      state.runtimesChecked = true
    }
  } catch (error) {
    if (request === state.runtimeRequest && rerender) setNotice(error, true)
  } finally {
    if (request === state.runtimeRequest) {
      state.runtimeLoading = false
      if (state.tab === 'Runtimes') renderPane()
      else if (state.tab === 'Play') {
        updateQuickGraphics()
        updateFactsBar()
      } else if (state.tab === 'Settings' && state.settingsTab === 'upscaling') {
        drawSettingsTabContent()
        updateChrome()
      } else {
        updateChrome()
      }
    }
  }
}

export async function installRuntimeIds(ids: string[]): Promise<boolean> {
  if (state.runtimeBusy || isBusyProcess() || !state.config.paths.larpExe || !ids.length) return false
  state.runtimeBusy = true
  state.runtimeRequest++
  state.runtimeLoading = false
  setNotice()
  updateChrome()

  try {
    const larpExe = state.config.paths.larpExe
    for (const id of ids) {
      state.runtimeProgress = { id, message: `Installing ${id}…`, bytes: 0, total: null }
      updateChrome()
      drawRuntimeProgress()
      state.packages = await invoke<Package[]>('install_runtimes', { larpExe, id })
    }
    state.runtimesChecked = true
    setNotice('Installed and verified DLSS Frame Gen + MFG-Unlocker runtimes.')
    return true
  } catch (error) {
    setNotice(error, true)
    await refreshRuntimes(false)
    return false
  } finally {
    state.runtimeBusy = false
    state.runtimeProgress = undefined
    if (state.tab === 'Runtimes') renderPane()
    else if (state.tab === 'Play') {
      updateQuickGraphics()
      updateFactsBar()
    } else if (state.tab === 'Settings') {
      drawSettingsTabContent()
      updateChrome()
    } else {
      updateChrome()
    }
  }
}

export async function runRuntimeAction(act: string, id?: string): Promise<void> {
  if (state.runtimeBusy || isBusyProcess() || !state.config.paths.larpExe) return
  let files: string[] = []
  if (act === 'import') {
    const selection = await open({
      title: 'Import runtime files',
      multiple: true,
      filters: [{ name: 'Runtime files', extensions: ['dll', 'zip', 'nupkg', 'txt'] }],
    })
    files = Array.isArray(selection) ? selection : selection ? [selection] : []
    if (!files.length || state.runtimeBusy || isBusyProcess()) return
  }

  state.runtimeBusy = true
  state.runtimeRequest++
  state.runtimeLoading = false
  state.runtimeProgress = {
    id: id ?? (act === 'all' ? '' : act),
    message: 'Preparing…',
    bytes: 0,
    total: null,
  }
  updateChrome()
  drawRuntimeProgress()
  setNotice()

  try {
    const larpExe = state.config.paths.larpExe
    state.packages =
      act === 'import'
        ? await invoke<Package[]>('import_runtime', { larpExe, id, files })
        : await invoke<Package[]>('install_runtimes', { larpExe, id: act === 'all' ? null : act })
    state.runtimesChecked = true
    setNotice(act === 'import' ? 'Verified and imported runtime files.' : 'Runtime installation complete.')
  } catch (error) {
    setNotice(error, true)
    await refreshRuntimes(false)
  } finally {
    state.runtimeBusy = false
    state.runtimeProgress = undefined
    if (state.tab === 'Runtimes') renderPane()
    else if (state.tab === 'Play') {
      updateQuickGraphics()
      updateFactsBar()
    } else if (state.tab === 'Settings') {
      drawSettingsTabContent()
      updateChrome()
    } else {
      updateChrome()
    }
  }
}
