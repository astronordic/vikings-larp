/** Finds and installs new versions of the program. */

import { invoke } from '@tauri-apps/api/core'
import { updateChrome } from '../app/chrome'
import { setNotice } from '../app/notice'
import { isBusyProcess } from '../app/selectors'
import { state } from '../app/state'
import type { UpdateInfo } from '../data/types'
import { el, esc } from '../ui/dom'
import { formatBytes } from '../ui/format'

let updateInfo: UpdateInfo | undefined

let updateChecking = false

/** The version in the header: a button only when this build has a repository to update from. */
export function showVersion(): void {
  const slot = el('rail-version')
  if (!slot) return
  const label = `<span class="rail-update-ver">v${esc(state.boot.appVersion)}</span>`
  slot.outerHTML = state.boot.updatesEnabled
    ? `<button type="button" class="top-ver-btn" id="rail-update-btn" data-action="check-update" title="Check for vikings-larp updates">${label}</button>`
    : `<span class="top-ver-btn">${label}</span>`
}

export function drawUpdateUi(): void {
  const version = state.boot?.appVersion ?? ''
  const railBtn = el<HTMLButtonElement>('rail-update-btn')
  if (railBtn) {
    railBtn.disabled = updateChecking || state.updateInstalling
    railBtn.classList.toggle('has-update', Boolean(updateInfo?.updateAvailable))
    if (state.updateInstalling) {
      railBtn.innerHTML = `<span class="dot live"></span><span class="rail-update-label">Updating…</span>`
    } else if (updateChecking) {
      railBtn.innerHTML = `<span class="rail-update-ver">v${esc(version)}</span><span class="rail-update-label">…</span>`
    } else if (updateInfo?.updateAvailable) {
      railBtn.innerHTML = `<span class="dot live"></span><span class="rail-update-label">Update v${esc(updateInfo.latestVersion)}</span>`
      railBtn.title = `vikings-larp v${updateInfo.latestVersion} is available`
    } else {
      railBtn.innerHTML = `<span class="rail-update-ver">v${esc(version)}</span>`
      railBtn.title = `vikings-larp v${version} — click to check for updates`
    }
  }

  const banner = el('update-banner')
  if (!banner) return
  const show = state.updateInstalling || (Boolean(updateInfo?.updateAvailable) && !state.updateDismissed)
  banner.hidden = !show
  if (!show) return

  if (state.updateInstalling) {
    const p = state.updateProgress
    const msg = p?.message || 'Preparing update…'
    const hasTotal = p?.total != null && p.total > 0
    const pct = hasTotal ? Math.min(100, Math.round((p!.bytes / p!.total!) * 100)) : null
    const detail =
      p?.stage === 'downloading' && hasTotal
        ? `${formatBytes(p.bytes)} / ${formatBytes(p.total!)} (${pct}%)`
        : p?.stage === 'downloading' && p.bytes > 0
          ? formatBytes(p.bytes)
          : ''
    banner.innerHTML = `
      <div class="update-banner-head">
        <div class="update-banner-copy">
          <strong>${esc(msg)}</strong>
          ${detail ? `<small>${esc(detail)}</small>` : ''}
        </div>
      </div>
      <div class="update-banner-track${pct == null ? ' indeterminate' : ''}">
        <div class="update-banner-fill" style="width:${pct ?? 35}%"></div>
      </div>`
    return
  }

  if (updateInfo?.updateAvailable) {
    const sizeText = updateInfo.assetSize ? ` · ${formatBytes(updateInfo.assetSize)}` : ''
    const busy = isBusyProcess() || state.runtimeBusy
    banner.innerHTML = `
      <div class="update-banner-head">
        <div class="update-banner-copy">
          <strong>vikings-larp v${esc(updateInfo.latestVersion)} is available</strong>
          <small><span>Installed v${esc(updateInfo.currentVersion)} · Verified with SHA-256 from ${esc(updateInfo.source ?? 'GitHub')}</span>${esc(sizeText)}</small>
        </div>
        <div class="update-banner-actions">
          <button type="button" class="btn sm ghost" data-action="dismiss-update">Later</button>
          <button type="button" class="btn sm primary" data-action="install-update"${busy ? ' disabled' : ''}>
            <span>Update &amp; Restart</span>
          </button>
        </div>
      </div>`
  }
}

export async function checkForUpdates(manual: boolean): Promise<void> {
  if (!state.boot?.updatesEnabled || updateChecking || state.updateInstalling) return
  if (manual && updateInfo?.updateAvailable && state.updateDismissed) {
    state.updateDismissed = false
    drawUpdateUi()
    return
  }
  updateChecking = true
  drawUpdateUi()
  try {
    const info = await invoke<UpdateInfo>('check_update')
    updateInfo = info
    if (info.updateAvailable) {
      state.updateDismissed = false
    } else if (manual) {
      setNotice(`vikings-larp v${info.currentVersion} is up to date.`)
    }
  } catch (error) {
    if (manual) setNotice(error, true)
  } finally {
    updateChecking = false
    drawUpdateUi()
  }
}

export async function installUpdate(): Promise<void> {
  if (state.updateInstalling) return
  if (isBusyProcess()) {
    setNotice('Stop vikings-larp before installing an update.', true)
    return
  }
  if (state.runtimeBusy) {
    setNotice('Wait for runtime installation to finish before updating.', true)
    return
  }
  state.updateInstalling = true
  state.updateDismissed = false
  state.updateProgress = { stage: 'checking', message: 'Starting update…', bytes: 0, total: null }
  updateChrome()
  try {
    await invoke<UpdateInfo>('install_update', { larpExe: state.config.paths.larpExe })
  } catch (error) {
    state.updateInstalling = false
    state.updateProgress = undefined
    setNotice(error, true)
    updateChrome()
  }
}
