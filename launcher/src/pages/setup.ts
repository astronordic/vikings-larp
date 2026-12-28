/** The PC Setup page. */

import { invoke } from '@tauri-apps/api/core'
import { updateSetupBadge } from '../app/chrome'
import { renderPane } from '../app/navigation'
import { setNotice } from '../app/notice'
import { dropNativeOnSeriesS, settingValue } from '../app/selectors'
import { state } from '../app/state'
import { icons } from '../data/controls'
import type { SetupCheck } from '../data/types'
import { translateString } from '../i18n/i18n'
import { flushSettingWrites, saveConfig, saveTitleSetting } from '../services/config'
import { recommendedPreset } from '../services/presets'
import { esc } from '../ui/dom'
import { renderSaves } from './saves'
import { renderVodkaMigration } from './vodka-import'

let setupLoading = false

export async function refreshSetup(): Promise<void> {
  if (setupLoading) return
  setupLoading = true
  if (state.tab === 'Setup') renderPane()
  try {
    state.setupChecks = await invoke<SetupCheck[]>('pc_checks', {
      config: state.config,
      console: state.config.launch.console,
      texture: settingValue('texture_detail'),
    })
  } catch (error) {
    setNotice(error, true)
  } finally {
    setupLoading = false
    if (state.tab === 'Setup') renderPane()
    updateSetupBadge()
  }
}

export async function applySetupFix(id: string): Promise<boolean> {
  state.setupBusy = id
  if (state.tab === 'Setup') renderPane()
  try {
    if (id === 'preset') {
      const preset = recommendedPreset()
      if (preset) {
        if (state.config.launch.console !== preset.console) {
          state.config.launch.console = preset.console
          await saveConfig('Console: Series S')
        }
        dropNativeOnSeriesS()
        if (preset.texture !== 'default' && settingValue('texture_detail') !== preset.texture) {
          saveTitleSetting('texture_detail', preset.texture, 'Texture Detail')
          // The settings notice says why.
          if (!(await flushSettingWrites('Recommended settings'))) return false
        }
      }
      state.setupResults[id] = 'Recommended settings applied.'
    } else if (id === 'driver') {
      await invoke<void>('open_link', { name: 'nvidia-driver' })
    } else {
      state.setupResults[id] = await invoke<string>('pc_fix', { config: state.config, id })
    }
    return true
  } catch (error) {
    state.setupResults[id] = String(error)
    return false
  } finally {
    state.setupBusy = null
  }
}

export async function applyAllSetupFixes(): Promise<void> {
  // The driver page is a link, not a fix: leave it to its button.
  const fixable = state.setupChecks.filter(c => c.fix && c.id !== 'driver')
  const failed: string[] = []
  for (const check of fixable) if (!(await applySetupFix(check.id))) failed.push(translateString(check.title))
  await refreshSetup()
  if (failed.length) {
    setNotice(`Could not apply: ${failed.join(', ')}. The reason is shown in PC Setup.`, true, [{ label: 'Open PC Setup', action: 'notice-open-setup' }])
    return
  }
  const reboot = fixable.some(c => c.reboot)
  setNotice(reboot ? 'Recommended fixes applied. Restart Windows so the pagefile / GPU scheduling changes take effect.' : 'Recommended fixes applied.')
}

function renderSetupRow(check: SetupCheck): string {
  const dot = check.status === 'ok' ? 'ok' : check.status === 'info' ? 'hollow' : 'warn'
  const label = check.status === 'ok' ? 'OK' : check.status === 'bad' ? 'Fix needed' : check.status === 'warn' ? 'Recommended' : 'Info'
  const busy = state.setupBusy === check.id
  const result = state.setupResults[check.id]
  // One note for the RAM and one for the disk.
  const detail = check.id === 'memory'
    ? check.detail.split(/(?<=\.) (?=(?:Only )?\d)/).map(translateString).join(' ')
    : check.detail
  const flags = [check.admin ? 'asks for admin' : '', check.reboot ? 'needs a restart' : ''].filter(Boolean).map(translateString).join(' · ')
  return `
    <article class="runtime-row setup-row" data-status="${esc(check.status)}">
      <div class="runtime-info">
        <div class="runtime-title-line">
          <span class="dot ${dot}"></span>
          <h2 class="runtime-title">${esc(check.title)}</h2>
          <span class="runtime-tag setup-tag-${esc(check.status)}">${label}</span>
        </div>
        <p class="runtime-detail">${esc(detail)}</p>
        ${result ? `<p class="runtime-files-note">${esc(result)}</p>` : ''}
      </div>
      <div class="runtime-actions">
        ${
          check.fix
            ? `<button type="button" class="btn sm ${check.status === 'bad' ? 'primary' : ''}" data-action="setup-fix" data-fix="${esc(check.id)}"${busy || state.setupBusy ? ' disabled' : ''} title="${esc(flags)}">
                ${busy ? icons.refresh : icons.check}<span>${esc(busy ? 'Applying…' : check.fix)}</span>
              </button>`
            : ''
        }
        ${flags && check.fix ? `<span class="setup-flags">${esc(flags)}</span>` : ''}
      </div>
    </article>`
}

export function renderSetup(): string {
  const problems = state.setupChecks.filter(c => c.status === 'bad' || c.status === 'warn')
  const fixable = state.setupChecks.filter(c => c.fix && c.id !== 'driver')
  const needsAdmin = fixable.some(c => c.admin)
  const list = state.setupChecks.length
    ? state.setupChecks.map(renderSetupRow).join('')
    : `<div class="empty-state">${setupLoading ? 'Checking your PC…' : 'Press Recheck to check your PC.'}</div>`
  return `
    <div class="runtimes-stack">
      <section class="runtimes-header-bar">
        <div class="runtimes-summary">
          <div class="runtimes-summary-top">
            <span class="card-title">PC Setup</span>
            <span class="readiness-pill">
              <span class="dot ${problems.length ? 'warn' : state.setupChecks.length ? 'ok' : 'hollow'}"></span>
              <span>${setupLoading ? 'Checking…' : problems.length ? `${problems.length} to look at` : state.setupChecks.length ? 'All good' : 'Not checked'}</span>
            </span>
          </div>
          <div class="runtimes-dir"><span class="runtimes-dir-text">${needsAdmin ? 'Some fixes ask for administrator approval once. ' : ''}Nothing changes until you press a button.</span></div>
        </div>
        <div class="runtimes-top-actions">
          <button type="button" class="btn sm" data-action="setup-recheck"${setupLoading ? ' disabled' : ''}>${icons.refresh}<span>Recheck</span></button>
          <button type="button" class="btn primary" data-action="setup-apply-all"${!fixable.length || state.setupBusy || setupLoading ? ' disabled' : ''}>
            ${icons.check}<span>${fixable.length ? `Apply all recommended (${fixable.length})` : 'Nothing to fix'}</span>
          </button>
        </div>
      </section>
      <section class="card" aria-label="PC checks">${list}</section>
      ${renderVodkaMigration()}
      ${renderSaves()}
    </div>`
}
