/** Brings settings and saves over from VODKA. */

import { invoke } from '@tauri-apps/api/core'
import { state } from '../app/state'
import { icons } from '../data/controls'
import type { VodkaProfilePreview } from '../data/types'
import { translateString } from '../i18n/i18n'
import { esc } from '../ui/dom'
import { formatBytes } from '../ui/format'

let vodkaOptionsInit = false

export async function refreshVodkaPreview(): Promise<void> {
  try {
    const preview = await invoke<VodkaProfilePreview>('inspect_vodka_profile', {
      dataDir: state.config.paths.dataDir,
      customDir: state.vodkaCustomDir,
    })
    state.vodkaPreview = preview
    if (!vodkaOptionsInit || state.vodkaCustomDir !== null) {
      state.vodkaOptions = {
        saves: preview.saveFiles > 0,
        settings: preview.hasSettingsIni,
        bindings: preview.hasBindingsIni,
        launcherOptions: preview.hasLauncherConfig,
      }
      vodkaOptionsInit = true
    }
  } catch (error) {
    state.vodkaError = String(error)
  }
}

export function renderVodkaMigration(): string {
  const p = state.vodkaPreview
  const hasAny = Boolean(p?.found)
  const savesAvail = Boolean(p && p.saveFiles > 0)
  const settingsAvail = Boolean(p?.hasSettingsIni)
  const bindingsAvail = Boolean(p?.hasBindingsIni)
  const configAvail = Boolean(p?.hasLauncherConfig)

  const canImport =
    hasAny &&
    !state.vodkaImporting &&
    !state.setupBusy &&
    ((state.vodkaOptions.saves && savesAvail) ||
      (state.vodkaOptions.settings && settingsAvail) ||
      (state.vodkaOptions.bindings && bindingsAvail) ||
      (state.vodkaOptions.launcherOptions && configAvail))

  const savesMeta = !p
    ? 'Scanning…'
    : savesAvail
      ? `${p.saveSlots > 0 ? `${p.saveSlots} story slot${p.saveSlots === 1 ? '' : 's'} · ` : ''}${p.saveFiles} file${p.saveFiles === 1 ? '' : 's'} (${formatBytes(p.saveBytes)})`
      : 'No save files detected'
  const settingsMeta = !p
    ? 'Scanning…'
    : settingsAvail
      ? 'settings.ini detected (graphics & engine overrides)'
      : 'No settings.ini detected'
  const bindingsMeta = !p
    ? 'Scanning…'
    : bindingsAvail
      ? `bindings.ini detected`
      : 'No custom bindings.ini detected'
  const launchMeta = !p
    ? 'Scanning…'
    : configAvail
      ? `${p.detectedOptionsSummary || 'launcher-config.json detected'} · keeps vikings-larp.exe & launcher theme`
      : 'No launcher-config.json detected'

  const statusPill = !p
    ? ''
    : p.sameAsCurrent
      ? `<span class="readiness-pill"><span class="dot warn"></span><span>Same as vikings-larp profile</span></span>`
      : p.found
        ? `<span class="readiness-pill"><span class="dot ok"></span><span>${p.autoDetected ? 'VODKA detected' : 'Folder ready'}</span></span>`
        : `<span class="readiness-pill"><span class="dot hollow"></span><span>Not found automatically</span></span>`

  const sourceLine = p?.sourceDir
    ? esc(p.sourceDir)
    : 'Pick your %APPDATA%\\app.skuza.vodka folder to import.'

  const bodyHtml = !p
    ? `<div class="empty-state">Press Rescan to look for a VODKA profile, or pick the folder.</div>`
    : p.sameAsCurrent
      ? `<div class="empty-state">The selected folder is already vikings-larp's own profile folder. Pick your VODKA folder instead (typically <code>%APPDATA%\\app.skuza.vodka</code>).</div>`
      : !p.found
        ? `<div class="empty-state">No VODKA profile found at <code>${esc(p.sourceDir || '%APPDATA%\\app.skuza.vodka')}</code>. Use <strong>Pick VODKA folder</strong> to select it manually.</div>`
        : `
          <div class="vodka-opt-grid">
            <label class="vodka-opt-tile${savesAvail ? '' : ' is-disabled'}${state.vodkaOptions.saves && savesAvail ? ' is-checked' : ''}">
              <input type="checkbox" data-vodka-opt="saves"${state.vodkaOptions.saves && savesAvail ? ' checked' : ''}${savesAvail && !state.vodkaImporting ? '' : ' disabled'}>
              <span class="vodka-opt-copy">
                <span class="vodka-opt-title">Game Saves</span>
                <span class="vodka-opt-meta">${esc(savesMeta)}</span>
              </span>
            </label>
            <label class="vodka-opt-tile${settingsAvail ? '' : ' is-disabled'}${state.vodkaOptions.settings && settingsAvail ? ' is-checked' : ''}">
              <input type="checkbox" data-vodka-opt="settings"${state.vodkaOptions.settings && settingsAvail ? ' checked' : ''}${settingsAvail && !state.vodkaImporting ? '' : ' disabled'}>
              <span class="vodka-opt-copy">
                <span class="vodka-opt-title">Graphics &amp; Game Settings</span>
                <span class="vodka-opt-meta">${esc(settingsMeta)}</span>
              </span>
            </label>
            <label class="vodka-opt-tile${bindingsAvail ? '' : ' is-disabled'}${state.vodkaOptions.bindings && bindingsAvail ? ' is-checked' : ''}">
              <input type="checkbox" data-vodka-opt="bindings"${state.vodkaOptions.bindings && bindingsAvail ? ' checked' : ''}${bindingsAvail && !state.vodkaImporting ? '' : ' disabled'}>
              <span class="vodka-opt-copy">
                <span class="vodka-opt-title">Controls / Keybinds</span>
                <span class="vodka-opt-meta">${esc(bindingsMeta)}</span>
              </span>
            </label>
            <label class="vodka-opt-tile${configAvail ? '' : ' is-disabled'}${state.vodkaOptions.launcherOptions && configAvail ? ' is-checked' : ''}">
              <input type="checkbox" data-vodka-opt="launcherOptions"${state.vodkaOptions.launcherOptions && configAvail ? ' checked' : ''}${configAvail && !state.vodkaImporting ? '' : ' disabled'}>
              <span class="vodka-opt-copy">
                <span class="vodka-opt-title">Game Paths &amp; Launch Options</span>
                <span class="vodka-opt-meta">${esc(launchMeta)}</span>
              </span>
            </label>
          </div>
          <div class="vodka-migrate-footer">
            <div class="vodka-safety-pill">
              <span class="dot ok"></span>
              <span>Copy-only · VODKA files are never modified · Automatic backup created before writing</span>
            </div>
            <button type="button" class="btn primary" data-action="vodka-import"${canImport ? '' : ' disabled'}>
              ${state.vodkaImporting ? icons.refresh : icons.download}
              <span>${state.vodkaImporting ? 'Importing…' : 'Import Selected from VODKA'}</span>
            </button>
          </div>`

  const feedbackHtml = state.vodkaError
    ? `<div class="vodka-report-banner is-error"><strong>Import failed:</strong> ${esc(state.vodkaError)}</div>`
    : state.vodkaReport
      ? `<div class="vodka-report-banner is-ok">
          <strong>Imported ${state.vodkaReport.filesCopied} file${state.vodkaReport.filesCopied === 1 ? '' : 's'} from VODKA</strong>
          <span>${esc(state.vodkaReport.importedSections.map(translateString).join(' · '))}</span>
          <small>vikings-larp backup saved to: <code>${esc(state.vodkaReport.backupPath)}</code></small>
        </div>`
      : ''

  return `
    <section class="runtimes-header-bar" id="vodka-migrate-section">
      <div class="runtimes-summary">
        <div class="runtimes-summary-top">
          <span class="card-title">Migrate from VODKA</span>
          ${statusPill}
        </div>
        <div class="runtimes-dir"><span class="runtimes-dir-text">${sourceLine}</span></div>
      </div>
      <div class="runtimes-top-actions">
        <button type="button" class="btn sm" data-action="vodka-rescan"${state.vodkaImporting ? ' disabled' : ''}>${icons.refresh}<span>Rescan</span></button>
        <button type="button" class="btn sm" data-action="vodka-browse"${state.vodkaImporting ? ' disabled' : ''}>${icons.folder}<span>Pick VODKA folder</span></button>
      </div>
    </section>
    <section class="card vodka-migrate-card" aria-label="Migrate from VODKA">
      ${bodyHtml}
      ${feedbackHtml}
    </section>`
}
