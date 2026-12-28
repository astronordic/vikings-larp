/** Notes and shortcuts between the rows of the Settings page. */

import { dlssFgStackState, getFieldDimState, isBusyProcess, settingValue } from '../../app/selectors'
import { state } from '../../app/state'
import { icons } from '../../data/controls'
import { presetActive, presetDisabled } from '../../services/presets'
import { esc } from '../../ui/dom'

export function renderPs5ProPill(): string {
  const disabled = presetDisabled() ? ' disabled' : ''
  const active = presetActive(state.ps5PresetValues)
  const undo = state.hasSettingsBackup
    ? `<button type="button" class="ps5-undo" data-action="restore-settings-backup" title="Restore previous settings" aria-label="Restore previous settings"${disabled}>${icons.revert}</button>`
    : ''
  return `<span class="ps5-sep" aria-hidden="true"></span><button type="button" class="ps5-pill" data-action="apply-ps5-pro-preset" aria-pressed="${active}" title="Tuned RTX graphics for 60 FPS with DLSS Quality and Ray Reconstruction. Your current settings are saved first."${disabled}><span class="ps5-pill-glyph">${icons.spark}</span><span class="ps5-pill-text">PS5 Pro</span></button>${undo}`
}

export function renderShareSettings(): string {
  const disabled = presetDisabled() ? ' disabled' : ''
  return `
    <div class="callout share-settings" role="note">
      <div class="callout-body">
        <span class="callout-icon">${icons.upload}</span>
        <p class="callout-text">
          <strong>Share settings</strong><br>
          Save your graphics and launch options to one file, or load a friend's. Resolution, HDR and folders stay on each PC. Your current settings are backed up before an import.
        </p>
      </div>
      <div class="callout-actions">
        <button type="button" class="btn sm" data-action="export-settings"${disabled}>${icons.upload}<span>Export</span></button>
        <button type="button" class="btn sm primary" data-action="import-settings"${disabled}>${icons.download}<span>Import</span></button>
      </div>
    </div>`
}

export function renderUpscalingCallout(): string {
  const stack = dlssFgStackState()

  const needsInstall = stack.checked && (!stack.streamlineReady || !stack.mfgReady)
  return `
    <div class="callout" role="note">
      <div class="callout-body">
        <span class="callout-icon">${icons.spark}</span>
        <p class="callout-text">
          <strong>Native DLSS Frame Gen (RTX 20/30/40/50):</strong> Built-in <strong>MFG-Unlocker v1.7.3</strong> unlocks NVIDIA Streamline DLSS Frame Generation (2×–4×) + Reflex.
        </p>
      </div>
      <div class="callout-actions">
        ${
          needsInstall
            ? `<button type="button" class="btn sm primary" data-action="install-dlss-fg">${icons.download}<span>Install DLSS FG + MFG</span></button>`
            : ''
        }
        <button type="button" class="btn sm ${needsInstall ? '' : 'primary'}" data-action="apply-best-preset">Apply Best RTX Setup</button>
      </div>
    </div>`
}

export function renderDlssRuntimeCallouts(): string {
  if (!state.runtimesChecked) return ''
  const dlssAvailable = !getFieldDimState('dlssInt8').disabled
  const nr = settingValue('neural_rendering') === 'on'
  const gpu = state.hardware?.gpu ?? ''
  const features = [
    { enabled: nr && /RTX\s*50\d\d/i.test(gpu), id: 'dlss-nr', label: 'signed DLSS 5 Neural Rendering' },
    { enabled: nr && /RTX\s*[234]0\d\d/i.test(gpu), id: 'dlss-nr-compat', label: 'unsigned openNR for DLSS 5' },
    { enabled: dlssAvailable && settingValue('ray_reconstruction') === 'on', id: 'dlss-rr', label: 'DLSS Ray Reconstruction' },
    { enabled: dlssAvailable && state.config.launch.dlssInt8 !== 'off', id: 'dlss-int8', label: 'DLSS INT8 Accelerator' },
  ]
  const unavailable = !state.config.paths.larpExe
  const disabled = unavailable || state.runtimeBusy || isBusyProcess() || state.updateInstalling
  return features
    .filter(({ enabled, id }) => enabled && state.packages.some(pkg => pkg.id === id && pkg.status === 'Missing'))
    .map(({ id, label }) => `
      <div class="callout" role="note">
        <div class="callout-body">
          <span class="callout-icon">${icons.info}</span>
          <p class="callout-text">Install the <strong>${esc(label)}</strong> runtime to use this setting.</p>
        </div>
        <div class="callout-actions">
          <button type="button" class="btn sm primary" data-runtime="${esc(id)}" data-unavailable="${unavailable}"${disabled ? ' disabled' : ''}>
            ${icons.download}<span>Install ${esc(label)}</span>
          </button>
        </div>
      </div>`)
    .join('')
}
