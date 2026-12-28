/** The Mods page. */

import { invoke } from '@tauri-apps/api/core'
import { open } from '@tauri-apps/plugin-dialog'
import { renderPane } from '../app/navigation'
import { setNotice } from '../app/notice'
import { state } from '../app/state'
import { icons } from '../data/controls'
import type { ModList, ModRow } from '../data/types'
import { esc } from '../ui/dom'
import { baseName, formatBytes } from '../ui/format'

let modsBusy = false

function renderModRow(mod: ModRow, enabledCount: number, locked: boolean): string {
  const name = esc(mod.name)
  const lock = locked ? 'disabled' : ''
  const position = mod.position ?? 0
  const detail = mod.enabled ? `Loads ${position} of ${enabledCount}` : 'Disabled · not loaded'
  const order = mod.enabled
    ? `<button type="button" class="btn sm icon-only ghost" data-mod-move="${name}" data-mod-position="${position - 1}"
         title="Load earlier" aria-label="Load ${name} earlier" ${locked || position <= 1 ? 'disabled' : ''}>${icons.chevronUp}</button>
       <button type="button" class="btn sm icon-only ghost" data-mod-move="${name}" data-mod-position="${position + 1}"
         title="Load later" aria-label="Load ${name} later" ${locked || position >= enabledCount ? 'disabled' : ''}>${icons.chevron}</button>`
    : ''

  return `
    <article class="runtime-row">
      <div class="runtime-info">
        <div class="runtime-title-line">
          <span class="dot ${mod.enabled ? 'ok' : 'hollow'}"></span>
          <h2 class="runtime-title" title="${esc(mod.path)}">${name}</h2>
          <span class="runtime-folder-tag">${esc(mod.kind.toUpperCase())}</span>
        </div>
        <p class="runtime-detail"><span>${detail}</span> · ${formatBytes(mod.size)}</p>
      </div>
      <div class="runtime-actions">
        ${order}
        <button type="button" class="btn sm ghost" data-mod-remove="${name}" ${lock}>Remove</button>
        <label class="switch">
          <input type="checkbox" data-mod-toggle="${name}" aria-label="Enable ${name}" ${mod.enabled ? 'checked' : ''} ${lock}>
          <span class="switch-track"></span>
        </label>
      </div>
    </article>`
}

function renderModsCallout(title: string, text: string, actions = ''): string {
  return `
    <div class="callout" role="note">
      <div class="callout-body">
        <span class="callout-icon">${icons.info}</span>
        <p class="callout-text"><strong>${title}</strong> ${text}</p>
      </div>
      ${actions ? `<div class="callout-actions">${actions}</div>` : ''}
    </div>`
}

export function renderMods(): string {
  const list = state.modList
  const locked = modsBusy || !list || !!list.gameFolder
  const enabledCount = list ? list.mods.filter(mod => mod.enabled).length : 0
  const off = !!list && (list.allOff || list.envOff)

  let summary = state.modsError ? 'Mods unavailable' : 'Reading the mods folder…'
  if (list) {
    if (off) summary = 'All mods are off'
    else if (list.mods.length === 0) summary = 'No mods installed'
    else summary = `${enabledCount} of ${list.mods.length} enabled`
  }

  let rows = `<div class="empty-state">${esc(state.modsError ?? 'Reading the mods folder…')}</div>`
  if (list) {
    rows = list.mods.length
      ? list.mods.map(mod => renderModRow(mod, enabledCount, locked)).join('')
      : '<div class="empty-state">No mods yet. Use “Add mod…” to copy a .dll or .asi file into the mods folder.</div>'
  }

  return `
    <div class="runtimes-stack">
      <section class="runtimes-header-bar">
        <div class="runtimes-summary">
          <div class="runtimes-summary-top">
            <span class="card-title">Mods</span>
            <span class="readiness-pill"><span class="dot ${list && !off ? 'ok' : 'warn'}"></span><span>${summary}</span></span>
          </div>
          ${list ? `<div class="runtimes-dir"><span class="runtimes-dir-text" title="${esc(list.dir)}">${esc(list.dir)}</span></div>` : ''}
        </div>
        <div class="runtimes-top-actions">
          <button type="button" class="btn sm primary" data-action="mods-add" ${locked ? 'disabled' : ''}>${icons.upload}<span>Add mod…</span></button>
          <button type="button" class="btn sm" data-action="mods-folder" ${list ? '' : 'disabled'}>${icons.folder}<span>Open folder</span></button>
          <button type="button" class="btn sm" data-action="mods-refresh">${icons.refresh}<span>Refresh</span></button>
          <button type="button" class="btn sm" data-action="${list?.allOff ? 'mods-all-on' : 'mods-all-off'}" ${locked ? 'disabled' : ''}>${list?.allOff ? 'Turn mods back on' : 'Turn all mods off'}</button>
        </div>
      </section>
      ${renderModsCallout(
        'Mods are native code with full access to your PC.',
        'Only install mods from sources you trust. Changes apply the next time the game starts.',
      )}
      ${list?.envOff ? renderModsCallout('LARP_NO_MODS=1 is set.', 'No mod loads until you remove that environment variable and restart the launcher.') : ''}
      ${list?.gameFolder ? renderModsCallout('Read only.', 'vikings-larp.exe is inside the game folder, where vikings-larp never writes. Move vikings-larp.exe out of it to manage mods here.') : ''}
      ${state.modReplace ? renderModsCallout(
        `${esc(baseName(state.modReplace))} is already installed.`,
        'Replace it? The old copy is moved to mods\\removed.',
        `<button type="button" class="btn sm primary" data-action="mods-replace" ${locked ? 'disabled' : ''}>Replace</button>
         <button type="button" class="btn sm ghost" data-action="mods-replace-cancel">Cancel</button>`,
      ) : ''}
      <section class="card" aria-label="Installed mods">${rows}</section>
    </div>`
}

export async function refreshMods(): Promise<void> {
  const request = ++state.modsRequest
  try {
    const next = await invoke<ModList>('list_mods', { config: state.config })
    if (request !== state.modsRequest) return
    state.modList = next
    state.modsError = undefined
  } catch (error) {
    if (request !== state.modsRequest) return
    state.modList = undefined
    state.modsError = String(error)
  }
  if (state.tab === 'Mods') renderPane()
}

/** Runs one command that changes the mods folder and shows the list it returns. */
export async function changeMods(command: string, args: Record<string, unknown>): Promise<boolean> {
  if (modsBusy) return false
  modsBusy = true
  const request = ++state.modsRequest
  let changed = false
  try {
    const next = await invoke<ModList>(command, { config: state.config, ...args })
    changed = true
    if (request === state.modsRequest) {
      state.modList = next
      state.modsError = undefined
    }
  } catch (error) {
    setNotice(error, true)
  }
  modsBusy = false
  // After a failure, read the folder again so the switches show what is on disk.
  if (!changed) await refreshMods()
  if (state.tab === 'Mods') renderPane()
  return changed
}

export async function addMod(source: string, overwrite: boolean): Promise<void> {
  state.modReplace = undefined
  if (await changeMods('add_mod', { source, overwrite })) {
    setNotice(`Added ${baseName(source)}. It loads the next time the game starts.`)
  }
}

export async function pickMod(): Promise<void> {
  const chosen = await open({
    title: 'Add a mod (only from a source you trust)',
    directory: false,
    multiple: false,
    filters: [{ name: 'Mods', extensions: ['dll', 'asi'] }],
  })
  if (typeof chosen !== 'string') return
  const name = baseName(chosen).toLowerCase()
  if (state.modList?.mods.some(mod => mod.name.toLowerCase() === name)) {
    state.modReplace = chosen
    renderPane()
    return
  }
  await addMod(chosen, false)
}
