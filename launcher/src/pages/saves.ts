/** Saved games found on this PC. */

import { invoke } from '@tauri-apps/api/core'
import { renderPane } from '../app/navigation'
import { setNotice } from '../app/notice'
import { state } from '../app/state'
import { icons } from '../data/controls'
import type { SaveSource } from '../data/types'
import { esc } from '../ui/dom'
import { locale } from '../ui/format'

/** Looks into other programs' save folders: only when the user asks. */
export async function refreshSaveSources(): Promise<void> {
  if (!state.config.paths.dataDir) return
  try {
    state.saveSources = await invoke<SaveSource[]>('find_saves', { dataDir: state.config.paths.dataDir, extra: state.savesExtra })
  } catch (error) {
    setNotice(error, true)
  }
  if (state.tab === 'Setup') renderPane()
}

export function renderSaves(): string {
  if (!state.config.paths.dataDir) return ''
  const list = state.saveSources ?? []
  const rows = list.length
    ? list
        .map(src => {
          const when = src.newest ? new Date(src.newest * 1000).toLocaleString(locale()) : 'unknown date'
          return `
            <article class="runtime-row">
              <div class="runtime-info">
                <div class="runtime-title-line">
                  <span class="dot ok"></span>
                  <h2 class="runtime-title">${esc(src.label)}</h2>
                  <span class="runtime-tag">${src.slots} save${src.slots === 1 ? '' : 's'}</span>
                </div>
                <p class="runtime-detail">${esc(src.dataDir)} · newest ${esc(when)}</p>
                ${state.setupResults['saves:' + src.dataDir] ? `<p class="runtime-files-note">${esc(state.setupResults['saves:' + src.dataDir])}</p>` : ''}
              </div>
              <div class="runtime-actions">
                <button type="button" class="btn sm primary" data-action="saves-import" data-source="${esc(src.dataDir)}"${state.setupBusy ? ' disabled' : ''}>
                  ${icons.download}<span>Import saves</span>
                </button>
              </div>
            </article>`
        })
        .join('')
    : `<div class="empty-state">${state.saveSources === null ? 'Press Rescan to look for LarpCity saves, or pick the folder.' : 'No LarpCity saves found automatically. Pick the LarpCity folder (the one with larp.exe or its data folder).'}</div>`
  return `
    <section class="runtimes-header-bar">
      <div class="runtimes-summary">
        <div class="runtimes-summary-top">
          <span class="card-title">Coming from LarpCity?</span>
        </div>
        <div class="runtimes-dir"><span class="runtimes-dir-text">Bring your story saves over. Your current vikings-larp saves are backed up first, never deleted.</span></div>
      </div>
      <div class="runtimes-top-actions">
        <button type="button" class="btn sm" data-action="saves-rescan">${icons.refresh}<span>Rescan</span></button>
        <button type="button" class="btn sm" data-action="saves-browse">${icons.folder}<span>Pick folder</span></button>
      </div>
    </section>
    <section class="card" aria-label="LarpCity saves">${rows}</section>`
}
