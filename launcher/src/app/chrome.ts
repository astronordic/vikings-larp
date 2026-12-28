/** The title bar, the tabs and the live chip around the page. */

import { getCurrentWindow } from '@tauri-apps/api/window'
import { icons } from '../data/controls'
import { detectActivePreset, getPreset, hasCustomTokenOverrides, resolveEffectiveTokens } from '../data/palette'
import type { Tab } from '../data/types'
import { updateHeroButtons, updateShaderDrawer } from '../pages/play'
import { updateSyncPill } from '../services/config'
import { presetDisabled } from '../services/presets'
import { standardRuntimes } from '../services/runtimes'
import { drawUpdateUi } from '../services/updates'
import { el, esc } from '../ui/dom'
import { formatDuration, formatNumber } from '../ui/format'
import { isBusyProcess } from './selectors'
import { state } from './state'

export const TABS: { id: Tab; label: string; icon: string }[] = [
  { id: 'Play', label: 'Play', icon: icons.play },
  { id: 'Setup', label: 'PC Setup', icon: icons.setup },
  { id: 'Settings', label: 'Settings', icon: icons.settings },
  { id: 'Runtimes', label: 'Runtimes', icon: icons.runtimes },
  { id: 'Mods', label: 'Mods', icon: icons.mods },
  { id: 'Console', label: 'Console', icon: icons.console },
]

function getPageTitleHtml(): string {
  if (state.tab === 'Setup') return 'PC <b>Setup</b>'
  if (state.tab !== 'Play') return esc(state.tab)
  if (state.process?.active && state.process.kind === 'play') return 'Playing'
  if (state.process?.active && state.process.kind === 'shaders') return 'Preparing <b>shaders</b>'
  if (!state.ready) return 'Set up <b>vikings-larp</b>'
  return 'Ready to <b>play</b>'
}

export function getTopbarSubtitle(): string {
  switch (state.tab) {
    case 'Play':
      return state.ready
        ? `vikings-larp v${state.boot?.appVersion ?? ''} · Quick settings save automatically and apply when the game starts.`
        : 'Two steps: point vikings-larp at the game and at vikings-larp.exe. Everything else is set up for you.'
    case 'Setup':
      return 'Checks your PC for the usual causes of crashes and low FPS, and fixes them in one click.'
    case 'Settings':
      return 'Synced with settings.ini and the launcher config. Changes save automatically and apply the next time the game starts.'
    case 'Runtimes': {
      const verified = standardRuntimes().filter(p => p.status === 'Verified').length
      return state.runtimesChecked
        ? `${verified} / ${standardRuntimes().length} verified · SHA-256`
        : 'Standard and optional runtimes'
    }
    case 'Mods':
      return 'Add, order and switch off the mods loaded with the game.'
    case 'Console':
      return `${formatNumber(state.logLines.length)} lines captured`
  }
}

export function updateTopbarLiveChip(): void {
  const chip = el('topbar-live-chip')
  if (!chip) return
  if (state.process?.active) {
    chip.hidden = false
    const label = el('topbar-live-label')
    if (label) {
      if (state.process.kind === 'play') {
        const elapsed = state.telemetry.startedAt ? formatDuration(Date.now() - state.telemetry.startedAt) : '00:00'
        const fpsPart = state.telemetry.fps != null ? ` · ${state.telemetry.fps.toFixed(0)} FPS` : ''
        label.textContent = `Running ${elapsed}${fpsPart}`
      } else if (state.process.kind === 'shaders') {
        const pct =
          state.process.done != null && state.process.total != null && state.process.total > 0
            ? ` ${Math.round((Math.min(state.process.done, state.process.total) / state.process.total) * 100)}%`
            : ''
        label.textContent = `Shaders${pct}`
      } else {
        label.textContent = 'NV Profile…'
      }
    }
  } else if (state.runtimeBusy) {
    chip.hidden = false
    const label = el('topbar-live-label')
    if (label) label.textContent = state.runtimeProgress?.message ? `Installing · ${state.runtimeProgress.message}` : 'Installing runtimes…'
  } else {
    chip.hidden = true
  }
}

export function updatePaletteTrigger(): void {
  const active = detectActivePreset(state.config.theme)
  const custom = hasCustomTokenOverrides(state.config.theme)
  const preset = getPreset(active)
  const resolved = resolveEffectiveTokens(state.config.theme)
  const nameEl = el('palette-trigger-name')
  const swatchesEl = el('palette-trigger-swatches')
  if (nameEl) nameEl.textContent = custom ? `${preset.name} (Custom)` : preset.name
  if (swatchesEl) {
    swatchesEl.innerHTML = [resolved.bg, resolved.surface, resolved.accent]
      .map(c => `<span class="swatch-dot" style="background:${c}"></span>`)
      .join('')
  }
  for (const btn of document.querySelectorAll<HTMLButtonElement>('.theme-chip[data-preset]')) {
    btn.setAttribute('aria-pressed', String(btn.dataset.preset === active && !custom))
  }
}

export function updateChrome(): void {
  el('app-frame')?.setAttribute('data-tab', state.tab)
  for (const btn of document.querySelectorAll<HTMLButtonElement>('.top-tabs [data-tab]')) {
    const selected = btn.dataset.tab === state.tab
    btn.setAttribute('aria-selected', String(selected))
    btn.tabIndex = selected ? 0 : -1
  }

  const runtimesBadge = el('nav-badge-runtimes')
  if (runtimesBadge) {
    const missing = standardRuntimes().filter(p => p.status !== 'Verified').length
    if (!state.runtimesChecked || state.packages.length === 0 || missing === 0) {
      runtimesBadge.hidden = true
    } else {
      runtimesBadge.hidden = false
      runtimesBadge.textContent = String(missing)
    }
  }

  const consoleDot = el('nav-dot-console')
  if (consoleDot) consoleDot.hidden = !state.process?.active

  const statusDot = el('rail-status-dot')
  const statusText = el('rail-status-text')
  if (statusDot && statusText) {
    statusDot.className = 'dot'
    if (state.stopping) {
      statusDot.classList.add('warn')
      statusText.textContent = 'Stopping…'
    } else if (state.process?.active) {
      statusDot.classList.add('live')
      if (state.process.kind === 'play') {
        const elapsed = state.telemetry.startedAt ? formatDuration(Date.now() - state.telemetry.startedAt) : '00:00'
        statusText.textContent = `Running · ${elapsed}`
      } else if (state.process.kind === 'shaders') {
        const pct =
          state.process.done != null && state.process.total != null && state.process.total > 0
            ? ` · ${Math.round((Math.min(state.process.done, state.process.total) / state.process.total) * 100)}%`
            : ''
        statusText.textContent = `Shaders${pct}`
      } else {
        statusText.textContent = 'NV Profile…'
      }
    } else if (state.starting) {
      statusDot.classList.add('live')
      statusText.textContent = 'Starting…'
    } else if (state.updateInstalling) {
      statusDot.classList.add('live')
      statusText.textContent = 'Updating…'
    } else if (state.runtimeBusy) {
      statusDot.classList.add('live')
      statusText.textContent = 'Installing…'
    } else if (state.process?.failed) {
      statusDot.classList.add('danger')
      statusText.textContent = 'Last run failed'
    } else if (state.ready) {
      statusDot.classList.add('ok')
      statusText.textContent = 'Ready to play'
    } else {
      statusDot.classList.add('warn')
      statusText.textContent = 'Setup required'
    }
  }

  const titleEl = el('topbar-title')
  const metaEl = el('topbar-meta')
  if (titleEl) titleEl.innerHTML = getPageTitleHtml()
  if (metaEl) metaEl.textContent = getTopbarSubtitle()
  updateTopbarLiveChip()
  updatePaletteTrigger()

  const quickLaunch = el<HTMLButtonElement>('topbar-launch')
  if (quickLaunch) {
    const isRunning = !!state.process?.active
    const label = isRunning
      ? state.stopping
        ? state.process?.kind === 'play' ? 'Stopping…' : 'Canceling…'
        : state.process?.kind === 'play' ? 'Stop' : 'Cancel'
      : state.starting
        ? 'Starting…'
        : 'Play'
    quickLaunch.innerHTML = `${isRunning ? icons.stop : icons.play}<span>${label}</span>`
    quickLaunch.classList.toggle('is-running', isRunning)
    quickLaunch.disabled = state.stopping || state.starting || state.runtimeBusy || state.updateInstalling || (!isRunning && !state.ready)
    quickLaunch.title = !isRunning && !state.ready ? 'Finish setup on the Play page first' : ''
  }

  updateHeroButtons()
  updateShaderDrawer()
  updateSyncPill()
  drawUpdateUi()

  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-process]')) {
    btn.disabled = isBusyProcess() || state.runtimeBusy || state.updateInstalling || !state.config.paths.larpExe
  }
  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-runtime]')) {
    btn.disabled = isBusyProcess() || state.runtimeBusy || state.updateInstalling || btn.dataset.unavailable === 'true'
  }
  for (const btn of document.querySelectorAll<HTMLButtonElement>('[data-action="install-dlss-fg"]')) {
    btn.disabled = isBusyProcess() || state.runtimeBusy || state.updateInstalling || !state.config.paths.larpExe
  }
  for (const btn of document.querySelectorAll<HTMLButtonElement>('.share-settings button, .ps5-pill, .ps5-undo, [data-seg-key="console"], [data-revert-key="console"]')) {
    btn.disabled = presetDisabled()
  }
}

export function updateSetupBadge(): void {
  const badge = el('nav-badge-setup')
  if (!badge) return
  const problems = state.setupChecks.filter(c => c.status === 'bad' || c.status === 'warn').length
  badge.hidden = problems === 0
  badge.textContent = String(problems)
}

/** What the header was last fitted for: its width and its words. */
let headerFitted = ''

/** The labels are longer in some languages, and so is the version of a test build. The header goes denser step by
 *  step until all of it is inside the window: in French the maximize and close buttons were not.
 *
 *  A width is only true once no transition is running (`is-fitting` turns them off), and with the same width and the
 *  same words the header only ever gets denser. So it always settles: in 0.6.0-test.1 it went round the steps for
 *  ever on PCs with Windows' animation effects off, and its buttons moved away from under the mouse. */
function fitHeader(): void {
  const nav = document.querySelector<HTMLElement>('.top-nav')
  if (!nav) return
  const fits = () => nav.scrollWidth <= nav.clientWidth
  const asked = `${nav.clientWidth} ${nav.textContent}`
  const same = asked === headerFitted
  if (same && fits()) return
  headerFitted = asked
  nav.classList.add('is-fitting')
  for (let step = same ? Number(nav.dataset.dense ?? 0) : 0; step <= 4; step++) {
    nav.dataset.dense = String(step)
    if (fits()) break
  }
  nav.classList.remove('is-fitting')
}

export function watchHeader(): void {
  const observer = new ResizeObserver(fitHeader)
  for (const part of document.querySelectorAll('.top-nav, .top-tabs, .top-nav-right')) observer.observe(part)
  // The labels get their own font a moment after the page: the room they need changes, and nothing else does.
  void document.fonts?.ready.then(() => {
    headerFitted = ''
    fitHeader()
  })
}

export async function syncWindowMaxState(): Promise<void> {
  try {
    const maximized = await getCurrentWindow().isMaximized()
    const frame = el('app-frame')
    if (frame) frame.classList.toggle('is-maximized', maximized)
    const btn = el<HTMLButtonElement>('win-max-btn')
    if (btn) {
      btn.innerHTML = maximized ? icons.winRestore : icons.winMax
      btn.setAttribute('aria-label', maximized ? 'Restore window' : 'Maximize window')
      btn.title = maximized ? 'Restore' : 'Maximize'
    }
  } catch {
    // Ignore when running outside Tauri window context
  }
}
