/** Which tab is on screen and how it is drawn. */

import type { Tab } from '../data/types'
import { appendConsoleLines, renderConsole, wireConsoleScroll } from '../pages/console'
import { refreshMods, renderMods } from '../pages/mods'
import { renderPlay } from '../pages/play'
import { drawRuntimeProgress, renderRuntimes } from '../pages/runtimes'
import { drawSettingsTabContent, renderSettings } from '../pages/settings'
import { refreshSetup, renderSetup } from '../pages/setup'
import { refreshSettings } from '../services/readiness'
import { refreshRuntimes } from '../services/runtimes'
import { el } from '../ui/dom'
import { updateChrome } from './chrome'
import { setNotice } from './notice'
import { state } from './state'

export function renderPane(): void {
  const canvas = el('canvas')
  const pane = el('pane')
  if (!canvas || !pane) return

  canvas.classList.toggle('is-console', state.tab === 'Console')
  pane.setAttribute('aria-labelledby', 'tab-' + state.tab)

  switch (state.tab) {
    case 'Play':
      pane.innerHTML = renderPlay()
      break
    case 'Setup':
      pane.innerHTML = renderSetup()
      break
    case 'Settings':
      pane.innerHTML = renderSettings()
      drawSettingsTabContent()
      break
    case 'Runtimes':
      pane.innerHTML = renderRuntimes()
      drawRuntimeProgress()
      break
    case 'Mods':
      pane.innerHTML = renderMods()
      break
    case 'Console':
      pane.innerHTML = renderConsole()
      appendConsoleLines(state.logLines, true)
      wireConsoleScroll()
      break
  }

  updateChrome()
}

export function selectTab(next: Tab, focus = false): void {
  if (state.tab !== next) {
    state.tab = next
    if (state.notice && !state.notice.error) setNotice()
    renderPane()
    const canvas = el('canvas')
    if (canvas) canvas.scrollTop = 0
    if (state.tab === 'Settings' || state.tab === 'Play') void refreshSettings()
    if (state.tab === 'Runtimes' && !state.runtimeBusy) void refreshRuntimes()
    if (state.tab === 'Setup') void refreshSetup()
    if (state.tab === 'Mods') {
      state.modReplace = undefined
      void refreshMods()
    }
  }
  if (focus) el('tab-' + next)?.focus()
}
