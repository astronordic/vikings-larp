import { invoke } from '@tauri-apps/api/core'
import { listen } from '@tauri-apps/api/event'
import { getTopbarSubtitle, syncWindowMaxState, updateChrome, updateTopbarLiveChip, watchHeader } from './app/chrome'
import { wireEvents } from './app/events'
import { renderPane, selectTab } from './app/navigation'
import { refineFailureNotice, setNotice } from './app/notice'
import { mountShell } from './app/shell'
import { state } from './app/state'
import type { Bootstrap } from './app/state'
import { applyUiScale } from './app/ui-scale'
import cinemaStageUrl from './assets/cinema-stage.jpg'
import { applyThemeToDocument } from './data/palette'
import type { DiscordRpcStatus, Hardware, LogLine, ProcessStatus, RuntimeProgress, StoredLogLine, UpdateProgress } from './data/types'
import { readLanguagePreference, setLanguage, watchDom } from './i18n/i18n'
import { MAX_LOG_LINES, appendConsoleLines, updateConsoleFilterCounts } from './pages/console'
import { updateFactsBar } from './pages/play'
import { updateQuickGraphics } from './pages/quick-graphics'
import { drawRuntimeProgress } from './pages/runtimes'
import { drawSettingsTabContent } from './pages/settings'
import { updateDiscordStatusLine } from './pages/settings/discord'
import { refreshSetup } from './pages/setup'
import { followBindings, refreshBindings } from './services/bindings'
import { ingestLogMetrics, resetLiveMetrics } from './services/live-metrics'
import { loadPs5PresetValues } from './services/presets'
import { refreshReady, refreshSettings } from './services/readiness'
import { refreshRuntimes } from './services/runtimes'
import { checkForUpdates, drawUpdateUi, showVersion } from './services/updates'
import { el } from './ui/dom'
import { formatTimestamp } from './ui/format'
import { initLiquidGlass } from './ui/liquid-glass'
import { playSignatureSplash } from './ui/splash'
import './styles/theme.css'
import './styles/style.css'
import './styles/shell.css'
import './styles/tequila-ui.css'

async function main(): Promise<void> {
  watchDom()
  await setLanguage(readLanguagePreference()).catch(() => setLanguage('en'))
  mountShell()
  watchHeader()
  state.boot = await invoke<Bootstrap>('bootstrap')
  showVersion()
  state.config = state.boot.config
  state.definitions = new Map(state.boot.definitions.map(def => [def.key, def]))

  await Promise.all([
    listen<ProcessStatus>('process-status', ({ payload }) => {
      const wasActive = !!state.process?.active
      state.process = payload
      if (state.process.active && !wasActive) resetLiveMetrics(state.process.kind)
      if (!state.process.active) {
        state.stopping = false
        state.telemetry.startedAt = null
        if (state.process.failed && state.process.message) {
          const refined = refineFailureNotice(state.process.message)
          setNotice(refined.text, true, refined.actions)
        } else {
          setNotice(state.process.message, state.process.failed)
        }
        if (state.process.kind === 'play') {
          void refreshSettings()
          void followBindings()
        }
      }
      updateChrome()
    }),
    listen<string>('process-warning', ({ payload }) => {
      setNotice(payload, false, [{ label: 'Open PC Setup', action: 'notice-open-setup' }])
    }),
    listen<LogLine[]>('process-log', ({ payload }) => {
      const ts = formatTimestamp()
      const currentKind = state.process?.kind
      const stamped: StoredLogLine[] = payload.map(line => {
        ingestLogMetrics(line)
        const looksShader =
          currentKind === 'shaders' ||
          /^(?:PROGRESS |programs\s+\d+|containers\s+\d+|DXIL\s+|replaced\s+\d+)/i.test(line.text.trim())
        return {
          ...line,
          category: looksShader ? 'shaders' : 'game',
          timestamp: ts,
        }
      })
      state.logLines.push(...stamped)
      if (state.logLines.length > MAX_LOG_LINES) {
        state.logLines.splice(0, state.logLines.length - MAX_LOG_LINES)
      }
      updateConsoleFilterCounts()
      if (state.tab === 'Console') appendConsoleLines(stamped)
    }),
    listen<RuntimeProgress>('runtime-progress', ({ payload }) => {
      state.runtimeProgress = payload
      updateTopbarLiveChip()
      if (state.tab === 'Runtimes') drawRuntimeProgress()
    }),
    listen<UpdateProgress>('update-progress', ({ payload }) => {
      state.updateProgress = payload
      drawUpdateUi()
    }),
    listen<DiscordRpcStatus>('discord-rpc-status', ({ payload }) => {
      state.discordStatus = payload
      updateDiscordStatusLine()
    }),
  ])

  void invoke<DiscordRpcStatus>('discord_rpc_status')
    .then(status => {
      state.discordStatus = status
      updateDiscordStatusLine()
    })
    .catch(() => undefined)

  applyThemeToDocument(state.config.theme)
  wireEvents()
  renderPane()
  void syncWindowMaxState()
  void applyUiScale()
  window.addEventListener('resize', () => {
    void syncWindowMaxState()
    void applyUiScale()
  })

  if (state.boot.notice) {
    setNotice(state.boot.notice + '\n' + state.boot.configPath, true)
  }

  void refreshReady()
  void refreshSettings()
  void refreshBindings()
  void loadPs5PresetValues()
  if (state.config.paths.larpExe) {
    void refreshRuntimes(false)
  }
  drawUpdateUi()
  initLiquidGlass()
  const frameEl = el('app-frame')
  if (frameEl) playSignatureSplash(frameEl, cinemaStageUrl)
  window.setTimeout(() => {
    void checkForUpdates(false)
  }, 1200)

  // First start: open PC Setup once so new users see the recommended fixes.
  let setupSeen = true
  try {
    setupSeen = localStorage.getItem('tequila.setupSeen') === '1'
    localStorage.setItem('tequila.setupSeen', '1')
  } catch {
    // No storage: skip the first-run jump.
  }
  if (!setupSeen) selectTab('Setup')
  else void refreshSetup()

  void invoke<Hardware>('hardware_info')
    .then(result => {
      state.hardware = result
      if (state.tab === 'Play') {
        updateFactsBar()
        updateQuickGraphics()
      } else if (state.tab === 'Settings' && state.settingsTab === 'upscaling') {
        drawSettingsTabContent()
      }
      const meta = el('topbar-meta')
      if (meta && state.tab === 'Play') meta.textContent = getTopbarSubtitle()
    })
    .catch(error => setNotice(error, true))
}

void main().catch(error => setNotice(error, true))
