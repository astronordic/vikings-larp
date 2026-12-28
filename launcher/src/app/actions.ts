/** What each `data-action` button does. */

import { invoke } from '@tauri-apps/api/core'
import { getCurrentWindow } from '@tauri-apps/api/window'
import { open } from '@tauri-apps/plugin-dialog'
import { icons } from '../data/controls'
import { applyThemeToDocument, buildThemeForPreset, detectActivePreset, formatCssTokensSnippet, hasCustomTokenOverrides } from '../data/palette'
import type { SupportBundle } from '../data/types'
import { translateString } from '../i18n/i18n'
import { appendConsoleLines, filteredLogs, formatPlainLog, updateConsoleFilterCounts } from '../pages/console'
import { addMod, changeMods, pickMod, refreshMods } from '../pages/mods'
import { drawPaletteDrawer, setPaletteOpen } from '../pages/palette-drawer'
import { refreshSaveSources } from '../pages/saves'
import { drawSettingsTabContent, refreshSettingsViewPreservingFocus } from '../pages/settings'
import { applyAllSetupFixes, applySetupFix, refreshSetup } from '../pages/setup'
import { refreshVodkaPreview } from '../pages/vodka-import'
import { refreshBindings } from '../services/bindings'
import { replaceSettings, saveConfig } from '../services/config'
import { launchProcess, stopProcess } from '../services/game-process'
import { applyBestPreset, exportSettings, importSettings, resetActiveSettingsTab } from '../services/presets'
import { refreshReady, refreshSettings } from '../services/readiness'
import { installRuntimeIds, refreshRuntimes } from '../services/runtimes'
import { checkForUpdates, drawUpdateUi, installUpdate } from '../services/updates'
import { el } from '../ui/dom'
import { syncWindowMaxState, updateChrome, updatePaletteTrigger } from './chrome'
import { renderPane, selectTab } from './navigation'
import { setNotice } from './notice'
import { dlssFgStackState, dropNativeOnSeriesS, larpRootDir } from './selectors'
import { state } from './state'
import type { VodkaImportReport } from './state'

/** Says so on the button for a moment. A second click meanwhile changes nothing. */
function showCopied(button: HTMLButtonElement): void {
  if (button.dataset.copied) return
  const label = button.innerHTML
  button.dataset.copied = '1'
  button.innerHTML = `${icons.check}<span>Copied</span>`
  window.setTimeout(() => {
    button.innerHTML = label
    delete button.dataset.copied
  }, 1500)
}

export async function runAction(name: string, triggerBtn?: HTMLButtonElement): Promise<void> {
  switch (name) {
    case 'dismiss-notice':
      setNotice()
      break
    case 'mods-add':
      await pickMod()
      break
    case 'mods-replace':
      if (state.modReplace) await addMod(state.modReplace, true)
      break
    case 'mods-replace-cancel':
      state.modReplace = undefined
      renderPane()
      break
    case 'mods-folder':
      await invoke('open_mods_folder', { config: state.config })
      break
    case 'mods-refresh':
      await refreshMods()
      break
    case 'mods-all-off':
      await changeMods('set_mods_off', { off: true })
      break
    case 'mods-all-on':
      await changeMods('set_mods_off', { off: false })
      break
    case 'notice-open-setup':
      selectTab('Setup')
      break
    case 'notice-open-graphics':
      state.settingsTab = 'graphics'
      if (state.tab === 'Settings') drawSettingsTabContent()
      else selectTab('Settings')
      break
    case 'topbar-launch':
      if (state.process?.active) await stopProcess()
      else await launchProcess('play')
      break
    case 'stop-process':
      await stopProcess()
      break
    case 'rail-status':
      if (state.process?.active || state.process?.failed) selectTab('Console')
      else selectTab('Play')
      break
    case 'open-palette':
      setPaletteOpen(!state.paletteOpen)
      break
    case 'close-palette':
      setPaletteOpen(false)
      break
    case 'win-min':
      await getCurrentWindow().minimize()
      break
    case 'win-max':
      await getCurrentWindow().toggleMaximize()
      await syncWindowMaxState()
      break
    case 'win-close':
      await getCurrentWindow().close()
      break
    case 'palette-reset': {
      const activePreset = detectActivePreset(state.config.theme)
      const custom = hasCustomTokenOverrides(state.config.theme)
      state.config.theme = custom ? buildThemeForPreset(activePreset) : buildThemeForPreset('sunset')
      applyThemeToDocument(state.config.theme)
      drawPaletteDrawer()
      updatePaletteTrigger()
      await saveConfig()
      break
    }
    case 'palette-copy': {
      const css = formatCssTokensSnippet(state.config.theme)
      await navigator.clipboard.writeText(css)
      if (triggerBtn) showCopied(triggerBtn)
      break
    }
    case 'clear-search': {
      state.search = ''
      const inp = el<HTMLInputElement>('setting-search')
      if (inp) {
        inp.value = ''
        inp.focus()
      }
      drawSettingsTabContent()
      break
    }
    case 'apply-best-preset':
      applyBestPreset()
      break
    case 'apply-ps5-pro-preset':
      if (!(await replaceSettings('apply_ps5_pro_preset'))) break
      // PS5 Pro runs as Series X (its texture pool), as in VODKA and LMB.
      if (state.config.launch.console !== 'series-x') {
        state.config.launch.console = 'series-x'
        dropNativeOnSeriesS()
        void saveConfig('Console: Series X').catch(() => undefined)
        refreshSettingsViewPreservingFocus()
      }
      break
    case 'restore-settings-backup':
      await replaceSettings('restore_settings_backup')
      break
    case 'export-settings':
      await exportSettings()
      break
    case 'import-settings':
      await importSettings()
      break
    case 'install-dlss-fg': {
      const stack = dlssFgStackState()
      const toInstall = stack.missingIds.length ? stack.missingIds : ['streamline', 'mfg']
      if (await installRuntimeIds(toInstall)) applyBestPreset()
      break
    }
    case 'reload-settings':
      await refreshSettings(true)
      break
    case 'reload-bindings':
      state.capturingBind = null
      await refreshBindings(true)
      break
    case 'reset-tab':
      await resetActiveSettingsTab()
      break
    case 'refresh-runtimes':
      await refreshRuntimes()
      break
    case 'copy-runtime-dir': {
      const dir = larpRootDir()
      if (!dir) break
      await navigator.clipboard.writeText(dir)
      setNotice('Copied runtime directory path.')
      break
    }
    case 'toggle-autoscroll': {
      state.autoScroll = !state.autoScroll
      if (triggerBtn) triggerBtn.setAttribute('aria-pressed', String(state.autoScroll))
      if (state.autoScroll) {
        const output = el('log-console')
        if (output) output.scrollTop = output.scrollHeight
        const jump = el('jump-latest')
        if (jump) jump.hidden = true
      }
      break
    }
    case 'jump-latest': {
      state.autoScroll = true
      const toggleBtn = el('toggle-autoscroll')
      if (toggleBtn) toggleBtn.setAttribute('aria-pressed', 'true')
      const output = el('log-console')
      if (output) output.scrollTop = output.scrollHeight
      const jump = el('jump-latest')
      if (jump) jump.hidden = true
      break
    }
    case 'copy-logs': {
      const visible = filteredLogs()
      if (!visible.length) break
      await navigator.clipboard.writeText(visible.map(formatPlainLog).join(''))
      if (triggerBtn) showCopied(triggerBtn)
      break
    }
    case 'clear-logs':
      state.logLines = []
      updateConsoleFilterCounts()
      appendConsoleLines([], true)
      setNotice()
      break
    case 'open-logs':
      await invoke<void>('open_logs')
      break
    case 'support-bundle': {
      const bundle = await invoke<SupportBundle>('support_bundle')
      let copied = true
      try {
        await navigator.clipboard.writeText(bundle.text)
      } catch {
        copied = false
      }
      const where = bundle.savedTo ? ` ${translateString(`Saved to ${bundle.savedTo}.`)}` : ''
      setNotice(
        copied
          ? `Support bundle copied to the clipboard.${where} User names and personal paths are replaced with <USER>; check it before sharing.`
          : `Could not copy to the clipboard.${where}`,
        !copied && !bundle.savedTo,
        [{ label: 'Open Logs Folder', action: 'open-logs' }],
      )
      break
    }
    case 'open-link':
      await invoke<void>('open_link', { name: triggerBtn?.dataset.link ?? '' })
      break
    case 'open-attribution':
      await invoke<void>('open_attribution')
      break
    case 'setup-recheck':
      state.setupResults = {}
      await refreshSetup()
      break
    case 'setup-fix': {
      const id = triggerBtn?.dataset.fix ?? ''
      if (id) {
        await applySetupFix(id)
        await refreshSetup()
      }
      break
    }
    case 'setup-fix-pagefile': {
      const done = await applySetupFix('pagefile')
      setNotice(state.setupResults.pagefile, !done, done ? undefined : [{ label: 'Open PC Setup', action: 'notice-open-setup' }])
      await refreshSetup()
      break
    }
    case 'setup-apply-all':
      await applyAllSetupFixes()
      break
    case 'saves-rescan':
      await refreshSaveSources()
      break
    case 'saves-browse': {
      const chosen = await open({ title: 'Select your LarpCity folder', directory: true, multiple: false })
      if (typeof chosen === 'string') {
        state.savesExtra = chosen
        await refreshSaveSources()
        if (!(state.saveSources ?? []).length) setNotice('No saves found in that folder (looked for data\\7952987A\\saves).', true)
      }
      break
    }
    case 'saves-import': {
      const source = triggerBtn?.dataset.source ?? ''
      if (source && state.config.paths.dataDir) {
        state.setupBusy = 'saves'
        renderPane()
        try {
          state.setupResults['saves:' + source] = await invoke<string>('import_saves', { source, dataDir: state.config.paths.dataDir })
        } catch (error) {
          state.setupResults['saves:' + source] = String(error)
        } finally {
          state.setupBusy = null
          renderPane()
        }
      }
      break
    }
    case 'open-vodka-migrate':
      selectTab('Setup')
      void refreshVodkaPreview().then(() => {
        if (state.tab === 'Setup') renderPane()
      })
      window.setTimeout(() => {
        el('vodka-migrate-section')?.scrollIntoView({ behavior: 'smooth', block: 'start' })
      }, 60)
      break
    case 'open-discord-regions':
      try {
        await invoke('open_discord_regions')
      } catch (err) {
        setNotice(String(err), true)
      }
      break
    case 'vodka-rescan':
      state.vodkaError = null
      state.vodkaReport = null
      await refreshVodkaPreview()
      if (state.tab === 'Setup') renderPane()
      break
    case 'vodka-browse': {
      const chosen = await open({ title: 'Select your VODKA profile folder (e.g. app.skuza.vodka)', directory: true, multiple: false })
      if (typeof chosen === 'string') {
        state.vodkaCustomDir = chosen
        state.vodkaError = null
        state.vodkaReport = null
        await refreshVodkaPreview()
        if (state.tab === 'Setup') renderPane()
      }
      break
    }
    case 'vodka-import': {
      if (!state.vodkaPreview?.found || state.vodkaImporting) break
      state.vodkaImporting = true
      state.vodkaError = null
      state.vodkaReport = null
      renderPane()
      try {
        const report = await invoke<VodkaImportReport>('import_from_vodka', {
          config: state.config,
          sourceDir: state.vodkaPreview.sourceDir,
          options: state.vodkaOptions,
        })
        state.config = report.config
        state.vodkaReport = report
        await Promise.all([refreshSettings(), refreshBindings(), refreshReady()])
        updateChrome()
        setNotice(
          `Imported from VODKA (${report.filesCopied} file${report.filesCopied === 1 ? '' : 's'}). Backup saved in ${report.backupPath}.`,
        )
      } catch (error) {
        state.vodkaError = String(error)
        setNotice(error, true)
      } finally {
        state.vodkaImporting = false
        if (state.tab === 'Setup') renderPane()
      }
      break
    }
    case 'check-update':
      await checkForUpdates(true)
      break
    case 'install-update':
      await installUpdate()
      break
    case 'dismiss-update':
      state.updateDismissed = true
      drawUpdateUi()
      break
  }
}
