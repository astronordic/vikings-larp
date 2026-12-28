/** The listeners of the whole page. */

import { invoke } from '@tauri-apps/api/core'
import type { LaunchOptions } from '../data/controls'
import { keyToken } from '../data/keys'
import { CORE_TOKEN_KEYS, applyThemeToDocument, buildThemeForPreset, isValidHex, resolveEffectiveTokens } from '../data/palette'
import type {
  AutoCenterMode,
  DiscordRpcConfig,
  LogFilter,
  Paths,
  PresetId,
  ProcessKind,
  PromptStyle,
  SettingsTab,
  SprintMode,
  Tab,
  VodkaImportOptions,
} from '../data/types'
import { setLanguage } from '../i18n/i18n'
import { appendConsoleLines } from '../pages/console'
import { changeMods } from '../pages/mods'
import { applyTokenColorChange, drawPaletteDrawer, setPaletteOpen } from '../pages/palette-drawer'
import { updateHeroLiveReadout, updateShaderDrawer } from '../pages/play'
import { drawSettingsTabContent, refreshSettingsViewPreservingFocus, syncSliderInPlace } from '../pages/settings'
import { mouseButtonToToken } from '../pages/settings/keybinds'
import { commitCapturedKey, fillRange, followBindings, persistBindings, scheduleBindingsSave } from '../services/bindings'
import { saveConfig, saveTitleSetting } from '../services/config'
import { launchProcess } from '../services/game-process'
import { handleLaunchInput, setLaunchOptionValue } from '../services/launch-options'
import { changePath, pickPath, refreshSettings } from '../services/readiness'
import { runRuntimeAction } from '../services/runtimes'
import { app, el } from '../ui/dom'
import { formatDuration } from '../ui/format'
import { runAction } from './actions'
import { TABS, updatePaletteTrigger, updateTopbarLiveChip } from './chrome'
import { renderPane, selectTab } from './navigation'
import { setNotice } from './notice'
import { getDiscordConfig } from './selectors'
import { state } from './state'
import { applyUiScale, writeUiScale } from './ui-scale'

export function wireEvents(): void {
  app.addEventListener('click', async event => {
    const target = event.target as HTMLElement

    if (target.id === 'drawer-backdrop') {
      setPaletteOpen(false)
      return
    }

    const button = target.closest<HTMLButtonElement>('button')
    if (!button) return

    try {
      if (button.dataset.uiScale) {
        writeUiScale(button.dataset.uiScale)
        for (const b of document.querySelectorAll<HTMLButtonElement>('[data-ui-scale]')) {
          b.setAttribute('aria-pressed', String(b.dataset.uiScale === button.dataset.uiScale))
        }
        await applyUiScale()
        return
      } else if (button.dataset.kbCancel) {
        state.capturingBind = null
        drawSettingsTabContent()
        return
      } else if (button.dataset.kbBindEsc) {
        commitCapturedKey('Esc')
        return
      } else if (button.dataset.kbCapture) {
        const action = button.dataset.kbCapture
        const index = button.dataset.kbIndex !== undefined ? Number.parseInt(button.dataset.kbIndex, 10) : null
        state.capturingBind = { action, index: Number.isNaN(index as number) ? null : index }
        drawSettingsTabContent()
        return
      } else if (button.dataset.kbRemove && button.dataset.kbIndex !== undefined && state.bindingsState) {
        const action = button.dataset.kbRemove
        const idx = Number.parseInt(button.dataset.kbIndex, 10)
        const list = [...(state.bindingsState.keys[action] ?? [])]
        if (idx >= 0 && idx < list.length) {
          list.splice(idx, 1)
          state.bindingsState.keys[action] = list
          drawSettingsTabContent()
          void persistBindings('Keybind removed')
        }
        return
      } else if (button.dataset.kbSprint && state.bindingsState) {
        state.bindingsState.sprintMode = button.dataset.kbSprint as SprintMode
        drawSettingsTabContent()
        void persistBindings('Sprint mode saved')
        return
      } else if (button.dataset.kbPrompts && state.bindingsState) {
        state.bindingsState.prompts = button.dataset.kbPrompts as PromptStyle
        drawSettingsTabContent()
        void persistBindings('Button prompts saved')
        return
      } else if (button.dataset.kbAutocenter && state.bindingsState) {
        state.bindingsState.vehicleAutoCenter = button.dataset.kbAutocenter as AutoCenterMode
        drawSettingsTabContent()
        void persistBindings('Vehicle auto-center saved')
        return
      } else if (button.dataset.jumpSettings) {
        state.capturingBind = null
        state.settingsTab = button.dataset.jumpSettings as SettingsTab
        selectTab('Settings')
      } else if (button.dataset.tab) {
        state.capturingBind = null
        selectTab(button.dataset.tab as Tab)
      } else if (button.dataset.settingsTab) {
        state.capturingBind = null
        state.settingsTab = button.dataset.settingsTab as SettingsTab
        drawSettingsTabContent()
        const canvas = el('canvas')
        if (canvas) canvas.scrollTop = 0
      } else if (button.dataset.action) {
        await runAction(button.dataset.action, button)
      } else if (button.dataset.modMove) {
        const position = Number(button.dataset.modPosition)
        await changeMods('move_mod', { name: button.dataset.modMove, position })
      } else if (button.dataset.modRemove) {
        const name = button.dataset.modRemove
        if (await changeMods('remove_mod', { name })) {
          setNotice(`Removed ${name}. The file was moved to mods\\removed.`)
        }
      } else if (button.dataset.pick) {
        await pickPath(button.dataset.pick as keyof Paths | 'mfgUnlocker')
      } else if (button.dataset.clearPath) {
        await changePath(button.dataset.clearPath as keyof Paths | 'mfgUnlocker', '')
      } else if (button.dataset.process) {
        await launchProcess(button.dataset.process as ProcessKind)
      } else if (button.dataset.runtime) {
        await runRuntimeAction(button.dataset.runtime, button.dataset.package)
      } else if (button.dataset.openRuntimeFolder !== undefined) {
        await invoke<void>('open_runtime_folder', { larpExe: state.config.paths.larpExe, id: button.dataset.openRuntimeFolder })
      } else if (button.dataset.segKind && button.dataset.segKey && button.dataset.segValue !== undefined) {
        const kind = button.dataset.segKind
        const key = button.dataset.segKey
        const val = button.dataset.segValue
        if (kind === 'setting') {
          saveTitleSetting(key, val)
          refreshSettingsViewPreservingFocus()
        } else {
          setLaunchOptionValue(key as keyof LaunchOptions, val)
        }
      } else if (button.dataset.revertKind && button.dataset.revertKey) {
        const kind = button.dataset.revertKind
        const key = button.dataset.revertKey
        if (kind === 'setting') {
          saveTitleSetting(key, 'default')
          refreshSettingsViewPreservingFocus()
        } else if (key === 'mfgUnlocker') {
          await changePath('mfgUnlocker', '')
        } else {
          const defVal = state.boot.defaultLaunch[key as keyof LaunchOptions]
          setLaunchOptionValue(key as keyof LaunchOptions, defVal)
        }
      } else if (button.dataset.logFilter) {
        state.logFilter = button.dataset.logFilter as LogFilter
        for (const b of document.querySelectorAll<HTMLButtonElement>('[data-log-filter]')) {
          b.setAttribute('aria-pressed', String(b.dataset.logFilter === state.logFilter))
        }
        appendConsoleLines(state.logLines, true)
      } else if (button.dataset.preset) {
        const nextPreset = button.dataset.preset as PresetId
        state.config.theme = buildThemeForPreset(nextPreset)
        applyThemeToDocument(state.config.theme)
        drawPaletteDrawer()
        updatePaletteTrigger()
        await saveConfig()
      }
    } catch (error) {
      setNotice(error, true)
    }
  })

  app.addEventListener('change', event => {
    const target = event.target as HTMLInputElement | HTMLSelectElement
    if (target.dataset.language !== undefined) {
      void setLanguage(target.value)
    } else if (target.dataset.path) {
      void changePath(target.dataset.path as keyof Paths | 'mfgUnlocker', target.value.trim())
    } else if (target.dataset.modToggle) {
      const enabled = (target as HTMLInputElement).checked
      void changeMods('set_mod_enabled', { name: target.dataset.modToggle, enabled })
    } else if (target.dataset.setting) {
      saveTitleSetting(target.dataset.setting, target.value)
      refreshSettingsViewPreservingFocus()
    } else if (target.dataset.option) {
      handleLaunchInput(target, target.dataset.option as keyof LaunchOptions)
    } else if (target.dataset.discord) {
      const key = target.dataset.discord as keyof DiscordRpcConfig
      const dc = getDiscordConfig()
      if (key === 'clientId' || key === 'configUrl') {
        dc[key] = target.value.trim()
      } else {
        dc[key] = (target as HTMLInputElement).checked
      }
      void saveConfig('Discord RPC').catch(err => setNotice(String(err), true))
    } else if (target.dataset.vodkaOpt) {
      const key = target.dataset.vodkaOpt as keyof VodkaImportOptions
      state.vodkaOptions = { ...state.vodkaOptions, [key]: (target as HTMLInputElement).checked }
      if (state.tab === 'Setup') renderPane()
    } else if (target.dataset.kbBool && state.bindingsState) {
      const key = target.dataset.kbBool as
        | 'nativeAim'
        | 'invertY'
        | 'menuMouse'
        | 'keyboardDriving'
        | 'nativeActions'
        | 'wheelWeaponSwitch'
      state.bindingsState[key] = (target as HTMLInputElement).checked
      void persistBindings('Saved')
    } else if (target.dataset.kbNum && state.bindingsState) {
      const key = target.dataset.kbNum as 'aimSensitivity' | 'sensitivity'
      const parsed = Number.parseFloat(target.value)
      if (Number.isFinite(parsed) && parsed > 0) {
        state.bindingsState[key] =
          key === 'aimSensitivity'
            ? Math.min(0.05, Math.max(0.00005, parsed))
            : Math.min(5, Math.max(0.005, parsed))
        const range = document.querySelector<HTMLInputElement>(`input[data-kb-range="${key}"]`)
        if (range) {
          range.value = String(state.bindingsState[key])
          fillRange(range)
        }
        void persistBindings('Sensitivity saved')
      }
      // Not a new page: the box may hold the focus.
      target.value = String(state.bindingsState[key])
    } else if (target.dataset.swatchHex) {
      const token = target.dataset.swatchHex
      if (!isValidHex(target.value)) {
        const resolved = resolveEffectiveTokens(state.config.theme)
        target.value = resolved[token]
        target.removeAttribute('aria-invalid')
      }
    }
  })

  app.addEventListener('input', event => {
    const target = event.target as HTMLInputElement

    if (target.id === 'setting-search') {
      if (!state.search.trim()) state.untestedOpen = !!el<HTMLDetailsElement>('advanced-disclosure')?.open
      state.search = target.value
      const caret = target.selectionStart
      drawSettingsTabContent()
      const nextInp = el<HTMLInputElement>('setting-search')
      if (nextInp) {
        nextInp.focus()
        if (caret != null) nextInp.setSelectionRange(caret, caret)
      }
    } else if (target.dataset.slider) {
      const key = target.dataset.slider
      const idx = Number.parseInt(target.value, 10)
      if (key === 'upscaler_sharpening') {
        const steps = ['off', '0.1', '0.2', '0.3', '0.4', '0.5', '0.6', '0.7', '0.8', '0.9', '1']
        saveTitleSetting(key, steps[idx] ?? 'default', undefined, 180)
        syncSliderInPlace(key)
      } else if (key === 'gamma') {
        saveTitleSetting(key, String(idx), undefined, 180)
        syncSliderInPlace(key)
      }
    } else if (target.dataset.kbRange && state.bindingsState) {
      const key = target.dataset.kbRange as 'aimSensitivity' | 'sensitivity'
      const parsed = Number.parseFloat(target.value)
      if (Number.isFinite(parsed) && parsed > 0) {
        state.bindingsState[key] = parsed
        fillRange(target)
        const numInput = document.querySelector<HTMLInputElement>(`input[data-kb-num="${key}"]`)
        if (numInput) numInput.value = String(parsed)
        scheduleBindingsSave('Sensitivity saved')
      }
    } else if (target.dataset.swatchPicker) {
      const key = target.dataset.swatchPicker
      const isCore = CORE_TOKEN_KEYS.includes(key as (typeof CORE_TOKEN_KEYS)[number])
      applyTokenColorChange(key, target.value, isCore)
    } else if (target.dataset.kbBool && state.bindingsState) {
      const key = target.dataset.kbBool as
        | 'nativeAim'
        | 'invertY'
        | 'menuMouse'
        | 'keyboardDriving'
        | 'nativeActions'
        | 'wheelWeaponSwitch'
      state.bindingsState[key] = (target as HTMLInputElement).checked
      void persistBindings('Saved')
    } else if (target.dataset.swatchHex) {
      const key = target.dataset.swatchHex
      if (isValidHex(target.value)) {
        const isCore = CORE_TOKEN_KEYS.includes(key as (typeof CORE_TOKEN_KEYS)[number])
        applyTokenColorChange(key, target.value, isCore)
      } else {
        target.setAttribute('aria-invalid', 'true')
      }
    }
  })

  app.addEventListener(
    'toggle',
    event => {
      const target = event.target as HTMLElement
      if (target.id === 'palette-tokens-disclosure') {
        state.tokensOpen = (target as HTMLDetailsElement).open
      } else if (target.id === 'advanced-disclosure') {
        state.untestedOpen = (target as HTMLDetailsElement).open
      } else if (target.id === 'kb-look-disclosure') {
        state.lookKeysOpen = (target as HTMLDetailsElement).open
      }
    },
    true,
  )

  document.addEventListener(
    'keydown',
    event => {
      if (state.capturingBind) {
        event.preventDefault()
        event.stopPropagation()
        if (event.key === 'Escape') {
          state.capturingBind = null
          drawSettingsTabContent()
          return
        }
        const token = keyToken(event)
        if (token) commitCapturedKey(token)
        return
      }
      if (event.key === 'Escape' && state.paletteOpen) {
        event.preventDefault()
        setPaletteOpen(false)
        return
      }

    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === 'k') {
      event.preventDefault()
      state.settingsTab = 'advanced'
      if (state.tab !== 'Settings') selectTab('Settings')
      else drawSettingsTabContent()
      el<HTMLInputElement>('setting-search')?.focus()
      return
    }

    if (!(event.target instanceof HTMLElement) || !event.target.closest('.top-tabs')) return
    const tabIds = TABS.map(t => t.id)
    const index = tabIds.indexOf(state.tab)
    switch (event.key) {
      case 'ArrowUp':
      case 'ArrowLeft':
        selectTab(tabIds[(index + tabIds.length - 1) % tabIds.length], true)
        break
      case 'ArrowDown':
      case 'ArrowRight':
        selectTab(tabIds[(index + 1) % tabIds.length], true)
        break
      case 'Home':
        selectTab(tabIds[0], true)
        break
      case 'End':
        selectTab(tabIds[tabIds.length - 1], true)
        break
      default:
        return
    }
    event.preventDefault()
  }, true)

  document.addEventListener(
    'mousedown',
    event => {
      if (!state.capturingBind) return
      const target = event.target as HTMLElement | null
      if (target?.closest('[data-kb-cancel], [data-kb-bind-esc]')) return
      event.preventDefault()
      event.stopPropagation()
      const token = mouseButtonToToken(event.button)
      if (token) commitCapturedKey(token)
    },
    true,
  )

  document.addEventListener(
    'contextmenu',
    event => {
      if (state.capturingBind) {
        event.preventDefault()
      }
    },
    true,
  )

  document.addEventListener(
    'wheel',
    event => {
      if (!state.capturingBind || event.deltaY === 0) return
      event.preventDefault()
      event.stopPropagation()
      commitCapturedKey(event.deltaY < 0 ? 'WheelUp' : 'WheelDown')
    },
    { capture: true, passive: false },
  )

  window.addEventListener('focus', () => {
    void refreshSettings()
    void followBindings()
  })

  window.setInterval(() => {
    if (!document.hidden && (state.tab === 'Settings' || state.tab === 'Play')) {
      void refreshSettings()
    }
  }, 2500)

  window.setInterval(() => {
    if (!state.process?.active || !state.telemetry.startedAt) return
    updateTopbarLiveChip()
    updateHeroLiveReadout()
    updateShaderDrawer()
    const statusText = el('rail-status-text')
    if (statusText && state.process.kind === 'play') {
      statusText.textContent = `Running · ${formatDuration(Date.now() - state.telemetry.startedAt)}`
    }
  }, 1000)
}
