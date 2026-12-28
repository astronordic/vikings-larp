/** Changes to the launch options. */

import { setNotice } from '../app/notice'
import { dropNativeOnSeriesS } from '../app/selectors'
import { state } from '../app/state'
import { launchFields } from '../data/controls'
import type { LaunchOptions } from '../data/controls'
import { translateString } from '../i18n/i18n'
import { refreshSettingsViewPreservingFocus } from '../pages/settings'
import { formatChoiceLabel } from '../ui/format'
import { replaceSettings, saveConfig } from './config'

export function setLaunchOptionValue(key: keyof LaunchOptions, value: string | boolean | number | null): void {
  if (key === 'console' && typeof value === 'string' && value !== state.config.launch.console) void changeConsole(value)
  else storeLaunchOption(key, value)
}

/** Each console has its preset: graphics quality back to the game's own for that console, Series S lighter,
 *  Series X with the finest textures (↺ restores). Without it the console stays as it is. */
async function changeConsole(value: string): Promise<void> {
  if (await replaceSettings('apply_console_preset', value)) storeLaunchOption('console', value)
}

function storeLaunchOption(key: keyof LaunchOptions, value: string | boolean | number | null): void {
  Object.assign(state.config.launch, { [key]: value })
  if (key === 'console') dropNativeOnSeriesS()
  const field = launchFields.find(f => f.key === key)
  const label = key === 'resolution' ? 'Resolution' : field?.label ?? key
  const choiceLabel = field?.choices?.find(([v]) => v === value)?.[1]
  const valStr = key === 'subrenderWorkers' && value === 0 ? 'Auto' : key === 'cpuProfile' && choiceLabel ? choiceLabel : typeof value === 'boolean' ? (value ? 'On' : 'Off') : value == null ? 'Default' : formatChoiceLabel(String(value))
  void saveConfig(`${translateString(label)}: ${translateString(valStr)}`).catch(() => undefined)
  refreshSettingsViewPreservingFocus()
}

export function handleLaunchInput(target: HTMLInputElement | HTMLSelectElement, key: keyof LaunchOptions): void {
  if (!target.reportValidity()) return
  const field = launchFields.find(f => f.key === key)
  let value: string | boolean | number | null = target.value
  if (key === 'mipBias') {
    value = target.value.trim() || 'stable'
    if (!field?.choices?.some(([mode]) => mode === value) &&
        (!/^[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?$/i.test(value) || !Number.isFinite(Math.fround(Number(value))))) {
      setNotice('Choose stable, auto-soft, auto, off or a finite numeric offset.', true)
      return
    }
  } else if (target instanceof HTMLInputElement) {
    if (target.type === 'checkbox') value = target.checked
    else if (target.type === 'number') value = target.value === '' ? null : target.valueAsNumber
  } else if (key === 'subrenderWorkers') {
    value = Number(target.value)
  } else if (target.value === '') {
    value = null
  }
  if (
    typeof value === 'number' &&
    (!Number.isFinite(value) || (field?.control === 'integer' && !Number.isSafeInteger(value)))
  ) {
    setNotice(`Enter a valid number for ${field?.label ?? key}.`, true)
    return
  }
  setLaunchOptionValue(key, value)
}
