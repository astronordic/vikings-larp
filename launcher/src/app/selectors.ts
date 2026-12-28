/** Questions the pages ask about the shared state. */

import type { LaunchOptions } from '../data/controls'
import type { DiscordRpcConfig } from '../data/types'
import { saveTitleSetting } from '../services/config'
import { state } from './state'

export function larpRootDir(): string {
  return state.config.paths.larpExe.replace(/[\\/][^\\/]+$/, '')
}

export function isBusyProcess(): boolean {
  return state.starting || !!state.process?.active
}

export function settingValue(key: string): string {
  return state.pendingSettingWrites[key] ?? state.values[key] ?? 'default'
}

export function isTitleModified(key: string): boolean {
  return settingValue(key) !== 'default'
}

export function isLaunchModified(key: keyof LaunchOptions): boolean {
  return state.config.launch[key] !== state.boot.defaultLaunch[key]
}

export function dlssFgStackState(): {
  checked: boolean
  dlssReady: boolean
  streamlineReady: boolean
  mfgReady: boolean
  missingIds: string[]
} {
  if (!state.runtimesChecked || state.packages.length === 0) {
    return { checked: false, dlssReady: false, streamlineReady: false, mfgReady: false, missingIds: [] }
  }
  const ok = (id: string) => {
    const p = state.packages.find(pkg => pkg.id === id)
    return !!p && p.status !== 'Missing'
  }
  const dlssReady = ok('dlss')
  const streamlineReady = ok('streamline')
  const mfgReady = ok('mfg')
  const missingIds: string[] = []
  if (!dlssReady) missingIds.push('dlss')
  if (!streamlineReady) missingIds.push('streamline')
  if (!mfgReady) missingIds.push('mfg')
  return { checked: true, dlssReady, streamlineReady, mfgReady, missingIds }
}

/** Contextual dimming rules inspired by Downhill Revived (`when` + `offHint`). */
export function getFieldDimState(key: string): { disabled: boolean; offHint?: string } {
  const up = settingValue('upscaler')
  const fg = settingValue('frame_generation')
  const fgOff = fg === 'default' || fg === 'off'

  if (key === 'upscaler_mode' || key === 'upscaler_sharpening') {
    if (up === 'off') return { disabled: true, offHint: 'Only when Upscaler is enabled.' }
  }
  if (key === 'neural_rendering_scale' && settingValue('neural_rendering') !== 'on') {
    return { disabled: true, offHint: 'Turn on Neural Rendering to change its resolution.' }
  }
  if (key === 'frame_warp_reach' && settingValue('frame_warp') !== 'on') {
    return { disabled: true, offHint: 'Turn on Frame Warp to adjust its reach.' }
  }
  if (key === 'dlssPreset' || key === 'ray_reconstruction' || key === 'dlssInt8') {
    if (up === 'off') {
      return { disabled: true, offHint: 'Only when Upscaler is set to DLSS or Auto.' }
    }
  }
  if (key === 'upscaler_sharpener') {
    if (up === 'off') {
      return { disabled: true, offHint: 'Only when Upscaler is set to DLSS or Auto.' }
    }
    const sharp = settingValue('upscaler_sharpening')
    if (sharp === 'off') {
      return { disabled: true, offHint: 'Turn on Upscaler Sharpening above to choose RCAS or CAS.' }
    }
  }
  if ((key === 'asyncCompute' || key === 'subrenderWorkers') && state.config.launch.cpuProfile !== 'custom') {
    return { disabled: true, offHint: 'Set by the CPU Profile. Choose Custom to change it.' }
  }
  if (key === 'useMfgUnlocker') {
    if (fgOff) return { disabled: true, offHint: 'Turn on Frame Generation above to use MFG-Unlocker.' }
  }
  return { disabled: false }
}

/** The game asserts at a native render size on Series S, so Native / DLAA is Series X only. */
function isSeriesS(): boolean {
  return state.config.launch.console === 'series-s'
}

/** A setting's choices as this console can take them. */
export function choicesFor(key: string, choices: string[]): string[] {
  return key === 'upscaler_mode' && isSeriesS() ? choices.filter(c => c !== 'native') : choices
}

/** On Series S a saved Native / DLAA becomes Quality. */
export function dropNativeOnSeriesS(): void {
  if (isSeriesS() && settingValue('upscaler_mode') === 'native') {
    saveTitleSetting('upscaler_mode', 'quality', 'Upscaler Mode (Native is Series X only)')
  }
}

export function getDiscordConfig(): DiscordRpcConfig {
  if (!state.config.discord) {
    state.config.discord = { enabled: true, clientId: '', showActivity: true }
  }
  return state.config.discord
}
