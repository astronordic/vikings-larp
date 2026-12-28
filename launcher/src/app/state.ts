/** What the pages share. A value only one module uses stays in that module. */

import type { LaunchOptions } from '../data/controls'
import type {
  Bindings,
  Bootstrap as BaseBootstrap,
  Config as BaseConfig,
  Definition,
  DiscordRpcStatus,
  Hardware,
  LiveTelemetry,
  LogFilter,
  ModList,
  Package,
  PathCheckState,
  Paths,
  ProcessStatus,
  RuntimeProgress,
  SaveSource,
  SettingsTab,
  SetupCheck,
  ShaderStats,
  StoredLogLine,
  Tab,
  UpdateProgress,
  Values,
  VodkaImportOptions,
  VodkaImportReport as BaseImportReport,
  VodkaProfilePreview,
} from '../data/types'

export type Config = Omit<BaseConfig, 'launch'> & { launch: LaunchOptions }

export type Bootstrap = Omit<BaseBootstrap, 'config' | 'defaultLaunch'> & { config: Config; defaultLaunch: LaunchOptions }

export type VodkaImportReport = Omit<BaseImportReport, 'config'> & { config: Config }

export type NoticeAction = { label: string; action: string; primary?: boolean }

export interface AppState {
  boot: Bootstrap
  config: Config
  tab: Tab
  hardware: Hardware | undefined
  values: Values
  definitions: Map<string, Definition>
  process: ProcessStatus | undefined
  starting: boolean
  stopping: boolean
  runtimeBusy: boolean
  runtimeLoading: boolean
  runtimeProgress: RuntimeProgress | undefined
  updateInstalling: boolean
  updateProgress: UpdateProgress | undefined
  updateDismissed: boolean
  packages: Package[]
  runtimesChecked: boolean
  runtimeRequest: number
  modList: ModList | undefined
  modsError: string | undefined
  modsRequest: number
  /** A picked file that would replace an installed mod, waiting for confirmation. */
  modReplace: string | undefined
  settingsRequest: number
  hasSettingsBackup: boolean
  presetBusy: boolean
  ps5PresetValues: Values | null
  configQueue: Promise<void>
  settingsQueue: Promise<boolean>
  pendingSettingWrites: Values
  savingCount: number
  ready: boolean
  pathStates: Record<keyof Paths, PathCheckState>
  notice: { text: string; error: boolean; actions?: NoticeAction[] } | undefined
  logLines: StoredLogLine[]
  logFilter: LogFilter
  autoScroll: boolean
  search: string
  settingsTab: SettingsTab
  untestedOpen: boolean
  paletteOpen: boolean
  tokensOpen: boolean
  bindingsState: Bindings | undefined
  bindingsQueue: Promise<void>
  bindingsPath: string
  bindingsExists: boolean
  bindingsLoading: boolean
  bindingsError: string | undefined
  bindingsSaveTimer: number | undefined
  capturingBind: { action: string; index: number | null } | null
  lookKeysOpen: boolean
  telemetry: LiveTelemetry
  shaderStats: ShaderStats
  discordStatus: DiscordRpcStatus | undefined
  setupChecks: SetupCheck[]
  setupBusy: string | null
  setupResults: Record<string, string>
  saveSources: SaveSource[] | null
  savesExtra: string | null
  vodkaPreview: VodkaProfilePreview | null
  vodkaCustomDir: string | null
  vodkaOptions: VodkaImportOptions
  vodkaImporting: boolean
  vodkaReport: VodkaImportReport | null
  vodkaError: string | null
}

export const state: AppState = {
  // Set by main() before anything is drawn.
  boot: undefined!,
  // Set by main() before anything is drawn.
  config: undefined!,
  tab: 'Play',
  hardware: undefined,
  values: {},
  definitions: new Map<string, Definition>(),
  process: undefined,
  starting: false,
  stopping: false,
  runtimeBusy: false,
  runtimeLoading: false,
  runtimeProgress: undefined,
  updateInstalling: false,
  updateProgress: undefined,
  updateDismissed: false,
  packages: [],
  runtimesChecked: false,
  runtimeRequest: 0,
  modList: undefined,
  modsError: undefined,
  modsRequest: 0,
  modReplace: undefined,
  settingsRequest: 0,
  hasSettingsBackup: false,
  presetBusy: false,
  ps5PresetValues: null,
  configQueue: Promise.resolve(),
  settingsQueue: Promise.resolve(true),
  pendingSettingWrites: {},
  savingCount: 0,
  ready: false,
  pathStates: {
    gameDir: { state: 'missing', detail: 'Checking…' },
    larpExe: { state: 'missing', detail: 'Checking…' },
    dataDir: { state: 'missing', detail: 'Checking…' },
    cacheDir: { state: 'missing', detail: 'Checking…' },
    bindings: { state: 'optional', detail: 'Optional' },
    shaderReplace: { state: 'optional', detail: 'Auto' },
  },
  notice: undefined,
  logLines: [],
  logFilter: 'all',
  autoScroll: true,
  search: '',
  settingsTab: 'graphics',
  untestedOpen: false,
  paletteOpen: false,
  tokensOpen: false,
  bindingsState: undefined,
  bindingsQueue: Promise.resolve(),
  bindingsPath: '',
  bindingsExists: false,
  bindingsLoading: false,
  bindingsError: undefined,
  bindingsSaveTimer: undefined,
  capturingBind: null,
  lookKeysOpen: false,
  telemetry: { startedAt: null, fps: null, frameMs: null },
  shaderStats: { translated: null, total: null, cached: null, pipelines: null },
  discordStatus: undefined,
  setupChecks: [],
  setupBusy: null,
  setupResults: {},
  saveSources: null,
  savesExtra: null,
  vodkaPreview: null,
  vodkaCustomDir: null,
  vodkaOptions: {
    saves: true,
    settings: true,
    bindings: true,
    launcherOptions: true,
  },
  vodkaImporting: false,
  vodkaReport: null,
  vodkaError: null,
}
