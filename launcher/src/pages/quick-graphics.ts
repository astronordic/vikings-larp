/** The graphics shortcuts of the Play page. */

import { updateChrome } from '../app/chrome'
import { settingValue } from '../app/selectors'
import { state } from '../app/state'
import { segmentedTitleControls } from '../data/controls'
import { presetDisabled } from '../services/presets'
import { el } from '../ui/dom'
import { renderMfgBannerOnPlay } from './play'
import { renderPs5ProPill } from './settings/callouts'
import { renderResolutionSelectHtml, renderSegmentedHtml, renderUpscalerModeSelectHtml } from './settings/fields'

export function renderQuickGraphicsInner(): string {
  const up = settingValue('upscaler')
  const fg = settingValue('frame_generation')
  const fgOff = fg === 'default' || fg === 'off'

  const row = (label: string, hint: string, control: string): string => `
      <div class="quick-item">
        <div class="quick-copy">
          <span class="quick-label">${label}</span>
          <small class="quick-hint">${hint}</small>
        </div>
        <div class="quick-pair">${control}</div>
      </div>`

  return `
    <div class="quick-grid">
      ${row(
        'Console profile',
        'Which Xbox the game runs as. Series S asks less of the GPU. PS5 Pro applies a tuned 60 FPS RTX preset. With 12 GB of VRAM or more it turns on Max Ray Tracing.',
        renderSegmentedHtml('option', 'console', state.config.launch.console, [
          { value: 'series-s', label: 'Series S' },
          { value: 'series-x', label: 'Series X' },
        ], presetDisabled()) + renderPs5ProPill(),
      )}
      ${row('Resolution', 'Size of the game window.', renderResolutionSelectHtml('quick-resolution'))}
      ${row(
        'Upscaler',
        'Draws at a lower resolution and upscales the picture.',
        renderSegmentedHtml('setting', 'upscaler', up, segmentedTitleControls.upscaler) +
          renderUpscalerModeSelectHtml('quick-upscaler-mode', up === 'off'),
      )}
      ${row(
        'Frame generation',
        'Inserts generated frames between rendered ones.',
        renderSegmentedHtml('setting', 'frame_generation', fg, segmentedTitleControls.frame_generation),
      )}
      ${row(
        'FPS cap',
        'Highest frame rate the game runs at.',
        renderSegmentedHtml('setting', 'frame_rate', settingValue('frame_rate'), segmentedTitleControls.frame_rate),
      )}
      <div class="quick-item quick-item-engine">
        <div class="quick-copy">
          <span class="quick-label">vikings-larp Engine Optimizations</span>
          <small class="quick-hint">Hybrid P/E-core scheduling · Zero-freeze RR · RAM PSO cache · Fat LTO AVX2</small>
        </div>
        <div class="quick-pair">
          <span class="teq-engine-badge"><span class="dot ok"></span>Active</span>
          <button type="button" class="btn sm" data-jump-settings="advanced">Configure</button>
        </div>
      </div>
    </div>
    ${renderMfgBannerOnPlay()}`
}

export function updateQuickGraphics(): void {
  const host = el('quick-graphics-body')
  if (host) host.innerHTML = renderQuickGraphicsInner()
  updateChrome()
}
