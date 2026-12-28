/** The appearance section: theme, language and size. */

import { state } from '../../app/state'
import { renderUiScaleControl } from '../../app/ui-scale'
import { PALETTE_PRESETS, detectActivePreset, getPreset, hasCustomTokenOverrides, resolveEffectiveTokens } from '../../data/palette'
import { LAUNCHER_LANGUAGES, getLanguagePreference } from '../../i18n/i18n'
import { esc } from '../../ui/dom'

export function renderAppearanceSection(): string {
  const active = detectActivePreset(state.config.theme)
  const custom = hasCustomTokenOverrides(state.config.theme)
  const preset = getPreset(active)
  const resolved = resolveEffectiveTokens(state.config.theme)
  const chips = PALETTE_PRESETS.map(p => {
    const pressed = p.id === active && !custom
    return `<button type="button" class="theme-chip" data-preset="${p.id}" aria-pressed="${pressed}" title="${esc(p.tagline)}">
      <span class="theme-chip-dots" aria-hidden="true">
        <span style="background:${p.tokens.bg}"></span>
        <span style="background:${p.tokens.surface}"></span>
        <span style="background:${p.tokens.accent}"></span>
      </span>
      <span>${esc(p.name)}</span>
    </button>`
  }).join('')

  return `
    <div class="adv-section">
      <h3 class="adv-section-title">Appearance &amp; Theme</h3>
      <div class="flat-rows">
        <div class="setting-row">
          <div class="setting-info">
            <div class="setting-label-row">
              <span class="setting-label">Interface size</span>
            </div>
            <p class="setting-desc">Auto grows the launcher with its window, so a maximized window on a big screen gets bigger text and controls.</p>
          </div>
          <div class="setting-control-cell">${renderUiScaleControl()}</div>
        </div>
        <div class="setting-row">
          <div class="setting-info">
            <div class="setting-label-row">
              <span class="setting-label">Language</span>
            </div>
            <p class="setting-desc">Language of the launcher. The game keeps its own language setting.</p>
          </div>
          <div class="setting-control-cell">${renderLanguageControl()}</div>
        </div>
        <div class="setting-row">
          <div class="setting-info">
            <div class="setting-label-row">
              <span class="setting-label">Color Theme</span>
            </div>
            <p class="setting-desc">Applies to the vikings-larp launcher and all in-game overlays (F9 performance HUD, F10 menu, pipeline progress). Default: Vice.</p>
          </div>
          <div class="setting-control-cell">
            <div class="theme-presets-inline">${chips}</div>
          </div>
        </div>
        <div class="setting-row">
          <div class="setting-info">
            <div class="setting-label-row">
              <span class="setting-label">Palette Studio</span>
            </div>
            <p class="setting-desc">Fine-tune individual background, surface, text, and accent colors for both launcher and overlays.</p>
          </div>
          <div class="setting-control-cell">
            <button type="button" class="palette-trigger" id="palette-trigger"
              data-action="open-palette" aria-haspopup="dialog" aria-expanded="${state.paletteOpen}" aria-controls="palette-drawer">
              <span class="swatch-trio" id="palette-trigger-swatches" aria-hidden="true">
                ${[resolved.bg, resolved.surface, resolved.accent].map(c => `<span class="swatch-dot" style="background:${c}"></span>`).join('')}
              </span>
              <span id="palette-trigger-name">${esc(custom ? `${preset.name} (Custom)` : preset.name)}</span>
            </button>
          </div>
        </div>
      </div>
    </div>`
}

function renderLanguageControl(): string {
  const current = getLanguagePreference()
  return `<select id="launcher-language" class="select-native" data-language aria-label="Language">${LAUNCHER_LANGUAGES.map(
    ([value, name]) =>
      `<option value="${value}"${value === current ? ' selected' : ''}${value === 'auto' ? '' : ' data-no-i18n'}>${esc(name)}</option>`,
  ).join('')}</select>`
}
