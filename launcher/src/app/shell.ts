/** The page skeleton: built once, then filled by the tabs. */

import cinemaStageUrl from '../assets/cinema-stage.jpg'
import { icons } from '../data/controls'
import { app } from '../ui/dom'
import { TABS } from './chrome'
import { state } from './state'

export function mountShell(): void {
  app.innerHTML = `
    <div class="app-frame teq-shell" id="app-frame" data-tab="${state.tab}">
      <header class="top-nav" data-tauri-drag-region>
        <div class="top-nav-brand" data-tauri-drag-region>
          <button type="button" class="brand-home" data-tab="Play" title="vikings-larp — Home">
            <span class="brand-wordmark">vikings-larp</span>
          </button>
        </div>

        <nav class="top-tabs" role="tablist" aria-orientation="horizontal" aria-label="Primary views">
          ${TABS.map(
            item => `
            <button type="button" class="top-tab" id="tab-${item.id}" role="tab"
              data-tab="${item.id}" aria-controls="pane" aria-selected="${item.id === state.tab}">
              ${item.icon}
              <span class="nav-label">${item.label}</span>
              <span class="nav-meta">
                ${item.id === 'Runtimes' ? '<span class="nav-pill" id="nav-badge-runtimes" hidden>0</span>' : ''}
                ${item.id === 'Setup' ? '<span class="nav-pill" id="nav-badge-setup" hidden>0</span>' : ''}
                ${item.id === 'Console' ? '<span class="dot live" id="nav-dot-console" hidden></span>' : ''}
              </span>
            </button>`,
          ).join('')}
        </nav>

        <div class="top-nav-right">
          <span id="rail-version"></span>
          <div class="win-controls" aria-label="Window controls">
            <button type="button" class="win-btn" data-action="win-min" title="Minimize" aria-label="Minimize window">${icons.winMin}</button>
            <button type="button" class="win-btn" id="win-max-btn" data-action="win-max" title="Maximize" aria-label="Maximize window">${icons.winMax}</button>
            <button type="button" class="win-btn close" data-action="win-close" title="Close" aria-label="Close window">${icons.winClose}</button>
          </div>
        </div>
      </header>

      <div class="workspace">
        <div class="teq-cinema-stage" style="background-image:url('${cinemaStageUrl}')" aria-hidden="true"></div>
        <main class="canvas" id="canvas">
          <div class="canvas-inner">
            <section class="teq-hero" id="teq-hero" aria-label="vikings-larp Command Center">
              <div class="teq-hero-bg" style="background-image:url('${cinemaStageUrl}')" aria-hidden="true"></div>
              <div class="teq-hero-scrim" aria-hidden="true"></div>
              <div class="teq-hero-content">
                <div class="teq-hero-left">
                  <div class="teq-hero-brand">
                    <span class="teq-hero-wordmark">vikings-larp</span>
                  </div>
                  <div class="teq-hero-copy">
                    <h1 class="page-title" id="topbar-title">Play</h1>
                    <p class="page-meta" id="topbar-meta"></p>
                  </div>
                  <button type="button" class="hero-status-pill" data-action="rail-status" title="Open Console / Show details">
                    <span class="dot" id="rail-status-dot"></span>
                    <span class="rail-status-text" id="rail-status-text" aria-live="polite">Initializing…</span>
                    <span class="live-chip" id="topbar-live-chip" hidden>
                      <span class="dot live"></span>
                      <span class="live-chip-label" id="topbar-live-label"></span>
                    </span>
                  </button>
                </div>
                <div class="teq-hero-actions">
                  <button type="button" class="btn primary btn-launch teq-play-cta" id="topbar-launch" data-action="topbar-launch">
                    ${icons.play}<span>Play</span>
                  </button>
                  <button type="button" class="btn teq-shaders-btn" data-process="shaders" title="Translate and cache the game's shaders ahead of play">
                    ${icons.shaders}<span>Prepare Shaders</span>
                  </button>
                </div>
              </div>
            </section>

            <div class="update-banner" id="update-banner" role="region" aria-label="vikings-larp update" hidden></div>
            <div class="notice" id="notice" role="status" hidden></div>
            <div id="pane" role="tabpanel"></div>
          </div>
        </main>
      </div>
    </div>

    <div class="drawer-backdrop" id="drawer-backdrop"></div>
    <aside class="palette-drawer" id="palette-drawer" role="dialog" aria-label="Palette Studio" aria-hidden="true">
      <div class="drawer-head">
        <span class="drawer-head-title">${icons.palette}<span>Palette Studio</span></span>
        <button type="button" class="btn sm icon-only ghost" data-action="close-palette" aria-label="Close Palette Studio">${icons.close}</button>
      </div>
      <div class="drawer-body" id="palette-drawer-body"></div>
      <div class="drawer-foot">
        <button type="button" class="btn sm" id="palette-reset-btn" data-action="palette-reset">Reset</button>
        <button type="button" class="btn sm primary" data-action="palette-copy">${icons.copy}<span>Copy CSS Tokens</span></button>
      </div>
    </aside>`
}
