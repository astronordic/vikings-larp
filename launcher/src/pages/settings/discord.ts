/** The Discord Rich Presence section. */

import { getDiscordConfig } from '../../app/selectors'
import { state } from '../../app/state'
import type { DiscordRpcStatus } from '../../data/types'
import { translateString } from '../../i18n/i18n'
import { el, esc } from '../../ui/dom'

function renderDiscordRpcStatusText(status?: DiscordRpcStatus): string {
  if (!status) return 'Starting…'
  const parts: string[] = [status.message]
  if (status.details) {
    parts.push(status.activityState ? `${status.details} — ${status.activityState}` : status.details)
  }
  if (status.gameRunning && status.telemetryAvailable) {
    const bits: string[] = []
    if (status.onMission) bits.push('Mission active')
    if (status.region) bits.push(status.region)
    if (status.coords) bits.push(`(${status.coords[0]}, ${status.coords[1]}, ${status.coords[2]})`)
    if (bits.length) parts.push(`Live: ${bits.join(' · ')}`)
  }
  return parts.map(translateString).join(' • ')
}

export function renderDiscordRpcSection(): string {
  const dc = getDiscordConfig()
  const st = state.discordStatus
  return `
      <div class="adv-section" id="discord-rpc-section">
        <h3 class="adv-section-title">Discord Rich Presence</h3>
        <div class="flat-rows">
          <div class="setting-row">
            <div class="setting-info">
              <div class="setting-label-row">
                <span class="setting-label">Enable Discord Rich Presence</span>
              </div>
              <p class="setting-desc" id="discord-rpc-status-line">${esc(renderDiscordRpcStatusText(st))}</p>
            </div>
            <div class="setting-control-cell">
              <label class="switch">
                <input id="dc-enabled" type="checkbox" data-discord="enabled"${dc.enabled ? ' checked' : ''}>
                <span class="switch-track"></span>
              </label>
            </div>
          </div>
          <div class="setting-row">
            <div class="setting-info">
              <div class="setting-label-row">
                <span class="setting-label">Show Activity &amp; Map Area</span>
              </div>
              <p class="setting-desc">Reads live game state (read-only) to show mission status, driving/flying/boating, and sub-areas from <code>discord-regions.json</code>.</p>
            </div>
            <div class="setting-control-cell">
              <label class="switch">
                <input id="dc-show-activity" type="checkbox" data-discord="showActivity"${dc.showActivity ? ' checked' : ''}>
                <span class="switch-track"></span>
              </label>
            </div>
          </div>
          <div class="setting-row">
            <div class="setting-info">
              <div class="setting-label-row">
                <span class="setting-label">Discord Application ID (optional override)</span>
              </div>
              <p class="setting-desc">Leave blank to use the built-in ID. Fill it in only to use your own Discord Developer app.</p>
            </div>
            <div class="setting-control-cell" style="display:flex;gap:8px;align-items:center;">
              <input id="dc-client-id" class="input" type="text" data-discord="clientId" value="${esc(dc.clientId)}" placeholder="Default" spellcheck="false" style="width:200px;">
              <button type="button" class="btn sm" data-action="open-link" data-link="discord-dev">Portal</button>
            </div>
          </div>
          <div class="setting-row">
            <div class="setting-info">
              <div class="setting-label-row">
                <span class="setting-label">Map Sub-Areas File</span>
              </div>
              <p class="setting-desc">Customize <code>rect</code> or <code>polygon</code> zones for neighborhoods and districts in <code>discord-regions.json</code> (auto-reloads live).</p>
            </div>
            <div class="setting-control-cell">
              <button type="button" class="btn sm" data-action="open-discord-regions">Edit Zones</button>
            </div>
          </div>
        </div>
      </div>`
}

export function updateDiscordStatusLine(): void {
  const line = el('discord-rpc-status-line')
  if (line) {
    line.textContent = renderDiscordRpcStatusText(state.discordStatus)
  }
}
