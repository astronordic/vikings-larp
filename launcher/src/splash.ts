/**
 * Splash intro: the "vikings-larp" wordmark settles over the backdrop, then
 * dissolves into the launcher. Any click or key press skips it at once.
 */

let splashPlayed = false

export function playSignatureSplash(
  host: HTMLElement,
  backdropUrl?: string,
): void {
  if (splashPlayed || document.getElementById('teq-splash')) return
  splashPlayed = true

  const reduceMotion = window.matchMedia?.('(prefers-reduced-motion: reduce)').matches
  if (reduceMotion) return

  const splash = document.createElement('div')
  splash.id = 'teq-splash'
  splash.className = 'teq-splash'
  splash.setAttribute('role', 'presentation')
  splash.innerHTML = `
    <div class="teq-splash-backdrop" ${backdropUrl ? `style="background-image:url('${backdropUrl}')"` : ''}></div>
    <div class="teq-splash-vignette"></div>
    <div class="teq-splash-stage">
      <div class="teq-splash-glow" aria-hidden="true"></div>
      <span class="teq-splash-wordmark">vikings-larp</span>
    </div>
    <div class="teq-splash-skip">Click anywhere to skip</div>
  `

  host.appendChild(splash)

  let dismissed = false
  let autoTimer = 0

  const dismiss = (fast: boolean) => {
    if (dismissed) return
    dismissed = true
    window.clearTimeout(autoTimer)
    window.removeEventListener('keydown', onKey, true)
    splash.classList.add(fast ? 'is-skip' : 'is-leaving')
    window.setTimeout(() => {
      splash.remove()
    }, fast ? 160 : 480)
  }

  const onKey = (e: KeyboardEvent) => {
    if (e.key === 'Meta' || e.key === 'Control' || e.key === 'Alt' || e.key === 'Shift') return
    dismiss(true)
  }

  splash.addEventListener('pointerdown', () => dismiss(true), { once: true })
  window.addEventListener('keydown', onKey, true)

  // Auto-dismiss at 2.0s, right as the wordmark settles.
  autoTimer = window.setTimeout(() => dismiss(false), 2000)
}
