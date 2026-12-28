import assert from 'node:assert/strict'
import { readdirSync } from 'node:fs'
import { registerHooks } from 'node:module'
import test from 'node:test'

// Run: node --test scripts/tests/launcher-texts.test.mjs (Node 22.18 or later, no packages).
// The launcher's own imports have no file extension.
registerHooks({
  resolve: (name, context, next) => next(/^\.\.?\/[^.]+$/.test(name) ? name + '.ts' : name, context),
})
const source = new URL('../../launcher/src/', import.meta.url)
const load = name => import(new URL(name, source))
const locales = readdirSync(new URL('i18n/locales/tequila/', source)).map(name => name.slice(0, -3))
const texts = async lang => ({
  ...(await load(`i18n/locales/${lang}.ts`)).default,
  ...(await load(`i18n/locales/tequila/${lang}.ts`)).default,
})
const places = text => [...text.matchAll(/\{\d+\}/g)].map(String).sort().join()

test('a translation has the places for values of its key', async () => {
  assert.equal(locales.length, 14)
  for (const lang of locales) {
    for (const [key, text] of Object.entries((await load(`i18n/locales/tequila/${lang}.ts`)).default)) {
      assert.deepEqual([...new Set(places(text).split(','))], [...new Set(places(key).split(','))], `${lang}: ${key}`)
    }
  }
})

test('the labels and descriptions of the settings pages are in Brazilian Portuguese', async () => {
  const known = await texts('pt-BR')
  const missing = new Set()
  const need = text => {
    // Names, keys and units stay as they are.
    if (/\p{L}{3}.*\s.*\p{L}{3}/u.test(text) && !Object.hasOwn(known, text)) missing.add(text)
  }
  const visit = value => {
    if (Array.isArray(value)) return value.forEach(visit)
    if (!value || typeof value !== 'object') return
    for (const [key, item] of Object.entries(value)) {
      if (['label', 'shortLabel', 'description', 'help', 'title'].includes(key) && typeof item === 'string') need(item)
      else visit(item)
    }
  }
  const controls = await load('data/controls.ts')
  visit(Object.values(controls))
  Object.values(controls.friendlyDescriptions).forEach(need)
  Object.values(controls.runtimeHighlights).forEach(need)
  controls.advancedGroups.forEach(need)
  assert.deepEqual([...missing], [])
})

test('every language has the errors of files and folders', async () => {
  for (const lang of locales) {
    const known = await texts(lang)
    for (const text of [
      'The Windows folder could not be located', 'Opening the logs folder', 'Creating the logs folder', 'Opening the mods folder',
      'Creating the mods folder', 'Opening the runtimes folder', 'Reading {0}', 'Opening {0}', 'Copying {0}',
      'ATTRIBUTION.md is missing beside the launcher. Extract the full package again.',
    ]) assert.ok(Object.hasOwn(known, text), `${lang}: ${text}`)
  }
})

Object.assign(globalThis, {
  document: { documentElement: {}, body: null },
  localStorage: { getItem: () => null, setItem: () => {} },
})

test('a text without a translation is never translated in part', async () => {
  const { setLanguage, translateString } = await load('i18n/i18n.ts')
  for (const lang of locales) {
    await setLanguage(lang)
    // "{0} / {1}", "{0} · {1}" and "Frame Gen {0}" are texts; the marks around the values are Arabic's.
    for (const text of ['Fault (0x1 in a file / Frame Gen driver): Try another one.', 'Fault: 3 story slots · 7 folders']) {
      assert.equal(translateString(text).replace(/[\u2068\u2069]/g, ''), text, lang)
    }
  }
})

test('texts made of several sentences are in Brazilian Portuguese to the end', async () => {
  const { setLanguage, translateError, translateString } = await load('i18n/i18n.ts')
  await setLanguage('pt-BR')
  const values = 'Auto uses the Intel P+E cores values: 8 Subrender Workers, Async Compute Off.'
  const hint = 'It came from DLSS / Frame Generation: turn off Built-in MFG-Unlocker or Frame Generation and update your NVIDIA driver.'
  const failed = 'Play stopped on an error the game or a graphics component did not handle (0xE06D7363)'
  for (const text of [
    `Detected Intel Core i5-14600KF (20 threads) with performance and efficiency cores. ${values}`,
    'Detected AMD Ryzen 7 5700X 8-Core Processor (16 threads), no efficiency cores and no 3D V-Cache. Auto keeps the standard values: 5 Subrender Workers, Async Compute On.',
    'Applies 8 workers, async compute off.',
    `${failed}. ${hint}`,
    `${failed} (std::bad_function_call). ${hint}`,
    `${failed}: the game said "Assertion 5. Value 3 / 4". ${hint}`,
    'Play stopped on an internal vikings-larp error (0xc0000409): panicked at a.rs:1:2. See the logs (Console → Open Logs Folder).',
    'DXGI_ERROR_DEVICE_HUNG 0x887A0006 (process exit 0x887A0005). Please keep the latest log from Console → Open Logs Folder. Include the error, GPU, driver version, Frame Generation setting and scene in your report. Redact personal paths.',
  ]) {
    const shown = translateString(text)
    assert.equal(translateError(text), shown)
    assert.doesNotMatch(shown, /\b(?:the|and|with|your|from|See|Auto uses|Compute|Play|Subrender)\b/i, shown)
  }
})

test('the causes of an error do not keep it in English', async () => {
  const { setLanguage, translateError } = await load('i18n/i18n.ts')
  await setLanguage('pt-BR')
  assert.equal(translateError('Opening the mods folder: Acesso negado. (os error 5)'), 'Abrindo a pasta de mods: Acesso negado. (os error 5)')
  assert.equal(translateError('Not a text: Opening the mods folder'), 'Not a text: Opening the mods folder')
})

test('a value inside a text is translated when it is a text of its own', async () => {
  const { setLanguage, translateString } = await load('i18n/i18n.ts')
  await setLanguage('pt-BR')
  const known = await texts('pt-BR')
  assert.equal(translateString(' 6 runtimes missing '), ' 6 runtimes faltando ')
  assert.equal(translateString('Reset Subrender Workers'), known['Reset {0}'].replace('{0}', known['Subrender Workers']))
  assert.equal(translateString('Reset C:\\Games'), known['Reset {0}'].replace('{0}', 'C:\\Games'))
  assert.equal(translateString('Not a text of the launcher'), 'Not a text of the launcher')
})
