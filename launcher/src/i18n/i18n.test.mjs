import assert from 'node:assert/strict'
import { readdirSync } from 'node:fs'
import test from 'node:test'
import { renamed } from './i18n.ts'

test('texts shipped under the name VODKA are found under this one', () => {
  const table = renamed({
    'VODKA v{0} is up to date.': 'O VODKA v{0} está atualizado.',
    'GPU used by vodka.exe': 'GPU usada pelo vodka.exe',
    'Version': 'Versão do VODKA',
    'Import from VODKA': 'Importar do VODKA',
  })
  assert.equal(table['vikings-larp v{0} is up to date.'], 'O vikings-larp v{0} está atualizado.')
  assert.equal(table['GPU used by vikings-larp.exe'], 'GPU usada pelo vikings-larp.exe')
  assert.equal(table['Version'], 'Versão do vikings-larp')
  // The import page still names the other program.
  assert.equal(table['Import from VODKA'], 'Importar do VODKA')
})

test('every language has the update message', async () => {
  const files = readdirSync(new URL('./locales/', import.meta.url)).filter(name => name.endsWith('.ts'))
  assert.equal(files.length, 14)
  for (const file of files) {
    const { default: table } = await import(`./locales/${file}`)
    assert.ok(renamed(table)['vikings-larp v{0} is up to date.'], file)
  }
})
