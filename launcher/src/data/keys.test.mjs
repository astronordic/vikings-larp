import assert from 'node:assert/strict'
import test from 'node:test'
import { keyToken, placeKey } from './keys.ts'

test('a key an action already has takes the place of the one that is changed', () => {
  assert.deepEqual(placeKey(['A', 'B', 'C'], 1, 'A'), ['A', 'C'])
  assert.deepEqual(placeKey(['A', 'B'], 1, 'A'), ['A'])
  assert.deepEqual(placeKey(['A', 'B', 'C'], 0, 'C'), ['C', 'B'])
  assert.deepEqual(placeKey(['A', 'B'], 1, 'B'), ['A', 'B'])
  assert.deepEqual(placeKey(['A', 'B'], 0, 'D'), ['D', 'B'])
  assert.deepEqual(placeKey(['A'], null, 'B'), ['A', 'B'])
  assert.deepEqual(placeKey(['A'], null, 'A'), ['A'])
})

test('the number pad has keys of its own', () => {
  assert.equal(keyToken({ keyCode: 97, code: 'Numpad1' }), 'Num1')
  assert.equal(keyToken({ keyCode: 105, code: 'Numpad9' }), 'Num9')
  // With Num Lock off Windows sends End for the same key.
  assert.equal(keyToken({ keyCode: 35, code: 'Numpad1' }), '0x23')
})

test('a key is stored by what Windows calls it, not by its place on a US keyboard', () => {
  const press = (keyCode, code, key) => keyToken({ keyCode, code, key })
  // AZERTY: the key labelled A has the code KeyQ, M is where Semicolon is. QWERTZ: Z and Y change places.
  assert.equal(press(65, 'KeyQ', 'a'), 'A')
  assert.equal(press(77, 'Semicolon', 'm'), 'M')
  assert.equal(press(90, 'KeyY', 'z'), 'Z')
  assert.equal(press(49, 'Digit1', '&'), '1')
  assert.equal(press(188, 'KeyM', ','), '0xBC')
  assert.equal(press(226, 'IntlBackslash', '<'), '0xE2')
  // An input method hides the key's own code.
  assert.equal(press(229, 'KeyW', 'Process'), 'W')
  assert.equal(press(16, 'ShiftRight', 'Shift'), 'Shift')
  assert.equal(press(13, 'NumpadEnter', 'Enter'), 'Enter')
  assert.equal(press(122, 'F11', 'F11'), 'F11')
  assert.equal(press(34, 'PageDown', 'PageDown'), '0x22')
  assert.equal(press(91, 'MetaLeft', 'Meta'), null)
})
