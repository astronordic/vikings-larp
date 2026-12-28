// The keys of the Keybinds page, under the names bindings.ini has for them.

const NAMED: Record<number, string> = {
  8: 'Backspace',
  9: 'Tab',
  13: 'Enter',
  16: 'Shift',
  17: 'Ctrl',
  18: 'Alt',
  20: 'CapsLock',
  32: 'Space',
  37: 'Left',
  38: 'Up',
  39: 'Right',
  40: 'Down',
}

/** Page and edit keys, then punctuation, which every keyboard layout has in other places. */
const BY_CODE = [33, 34, 35, 36, 45, 46, 186, 187, 188, 189, 190, 191, 192, 193, 194, 219, 220, 221, 222, 223, 226]

/** `keys` with `token` in the place of the one at `index`, or added at the end; never twice. */
export function placeKey(keys: readonly string[], index: number | null, token: string): string[] {
  const has = (key: string) => key.toLowerCase() === token.toLowerCase()
  if (index === null || index >= keys.length) return keys.some(has) ? [...keys] : [...keys, token]
  return keys.map((key, i) => (i === index ? token : key)).filter((key, i) => i === index || !has(key))
}

/** The name for the key pressed; null for one the game cannot use. The game asks Windows for virtual keys, which
 *  follow the keyboard layout. `keyCode` is that number here; `code` is the key's place on a US keyboard. */
export function keyToken({ keyCode, code }: Pick<KeyboardEvent, 'keyCode' | 'code'>): string | null {
  // 229: an input method took the key and hides its number.
  if (keyCode === 229) return /^(?:Key|Digit)(.)$/.exec(code)?.[1] ?? null
  if ((keyCode >= 48 && keyCode <= 57) || (keyCode >= 65 && keyCode <= 90)) return String.fromCharCode(keyCode)
  if (keyCode >= 96 && keyCode <= 105) return `Num${keyCode - 96}`
  if (keyCode >= 112 && keyCode <= 123) return `F${keyCode - 111}`
  if (NAMED[keyCode]) return NAMED[keyCode]
  return BY_CODE.includes(keyCode) ? '0x' + keyCode.toString(16).toUpperCase() : null
}
