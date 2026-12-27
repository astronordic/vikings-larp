// The byte of a pixel in the local lights' ray-traced shadow atlas that the lighting reads.
//
// Ported from Vodka Continued fce3f097 (GPL-3.0-or-later), by DexterZoo for Jaxe (JaxeMaster/Jaxe#364, GPL-3.0), with
// the packed byte in this layer's layout and our choice of the bytes that keep the class.
//
// There are two atlases of 8 x 8 tiles. The one the denoisers read (table 1 +0x240 of the tracers) holds the packed
// byte, here round(63 sqrt(v)) << 2 | class (the console: class << 6 | round(63 sqrt(v))), where the class is the
// frames the value was gathered over, 0 to 3. The other (+0x260; +0x120 of the Poisson denoisers) is the frame's
// result: the lighting reads it as byte / 255 (light_shadow, tiled_lighting.hlsli), and the next frame's tracers read
// it back as their history (+0xe0).
//
// The packed byte in the second atlas is wrong for the lighting twice over: it reads sqrt(v) for v, and a pixel in
// full shadow reads its class, up to 3/255, where a tile of one value, which has no place in the atlas, reads 0. In
// the light of a near lamp that difference draws the edges of the tiles.
//
// So the second atlas holds v over 255, rounded to a byte whose low two bits are the class, as in the packed byte:
//   classes 2 and 3: 2 and 3 mod 4 (the tracers count min(3, 1 + class) next: the two are one to them);
//   class 1: 1 mod 4, from 5 on; below, the byte of class 3;
//   class 0: 0 mod 4, from 4 on.
// A black pixel is byte 0, as a tile of one value is, but keeps class 0 (byte 1). The tracers give class 0 to every
// pixel of a tile whose shadow is cast by something that moves, so that the next frame starts anew; taken for settled
// it leaves dark patches behind what moves.
//
// Every replaced writer of that atlas uses lit_byte and the tracers' history reads packed_byte: 96ccb14ef981fd85,
// 0e64f14fae060d04, 002e93a6cc2aa355, dbdbf36298727135, 07c93bfb77fecebb, b1eb5db361c10621 and c07823591d4c66c0.
// Change them together. The raw versions for Ray Reconstruction (raw/lamp_trace.hlsli) already store v over 255.
//
// Known gap: the two translated writers for lights whose shadows come from the screen alone (e6ac855a4cddb16d,
// eb9a057a81d18c42) still store the packed byte. The lighting reads sqrt(v) from it, too bright. eb9a057a81d18c42 and
// one pixel of each pair of e6ac855a4cddb16d store class 0, whose dark pixel is 0; the other pixel of a pair can carry
// its class, and then a dark one reads up to 3/255 beside a tile of one value. When a tile goes from them to a tracer,
// class 0 starts anew as it should, whatever the value; a black pixel is taken for settled, and one with a class starts
// from a history that is too bright, each for a few frames. A change of theirs is a change of the translator, which
// every player's shaders would be made again for.

// From the packed byte to the lighting's.
uint lit_byte(uint p)
{
    uint q = (p >> 2u) & 63u, k = p & 3u;
    const uint one = 3969u;
    uint n = q * q * 255u; // 255 v, times 63 * 63
    if (k == 0u)
        return max(4u * min((n + 2u * one) / (4u * one), 63u), 1u);
    if (k == 1u && n >= 3u * one)
        return 4u * min((n + one) / (4u * one), 63u) + 1u;
    uint b = (2u * n + one) / (2u * one);
    if (b < 2u)
        return 0u;
    return (b & 3u) == 0u ? b - 1u : (b & 3u) == 1u ? b + 1u : b;
}

// Back to the packed byte, for the code that decodes it.
uint packed_byte(uint b)
{
    if (b < 2u)
        return b == 0u ? 3u : 0u;
    uint q = uint(63.0f * sqrt(float(b) / 255.0f) + 0.5f);
    return (q << 2u) | ((b & 3u) == 2u ? 3u : b & 3u);
}
