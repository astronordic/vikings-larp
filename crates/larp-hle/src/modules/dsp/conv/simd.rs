use super::*;
use std::arch::x86_64::*;

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn fft_stages(
    re: &mut [f32; N],
    im: &mut [f32; N],
    inverse: bool,
    plan: &FftPlan,
    tw_re: &[f32],
    tw_im: &[f32],
) {
    // Fold bit reversal into the first two radix-2 stages. In
    // bit-reversed groups of four the high bits are 00, 10, 01, 11.
    if inverse {
        let (xr, xi) = (*re, *im);
        for i in (0..N).step_by(4) {
            let a = plan.bit_rev[i] as usize;
            let b = a + BLOCK;
            let c = a + BLOCK / 2;
            let d = c + BLOCK;
            let (r0, r1) = (xr[a] + xr[b], xr[a] - xr[b]);
            let (i0, i1) = (xi[a] + xi[b], xi[a] - xi[b]);
            let (r2, r3) = (xr[c] + xr[d], xr[c] - xr[d]);
            let (i2, i3) = (xi[c] + xi[d], xi[c] - xi[d]);
            re[i..i + 4].copy_from_slice(&[r0 + r2, r1 - i3, r0 - r2, r1 + i3]);
            im[i..i + 4].copy_from_slice(&[i0 + i2, i1 + r3, i0 - i2, i1 - r3]);
        }
    } else {
        // Real, zero-padded forward input: each group is [a, 0, b, 0].
        let input: [f32; BLOCK] = re[..BLOCK].try_into().unwrap();
        for i in (0..N).step_by(4) {
            let j = plan.bit_rev[i] as usize;
            let (a, b) = (input[j], input[j + BLOCK / 2]);
            re[i..i + 4].copy_from_slice(&[a + b, a, a - b, a]);
            im[i..i + 4].copy_from_slice(&[0.0, -b, 0.0, b]);
        }
    }
    for (r, i) in re.chunks_exact_mut(8).zip(im.chunks_exact_mut(8)) {
        let (ar, br) = r.split_at_mut(4);
        let (ai, bi) = i.split_at_mut(4);
        fft_butterfly_block(ar, ai, br, bi, &tw_re[3..7], &tw_im[3..7]);
    }
    for stage in 3..FFT_LOG2 {
        let half = 1usize << stage;
        let wr = &tw_re[half - 1..2 * half - 1];
        let wi = &tw_im[half - 1..2 * half - 1];
        for start in (0..N).step_by(2 * half) {
            for k in (0..half).step_by(8) {
                let a = start + k;
                let b = a + half;
                // SAFETY: half is a multiple of eight, 2 * half divides N,
                // and both checked twiddle slices have half entries.
                unsafe {
                    let ar = _mm256_loadu_ps(re.as_ptr().add(a));
                    let ai = _mm256_loadu_ps(im.as_ptr().add(a));
                    let br = _mm256_loadu_ps(re.as_ptr().add(b));
                    let bi = _mm256_loadu_ps(im.as_ptr().add(b));
                    let cr = _mm256_loadu_ps(wr.as_ptr().add(k));
                    let ci = _mm256_loadu_ps(wi.as_ptr().add(k));
                    let tr = _mm256_fmsub_ps(br, cr, _mm256_mul_ps(bi, ci));
                    let ti = _mm256_fmadd_ps(br, ci, _mm256_mul_ps(bi, cr));
                    _mm256_storeu_ps(re.as_mut_ptr().add(a), _mm256_add_ps(ar, tr));
                    _mm256_storeu_ps(im.as_mut_ptr().add(a), _mm256_add_ps(ai, ti));
                    _mm256_storeu_ps(re.as_mut_ptr().add(b), _mm256_sub_ps(ar, tr));
                    _mm256_storeu_ps(im.as_mut_ptr().add(b), _mm256_sub_ps(ai, ti));
                }
            }
        }
    }
}

// Keep all 32 complex sums in eight YMM registers across the entire
// lag list. Preserve the two fused operations per component per lag.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn accumulate<const SPARSE: bool>(c: &mut Convolver, head: usize, active_tiles: u32) {
    let parts = c.ring_live.len();
    assert!(c.active.iter().all(|&(r, p)| r < parts && p < parts));
    for t in 0..NUM_TILES {
        if !c.prepare_tile(head, t, active_tiles) {
            continue;
        }
        let b = t * TILE_BINS;
        let range = t * parts..(t + 1) * parts;
        let ring = &c.ring[range.clone()];
        let ir = &c.ir[range];

        // SAFETY: both slabs have parts entries and the lag indices
        // were checked above. Each tile consists of two consecutive
        // 32-float planes. The four 8-float accesses per plane and
        // FFT output tile are aligned and in bounds (see layout checks).
        unsafe {
            let mut ar0 = _mm256_setzero_ps();
            let mut ai0 = _mm256_setzero_ps();
            let mut ar1 = _mm256_setzero_ps();
            let mut ai1 = _mm256_setzero_ps();
            let mut ar2 = _mm256_setzero_ps();
            let mut ai2 = _mm256_setzero_ps();
            let mut ar3 = _mm256_setzero_ps();
            let mut ai3 = _mm256_setzero_ps();

            let r_const = ring.as_ptr();
            let ir_ptr = ir.as_ptr();
            for &(r, p) in &c.active {
                if SPARSE && c.ir_tiles[p] & (1 << t) == 0 {
                    continue;
                }
                let rf = r_const.add(r).cast::<f32>();
                let hf = ir_ptr.add(p).cast::<f32>();
                macro_rules! tile_cmac {
                    ($ar:ident, $ai:ident, $o:expr) => {{
                        let xr = _mm256_load_ps(rf.add($o));
                        let xi = _mm256_load_ps(rf.add(TILE_BINS + $o));
                        let hr = _mm256_load_ps(hf.add($o));
                        let hi = _mm256_load_ps(hf.add(TILE_BINS + $o));
                        $ar = _mm256_fmadd_ps(xr, hr, $ar);
                        $ar = _mm256_fnmadd_ps(xi, hi, $ar);
                        $ai = _mm256_fmadd_ps(xr, hi, $ai);
                        $ai = _mm256_fmadd_ps(xi, hr, $ai);
                    }};
                }
                tile_cmac!(ar0, ai0, 0);
                tile_cmac!(ar1, ai1, 8);
                tile_cmac!(ar2, ai2, 16);
                tile_cmac!(ar3, ai3, 24);
            }

            let r_dst = c.fft_re.0.as_mut_ptr().add(b);
            let i_dst = c.fft_im.0.as_mut_ptr().add(b);
            _mm256_store_ps(r_dst, ar0);
            _mm256_store_ps(i_dst, ai0);
            _mm256_store_ps(r_dst.add(8), ar1);
            _mm256_store_ps(i_dst.add(8), ai1);
            _mm256_store_ps(r_dst.add(16), ar2);
            _mm256_store_ps(i_dst.add(16), ai2);
            _mm256_store_ps(r_dst.add(24), ar3);
            _mm256_store_ps(i_dst.add(24), ai3);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn ramp(re: &[f32; N], output: &mut [f32], start: f32, step: f32) {
    let lanes = _mm256_setr_ps(0., 1., 2., 3., 4., 5., 6., 7.);
    for (i, dst) in output[..BLOCK]
        .as_chunks_mut::<8>()
        .0
        .iter_mut()
        .enumerate()
    {
        let idx = _mm256_add_ps(lanes, _mm256_set1_ps((8 * i) as f32));
        let gain = _mm256_fmadd_ps(idx, _mm256_set1_ps(step), _mm256_set1_ps(start));
        // SAFETY: each eight-sample output maps into the upper half of re.
        unsafe {
            let x = _mm256_loadu_ps(re.as_ptr().add(BLOCK + 8 * i));
            let scaled = _mm256_mul_ps(x, _mm256_set1_ps(IFFT_SCALE));
            _mm256_storeu_ps(dst.as_mut_ptr(), _mm256_mul_ps(scaled, gain));
        }
    }
}
