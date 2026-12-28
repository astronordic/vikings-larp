use super::{OnceLock, Rotations};
use std::arch::x86_64::*;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Kernels {
    avx2_fma: bool,
    pcm: Pcm,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Pcm {
    Scalar,
    Sse2,
    Avx2,
}

impl Kernels {
    pub(super) fn configured() -> Self {
        static KERNELS: OnceLock<Kernels> = OnceLock::new();
        *KERNELS.get_or_init(|| Self::select(std::env::var("LARP_XMA_SIMD").ok().as_deref()))
    }

    pub(super) fn select(_setting: Option<&str>) -> Self {
        let pcm = if _setting.map(str::trim) == Some("0") {
            Pcm::Scalar
        } else if is_x86_feature_detected!("avx2") {
            Pcm::Avx2
        } else {
            Pcm::Sse2 // Baseline on x86-64.
        };
        Self {
            avx2_fma: pcm == Pcm::Avx2 && is_x86_feature_detected!("fma"),
            pcm,
        }
    }

    pub(super) fn uses_avx2_fma(self) -> bool {
        self.avx2_fma
    }

    #[cfg(test)]
    pub(super) fn sse2() -> Self {
        Self {
            avx2_fma: false,
            pcm: Pcm::Sse2,
        }
    }

    pub(super) fn pcm(self, left: &[f32], right: Option<&[f32]>, out: &mut [i16]) {
        let channels = if right.is_some() { 2 } else { 1 };
        assert_eq!(out.len(), left.len() * channels);
        assert!(right.is_none_or(|r| r.len() == left.len()));
        let done = match self.pcm {
            Pcm::Scalar => 0,
            Pcm::Sse2 => pcm_blocks(left, right, out, pack_sse2),
            // SAFETY: select checked AVX2, which needs no FMA here.
            Pcm::Avx2 => unsafe { pcm_avx2(left, right, out) },
        };
        for (i, dst) in out.chunks_exact_mut(channels).enumerate().skip(done) {
            dst[0] = super::to_i16(left[i]);
            if let Some(r) = right {
                dst[1] = super::to_i16(r[i]);
            }
        }
    }

    pub(super) fn window_overlap(self, block: &mut [f32], window: &[f32]) {
        if self.avx2_fma {
            // SAFETY: same feature check as for the FFT.
            return unsafe { window_avx2(block, window) };
        }
        super::window_overlap(block, window);
    }
}

// Pack eight samples at a time. Interleave only after packing so stereo
// lanes stay in frame order even across AVX2's 128-bit lane boundary.
#[inline(always)]
fn pcm_blocks(
    left: &[f32],
    right: Option<&[f32]>,
    out: &mut [i16],
    pack: impl Fn(&[f32; 8]) -> __m128i,
) -> usize {
    let (left, _) = left.as_chunks::<8>();
    if let Some(right) = right {
        for ((l, r), dst) in left
            .iter()
            .zip(right.as_chunks::<8>().0)
            .zip(out.as_chunks_mut::<16>().0)
        {
            let (l, r) = (pack(l), pack(r));
            // SAFETY: the two unaligned stores cover exactly 16 samples.
            unsafe {
                _mm_storeu_si128(dst.as_mut_ptr().cast(), _mm_unpacklo_epi16(l, r));
                _mm_storeu_si128(dst.as_mut_ptr().add(8).cast(), _mm_unpackhi_epi16(l, r));
            }
        }
    } else {
        for (src, dst) in left.iter().zip(out.as_chunks_mut::<8>().0) {
            // SAFETY: dst contains eight samples, no alignment required.
            unsafe { _mm_storeu_si128(dst.as_mut_ptr().cast(), pack(src)) };
        }
    }
    left.len() * 8
}

// Work in magnitudes. MAX with zero as the second operand maps NaN to
// zero. Clamp at 32768, then let signed packing saturate positive 32768.
// Compare the exact remainder instead of adding 0.5, which would round
// the float immediately below 0.5 up to 1. Restore the sign last.
#[inline(always)]
fn pack_sse2(src: &[f32; 8]) -> __m128i {
    // SAFETY: SSE2 is baseline and both loads fit in the eight floats.
    unsafe {
        let round = |x| {
            let abs = _mm_andnot_ps(_mm_set1_ps(-0.0), x);
            let scaled = _mm_mul_ps(abs, _mm_set1_ps(32768.0));
            let v = _mm_min_ps(_mm_max_ps(scaled, _mm_setzero_ps()), _mm_set1_ps(32768.0));
            let whole = _mm_cvttps_epi32(v);
            let frac = _mm_sub_ps(v, _mm_cvtepi32_ps(whole));
            let up = _mm_castps_si128(_mm_cmpge_ps(frac, _mm_set1_ps(0.5)));
            let rounded = _mm_sub_epi32(whole, up);
            let sign = _mm_srai_epi32::<31>(_mm_castps_si128(x));
            _mm_sub_epi32(_mm_xor_si128(rounded, sign), sign)
        };
        _mm_packs_epi32(
            round(_mm_loadu_ps(src.as_ptr())),
            round(_mm_loadu_ps(src.as_ptr().add(4))),
        )
    }
}

#[target_feature(enable = "avx2")]
unsafe fn pcm_avx2(left: &[f32], right: Option<&[f32]>, out: &mut [i16]) -> usize {
    pcm_blocks(left, right, out, |src| {
        // SAFETY: src contains eight floats, no alignment required.
        let x = unsafe { _mm256_loadu_ps(src.as_ptr()) };
        let abs = _mm256_andnot_ps(_mm256_set1_ps(-0.0), x);
        let scaled = _mm256_mul_ps(abs, _mm256_set1_ps(32768.0));
        let v = _mm256_min_ps(
            _mm256_max_ps(scaled, _mm256_setzero_ps()),
            _mm256_set1_ps(32768.0),
        );
        let whole = _mm256_cvttps_epi32(v);
        let frac = _mm256_sub_ps(v, _mm256_cvtepi32_ps(whole));
        let up = _mm256_castps_si256(_mm256_cmp_ps::<_CMP_GE_OQ>(frac, _mm256_set1_ps(0.5)));
        let rounded = _mm256_sub_epi32(whole, up);
        let sign = _mm256_srai_epi32::<31>(_mm256_castps_si256(x));
        let signed = _mm256_sub_epi32(_mm256_xor_si256(rounded, sign), sign);
        _mm_packs_epi32(
            _mm256_castsi256_si128(signed),
            _mm256_extracti128_si256::<1>(signed),
        )
    })
}

// Adapted from larp-more-better v0.6.3, GPL-3.0-or-later.
// Keep the scalar f64 twiddles and separate rounding of products and
// sums. Narrow only at the original conversion to f32 before scaling.
#[target_feature(enable = "avx2,fma")]
pub(super) unsafe fn imdct_avx2(
    plan: &Rotations,
    input: &[f32],
    out: &mut [f32],
    scale: f32,
    re: &mut [f64],
    im: &mut [f64],
) {
    let n = input.len();
    let m = n / 2;
    debug_assert_eq!(plan.reversed.len(), m);
    let evens = _mm256_setr_epi32(0, 2, 4, 6, 0, 0, 0, 0);
    let odds = _mm256_setr_epi32(7, 5, 3, 1, 0, 0, 0, 0);
    for k in (0..m).step_by(4) {
        // SAFETY: each group spans eight inputs and four twiddles.
        let (a, b, c, s) = unsafe {
            let front = _mm256_loadu_ps(input.as_ptr().add(2 * k));
            let back = _mm256_loadu_ps(input.as_ptr().add(n - 2 * k - 8));
            (
                _mm256_cvtps_pd(_mm256_castps256_ps128(_mm256_permutevar8x32_ps(
                    front, evens,
                ))),
                _mm256_cvtps_pd(_mm256_castps256_ps128(_mm256_permutevar8x32_ps(back, odds))),
                _mm256_loadu_pd(plan.pre_re.as_ptr().add(k)),
                _mm256_loadu_pd(plan.pre_im.as_ptr().add(k)),
            )
        };
        let r = _mm256_sub_pd(_mm256_mul_pd(a, c), _mm256_mul_pd(b, s));
        let i = _mm256_add_pd(_mm256_mul_pd(a, s), _mm256_mul_pd(b, c));
        // SAFETY: __m256d contains four f64 lanes, in register order.
        let (r, i) = unsafe {
            (
                std::mem::transmute::<__m256d, [f64; 4]>(r),
                std::mem::transmute::<__m256d, [f64; 4]>(i),
            )
        };
        for (lane, &to) in plan.reversed[k..k + 4].iter().enumerate() {
            re[to] = r[lane];
            im[to] = i[lane];
        }
    }
    // Fuse the first two FFT stages. Use the cached twiddles even
    // for the quarter turn, preserving the scalar result near zero.
    let (cr0, ci0) = (plan.twiddle_re[1], plan.twiddle_im[1]);
    let (cr1, ci1) = (plan.twiddle_re[2], plan.twiddle_im[2]);
    for (r, i) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
        let (r0, r1, r2, r3) = (r[0] + r[1], r[0] - r[1], r[2] + r[3], r[2] - r[3]);
        let (i0, i1, i2, i3) = (i[0] + i[1], i[0] - i[1], i[2] + i[3], i[2] - i[3]);
        let (tr0, ti0) = (r2 * cr0 - i2 * ci0, r2 * ci0 + i2 * cr0);
        let (tr1, ti1) = (r3 * cr1 - i3 * ci1, r3 * ci1 + i3 * cr1);
        r.copy_from_slice(&[r0 + tr0, r1 + tr1, r0 - tr0, r1 - tr1]);
        i.copy_from_slice(&[i0 + ti0, i1 + ti1, i0 - ti0, i1 - ti1]);
    }
    plan.late_stages(re, im, |ar, ai, br, bi, wr, wi| {
        for (((((ar, ai), br), bi), wr), wi) in ar
            .chunks_exact_mut(4)
            .zip(ai.chunks_exact_mut(4))
            .zip(br.chunks_exact_mut(4))
            .zip(bi.chunks_exact_mut(4))
            .zip(wr.chunks_exact(4))
            .zip(wi.chunks_exact(4))
        {
            // SAFETY: each chunk contains exactly four doubles, and
            // the mutable halves are disjoint. No alignment required.
            unsafe {
                let a = _mm256_loadu_pd(ar.as_ptr());
                let b = _mm256_loadu_pd(ai.as_ptr());
                let c = _mm256_loadu_pd(br.as_ptr());
                let d = _mm256_loadu_pd(bi.as_ptr());
                let r = _mm256_loadu_pd(wr.as_ptr());
                let i = _mm256_loadu_pd(wi.as_ptr());
                // Preserve exact scalar f64 rounding across multiply and add/sub.
                let tr = _mm256_sub_pd(_mm256_mul_pd(c, r), _mm256_mul_pd(d, i));
                let ti = _mm256_add_pd(_mm256_mul_pd(c, i), _mm256_mul_pd(d, r));
                _mm256_storeu_pd(br.as_mut_ptr(), _mm256_sub_pd(a, tr));
                _mm256_storeu_pd(bi.as_mut_ptr(), _mm256_sub_pd(b, ti));
                _mm256_storeu_pd(ar.as_mut_ptr(), _mm256_add_pd(a, tr));
                _mm256_storeu_pd(ai.as_mut_ptr(), _mm256_add_pd(b, ti));
            }
        }
    });

    let gain = _mm_set1_ps(scale);
    let negate = _mm_set1_ps(-0.0);
    let even = _mm256_setr_epi32(-1, 0, -1, 0, -1, 0, -1, 0);
    let odd = _mm256_setr_epi32(0, -1, 0, -1, 0, -1, 0, -1);
    let order = _mm256_setr_epi32(0, 3, 1, 2, 2, 1, 3, 0);
    for k in (0..m).step_by(4) {
        // SAFETY: four complex points give eight output positions.
        // Even and reversed odd stores write disjoint samples.
        unsafe {
            let r = _mm256_loadu_pd(re.as_ptr().add(k));
            let i = _mm256_loadu_pd(im.as_ptr().add(k));
            let c = _mm256_loadu_pd(plan.post_re.as_ptr().add(k));
            let s = _mm256_loadu_pd(plan.post_im.as_ptr().add(k));
            let wr = _mm256_sub_pd(_mm256_mul_pd(r, c), _mm256_mul_pd(i, s));
            let wi = _mm256_add_pd(_mm256_mul_pd(r, s), _mm256_mul_pd(i, c));
            let lo = _mm_mul_ps(_mm_xor_ps(negate, _mm256_cvtpd_ps(wi)), gain);
            let hi = _mm_mul_ps(_mm256_cvtpd_ps(wr), gain);
            let asc = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(lo), order);
            let desc = _mm256_permutevar8x32_ps(_mm256_castps128_ps256(hi), order);
            _mm256_maskstore_ps(out.as_mut_ptr().add(2 * k), even, asc);
            _mm256_maskstore_ps(out.as_mut_ptr().add(n - 2 * k - 8), odd, desc);
        }
    }
}

#[target_feature(enable = "avx2,fma")]
unsafe fn window_avx2(block: &mut [f32], window: &[f32]) {
    let half = block.len() / 2;
    let (left, right) = block[..2 * half].split_at_mut(half);
    let (wl, wr) = window[..2 * half].split_at(half);
    let reverse = _mm256_setr_epi32(7, 6, 5, 4, 3, 2, 1, 0);
    for (((l, r), wi), wj) in left
        .chunks_exact_mut(8)
        .zip(right.rchunks_exact_mut(8))
        .zip(wl.chunks_exact(8))
        .zip(wr.rchunks_exact(8))
    {
        // SAFETY: four full eight-float chunks, disjoint outputs,
        // unaligned loads and stores. Read both sides before writing.
        unsafe {
            let a = _mm256_loadu_ps(l.as_ptr());
            let b = _mm256_permutevar8x32_ps(_mm256_loadu_ps(r.as_ptr()), reverse);
            let i = _mm256_loadu_ps(wi.as_ptr());
            let j = _mm256_permutevar8x32_ps(_mm256_loadu_ps(wj.as_ptr()), reverse);
            // Preserve scalar f32 rounding immediately before PCM conversion.
            let lo = _mm256_sub_ps(_mm256_mul_ps(a, j), _mm256_mul_ps(b, i));
            let hi = _mm256_add_ps(_mm256_mul_ps(a, i), _mm256_mul_ps(b, j));
            _mm256_storeu_ps(l.as_mut_ptr(), lo);
            _mm256_storeu_ps(r.as_mut_ptr(), _mm256_permutevar8x32_ps(hi, reverse));
        }
    }
    // Unpaired last samples stay untouched, just as in the scalar path.
    if !half.is_multiple_of(8) {
        let done = half / 8 * 8;
        let middle = done..2 * half - done;
        super::window_overlap(&mut block[middle.clone()], &window[middle]);
    }
}
