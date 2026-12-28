use std::sync::OnceLock;

/// Frames in one block.
pub const BLOCK: usize = 1024;
/// The transform's size, and the floats in one impulse response
/// partition (bins 0..1024, interleaved re/im).
const N: usize = 2 * BLOCK;
/// The first word of a trailing partition that is not response.
const MARKER: u32 = 0xFFFF_ACE1;

const FFT_LOG2: u32 = N.trailing_zeros();
const IFFT_SCALE: f32 = 2.0 / N as f32;

struct FftPlan {
    bit_rev: [u16; N],
    fwd_re: Vec<f32>,
    fwd_im: Vec<f32>,
    inv_re: Vec<f32>,
    inv_im: Vec<f32>,
}

static FFT_PLAN: OnceLock<FftPlan> = OnceLock::new();

fn fft_plan() -> &'static FftPlan {
    FFT_PLAN.get_or_init(|| {
        let mut bit_rev = [0; N];
        let shift = u16::BITS - FFT_LOG2;
        for i in 0..N {
            bit_rev[i] = (i as u16).reverse_bits() >> shift;
        }
        let mut fwd_re = Vec::with_capacity(N - 1);
        let mut fwd_im = Vec::with_capacity(N - 1);
        let mut inv_re = Vec::with_capacity(N - 1);
        let mut inv_im = Vec::with_capacity(N - 1);
        for stage in 0..FFT_LOG2 {
            let half = 1usize << stage;
            let len = (half << 1) as f64;
            for k in 0..half {
                let angle = 2.0 * std::f64::consts::PI * (k as f64) / len;
                let (sin, cos) = angle.sin_cos();
                let (c, s) = (cos as f32, sin as f32);
                fwd_re.push(c);
                fwd_im.push(-s);
                inv_re.push(c);
                inv_im.push(s);
            }
        }
        FftPlan {
            bit_rev,
            fwd_re,
            fwd_im,
            inv_re,
            inv_im,
        }
    })
}

#[inline(always)]
fn fft_butterfly_block(
    are: &mut [f32],
    aim: &mut [f32],
    bre: &mut [f32],
    bim: &mut [f32],
    wr: &[f32],
    wi: &[f32],
) {
    let len = are
        .len()
        .min(aim.len())
        .min(bre.len())
        .min(bim.len())
        .min(wr.len())
        .min(wi.len());
    let are = &mut are[..len];
    let aim = &mut aim[..len];
    let bre = &mut bre[..len];
    let bim = &mut bim[..len];
    let wr = &wr[..len];
    let wi = &wi[..len];
    for k in 0..len {
        let (ar, ai) = (are[k], aim[k]);
        let (br, bi) = (bre[k], bim[k]);
        let (cr, ci) = (wr[k], wi[k]);
        let tr = br * cr - bi * ci;
        let ti = br * ci + bi * cr;
        are[k] = ar + tr;
        aim[k] = ai + ti;
        bre[k] = ar - tr;
        bim[k] = ai - ti;
    }
}

/// In-place radix-2 DIT FFT over split real/imaginary arrays (unnormalized for
/// both forward and inverse) so butterfly stages auto-vectorize cleanly.
fn fft(re: &mut [f32; N], im: &mut [f32; N], inverse: bool, _kernels: DspKernels) {
    let plan = fft_plan();
    let (tw_re, tw_im) = if inverse {
        (plan.inv_re.as_slice(), plan.inv_im.as_slice())
    } else {
        (plan.fwd_re.as_slice(), plan.fwd_im.as_slice())
    };
    if _kernels.avx2_fma {
        // SAFETY: DspKernels::select checked both CPU features.
        return unsafe { simd::fft_stages(re, im, inverse, plan, tw_re, tw_im) };
    }
    for i in 0..N {
        let j = plan.bit_rev[i] as usize;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    // Stage 0 (half = 1): twiddle is (1.0, 0.0).
    for (rc, ic) in re.chunks_exact_mut(2).zip(im.chunks_exact_mut(2)) {
        let (ar, br) = (rc[0], rc[1]);
        let (ai, bi) = (ic[0], ic[1]);
        rc[0] = ar + br;
        rc[1] = ar - br;
        ic[0] = ai + bi;
        ic[1] = ai - bi;
    }
    // Stage 1 (half = 2): two butterflies per 4-element block.
    let (c0r, c0i, c1r, c1i) = (tw_re[1], tw_im[1], tw_re[2], tw_im[2]);
    for (rc, ic) in re.chunks_exact_mut(4).zip(im.chunks_exact_mut(4)) {
        let (t0r, t0i) = (rc[2] * c0r - ic[2] * c0i, rc[2] * c0i + ic[2] * c0r);
        let (t1r, t1i) = (rc[3] * c1r - ic[3] * c1i, rc[3] * c1i + ic[3] * c1r);
        let (a0r, a0i, a1r, a1i) = (rc[0], ic[0], rc[1], ic[1]);
        rc[0] = a0r + t0r;
        ic[0] = a0i + t0i;
        rc[2] = a0r - t0r;
        ic[2] = a0i - t0i;
        rc[1] = a1r + t1r;
        ic[1] = a1i + t1i;
        rc[3] = a1r - t1r;
        ic[3] = a1i - t1i;
    }
    for stage in 2..FFT_LOG2 {
        let half = 1usize << stage;
        let step = half << 1;
        let wr = &tw_re[(half - 1)..(half - 1 + half)];
        let wi = &tw_im[(half - 1)..(half - 1 + half)];
        for (rc, ic) in re.chunks_exact_mut(step).zip(im.chunks_exact_mut(step)) {
            let (are, bre) = rc.split_at_mut(half);
            let (aim, bim) = ic.split_at_mut(half);
            fft_butterfly_block(are, aim, bre, bim, wr, wi);
        }
    }
}

#[derive(Clone, Copy)]
struct DspKernels {
    avx2_fma: bool,
}

impl DspKernels {
    fn configured() -> Self {
        static KERNELS: OnceLock<DspKernels> = OnceLock::new();
        *KERNELS.get_or_init(|| Self::select(std::env::var("LARP_DSP_SIMD").ok().as_deref()))
    }

    fn select(_setting: Option<&str>) -> Self {
        Self {
            avx2_fma: _setting.map(str::trim) != Some("0")
                && is_x86_feature_detected!("avx2")
                && is_x86_feature_detected!("fma"),
        }
    }
}

mod simd;

const TILE_BINS: usize = 32;
const NUM_TILES: usize = BLOCK / TILE_BINS;

// Adapted from larp-more-better v0.7.0, GPL-3.0-or-later (862f596).
// Both slabs are [frequency tile][partition]. The ring head moves
// backwards so increasing lags stream forward in two runs, avoiding
// the 4 KiB stride between spectrum planes. Keep liveness out of the
// four-cacheline tile so consecutive partitions stay contiguous.
#[repr(C, align(256))]
#[derive(Clone, Copy)]
struct FreqTile {
    re: [f32; TILE_BINS],
    im: [f32; TILE_BINS],
}

impl FreqTile {
    const ZERO: Self = Self {
        re: [0.0; TILE_BINS],
        im: [0.0; TILE_BINS],
    };

    #[inline(always)]
    fn capture(&mut self, re: &AlignedFftBuf, im: &AlignedFftBuf, b: usize) {
        self.re.copy_from_slice(&re.0[b..b + TILE_BINS]);
        self.im.copy_from_slice(&im.0[b..b + TILE_BINS]);
    }
}

#[repr(C, align(64))]
struct AlignedFftBuf([f32; N]);

const _: () = {
    assert!(BLOCK.is_multiple_of(TILE_BINS));
    assert!(NUM_TILES == u32::BITS as usize);
    assert!(TILE_BINS == 32);
    assert!(std::mem::offset_of!(FreqTile, re) == 0);
    assert!(std::mem::offset_of!(FreqTile, im) == TILE_BINS * std::mem::size_of::<f32>());
    assert!(std::mem::size_of::<FreqTile>() == 2 * TILE_BINS * std::mem::size_of::<f32>());
    assert!(std::mem::align_of::<FreqTile>() == 256);
    assert!(std::mem::align_of::<AlignedFftBuf>() == 64);
};

pub struct Convolver {
    ir: Box<[FreqTile]>,
    ring: Box<[FreqTile]>,
    // Bit t is set only for a nonempty 32-bin tile in this lag.
    ir_tiles: Box<[u32]>,
    all_tiles: u32,
    sparse: bool,
    ring_live: Box<[bool]>,
    live_blocks: usize,
    ring_head: usize,
    active: Vec<(usize, usize)>,
    kernels: DspKernels,
    fft_re: Box<AlignedFftBuf>,
    fft_im: Box<AlignedFftBuf>,
}

impl Convolver {
    /// From the title's impulse response, excluding its trailing marker.
    pub fn new(ir_slice: &[f32]) -> Option<Self> {
        let mut num_partitions = ir_slice.len() / N;
        if num_partitions > 0 && ir_slice[(num_partitions - 1) * N].to_bits() == MARKER {
            num_partitions -= 1;
        }
        if num_partitions == 0 {
            return None;
        }
        let total = NUM_TILES.checked_mul(num_partitions)?;
        let mut ir = vec![FreqTile::ZERO; total].into_boxed_slice();
        let mut ir_tiles = vec![0u32; num_partitions].into_boxed_slice();
        for (p, src) in ir_slice.chunks_exact(N).take(num_partitions).enumerate() {
            for (t, bins) in src.chunks_exact(2 * TILE_BINS).enumerate() {
                if bins.iter().all(|&v| v == 0.0) {
                    continue;
                }
                ir_tiles[p] |= 1 << t;
                let tile = &mut ir[t * num_partitions + p];
                for (i, bin) in bins.chunks_exact(2).enumerate() {
                    tile.re[i] = bin[0];
                    tile.im[i] = bin[1];
                }
            }
        }
        Some(Self {
            ir,
            ring: vec![FreqTile::ZERO; total].into_boxed_slice(),
            all_tiles: ir_tiles.iter().fold(0, |mask, &tiles| mask | tiles),
            sparse: ir_tiles.iter().any(|&mask| mask != 0 && mask != u32::MAX),
            ir_tiles,
            ring_live: vec![false; num_partitions].into_boxed_slice(),
            live_blocks: 0,
            ring_head: 0,
            active: Vec::with_capacity(num_partitions),
            kernels: DspKernels::configured(),
            fft_re: Box::new(AlignedFftBuf([0.0; N])),
            fft_im: Box::new(AlignedFftBuf([0.0; N])),
        })
    }

    // Capture live input even if only a future lag needs this tile.
    // An inactive tile must contribute exact zeros to the inverse FFT.
    #[inline]
    fn prepare_tile(&mut self, head: usize, t: usize, active_tiles: u32) -> bool {
        let b = t * TILE_BINS;
        let bit = 1 << t;
        if self.ring_live[head] && self.all_tiles & bit != 0 {
            self.ring[t * self.ring_live.len() + head].capture(&self.fft_re, &self.fft_im, b);
        }
        if active_tiles & bit != 0 {
            return true;
        }
        if active_tiles != 0 {
            self.fft_re.0[b..b + TILE_BINS].fill(0.0);
            self.fft_im.0[b..b + TILE_BINS].fill(0.0);
        }
        false
    }

    fn accumulate<const SPARSE: bool>(&mut self, head: usize, active_tiles: u32) {
        if self.kernels.avx2_fma {
            // SAFETY: DspKernels::select checked both CPU features.
            return unsafe { simd::accumulate::<SPARSE>(self, head, active_tiles) };
        }
        let parts = self.ring_live.len();
        for t in 0..NUM_TILES {
            if !self.prepare_tile(head, t, active_tiles) {
                continue;
            }
            let b = t * TILE_BINS;
            let range = t * parts..(t + 1) * parts;
            let ring = &self.ring[range.clone()];
            let ir = &self.ir[range];
            let mut sum = FreqTile::ZERO;
            for &(r, p) in &self.active {
                if SPARSE && self.ir_tiles[p] & (1 << t) == 0 {
                    continue;
                }
                let (x, h) = (&ring[r], &ir[p]);
                for i in 0..TILE_BINS {
                    sum.re[i] += x.re[i] * h.re[i] - x.im[i] * h.im[i];
                    sum.im[i] += x.re[i] * h.im[i] + x.im[i] * h.re[i];
                }
            }
            self.fft_re.0[b..b + TILE_BINS].copy_from_slice(&sum.re);
            self.fft_im.0[b..b + TILE_BINS].copy_from_slice(&sum.im);
        }
    }

    fn advance(&mut self) -> usize {
        let parts = self.ring_live.len();
        let head = self.ring_head;
        self.ring_head = if head == 0 { parts - 1 } else { head - 1 };
        self.active.clear();
        head
    }

    // An empty active list alone is insufficient: a later lag may
    // still need an old input even after multiple silent partitions.
    pub(super) fn skip_silence(&mut self, input: &[f32]) -> bool {
        if self.all_tiles == 0 || (self.live_blocks == 0 && silent(input)) {
            self.advance();
            return true;
        }
        false
    }

    pub fn process(&mut self, input: &[f32; BLOCK], gains: [f32; 2], output: &mut [f32]) {
        if self.skip_silence(input) {
            output[..BLOCK].fill(0.0);
            return;
        }
        let parts = self.ring_live.len();
        let head = self.advance();
        // A single NaN or infinity would contaminate every bin and stay
        // in the ring for the entire response (LarpCity #5132).
        let mut nonzero = false;
        for (dst, &sample) in self.fft_re.0[..BLOCK].iter_mut().zip(input) {
            *dst = if sample.is_finite() { sample } else { 0.0 };
            nonzero |= *dst != 0.0;
        }
        let was_live = self.ring_live[head];
        self.ring_live[head] = nonzero;
        self.live_blocks = self.live_blocks - usize::from(was_live) + usize::from(nonzero);
        if nonzero {
            self.fft_re.0[BLOCK..].fill(0.0);
            self.fft_im.0.fill(0.0);
            fft(&mut self.fft_re.0, &mut self.fft_im.0, false, self.kernels);
        } else if was_live {
            for slab in self.ring.chunks_exact_mut(parts) {
                slab[head] = FreqTile::ZERO;
            }
        }

        // Even a silent block advances the ring. Older spectra may
        // still contribute a tail, including after silent IR partitions.
        let mut active_tiles = 0;
        for (p, r) in (head..parts).chain(0..head).enumerate() {
            if self.ir_tiles[p] != 0 && self.ring_live[r] {
                active_tiles |= self.ir_tiles[p];
                self.active.push((r, p));
            }
        }
        // Capture even when lag zero is dead: a later IR partition
        // may need this input after several silent blocks.
        if nonzero || active_tiles != 0 {
            // Choose once per block. Dense impulses keep the original
            // tight inner loop without a mask lookup for every lag.
            if self.sparse {
                self.accumulate::<true>(head, active_tiles);
            } else {
                self.accumulate::<false>(head, active_tiles);
            }
        }
        if active_tiles == 0 {
            output[..BLOCK].fill(0.0);
            return;
        }

        self.fft_re.0[BLOCK] = 0.0;
        self.fft_im.0[BLOCK] = 0.0;
        for b in 1..BLOCK {
            self.fft_re.0[N - b] = self.fft_re.0[b];
            self.fft_im.0[N - b] = -self.fft_im.0[b];
        }

        fft(&mut self.fft_re.0, &mut self.fft_im.0, true, self.kernels);

        let gain_start = gains[0];
        let gain_step = (gains[1] - gains[0]) / (BLOCK as f32);
        if self.kernels.avx2_fma {
            // SAFETY: DspKernels::select checked both CPU features.
            return unsafe { simd::ramp(&self.fft_re.0, output, gain_start, gain_step) };
        }
        for (i, (dst, &re)) in output[..BLOCK]
            .iter_mut()
            .zip(&self.fft_re.0[BLOCK..N])
            .enumerate()
        {
            let gain = gain_start + gain_step * (i as f32);
            *dst = re * IFFT_SCALE * gain;
        }
    }
}

fn silent(input: &[f32]) -> bool {
    input.iter().all(|&v| v == 0.0 || !v.is_finite())
}

#[cfg(test)]
fn noise(seed: &mut u32) -> f32 {
    *seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
    (*seed as i32) as f32 / 2147483648.0
}

#[test]
fn empty_response_and_idle_blocks_leave_fft_scratch_untouched() {
    let mut ir = vec![0.0; N * 3];
    for live in [false, true] {
        if live {
            ir[2 * N] = 0.25;
        }
        let mut c = Convolver::new(&ir).unwrap();
        let mut input = [if live { -0.0 } else { 1.0 }; BLOCK];
        input[7] = f32::NAN;
        let mut output = [1.0; BLOCK + 1];
        c.fft_re.0.fill(13.0);
        c.fft_im.0.fill(17.0);
        let capacity = c.active.capacity();
        for _ in 0..7 {
            c.process(&input, [1.0; 2], &mut output);
            assert!(output[..BLOCK].iter().all(|v| *v == 0.0));
            assert_eq!(output[BLOCK], 1.0);
            assert_eq!(c.active.capacity(), capacity);
        }
        assert_eq!(c.ring_head, 2);
        assert_eq!(c.live_blocks, 0);
        assert!(c.fft_re.0.iter().all(|v| *v == 13.0));
        assert!(c.fft_im.0.iter().all(|v| *v == 17.0));
    }
}

#[test]
fn silent_partitions_preserve_delayed_tail_and_clear_reused_slots() {
    let mut ir = vec![-0.0; 5 * N];
    ir[0] = 0.5;
    ir[3 * N] = -0.25;
    ir[4 * N + 3] = f32::MIN_POSITIVE;
    for setting in [Some("0"), None] {
        let mut c = Convolver::new(&ir).unwrap();
        c.kernels = DspKernels::select(setting);
        let mut output = [17.0; BLOCK + 1];
        let mut silence = [-0.0; BLOCK];
        silence[..3].copy_from_slice(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]);
        for i in 0..=5 {
            let input = if i == 0 { &[1.0; BLOCK] } else { &silence };
            c.process(input, [1.0; 2], &mut output);
            let expected = match i {
                0 => 0.5,
                3 => -0.25,
                _ => 0.0,
            };
            assert!(output[..BLOCK].iter().all(|&v| (v - expected).abs() < 1e-5));
            assert_eq!(output[BLOCK], 17.0);
            if matches!(i, 0 | 3 | 4) {
                assert_eq!(c.active, [(0, i)]);
            } else {
                assert!(c.active.is_empty());
                assert!(output[..BLOCK].iter().all(|&v| v == 0.0));
            }
        }
        for slab in c.ring.chunks_exact(c.ring_live.len()) {
            assert!(slab[0].re.iter().chain(&slab[0].im).all(|&v| v == 0.0));
        }
    }
}

#[test]
fn tiled_reverb_matches_untiled_lag_order_bit_exact() {
    // Independent partition-major history, newest first. In particular,
    // do not derive the expected lags or tile offsets from the convolver.
    let mut seed = 23;
    for setting in [Some("0"), None] {
        let kernels = DspKernels::select(setting);
        let fused = kernels.avx2_fma;
        for (parts, sparse) in [(1, false), (7, false), (33, false), (7, true), (33, true)] {
            let mut ir: Vec<_> = (0..parts * N).map(|_| noise(&mut seed) * 0.25).collect();
            if parts > 1 {
                // The first block must be captured even with no live lag.
                for part in ir.chunks_exact_mut(N).step_by(4) {
                    part.fill(-0.0);
                }
            }
            if sparse {
                // Vary empty tiles per lag. Include the top mask bit
                // and frequency bands needed only by delayed lags.
                for (p, part) in ir.chunks_exact_mut(N).enumerate() {
                    for (t, tile) in part.chunks_exact_mut(2 * TILE_BINS).enumerate() {
                        if (p + t) % 3 == 0 || t == 6 {
                            tile.fill(0.0);
                        }
                    }
                }
            }
            ir.push(f32::from_bits(MARKER));
            ir.resize((parts + 1) * N + 3, 1.0);
            let mut c = Convolver::new(&ir).unwrap();
            assert_eq!(c.sparse, sparse);
            c.kernels = kernels;
            let mut history = std::collections::VecDeque::with_capacity(parts);
            for block in 0..2 * parts + 3 {
                let mut input = [0.0; BLOCK];
                let mut xr = [0.0; N];
                let mut xi = [0.0; N];
                let live = block % 5 != 3;
                if live {
                    input.fill_with(|| noise(&mut seed));
                    xr[..BLOCK].copy_from_slice(&input);
                    fft(&mut xr, &mut xi, false, kernels);
                }
                if history.len() == parts {
                    history.pop_back();
                }
                history.push_front((xr, xi, live));
                let mut re = [0.0; N];
                let mut im = [0.0; N];
                let mut any = false;
                for ((xr, xi, live), h) in history.iter().zip(ir.chunks_exact(N)) {
                    if !live || h.iter().all(|&v| v == 0.0) {
                        continue;
                    }
                    any = true;
                    for b in 0..BLOCK {
                        let (hr, hi) = (h[2 * b], h[2 * b + 1]);
                        if fused {
                            re[b] = (-xi[b]).mul_add(hi, xr[b].mul_add(hr, re[b]));
                            im[b] = xi[b].mul_add(hr, xr[b].mul_add(hi, im[b]));
                        } else {
                            re[b] += xr[b] * hr - xi[b] * hi;
                            im[b] += xr[b] * hi + xi[b] * hr;
                        }
                    }
                }
                if any {
                    for b in 1..BLOCK {
                        re[N - b] = re[b];
                        im[N - b] = -im[b];
                    }
                    fft(&mut re, &mut im, true, kernels);
                }
                let mut output = [0.0; BLOCK];
                c.process(&input, [1.0; 2], &mut output);
                for (i, &sample) in output.iter().enumerate() {
                    let expected = re[BLOCK + i] * IFFT_SCALE;
                    assert_eq!(
                        sample.to_bits(),
                        expected.to_bits(),
                        "fma={fused}, parts={parts}, block={block}, sample={i}"
                    );
                }
            }
        }
    }
}

#[test]
fn simd_matches_scalar_reverb() {
    let fast = DspKernels::select(None);
    if !fast.avx2_fma {
        return;
    }
    let mut seed = 17;
    let mut max_error = 0.0f32;
    for count in [1, 2, 3, 4, 5, 7, 16, 64] {
        let mut ir: Vec<_> = (0..N * count).map(|_| noise(&mut seed) * 0.25).collect();
        for sparse in [false, true] {
            if sparse {
                for part in ir.chunks_exact_mut(N).skip(1).step_by(3) {
                    part.fill(0.0);
                }
                ir[(count - 1) * N..].fill(0.0);
            }
            let mut reference = Convolver::new(&ir).unwrap();
            reference.kernels = DspKernels::select(Some("0"));
            assert!(!reference.kernels.avx2_fma);
            let mut candidate = Convolver::new(&ir).unwrap();
            candidate.kernels = fast;
            for i in 0..(3 * count + 5) {
                let mut input = [0.0; BLOCK];
                if i == 0 {
                    input[BLOCK - 1] = 1.0;
                } else if i <= 2 * count && i % 7 != 0 {
                    input.fill_with(|| noise(&mut seed));
                }
                if i % 5 == 2 {
                    input[..3].copy_from_slice(&[f32::NAN, f32::NEG_INFINITY, f32::INFINITY]);
                }
                let gains = [noise(&mut seed), noise(&mut seed)];
                let mut a = [0.0; BLOCK];
                let mut b = [0.0; BLOCK];
                reference.process(&input, gains, &mut a);
                candidate.process(&input, gains, &mut b);
                for (j, (x, y)) in a.into_iter().zip(b).enumerate() {
                    let err = (x - y).abs();
                    assert!(
                        err < 1e-5,
                        "{count} partitions, block {i}, sample {j}: {x} vs {y}"
                    );
                    max_error = max_error.max(err);
                }
            }
        }
    }
    eprintln!("max absolute PCM error {max_error:e}");
}

#[test]
fn convolution_keeps_partition_order_as_ring_wraps() {
    let weights = [0.5, 0.25, -0.125];
    let mut ir = vec![0.0; N * (weights.len() + 1)];
    for (i, &weight) in weights.iter().enumerate() {
        ir[i * N] = weight;
    }
    ir[weights.len() * N] = f32::from_bits(MARKER);
    for setting in [Some("0"), None] {
        let mut convolver = Convolver::new(&ir).unwrap();
        convolver.kernels = DspKernels::select(setting);
        let inputs = [1.0, 3.0, -2.0, 0.0, 5.0, -4.0, 0.5, 1.0];
        let mut output = [0.0; BLOCK];
        for (i, &value) in inputs.iter().enumerate() {
            convolver.process(&[value; BLOCK], [0.5, 1.0], &mut output);
            let expected: f32 = weights
                .iter()
                .zip(inputs[..=i].iter().rev())
                .map(|(w, x)| w * x)
                .sum();
            for (j, &sample) in output.iter().enumerate() {
                let gain = 0.5 + 0.5 * j as f32 / BLOCK as f32;
                assert!(
                    (sample - expected * gain).abs() < 1e-5,
                    "block {i}, sample {j}"
                );
            }
        }
    }
}
