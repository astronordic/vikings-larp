//! Topologies, viewports, scissors and the other fixed-function state.

use super::*;

/// A view in a few words (diagnostics builds).
#[cfg(feature = "diagnostics")]
pub(super) fn describe(view: Option<&View>) -> String {
    let texture = |r: This| {
        crate::resource::host_made(r).map(|t| {
            // SAFETY: a live resource.
            let d = unsafe { t.GetDesc() };
            format!("{}x{} f{} flags {:#x} of {r:?}", d.Width, d.Height, d.Format.0, d.Flags.0)
        })
    };
    match view {
        None => "no view".into(),
        // A ray-tracing structure (dimension 11): its location.
        Some(View::Shader(0, Some(d))) if d[1] == 11 => {
            format!("structure at {:#x}", u64::from(d[4]) | u64::from(d[5]) << 32)
        }
        Some(v @ View::Shader(r, _)) => texture(*r as This)
            .unwrap_or_else(|| format!("buffer {:?}", crate::descriptor::host::buffer_range(v))),
        Some(v @ View::Unordered(r, ..)) => match texture(*r as This) {
            Some(t) => format!("uav texture {t}"),
            None => format!(
                "uav resource {r:#x} buffer {:?}",
                crate::descriptor::host::buffer_range(v)
            ),
        },
        Some(View::Placed(u, r, d)) => format!(
            "placed uav={u} dim {} {}x{} f{} layout {:#x} at {:#x}",
            r[0],
            u64::from(r[4]) | u64::from(r[5]) << 32,
            r[6],
            r[8],
            r[11],
            u64::from(d[10]) | u64::from(d[11]) << 32
        ),
        // The first four values, as a colour rectangle's constants are.
        Some(View::Constant(address, size))
            if *size >= 16 && crate::texture::committed(*address as *const u8, 16) =>
        {
            // Read through the kernel, not in place.
            let mut bytes = [0u8; 16];
            crate::host::read_into(*address as *const u8, &mut bytes);
            let v: [f32; 4] = std::array::from_fn(|i| f32::from_le_bytes(bytes[4 * i..4 * i + 4].try_into().unwrap_or_default()));
            format!("Constant({address:#x}, {size}) {v:?}")
        }
        Some(v) => format!("{v:?}").chars().take(60).collect(),
    }
}

/// The console's own primitive topologies.
pub(super) const TRIANGLE_FAN: u32 = 6;
pub(super) const RECTANGLES: u32 = 17;
pub(super) const LINE_LOOP: u32 = 18;
pub(super) const QUADS: u32 = 19;
pub(super) const QUAD_STRIP: u32 = 20;

#[derive(Debug, PartialEq, Eq)]
pub(super) enum IndexedDraw<P> {
    Unavailable,
    Unsupported,
    Ready { pipeline: P, expand_rects: bool },
}

pub(super) fn skip_masked_draw(class: Quad, first_stage_stores: impl FnOnce() -> bool) -> bool {
    matches!(class, Quad::Pixels(0, _)) && !first_stage_stores()
}

/// Peeking alone never queues a lazy pipeline. Request it before checking
/// rectangle support and keep that same pipeline for binding.
pub(super) fn resolve_indexed<P>(
    topology: u32,
    request: impl FnOnce() -> Option<(P, RectMode)>,
) -> IndexedDraw<P> {
    let Some((pipeline, mode)) = request() else {
        return IndexedDraw::Unavailable;
    };
    let expand_rects = match (topology, mode) {
        (RECTANGLES, RectMode::None) => return IndexedDraw::Unsupported,
        // Only zero-GS replacements discard the index buffer. Geometry
        // shaders consume the title's original indexed triangles.
        (RECTANGLES, RectMode::ExpandTriangles) => true,
        _ => false,
    };
    IndexedDraw::Ready { pipeline, expand_rects }
}

/// What one draw or dispatch does with textures it may also read through
/// a view in another format ([`CAST_USE`]).
pub(super) struct CastUse {
    pub(super) written: Vec<usize>,
    /// Diagnostics: those read through such a view, and whether one is
    /// both (counted, `crate::formatviews::both_ways`).
    #[cfg(feature = "diagnostics")]
    pub(super) read: Vec<usize>,
    #[cfg(feature = "diagnostics")]
    pub(super) both: bool,
}

impl CastUse {
    pub(super) fn clear(&mut self) {
        self.written.clear();
        #[cfg(feature = "diagnostics")]
        {
            self.read.clear();
            self.both = false;
        }
    }

    /// The command reads `texture` through a view in another format:
    /// whether it moved it to unordered access already.
    pub(super) fn read(&mut self, texture: usize) -> bool {
        let written = self.written.contains(&texture);
        #[cfg(feature = "diagnostics")]
        {
            self.read.push(texture);
            self.both |= written;
        }
        written
    }

    /// The command moves `texture` to unordered access.
    pub(super) fn wrote(&mut self, texture: usize) {
        self.written.push(texture);
        #[cfg(feature = "diagnostics")]
        if !self.read.is_empty() && self.read.contains(&texture) {
            self.both = true;
        }
    }
}

/// Visit occupied slots in ascending D3D input order.
#[inline]
pub(super) fn vertex_slots(slots: u32, sparse: bool) -> impl Iterator<Item = usize> {
    let mut remaining = if sparse { slots } else { u32::MAX };
    std::iter::from_fn(move || {
        while remaining != 0 {
            let slot = remaining.trailing_zeros();
            remaining &= remaining - 1;
            if sparse || slots & (1 << slot) != 0 {
                return Some(slot as usize);
            }
        }
        None
    })
}

/// Fixed-function state, straight onto the host list.
pub(super) fn viewports_eq(a: &[D3D12_VIEWPORT], b: &[D3D12_VIEWPORT]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| {
            x.TopLeftX.to_bits() == y.TopLeftX.to_bits()
                && x.TopLeftY.to_bits() == y.TopLeftY.to_bits()
                && x.Width.to_bits() == y.Width.to_bits()
                && x.Height.to_bits() == y.Height.to_bits()
                && x.MinDepth.to_bits() == y.MinDepth.to_bits()
                && x.MaxDepth.to_bits() == y.MaxDepth.to_bits()
        })
}

pub(super) fn rects_eq(a: &[RECT], b: &[RECT]) -> bool {
    a.len() == b.len()
        && a.iter()
            .zip(b)
            .all(|(x, y)| x.left == y.left && x.top == y.top && x.right == y.right && x.bottom == y.bottom)
}

pub(super) fn f32_array_eq<const N: usize>(a: &[f32; N], b: &[f32; N]) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

pub(crate) fn viewports(list: &HostList, viewports: &[D3D12_VIEWPORT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetViewports(viewports) };
}

pub(crate) fn scissors(list: &HostList, rects: &[RECT]) {
    // SAFETY: an open list.
    unsafe { list.list.RSSetScissorRects(rects) };
}

pub(crate) fn blend_factor(list: &HostList, factor: Option<&[f32; 4]>) {
    // SAFETY: an open list.
    unsafe { list.list.OMSetBlendFactor(factor) };
}

pub(crate) fn stencil_ref(list: &HostList, reference: u32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || format!("STENCIL REF {reference:#x}"));
    // SAFETY: an open list.
    unsafe { list.list.OMSetStencilRef(reference) };
}

pub(crate) fn depth_bounds(list: &HostList, min: f32, max: f32) {
    #[cfg(feature = "diagnostics")]
    crate::capture::op(std::ptr::from_ref(list) as usize, || {
        format!("DEPTH BOUNDS {min}..{max}")
    });
    if crate::host::host().is_some_and(|h| h.depth_bounds()) {
        // The list's `ID3D12GraphicsCommandList7`, already held, has
        // `OMSetDepthBounds` (from List1): no QueryInterface per call.
        // SAFETY: an open list on a device that supports depth bounds.
        unsafe { list.list7.OMSetDepthBounds(min, max) };
    }
}

#[cfg(test)]
pub(super) mod heap_table_and_dispatch_tests {
    use super::{CLAMP_SIGNATURES, HeapTable, clamp_direct_dispatch, first_clamp_signature, merged_dispatch};

    #[test]
    fn fast_heap_tables_answer_only_the_same_list_heaps_and_epoch() {
        let t = HeapTable { list: 7, heaps: [0x100, 0x200], gpu: 0xdead_0000, epoch: 3 };
        assert_eq!(t.fast_at(7, [0x100, 0x200], 3, true), Some(0xdead_0000));
        // Another list, other heaps, a heap gone since, or the switch off: looked up again.
        assert_eq!(t.fast_at(8, [0x100, 0x200], 3, true), None);
        assert_eq!(t.fast_at(7, [0x100, 0x300], 3, true), None);
        assert_eq!(t.fast_at(7, [0x100, 0x200], 4, true), None);
        assert_eq!(t.fast_at(7, [0x100, 0x200], 3, false), None);
        // A forgotten table (`clear`, `tables_done`, new heaps) answers nothing.
        assert_eq!(HeapTable::default().fast_at(0, [0, 0], 0, true), None);
        assert!(t.asked(7, 0xdead_0000) && !t.asked(7, 0xbeef_0000) && !t.asked(8, 0xdead_0000));
    }

    #[test]
    fn direct_dispatch_clamps_dimensions_over_65535() {
        // TrailMap's 65,536 groups, no group_base split.
        assert_eq!(clamp_direct_dispatch([65_536, 1, 1], false), ([65_535, 1, 1], true));
        assert_eq!(clamp_direct_dispatch([65_535, 65_535, 65_535], false), ([65_535, 65_535, 65_535], false));
        assert_eq!(clamp_direct_dispatch([1, 70_000, 80_000], false), ([1, 65_535, 65_535], true));
        // With group_base the caller splits x; y and z still clamp.
        assert_eq!(clamp_direct_dispatch([131_072, 1, 1], true), ([131_072, 1, 1], false));
        assert_eq!(clamp_direct_dispatch([131_072, 65_536, 2], true), ([131_072, 65_535, 2], true));
    }

    #[test]
    fn merged_dispatches_cover_the_consoles_groups_and_no_more() {
        assert_eq!(merged_dispatch([480, 540, 1], [1, 2, 1]), [480, 270, 1]);
        // An odd count keeps its last console group; nothing asked is nothing run.
        assert_eq!(merged_dispatch([320, 181, 1], [1, 2, 1]), [320, 91, 1]);
        assert_eq!(merged_dispatch([480, 0, 1], [1, 2, 1]), [480, 0, 1]);
        assert_eq!(merged_dispatch([7, 5, 3], [1; 3]), [7, 5, 3]);
    }

    #[test]
    fn clamped_dispatches_are_said_once_per_signature_and_bounded() {
        let mut said = Vec::new();
        assert!(first_clamp_signature(&mut said, (1, [65_536, 1, 1])));
        assert!(!first_clamp_signature(&mut said, (1, [65_536, 1, 1])));
        assert!(first_clamp_signature(&mut said, (2, [65_536, 1, 1])));
        assert!(first_clamp_signature(&mut said, (1, [70_000, 1, 1])));
        for i in 0..CLAMP_SIGNATURES * 2 {
            first_clamp_signature(&mut said, (100 + i, [65_536, 1, 1]));
        }
        assert_eq!(said.len(), CLAMP_SIGNATURES);
    }
}
