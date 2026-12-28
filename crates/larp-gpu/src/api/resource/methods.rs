//! The console's heap and resource methods.

use super::*;

pub(crate) extern "system" fn create_placed(
    _: This,
    heap: This,
    offset: u64,
    desc: *const ResourceDesc,
    state: u32,
    clear: *const c_void,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if heap.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: the title passes one of our heaps.
    let h = unsafe { &*heap.cast::<Heap>() };
    let fits = footprint(&desc).is_some_and(|info| {
        offset.is_multiple_of(info.alignment)
            && offset
                .checked_add(info.size)
                .is_some_and(|end| end <= h.desc.size)
    });
    if !fits {
        tracing::warn!(
            ?desc,
            offset,
            heap = h.desc.size,
            "placed resource does not fit"
        );
        return E_INVALIDARG;
    }
    object::add_ref(heap);
    let backing = Backing::Placed { heap, offset };
    let made = hand_out_resource(
        desc,
        h.desc.properties,
        h.desc.flags,
        backing,
        crate::barriers::state_layout(state),
        clear,
        &[],
        iid,
        out,
    );
    if made == S_OK {
        // SAFETY: on success the title's out pointer holds the resource.
        evented_from_creation(unsafe { out.read() }, Creation::Heap);
    }
    made
}

pub(super) extern "system" fn resource_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        RESOURCE,
        iid,
        object::is(iid, &RESOURCE_IIDS).then_some(this),
        out,
    )
}
pub(super) extern "system" fn resource_release(this: This) -> u32 {
    object::release_boxed::<Resource>(this)
}
/// Memory is always mapped (subresources are not told apart yet); a null
/// `out` only asks for residency.
pub(super) extern "system" fn map(this: This, _sub: u32, read: *const c_void, out: *mut *mut u8) -> HRESULT {
    // An object at a loaded handle has no memory: the title's use of the
    // pointer faults at the instruction that names the reader (said here
    // first, counted).
    if let Backing::Handle(handle) = resource(this).backing {
        crate::mips::object_mapped(handle);
        if !out.is_null() {
            // SAFETY: checked non-null; the title passes room for a pointer.
            unsafe { out.write(handle as *mut u8) };
        }
        return S_OK;
    }
    if !out.is_null() {
        // A buffer at a piece's address (`crate::pieces`): its system copy.
        let data = resource(this).data();
        let data = if resource(this).desc.dimension == BUFFER && crate::pieces::holds(data as u64, 1) {
            crate::pieces::readable(data as u64, resource(this).desc.width, crate::pieces::Reader::Map) as *mut u8
        } else {
            data
        };
        // SAFETY: checked non-null; the title passes room for a pointer.
        unsafe { out.write(data) };
        // A texture's map opens (its Unmap is the event, `crate::texevents`).
        if resource(this).desc.dimension != BUFFER {
            crate::texevents::object_mapped(this);
        }
        // A read lock of a texture the GPU writes: answered with its
        // readback buffer (`crate::copyback::mapped`).
        if resource(this).desc.dimension != BUFFER
            && let Some(buffer) = crate::copyback::mapped(this, read, out)
        {
            // SAFETY: as above.
            unsafe { out.write(buffer) };
        }
    }
    S_OK
}
/// A texture's Unmap after a lock that may have written it is the title's
/// statement that its memory holds new contents (`crate::texevents`); the
/// written range is not used (the title passes none for textures).
pub(super) extern "system" fn unmap(this: This, _sub: u32, _written: *const c_void) {
    if resource(this).desc.dimension != BUFFER && !matches!(resource(this).backing, Backing::Handle(_)) {
        crate::texevents::object_unmapped(this);
    }
}
pub(super) extern "system" fn resource_desc(this: This, out: *mut ResourceDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(resource(this).desc) };
    }
}
/// Device method `GetCustomHeapProperties`, returning its struct through a
/// hidden first argument: what a standard heap type is as a custom heap.
/// Memory is unified and cache-coherent (as the architecture query says),
/// so every type is in pool L0, default heaps are not CPU-visible and the
/// others are write-back.
pub(crate) extern "system" fn custom_heap_properties(
    out: *mut HeapProperties,
    _: This,
    nodes: u32,
    kind: u32,
) -> *mut HeapProperties {
    const CUSTOM: u32 = 4;
    const NOT_AVAILABLE: u32 = 1;
    const WRITE_BACK: u32 = 3;
    const L0: u32 = 1;
    let nodes = nodes.max(1);
    let cpu_pages = match kind {
        1 => NOT_AVAILABLE,
        2 | 3 => WRITE_BACK,
        _ => 0,
    };
    let properties = HeapProperties {
        kind: CUSTOM,
        cpu_pages,
        pool: if cpu_pages == 0 { 0 } else { L0 },
        creation_nodes: nodes,
        visible_nodes: nodes,
    };
    // SAFETY: the title passes room for the result (null is tolerated).
    if let Some(out) = unsafe { out.as_mut() } {
        *out = properties;
    }
    out
}

pub(super) extern "system" fn gpu_address(this: This) -> u64 {
    let r = resource(this);
    // (An object at a loaded handle answers with the handle: no title code
    // left standing asks a loaded texture's object for it, and one not found
    // faults on the value.)
    let at = r.data() as u64;
    // The console's GPU addresses fit in 40 bits; its ray-tracing builder
    // refuses others (diagnostics: which memory breaks that).
    #[cfg(feature = "diagnostics")]
    if at >> 40 != 0 && !matches!(r.backing, Backing::Handle(_)) {
        static ONCE: [std::sync::Once; 2] = [std::sync::Once::new(), std::sync::Once::new()];
        ONCE[usize::from(r.desc.dimension == BUFFER)].call_once(|| {
            let backing = match r.backing {
                Backing::Committed(ref m) => format!("committed, attributes {:?}", m.attributes),
                Backing::Placed { offset, .. } => format!("placed in a heap at {offset:#x}"),
                Backing::Address(_) => "at a title address".into(),
                Backing::Handle(_) => "at a loaded handle".into(),
            };
            tracing::warn!(address = format_args!("{at:#x}"), backing, desc = ?r.desc, "a GPU address above 40 bits")
        });
    }
    at
}
pub(super) extern "system" fn heap_properties(
    this: This,
    properties: *mut HeapProperties,
    flags: *mut u32,
) -> HRESULT {
    let r = resource(this);
    // SAFETY: either pointer may be null; otherwise the title passes room.
    unsafe {
        if let Some(p) = properties.as_mut() {
            *p = r.heap;
        }
        if let Some(f) = flags.as_mut() {
            *f = r.heap_flags;
        }
    }
    S_OK
}

/// IUnknown 3, object 4, device child 1, heap 1.
pub(super) static HEAP_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<HEAP, 24>());
    f[0] = heap_query as *const ();
    f[2] = heap_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = heap_desc as *const (); // 0x40
    Table(f)
};

/// IUnknown 3, object 4, device child 1, resource 10 (7 as on PC, then 3
/// console ones).
pub(super) static RESOURCE_FUNCTIONS: Table<32> = {
    let mut f = object::d3d12_object(object::missing_table::<RESOURCE, 32>());
    f[0] = resource_query as *const ();
    f[2] = resource_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = map as *const (); // 0x40
    f[9] = unmap as *const (); // 0x48
    f[10] = resource_desc as *const (); // 0x50
    f[11] = gpu_address as *const (); // 0x58
    f[14] = heap_properties as *const (); // 0x70
    Table(f)
};

#[cfg(test)]
pub(super) mod lookup_tests {
    use super::*;

    fn addressed_resource(dimension: u32, flags: u32, data: &mut [u8]) -> Box<Resource> {
        let desc = ResourceDesc {
            dimension,
            alignment: 0,
            width: data.len() as u64,
            height: 1,
            depth_or_array_size: 1,
            mip_levels: 1,
            format: 0,
            sample_count: 1,
            sample_quality: 0,
            layout: 0,
            flags,
        };
        let heap = HeapProperties { kind: 1, cpu_pages: 0, pool: 0, creation_nodes: 1, visible_nodes: 1 };
        new_resource(desc, heap, 0, Backing::Address(data.as_mut_ptr()), 0, std::ptr::null(), &[])
    }

    #[test]
    fn six_readers_share_buffer_metadata_without_making_a_texture() {
        let mut data = [0u8; 137];
        let buffer = addressed_resource(BUFFER, 0, &mut data);
        let address = data.as_mut_ptr() as usize;
        // Both the resource and its backing outlive every scoped reader.
        let object = std::ptr::from_ref(&*buffer) as usize;
        std::thread::scope(|scope| {
            for _ in 0..6 {
                scope.spawn(move || {
                    let this = object as This;
                    for _ in 0..1024 {
                        assert_eq!(buffer_bytes(this), Some((address as *mut u8, 137)));
                        assert!(!title_fills(this));
                        assert_eq!(view_format(this), None);
                        assert!(!stands_in(this));
                        assert!(host_side(this).is_none());
                        assert!(twin_resource(this).is_none());
                        assert!(twin_plane_resource(this).is_none());
                    }
                });
            }
        });
        assert!(buffer.host.made.get().is_none());
        assert!(!buffer.host.refused.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn refused_textures_keep_their_fill_policy_and_never_publish_a_copy() {
        let mut data = [0u8; 16];
        for flags in [0, 1, 2, 4, 6, 8] {
            let texture = addressed_resource(3, flags, &mut data);
            let this = std::ptr::from_ref(&*texture).cast();
            assert!(host_copy_made(this).is_none());
            texture.host.refused.store(true, std::sync::atomic::Ordering::Relaxed);
            assert_eq!(title_fills(this), matches!(flags, 0 | 8));
            assert!(buffer_bytes(this).is_none());
            assert!(host_resource(this).is_none());
            assert!(host_copy(this).is_none());
            assert!(host_side(this).is_none());
            assert!(twin_resource(this).is_none());
            assert!(twin_plane_resource(this).is_none());
            assert!(texture.host.made.get().is_none());
        }
    }

    #[test]
    fn a_texture_refused_for_a_moment_gets_its_host_copy() {
        if crate::host::host().is_none() {
            eprintln!("skipped: no host GPU here");
            return;
        }
        let mut data = [0u8; 16];
        // A render target: made resident at once, by one creation.
        let mut texture = addressed_resource(3, 1, &mut data);
        texture.desc.format = 28;
        REFUSE_COMMITTED.set(1);
        assert!(hosted(&texture).is_some(), "refused for good");
        assert_eq!(REFUSE_COMMITTED.take(), 0);
        assert!(!texture.host.refused.load(std::sync::atomic::Ordering::Relaxed));
    }

    #[test]
    fn a_shadow_map_nothing_used_only_notes_the_layout_it_is_taken_to() {
        use std::sync::atomic::Ordering::Relaxed;
        const UNORDERED_TO_READ: [u32; 2] = [3, 6];
        let mut data = [0u8; 16];
        let texture = addressed_resource(3, 6, &mut data);
        let this = std::ptr::from_ref(&*texture).cast();
        // Created in another layout: its barrier is recorded.
        assert!(!moved_unmade(this, UNORDERED_TO_READ));
        texture.host.layout.store(3, Relaxed);
        assert!(host_waits(this) && unordered_waits(this));
        assert!(moved_unmade(this, UNORDERED_TO_READ));
        assert_eq!(texture.host.layout.load(Relaxed), 6);
        assert!(texture.host.pair().is_none());
        // Once only: from here on the title takes it from the layout noted.
        assert!(!moved_unmade(this, UNORDERED_TO_READ));
        // Not one of an earlier frame that shaders may have written since.
        for (old, viewed) in [(true, false), (false, true), (true, true)] {
            let mut map = addressed_resource(3, 6, &mut data);
            map.host.layout.store(3, Relaxed);
            if old {
                map.host.created = u64::MAX;
            }
            let this: This = std::ptr::from_ref(&*map).cast();
            if viewed {
                crate::descriptor::unordered_view_for_test(this as usize);
            }
            assert_eq!(moved_unmade(this, UNORDERED_TO_READ), !(old && viewed), "{old} {viewed}");
            crate::descriptor::forget(this as usize);
        }
        // One the host refuses has no copy to make later.
        texture.host.layout.store(3, Relaxed);
        texture.host.refused.store(true, Relaxed);
        assert!(!moved_unmade(this, UNORDERED_TO_READ) && !unordered_waits(this));
        assert!(twinned(this).is_none());
    }

    #[test]
    fn element_preserves_block_sizes_and_console_formats() {
        assert_eq!(element(69), Some((2, 1)));
        assert_eq!(element(70), Some((8, 4)));
        assert_eq!(element(73), Some((16, 4)));
        assert_eq!(element(118), Some((3, 1)));
        assert_eq!(element(190), Some((1, 1)));
        assert_eq!(element(191), Some((4, 1)));
        assert_eq!(element(192), None);
        assert_eq!(element(u32::MAX), None);
    }
}
