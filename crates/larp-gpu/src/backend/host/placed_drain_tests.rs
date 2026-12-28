//! A placed texture on the card, through the drains of submissions with and
//! without upload memory ([`Host::texture_drain`]).
//!
//! Adapted from LarpCity 98b6dca0a (gamingwithhomie and vanya890),
//! GPL-3.0-or-later.

use super::*;
use crate::texevents::unfilled_tests::{BYTES, ROW, entry, no_memory_left, refuse_uploads, view, waiting};

/// Sends the drain of submission `number` and waits for what it recorded.
fn drain(h: &Host, number: u64) {
    h.texture_send(number, None);
    run(h, None);
}

fn run(h: &Host, list: Option<ID3D12CommandList>) {
    // SAFETY: a closed list whose resources the caller holds until the fence
    // says it has run.
    unsafe {
        let done: ID3D12Fence = h.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let queue = &h.queues[crate::queues::GRAPHICS];
        if list.is_some() {
            queue.ExecuteCommandLists(&[list]);
        }
        queue.Signal(&done, 1).unwrap();
        let start = std::time::Instant::now();
        while done.GetCompletedValue() == 0 {
            assert!(start.elapsed().as_secs() < 30, "the list did not run");
            std::thread::yield_now();
        }
        assert_eq!(done.GetCompletedValue(), 1, "the device was removed");
    }
}

/// The bytes of the one level of `texture`, which is in `state` and stays so.
fn read_back(h: &Host, texture: &ID3D12Resource, state: D3D12_RESOURCE_STATES) -> Vec<u8> {
    let (buffer, data) = h.shared_buffer(Pool::Bind, BYTES as u64).expect("a read-back buffer");
    // SAFETY: live objects; the footprint is the texture's one level, inside
    // the buffer, which is read after the list has run.
    unsafe {
        let allocator: ID3D12CommandAllocator = h.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList =
            h.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        list.ResourceBarrier(&[transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        let to = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(&buffer),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 0,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: texture.GetDesc().Format,
                        Width: 256,
                        Height: 256,
                        Depth: 1,
                        RowPitch: ROW as u32,
                    },
                },
            },
        };
        let from = D3D12_TEXTURE_COPY_LOCATION {
            pResource: std::mem::transmute_copy(texture),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
        };
        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
        list.ResourceBarrier(&[transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state)]);
        list.Close().unwrap();
        run(h, Some(list.cast().unwrap()));
        std::slice::from_raw_parts(data, BYTES).to_vec()
    }
}

/// A first copy with no upload memory is not counted as sent and comes with a
/// later drain, which asks for memory again only after a time; an update with
/// none leaves the contents, and comes too; a release ends the wait.
#[test]
fn a_placed_texture_gets_its_bytes_once_there_is_upload_memory() {
    if crate::texevents::registry_tests::run_isolated(
        "backend::host::placed_drain_tests::a_placed_texture_gets_its_bytes_once_there_is_upload_memory",
    ) {
        return;
    }
    let Some(h) = host() else {
        eprintln!("skipped: no host GPU here");
        return;
    };
    // Bytes that differ from row to row and along each.
    let mut title: Vec<u8> = (0..BYTES).map(|i| (i % 251) as u8 ^ (i / ROW) as u8).collect();
    let address = title.as_ptr() as u64;
    refuse_uploads(true);
    crate::texevents::placed(&view(address));
    let hosted = entry(address).expect("the event's texture");
    drain(h, 1);
    assert!(hosted.unfilled(), "no copy was made");
    assert_eq!(waiting(), 1, "the upload waits");
    // (Asked once by the drain, and by a texture thread if it came first.)
    assert!((1..=2).contains(&refuse_uploads(true)));
    drain(h, 2);
    assert_eq!(refuse_uploads(false), 1, "asked again");
    assert!(hosted.unfilled() && waiting() == 1);
    drain(h, 3);
    assert!(hosted.ready() && !hosted.unfilled());
    assert_eq!(waiting(), 0);
    let texture = hosted.made().expect("made").clone();
    assert!(read_back(h, &texture, hosted.rest()) == title, "the title's bytes");

    // An update, which would fit the memory the first copy was given.
    no_memory_left();
    let before = title.clone();
    title.iter_mut().for_each(|b| *b = !*b);
    refuse_uploads(true);
    crate::texevents::ours(address as usize, 4);
    drain(h, 4);
    assert!(hosted.ready() && !hosted.unfilled());
    assert!(read_back(h, &texture, hosted.rest()) == before, "its contents stay");
    // For a time the drains ask for no memory, and lose nothing.
    drain(h, 5);
    assert_eq!(waiting(), 1);
    assert_eq!(refuse_uploads(false), 1, "asked once in that time");
    drain(h, 6);
    assert!(read_back(h, &texture, hosted.rest()) == title, "the update is not lost");

    // One whose memory is released meanwhile is given up.
    no_memory_left();
    refuse_uploads(true);
    crate::texevents::ours(address as usize, 4);
    drain(h, 7);
    assert_eq!(waiting(), 1);
    crate::texevents::released(address as usize, BYTES);
    refuse_uploads(false);
    drain(h, 8);
    assert_eq!(waiting(), 0);
    assert!(read_back(h, &texture, hosted.rest()) == title);
    assert!(entry(address).is_none());
}
