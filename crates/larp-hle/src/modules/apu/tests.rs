use super::*;
use opus_pure::{Application, OpusEncoder};

fn id(kind: u32, stream: u32) -> CommandId {
    CommandId {
        kind,
        stream,
        sequence: 7,
        options: 0,
        context: 0x1234,
    }
}

#[test]
fn parallel_workers_decode_identical_packets_in_submission_order() {
    let (handle, base) = connect(DECODE_OPUS, 0, RESULT_EVENT);
    // SAFETY: this test exclusively owns the connection before dispatch.
    unsafe { (*handle).asynchronous = true };
    let tone: Vec<_> = (0..960).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
    let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
    let mut packet = [0; 1500];
    let n = encoder.encode(&tone, 960, &mut packet).unwrap();
    // SAFETY: the packet is read-only for the lifetime of these jobs.
    unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
    let enqueue_cmd = |cmd: *const CommandId| {
        assert_eq!(XApuEnqueueCommand(handle, cmd, std::ptr::null_mut()), S_OK)
    };
    for stream in 0..2 {
        let start = activate(stream, 1, 1.0);
        enqueue_cmd((&raw const start).cast());
    }
    let outputs = [base.wrapping_add(4096), base.wrapping_add(8193)];
    for stream in 0..2 {
        let process = Process {
            id: CommandId {
                options: SIGNAL,
                ..id(PROCESS, stream)
            },
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 960 * 4,
            output: outputs[stream as usize],
        };
        enqueue_cmd((&raw const process).cast());
    }
    for kind in [RESET, DEACTIVATE] {
        for stream in 0..2 {
            enqueue_cmd(&id(kind, stream));
        }
    }
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    for kind in [ACTIVATE, PROCESS, RESET, DEACTIVATE] {
        for stream in 0..2 {
            let mut result = std::mem::MaybeUninit::uninit();
            loop {
                let status = XApuDequeueResult(handle, result.as_mut_ptr());
                if status == S_OK {
                    break;
                }
                assert_eq!(status, PENDING_RESULTS);
                assert!(std::time::Instant::now() < deadline);
                std::thread::yield_now();
            }
            // SAFETY: the successful dequeue published the result.
            let r = unsafe { result.assume_init() };
            assert_eq!((r.id.kind, r.id.stream, r.error), (kind, stream, S_OK));
            if kind == PROCESS {
                assert_eq!((r.frames, r.output_length), (960, 3840));
            }
        }
    }
    // SAFETY: both PROCESS results were dequeued, buffers are still live.
    let [a, b] = outputs.map(|p| unsafe { std::slice::from_raw_parts(p, 3840) });
    assert_eq!(a, b);
    assert!(a.iter().any(|&byte| byte != 0));
    assert_eq!(XApuDisconnect(handle), S_OK);
}

#[test]
fn disconnect_drains_outstanding_commands_before_freeing_memory() {
    let (handle, _) = connect(DECODE_OPUS, 0, 0);
    // SAFETY: the connection is exclusively owned until disconnect.
    let connection = unsafe { &*handle };
    let mut pending = None;
    assert_eq!(
        enqueue(connection, id(NOTIFY, 0), Command::Notify, |_, job| {
            pending = Some(job)
        }),
        S_OK
    );
    let job = pending.unwrap();
    let worker = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while !job.shared.disconnecting.load(Ordering::SeqCst) {
            if std::time::Instant::now() >= deadline {
                super::run(job);
                panic!("disconnect did not start");
            }
            std::thread::yield_now();
        }
        super::run(job);
    });
    assert_eq!(XApuDisconnect(handle), S_OK);
    worker.join().unwrap();
}

#[test]
fn unity_conversion_keeps_interpolation_and_lookahead_across_packets() {
    let samples = [
        -0.0, -0.0, 0.0, 0.5, -0.75, f32::MAX, f32::MAX, -f32::MAX,
        f32::INFINITY, f32::NAN, 0.25, -0.25,
    ];
    for channels in [1, 2] {
        let mut c = Converter::new(channels, 1.0);
        for packet in samples.chunks_exact(6) {
            let frames = c.input_frames() + packet.len() / channels;
            c.input.extend_from_slice(packet);
            assert_eq!(c.run(1.0, 0.25), frames - 1);
            assert_eq!(c.input_frames(), 1);
            assert_eq!((c.pitch, c.pos), (1.0, 0.0));
        }
        assert_eq!(c.output.len(), samples.len() - channels);
        for (i, &actual) in c.output.iter().enumerate() {
            let a = samples[i];
            let expected = a + (samples[i + channels] - a) * 0.0;
            assert!(actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()));
        }
        assert_eq!(&c.input[c.input_head..], &samples[samples.len() - channels..]);
    }
}

#[test]
fn the_converter_follows_its_pitch() {
    // Pitch 1: the input as it is (behind by the one frame it needs).
    let mut c = Converter::new(1, 1.0);
    c.input.extend((0..100).map(|i| i as f32));
    assert_eq!(c.run(1.0, 0.0), 99);
    assert_eq!(
        c.output.iter().copied().collect::<Vec<_>>(),
        (0..99).map(|i| i as f32).collect::<Vec<_>>()
    );
    // Pitch 2: every other frame; half as many.
    let mut c = Converter::new(2, 2.0);
    c.input
        .extend((0..200).flat_map(|i| [i as f32, -(i as f32)]));
    c.run(2.0, 0.0);
    assert_eq!(c.output.len() / 2, 100);
    assert_eq!((c.output[2], c.output[3]), (2.0, -2.0));
    // Pitch 0.5: between frames, twice as many.
    let mut c = Converter::new(1, 0.5);
    c.input.extend([0.0, 1.0, 2.0]);
    c.run(0.5, 0.0);
    assert_eq!(
        c.output.iter().copied().collect::<Vec<_>>(),
        [0.0, 0.5, 1.0, 1.5]
    );
    // A ramp moves the pitch by its rate per output frame, up to the target.
    let mut c = Converter::new(1, 1.0);
    c.input.extend(std::iter::repeat_n(0.0, 50));
    c.run(1.5, 0.01);
    assert!(
        (c.pitch - 1.4).abs() < 0.02 || c.pitch == 1.5,
        "{}",
        c.pitch
    );
    c.input.extend(std::iter::repeat_n(0.0, 500));
    c.run(1.5, 0.01);
    assert_eq!(c.pitch, 1.5);
    // Pitches outside 1/8 to 8 are taken to the nearest.
    assert_eq!(Converter::new(1, 20.0).pitch, 8.0);
}

fn connect(process: u32, chunk: u32, options: u32) -> (*mut Connection, *mut u8) {
    let input = ConnectInput {
        process,
        streams: 2,
        commands_per_stream: 4,
        memory: 0x4_0000,
        frames_per_output: chunk,
        options,
    };
    let mut output = ConnectOutput {
        memory: std::ptr::null_mut(),
        result_event: std::ptr::null_mut(),
    };
    let mut handle = std::ptr::null_mut();
    assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
    (handle, output.memory.cast())
}

fn run(handle: *mut Connection, command: *const CommandId) -> ApuResult {
    assert_eq!(
        XApuEnqueueCommand(handle, command, std::ptr::null_mut()),
        S_OK
    );
    let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        let hr = XApuDequeueResult(handle, result.as_mut_ptr());
        if hr == S_OK {
            break;
        }
        assert_eq!(hr, PENDING_RESULTS);
        assert!(
            std::time::Instant::now() < deadline,
            "async Opus result timed out"
        );
        std::thread::yield_now();
    }
    // SAFETY: written above.
    unsafe { result.assume_init() }
}

fn activate(stream: u32, channels: u32, pitch: f32) -> Activate {
    Activate {
        id: id(ACTIVATE, stream),
        channels,
        init_length: 0,
        init: std::ptr::null(),
        start_pitch: pitch,
        processing_length: 0,
        processing: std::ptr::null_mut(),
    }
}

#[test]
fn notifications_skip_the_worker_only_after_the_stream_tail_completes() {
    let (handle, _) = connect(DECODE_OPUS, 0, RESULT_EVENT);
    // SAFETY: test owns the connection until disconnect below.
    let connection = unsafe { &*handle };
    // Keep a live tail across the public command counter's wrap.
    {
        let mut state = lock(connection);
        state.commands = u32::MAX;
        state.dequeued = state.commands;
    }
    let mut pending = Vec::new();
    for sequence in 0..3 {
        let cmd = CommandId { sequence, ..id(NOTIFY, 0) };
        assert_eq!(enqueue(connection, cmd, Command::Notify, |_, job| {
            assert_eq!(job.inline_notify, sequence != 1);
            pending.push(job);
        }), S_OK);
        if sequence != 0 {
            for job in pending.drain(..) {
                super::run(job);
            }
        }
    }
    for sequence in 0..3 {
        let mut out = std::mem::MaybeUninit::uninit();
        assert_eq!(XApuDequeueResult(handle, out.as_mut_ptr()), S_OK);
        // SAFETY: successful dequeue initialized the result.
        let actual = unsafe { out.assume_init() }.id.sequence;
        assert_eq!(actual, sequence);
    }
    assert_eq!(XApuDisconnect(handle), S_OK);
}

#[test]
fn idle_notifications_reuse_only_unshared_results() {
    let (handle, _) = connect(DECODE_OPUS, 0, RESULT_EVENT);
    // SAFETY: test owns the connection through the final dequeue.
    let connection = unsafe { &*handle };
    let mut previous = None;
    let mut held = None;
    for sequence in 0..4 {
        let cmd = CommandId { sequence, options: sequence & SIGNAL, ..id(NOTIFY, 0) };
        assert_eq!(enqueue(connection, cmd, Command::Notify, |_, job| {
            assert!(job.inline_notify);
            let at = Arc::as_ptr(&job.slot);
            if let Some(prev) = previous {
                assert_eq!(at == prev, sequence != 2);
            }
            previous = Some(at);
            if sequence == 1 {
                // Stand in for a dispatcher still publishing its marker.
                held = Some(Arc::clone(&job.slot));
            }
            super::run(job);
        }), S_OK);
        let mut out = std::mem::MaybeUninit::uninit();
        assert_eq!(XApuDequeueResult(handle, out.as_mut_ptr()), S_OK);
        // SAFETY: successful dequeue filled the complete result.
        let actual = unsafe { out.assume_init() }.id.sequence;
        assert_eq!(actual, sequence);
        assert_eq!(connection.shared.owed.load(Ordering::Acquire), 0);
    }
    assert!(held.unwrap().dispatched.get().is_some());
    assert_eq!(XApuDisconnect(handle), S_OK);
}

#[test]
fn wrapped_output_copies_only_the_requested_unaligned_prefix() {
    let (handle, base) = connect(CONVERT_PCM, 256, 0);
    let start = activate(0, 1, 1.0);
    let error = run(handle, (&raw const start).cast()).error;
    assert_eq!(error, S_OK);
    {
        // SAFETY: the connection remains live and activation completed.
        let mut slot = unsafe { &*handle }.shared.streams[0].lock().unwrap();
        let c = slot.as_mut().unwrap().converter.as_mut().unwrap();
        c.output.reserve(8);
        c.output.resize(c.output.capacity(), 1.0);
        c.output.drain(..c.output.len() - 1);
        c.output.extend([2.0, 3.0, 4.0]);
        assert!(!c.output.as_slices().1.is_empty());
        c.silent_frames = 1;
    }
    let mut cmd = Process {
        id: id(PROCESS, 0),
        pitch_ramp: 0.0,
        target_pitch: 1.0,
        first_frame: 0,
        frame_count: 0,
        input_length: 0,
        input: std::ptr::null(),
        output_length: 16,
        output: base.wrapping_add(1),
    };
    cmd.id.options = FLUSH;
    let result = run(handle, (&raw const cmd).cast());
    assert_eq!((result.frames, result.state_data & 0xffff), (4, 1));
    // SAFETY: the connection has room for these four unaligned samples.
    let samples = unsafe { base.add(1).cast::<[f32; 4]>().read_unaligned() };
    assert_eq!(samples, [0.0, 1.0, 2.0, 3.0]);
    assert_eq!(XApuDisconnect(handle), S_OK);
}

#[test]
fn silent_pcm_keeps_lookahead_and_drains_before_audible_input_without_growing_buffers() {
    for options in [0, DEINTERLEAVED_OUTPUT] {
        let (handle, base) = connect(CONVERT_PCM, 256, options);
        let start = activate(0, 2, 1.0);
        let error = run(handle, (&raw const start).cast()).error;
        assert_eq!(error, S_OK);
        let mut cmd = Process {
            id: id(PROCESS, 0),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 256,
            input_length: 256 * 8,
            input: base,
            output_length: 256 * 8,
            output: base.wrapping_add(0x10001),
        };
        let buffers = || {
            // SAFETY: the test connection is live while commands run.
            let slot = unsafe { &*handle }.shared.streams[0].lock().unwrap();
            let c = slot.as_ref().unwrap().converter.as_ref().unwrap();
            (c.input.capacity(), c.output.capacity())
        };
        let capacity = buffers();
        for i in 0..8 {
            let r = run(handle, (&raw const cmd).cast());
            let (frames, data) = (r.frames, r.state_data);
            assert_eq!(frames, if i == 0 { 0 } else { 256 });
            assert_eq!((data & 0xffff, data >> 48), (255, 1));
            assert_eq!(buffers(), capacity);
        }
        // One zero lookahead follows the queued 255. The next flush
        // should then expose exactly the first two new stereo frames.
        let samples = [1.0_f32, -1.0, 2.0, -2.0, 3.0, -3.0];
        // SAFETY: both spans fit in the connection's memory.
        unsafe { std::ptr::copy_nonoverlapping(samples.as_ptr().cast::<u8>(), base, 24) };
        cmd.input_length = 24;
        let r = run(handle, (&raw const cmd).cast());
        let frames = r.frames;
        assert_eq!(frames, 256);
        // SAFETY: the title output is unaligned but holds 512 floats.
        let output = cmd.output;
        let sample = |i: usize| unsafe { output.add(i * 4).cast::<f32>().read_unaligned() };
        assert!((0..512).all(|i| sample(i) == 0.0));
        cmd.id.options = FLUSH;
        cmd.input_length = 0;
        let frames = run(handle, (&raw const cmd).cast()).frames;
        assert_eq!(frames, 2);
        if options == 0 {
            assert_eq!([sample(0), sample(1), sample(2), sample(3)], samples[..4]);
        } else {
            assert_eq!([sample(0), sample(1), sample(256), sample(257)], [1.0, 2.0, -1.0, -2.0]);
        }
        assert_eq!(XApuDisconnect(handle), S_OK);
    }
}

/// Float PCM converted at pitch 1 comes out in whole outputs of the
/// connection's size, the rest kept; `Flush` gives out what there is.
#[test]
fn pcm_converts_in_whole_outputs() {
    // A converting kind needs an output size; decoding alone has none.
    let bad = ConnectInput {
        process: CONVERT_PCM,
        streams: 1,
        commands_per_stream: 1,
        memory: 0x1000,
        frames_per_output: 300,
        options: 0,
    };
    let mut out = ConnectOutput {
        memory: std::ptr::null_mut(),
        result_event: std::ptr::null_mut(),
    };
    let mut h = std::ptr::null_mut();
    assert_eq!(XApuConnect(&bad, &mut out, &mut h), E_INVALIDARG);

    for deinterleaved in [false, true] {
        let options = if deinterleaved {
            DEINTERLEAVED_OUTPUT
        } else {
            0
        };
        let (handle, base) = connect(CONVERT_PCM, 256, options);
        let start = activate(0, 2, 1.0);
        let error = run(handle, (&raw const start).cast()).error;
        assert_eq!(error, S_OK);
        // 200 stereo frames: left counts up, right down.
        let frames = 200usize;
        let samples: Vec<f32> = (0..frames).flat_map(|i| [i as f32, -(i as f32)]).collect();
        // SAFETY: inside the connection memory.
        unsafe {
            std::ptr::copy_nonoverlapping(
                samples.as_ptr().cast::<u8>(),
                base,
                samples.len() * 4,
            )
        };
        let mut command = Process {
            id: id(PROCESS, 0),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: frames as u32,
            input_length: (samples.len() * 4) as u32,
            input: base,
            output_length: 256 * 2 * 4,
            output: base.wrapping_add(0x1_0000),
        };
        // 199 converted: less than an output, kept.
        let first = run(handle, (&raw const command).cast());
        let (error, given, state, data) =
            (first.error, first.frames, first.state, first.state_data);
        assert_eq!(
            (error, given, state & NEED_MORE_INPUT),
            (S_OK, 0, NEED_MORE_INPUT)
        );
        assert_eq!(data & 0xffff, 199, "converted and kept");
        // 399 converted: one output of 256 frames, 143 kept.
        let second = run(handle, (&raw const command).cast());
        let (given, state, data) = (second.frames, second.state, second.state_data);
        assert_eq!((given, state & OUTPUT_READY), (256, OUTPUT_READY));
        assert_eq!(data & 0xffff, 143);
        let frame = |i: usize| {
            // SAFETY: the preceding command initialized the output. Borrow
            // only between commands so the next writer owns the buffer.
            let pcm = unsafe {
                std::slice::from_raw_parts(base.wrapping_add(0x1_0000).cast::<f32>(), 512)
            };
            if deinterleaved {
                (pcm[i], pcm[256 + i])
            } else {
                (pcm[2 * i], pcm[2 * i + 1])
            }
        };
        for i in [0, 1, 199, 200, 255] {
            assert_eq!(
                frame(i),
                ((i % 200) as f32, -((i % 200) as f32)),
                "frame {i}"
            );
        }
        // Flush: the 143 kept (and what this command adds) at once.
        command.id.options = FLUSH;
        command.input_length = 0;
        let flushed = run(handle, (&raw const command).cast());
        let (given, bytes) = (flushed.frames, flushed.output_length);
        assert_eq!(
            (given, bytes),
            (143, 4 * if deinterleaved { 256 + 143 } else { 2 * 143 })
        );
        assert_eq!(frame(0), (56.0, -56.0));
        assert_eq!(frame(142), (198.0, -198.0));
        assert_eq!(XApuDisconnect(handle), S_OK);
    }
}

/// Opus decoded and converted at pitch 2: half the frames, in outputs.
#[test]
fn decoded_opus_converts_at_its_pitch() {
    let tone: Vec<f32> = (0..960)
        .map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
        .collect();
    let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
    let mut packet = [0u8; 1500];
    let n = encoder.encode(&tone, 960, &mut packet).unwrap();
    let (handle, base) = connect(DECODE_CONVERT_OPUS, 480, 0);
    let start = activate(1, 1, 2.0);
    let error = run(handle, (&raw const start).cast()).error;
    assert_eq!(error, S_OK);
    // SAFETY: inside the connection memory.
    unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
    let command = Process {
        id: id(PROCESS, 1),
        pitch_ramp: 0.0,
        target_pitch: 2.0,
        first_frame: 0,
        frame_count: u32::MAX,
        input_length: n as u32,
        input: base,
        output_length: 480 * 4,
        output: base.wrapping_add(0x1_0000),
    };
    // 960 frames at pitch 2: 480 out, one whole output.
    let result = run(handle, (&raw const command).cast());
    let (error, frames, pitch) = (result.error, result.frames, result.pitch);
    assert_eq!((error, frames, pitch), (S_OK, 480, 2.0));
    assert_eq!(XApuDisconnect(handle), S_OK);
}

#[test]
fn decodes_opus_as_the_title_drives_it() {
    assert_eq!(size_of::<ApuResult>(), 0x50);
    // 256 mono/stereo streams, two commands each, as the title connects.
    let input = ConnectInput {
        process: DECODE_OPUS,
        streams: 256,
        commands_per_stream: 2,
        memory: 0x10_4000,
        frames_per_output: 0,
        options: 1,
    };
    let mut output = ConnectOutput {
        memory: std::ptr::null_mut(),
        result_event: std::ptr::null_mut(),
    };
    let mut handle = std::ptr::null_mut();
    assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
    let base = output.memory.cast::<u8>();

    let activate = Activate {
        id: id(ACTIVATE, 3),
        channels: 2,
        init_length: 0,
        init: std::ptr::null(),
        start_pitch: 1.0,
        processing_length: 0,
        processing: std::ptr::null_mut(),
    };
    assert_eq!(
        XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
        S_OK
    );

    // A 20 ms stereo packet of a 440 Hz tone.
    let tone: Vec<f32> = (0..960 * 2)
        .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
        .collect();
    let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
    let mut packet = [0u8; 1500];
    let n = encoder.encode(&tone, 960, &mut packet).unwrap();
    // SAFETY: inside the connection memory.
    unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
    let process = Process {
        id: id(PROCESS, 3),
        pitch_ramp: 0.0,
        target_pitch: 1.0,
        first_frame: 0,
        frame_count: 960,
        input_length: n as u32,
        input: base,
        output_length: 0xf00 * 2,
        output: base.wrapping_add(0x14000),
    };
    let mut total = 0;
    assert_eq!(
        XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
        S_OK
    );
    assert_eq!(total, 2);
    // Two results queued for stream 3: its queue is full.
    assert_eq!(
        XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
        QUEUE_FULL
    );
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while XApuGetResultCount(handle, std::ptr::null_mut()) < 2 {
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for async APU results"
        );
        std::thread::yield_now();
    }
    assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

    let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
    assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
    // SAFETY: written above.
    let first = unsafe { result.assume_init() };
    let (kind, error, context) = (first.id.kind, first.error, first.id.context);
    assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
    assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
    // SAFETY: written above.
    let decoded = unsafe { result.assume_init() };
    let (kind, error, frames, length) = (
        decoded.id.kind,
        decoded.error,
        decoded.frames,
        decoded.output_length,
    );
    assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
    // SAFETY: the decoder wrote 960 stereo frames there.
    let pcm =
        unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
    let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
    assert!(energy > 0.01, "decoded a tone, energy {energy}");
    assert_eq!(
        XApuDequeueResult(handle, result.as_mut_ptr()),
        PENDING_RESULTS
    );
    let mut dequeued = 0;
    assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
    assert_eq!(dequeued, 2);

    // A process on a stream that was never activated fails in its result.
    let mut stray = process;
    stray.id.stream = 4;
    assert_eq!(
        XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
        S_OK
    );
    assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
    // SAFETY: written above.
    let error = unsafe { result.assume_init() }.error;
    assert_eq!(error, INVALID_STREAM);
    assert_eq!(XApuDisconnect(handle), S_OK);
}

#[test]
fn decodes_into_unaligned_output_interleaved_and_deinterleaved() {
    let tone: Vec<f32> = (0..960 * 2)
        .map(|i| {
            let phase = (i / 2) as f32 * std::f32::consts::TAU / 48_000.0;
            if i % 2 == 0 {
                (phase * 440.0).sin() * 0.5
            } else {
                (phase * 880.0).sin() * 0.25
            }
        })
        .collect();
    let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
    let mut packet = [0u8; 1500];
    let n = encoder.encode(&tone, 960, &mut packet).unwrap();

    for (options, deinterleaved) in [(0u32, false), (DEINTERLEAVED_OUTPUT, true)] {
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 4,
            commands_per_stream: 4,
            memory: 0x4_0000,
            frames_per_output: 0,
            options,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();

        // Invalid channel counts fail cleanly without activating the stream.
        for bad_channels in [0u32, 3, u32::MAX] {
            let bad = Activate {
                id: id(ACTIVATE, 0),
                channels: bad_channels,
                init_length: 0,
                init: std::ptr::null(),
                start_pitch: 1.0,
                processing_length: 0,
                processing: std::ptr::null_mut(),
            };
            assert_eq!(
                XApuEnqueueCommand(handle, (&raw const bad).cast(), std::ptr::null_mut()),
                S_OK
            );
            let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
            assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
            // SAFETY: written by `XApuDequeueResult`.
            let err = unsafe { res.assume_init() }.error;
            assert_eq!(err, E_INVALIDARG, "channels={bad_channels}");
        }

        // Activate two identical stereo decoders so aligned and unaligned outputs match bit-for-bit.
        for stream in [0u32, 1] {
            let activate = Activate {
                id: id(ACTIVATE, stream),
                channels: 2,
                init_length: 0,
                init: std::ptr::null(),
                start_pitch: 1.0,
                processing_length: 0,
                processing: std::ptr::null_mut(),
            };
            assert_eq!(
                XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
                S_OK
            );
            let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
            assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
            // SAFETY: written by `XApuDequeueResult`.
            let err = unsafe { res.assume_init() }.error;
            assert_eq!(err, S_OK);
        }

        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let aligned_out = base.wrapping_add(0x10000);
        let unaligned_out = base.wrapping_add(0x20001); // 1 mod 4: misaligned for f32

        for (stream, out_ptr, frame_count) in [
            (0u32, aligned_out, 960u32),
            (1u32, unaligned_out, 960u32),
            (1u32, base.wrapping_add(0x30003), 0u32), // zero frames at misaligned ptr
        ] {
            let proc_cmd = Process {
                id: id(PROCESS, stream),
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count,
                input_length: n as u32,
                input: base,
                output_length: 960 * 8,
                output: out_ptr,
            };
            let decoded = run(handle, (&raw const proc_cmd).cast());
            let (err, frames, len) = (decoded.error, decoded.frames, decoded.output_length);
            assert_eq!((err, frames, len), (S_OK, frame_count, frame_count * 8));
        }

        // SAFETY: both output regions are inside connection memory and hold 960 * 8 bytes.
        let (aligned_bytes, unaligned_bytes) = unsafe {
            (
                std::slice::from_raw_parts(aligned_out, 960 * 8),
                std::slice::from_raw_parts(unaligned_out, 960 * 8),
            )
        };
        assert_eq!(
            unaligned_bytes, aligned_bytes,
            "unaligned output must match aligned output (deinterleaved={deinterleaved})"
        );
        let samples: Vec<f32> = unaligned_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        let energy: f32 = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
        assert!(
            energy > 0.01,
            "expected decoded tone (deinterleaved={deinterleaved}), energy={energy}"
        );
        assert_eq!(XApuDisconnect(handle), S_OK);
    }
}

#[test]
fn converter_compacts_input_lazily_and_reuses_capacity() {
    let mut conv = Converter::new(2, 1.0);
    for f in 0..8 {
        conv.input.push(f as f32);
        conv.input.push(-(f as f32));
    }
    let cap_before = conv.input.capacity();
    // Advance halfway: input_head < len / 2 until consumed >= len / 2.
    let used = conv.run(1.0, 0.0);
    assert_eq!(used, 7);
    assert_eq!(
        conv.input_head, 0,
        ">= half consumed should trigger compaction"
    );
    assert_eq!(conv.input_frames(), 1);
    assert_eq!(&conv.input, &[7.0, -7.0]);
    assert_eq!(conv.input.capacity(), cap_before);

    // Append lots so remaining keeps input_head < half, then check output consistency.
    for f in 8..20 {
        conv.input.push(f as f32);
        conv.input.push(-(f as f32));
    }
    conv.input_head = 0;
    // Consume only 2 of 13 frames by temporarily checking compact_input threshold directly.
    conv.input_head = 4; // 4 < 26 / 2
    conv.compact_input();
    assert_eq!(conv.input_head, 4, "prefix under half stays unshifted");
    assert_eq!(conv.input_frames(), 11);

    conv.reset();
    assert_eq!(conv.input_head, 0);
    assert_eq!(conv.input_frames(), 0);
    assert!(conv.output.is_empty());
}

#[test]
fn decode_into_scratch_reuses_buffer_without_shrinking() {
    let tone: Vec<f32> = (0..960)
        .map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
        .collect();
    let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
    let mut packet = [0u8; 1500];
    let n = encoder.encode(&tone, 960, &mut packet).unwrap();

    let mut decoder = Decoder::new(48_000, 1).unwrap();
    let mut scratch = Vec::new();
    let first_len = decode_into_scratch(&mut decoder, &packet[..n], &mut scratch, 0, 960)
        .expect("first decode")
        .len();
    assert_eq!(first_len, 960);
    let cap = scratch.capacity();
    let ptr = scratch.as_ptr();
    assert!(cap >= MAX_FRAMES);

    let second = decode_into_scratch(&mut decoder, &packet[..n], &mut scratch, 10, 100)
        .expect("second decode");
    assert_eq!(second.len(), 100);
    assert_eq!(scratch.capacity(), cap);
    assert_eq!(
        scratch.as_ptr(),
        ptr,
        "scratch buffer should be reused in place"
    );
}
