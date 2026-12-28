//! `Host`: putting a finished frame on the screen.

use super::*;

impl Host {
    /// Shows `shown`, a title texture's host copy, as frame `frame` (saved
    /// if captures are on), with the planes `over` laid over it in their
    /// order (`crate::planes`); the window's picture has the size of the
    /// largest of them. The title has handed them to the display, which
    /// on the host is the common layout (`crate::barriers`): the copy and
    /// the draws read them there, bracketed like any of the layer's own at
    /// a submission if they are not. `None` if nothing was shown; else, in
    /// diagnostics builds, whether the frame was black.
    pub(crate) fn present(
        &self,
        shown: &crate::resource::HostTexture,
        over: &[std::sync::Arc<crate::resource::HostTexture>],
        frame: u64,
    ) -> Option<bool> {
        let _zone = larp_tracy::zone!("present: copy and Present");
        let texture = &shown.texture;
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let Some(format) = swap_format(desc.Format) else {
            tracing::warn!(format = desc.Format.0, "present: a picture of this format cannot be presented");
            return None;
        };
        // The planes laid over the first, each with the format it is read
        // in: its own as the window has it.
        let over: Vec<(&crate::resource::HostTexture, DXGI_FORMAT, u32, u32)> = over
            .iter()
            .filter_map(|plane| {
                // SAFETY: a live resource.
                let of = unsafe { plane.texture.GetDesc() };
                let Some(viewed) = swap_format(of.Format) else {
                    static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
                    if !ONCE.swap(true, Ordering::Relaxed) {
                        tracing::warn!(format = of.Format.0, "present: a plane of this format is not shown (said once)");
                    }
                    return None;
                };
                Some((&**plane, viewed, of.Width as u32, of.Height))
            })
            .collect();
        // The scene plane sets the presentation size. Overlay planes, including
        // the Series S 4K UI, are sampled at that size when composed.
        let size @ [width, height] = [desc.Width as u32, desc.Height];
        if !over.is_empty() {
            static ONCE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            if !ONCE.swap(true, Ordering::Relaxed) {
                tracing::debug!(
                    first = ?size,
                    over = ?over.iter().map(|plane| (plane.2, plane.3)).collect::<Vec<_>>(),
                    frame,
                    "present: the title presents more than one plane; the later ones are blended over the first"
                );
            }
        }
        let mut presenter = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        if WINDOW_LOST.load(Ordering::Acquire) {
            return None;
        }
        if crate::streamline::wants_swap_chain() {
            self.let_presenter_go(&mut presenter);
        }
        if presenter.is_none() {
            *presenter = match self.presenter(width, height, format) {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, "swap chain: not made");
                    crate::streamline::swap_chain_refused();
                    return None;
                }
            };
        }
        let p = presenter.as_mut()?;
        // Issue #96: if the HWND was destroyed under the swap chain (session change, a close
        // that reached the title's own procedure), end the run instead of running on as a
        // headless zombie process; #267: through the title's ending, not `process::exit`.
        if !p.hwnd.0.is_null() {
            // SAFETY: Win32 IsWindow accepts any HWND value safely.
            let alive = unsafe { windows::Win32::UI::WindowsAndMessaging::IsWindow(Some(p.hwnd)).as_bool() };
            if !alive {
                let hwnd = p.hwnd;
                finish_window_loss(presenter, &WINDOW_LOST, || window_gone(hwnd));
                return None;
            }
        }
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            // Advance the target-view epoch strictly before `ResizeBuffers`
            // releases the old back buffers (`self.presenter` is locked).
            invalidate_target_views();
            crate::dlssfg::before_resize();
            crate::framewarp::before_resize();
            // SAFETY: no back buffer is held; every submission was waited for.
            let resized = unsafe {
                p.swap_chain
                    .ResizeBuffers(buffers(), width, height, format, swap_chain_flags())
            };
            match resized {
                Ok(()) => {
                    (p.width, p.height, p.format) = (width, height, format);
                    let was = SWAPCHAIN_SIZE.swap(
                        (u64::from(width) << 32) | u64::from(height),
                        Ordering::AcqRel,
                    );
                    let (was_w, was_h) = (was >> 32, was & 0xFFFF_FFFF);
                    let shown = SHOWN_IN.load(Ordering::Acquire);
                    // Another aspect: a borderless window fits it again on its own thread.
                    if was != 0
                        && shown != 0
                        && u64::from(width) * was_h != u64::from(height) * was_w
                    {
                        post_refit(HWND(shown as *mut std::ffi::c_void));
                    }
                    crate::hdr::apply_swap_chain(&p.swap_chain, format);
                    self.tag_back_buffers(&p.swap_chain);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "swap chain: buffers made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain: not resized");
                    return None;
                }
            }
        }
        // Select one scene for generation, both warp paths, readbacks and direct
        // presentation. The title keeps its unmodified image and temporal history.
        let enhanced = crate::dlss::nr::present(self, shown, size, format);
        let shown = enhanced.as_deref().unwrap_or(shown);
        let texture = &shown.texture;
        let shot = crate::capture::take_shot();
        let read_now = shot.is_some() || crate::capture::wanted(frame) || crate::capture::listed(frame);
        let laid: Vec<crate::dlssfg::Over> = over.iter().map(|plane| (plane.0, plane.1)).collect();
        // Synchronize FG-active barrier safety gate (zero-cost relaxed atomic on Native 4K)
        // and pre-UI hudless capture interest between frames.
        crate::perf_flags::set_fg_active(crate::dlssfg::generated_each() != 0);
        crate::hudless::update_wanted();
        let dlssfg_t0 = std::time::Instant::now();
        crate::dlssfg::present(self, &p.swap_chain, shown, &laid, size, size, format, read_now);
        note_hitch_us(HITCH_DLSSFG, dlssfg_t0.elapsed().as_micros() as u64);
        // SAFETY: our swap chain, list and a live source texture.
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            let mut air = 0;
            let slot = if late() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                air = p.ahead.iter().filter(|(_, flown)| *flown > finished).count() as u64;
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            if let Some(scene) = enhanced.as_ref() {
                copy.hold(Box::new(scene.clone()));
            }
            copy.note_gpu_work();
            let list = &copy.list;
            // Its card time under its own name; it goes with the
            // submission made of it below (`crate::cardzones::layer`).
            crate::cardzones::layer(list, false, "layer: the present's copy");
            // The picture: the first plane, then the others over it. With
            // planes drawn, a saved frame is read from the picture.
            let drawn = !over.is_empty();
            let mut state = D3D12_RESOURCE_STATE_PRESENT;
            let to = |state: &mut D3D12_RESOURCE_STATES, next: D3D12_RESOURCE_STATES| {
                list.ResourceBarrier(&[transition(&back, *state, next)]);
                *state = next;
            };
            to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
            // Experimental native Frame Warp: runs strictly on the HUDless 3D
            // scene before `planes::record` and `overlay::record` composite the
            // HUD/UI unwarped on top.
            let sl_warped = crate::dlssfg::take_streamline_warped();
            let direct_warped = if sl_warped.is_none() && crate::framewarp::active() {
                crate::dlssfg::take_for_framewarp().and_then(|fw_in| {
                    let mut work = crate::framewarp::WarpWork::default();
                    let target = crate::framewarp::record_warp(
                        self,
                        list,
                        shown,
                        size,
                        format,
                        &fw_in,
                        crate::framewarp::WarpPath::Direct,
                        &mut work,
                    );
                    let res = target.and_then(|_| work.output.clone());
                    copy.hold(Box::new((fw_in.depth, work)));
                    res
                })
            } else {
                None
            };
            let copy_src = sl_warped.as_ref().or(direct_warped.as_ref()).unwrap_or(texture);
            // A plane laid over the picture in light is computed from it.
            let scene = (over.len() == 1 && crate::planes::in_light(size)).then_some(copy_src);
            let access = if scene.is_some() { crate::barriers::ACCESS_READ } else { crate::barriers::ACCESS_COPY_SOURCE };
            let (mut read, mut unread) = crate::barriers::bracket(shown, access);
            for plane in &over {
                let (there, from) = crate::barriers::bracket(plane.0, crate::barriers::ACCESS_SHADER_RESOURCE);
                read.extend(there);
                unread.extend(from);
            }
            crate::barriers::record_textures(list, &read);
            list.CopyResource(&back, copy_src);
            if let Some(ref w) = sl_warped {
                copy.hold(Box::new(w.clone()));
            }
            if drawn {
                to(&mut state, D3D12_RESOURCE_STATE_RENDER_TARGET);
                // (A warped picture is one of ours, in its state of rest.)
                let warped = match (&sl_warped, &direct_warped) {
                    (Some(w), _) => Some((w, crate::dlssfg::HUDLESS_REST)),
                    (None, Some(w)) => Some((w, D3D12_RESOURCE_STATE_COPY_SOURCE)),
                    (None, None) => None,
                };
                let warped = warped.filter(|_| scene.is_some());
                if let Some((w, rest)) = warped {
                    list.ResourceBarrier(&[transition(w, rest, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE)]);
                }
                for plane in &over {
                    crate::planes::record(self, list, &back, size, format, &plane.0.texture, plane.1, true, scene);
                }
                if let Some((w, rest)) = warped {
                    list.ResourceBarrier(&[transition(w, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, rest)]);
                }
            }
            let capture = (shot.is_some() || crate::capture::wanted(frame))
                .then(|| {
                    if drawn && !crate::capture::scene_only() {
                        to(&mut state, D3D12_RESOURCE_STATE_COPY_SOURCE);
                        crate::capture::read_back(&self.device, list, &back)
                    } else {
                        crate::capture::read_back(&self.device, list, texture)
                    }
                })
                .flatten();
            // The layer's panel over the frame, if one shows (expects and leaves `back` in COPY_DEST).
            // When the overlay is hidden, skip the redundant `state -> COPY_DEST` barrier and
            // transition directly `state -> PRESENT` below.
            let overlay = if crate::overlay::shown() {
                if state != D3D12_RESOURCE_STATE_COPY_DEST {
                    to(&mut state, D3D12_RESOURCE_STATE_COPY_DEST);
                }
                crate::overlay::record(self, list, &back, format, width, height)
            } else {
                None
            };
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() { None } else { crate::capture::probe(&self.device, list, texture) };
            // Diagnostics: rows for the pass recorder's flash detector.
            #[cfg(feature = "diagnostics")]
            let rows = crate::passrec::rows(list, texture, frame);
            crate::barriers::record_textures(list, &unread);
            if state != D3D12_RESOURCE_STATE_PRESENT {
                list.ResourceBarrier(&[transition(&back, state, D3D12_RESOURCE_STATE_PRESENT)]);
            }
            // Beer RR: the raw chain's per-present reports (`crate::rrraw`); nothing unarmed.
            crate::rrraw::present(copy);
            crate::cardzones::layer_close(list);
            copy.close();
            let flown = match slot {
                Some(i) => {
                    let flown = self.execute_own(copy);
                    p.ahead[i].1 = flown;
                    crate::tickhold::presented(crate::reflex::presenting_frame(), flown);
                    flown
                }
                None => {
                    self.execute(&[copy]);
                    0
                }
            };
            #[cfg(feature = "diagnostics")]
            crate::passrec::rows_sent(rows, flown);
            if let Some(panel) = overlay {
                // Until the list that copies from it has run.
                retire(panel);
            }
            if let Some((buffer, footprint)) = capture {
                crate::capture::save_read_back(frame, shot, &buffer, &footprint);
            }
            {
                let _zone = larp_tracy::zone!("swap chain Present");
                let called = std::time::Instant::now();
                let streamline = crate::streamline::owns_swap_chain();
                let paced = paced_in_flight(streamline);
                match paced {
                    Some(most) => pace_presents(&mut p.paced, most),
                    None => p.paced.clear(),
                }
                leave_dxgi_fullscreen(&p.swap_chain);
                let (base_sync, flags) = present_params();
                let held = present_vblanks(
                    p.hwnd,
                    &p.swap_chain,
                    flags,
                    streamline && crate::dlssfg::dlss_wanted(),
                );
                let sync_interval = vblanks::effective_sync(base_sync, held);
                if sync_interval != 0 {
                    crate::tickhold::synced_to(monitor_refresh(p.hwnd, &p.swap_chain));
                }
                let present_t0 = std::time::Instant::now();
                presented(p.swap_chain.Present(sync_interval, flags));
                let present_us = present_t0.elapsed().as_micros() as u64;
                crate::shown::title_presented();
                note_hitch_us(HITCH_PRESENT, present_us);
                crate::tickhold::blocked(crate::reflex::presenting_frame(), present_us);
                vblanks::drain_swap_chain(&p.swap_chain, held);
                if flown != 0 {
                    present_ahead(flown, air, called.elapsed());
                    if paced.is_some() {
                        p.paced.push_back(flown);
                    }
                }
            }
            p.meter.frame(p.hwnd);
            #[cfg(feature = "diagnostics")]
            return Some(probe.is_some_and(|b| crate::capture::black(&b)));
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    /// Graphics queue timestamp frequency in Hz for GPU timing passes (`framewarp`).
    pub(crate) fn graphics_timestamp_frequency(&self) -> Option<u64> {
        // SAFETY: live graphics command queue.
        unsafe { self.queues[crate::queues::GRAPHICS].GetTimestampFrequency().ok() }.filter(|&f| f > 0)
    }

    /// DLSS frame generation is asked for and the swap chain is not
    /// Streamline's yet (`LARP_SL_ON_DEMAND`). A window has one at a time:
    /// the old one goes first, and before it all that names it or its buffers.
    pub(super) fn let_presenter_go(&self, presenter: &mut Option<Presenter>) {
        let Some(p) = presenter.as_mut() else { return };
        settle_now(WHY_SYNC);
        invalidate_target_views();
        crate::dlssfg::before_resize();
        crate::framewarp::before_resize();
        crate::dlssfg::let_swap_chain_go();
        p.replaced = true;
        let chain = p.swap_chain.clone();
        // SAFETY: a fence of our own behind the last present on our queue
        // (without an event the call waits for it); then the last reference
        // of ours to the swap chain, given back by hand for its count.
        let left = unsafe {
            if let Ok(fence) = self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE)
                && self.queues[crate::queues::GRAPHICS].Signal(&fence, 1).is_ok()
            {
                let _ = fence.SetEventOnCompletion(1, HANDLE::default());
            }
            *presenter = None;
            let chain = chain.into_raw();
            let calls = *chain.cast::<*const windows::core::IUnknown_Vtbl>();
            ((*calls).Release)(chain)
        };
        tracing::info!(left, "swap chain: given back (left: references still held, 0 expected), made again for DLSS frame generation");
    }

    pub(super) fn presenter(
        &self,
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(width, height)?,
        };
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: plain object creation for our window.
        unsafe {
            let mut factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            // Adapted from readmet3xt-lab/Beer-by-Foxhound b001b2f (GPL-3.0-or-later).
            // Streamline's proxy may accept the association without forwarding it.
            let plain = factory.clone();
            // Streamline's factory proxy, else our plain swap chain.
            if crate::streamline::takes_swap_chain()
                && let Some(proxy) = crate::streamline::upgrade_factory(&factory)
            {
                factory = proxy;
            }
            // Presents that the screen's refresh does not hold, where the
            // system has them ([`TEARING`]).
            let mut tearing = windows::core::BOOL(0);
            let asked = factory.cast::<IDXGIFactory5>().and_then(|f| {
                f.CheckFeatureSupport(
                    DXGI_FEATURE_PRESENT_ALLOW_TEARING,
                    std::ptr::from_mut(&mut tearing).cast(),
                    std::mem::size_of::<windows::core::BOOL>() as u32,
                )
            });
            let no_tearing = std::env::var("LARP_NO_TEARING")
                .ok()
                .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "on" | "true"));
            let oversized = {
                use windows::Win32::Graphics::Gdi::{
                    GetMonitorInfoW, MONITOR_DEFAULTTONEAREST, MONITORINFO, MonitorFromWindow,
                };
                let _dpi = PerMonitorDpiAwareness::enter();
                let mut monitor =
                    MONITORINFO { cbSize: size_of::<MONITORINFO>() as u32, ..Default::default() };
                if GetMonitorInfoW(MonitorFromWindow(hwnd, MONITOR_DEFAULTTONEAREST), &mut monitor)
                    .as_bool()
                {
                    let m = monitor.rcMonitor;
                    let mw = u32::try_from(m.right - m.left).unwrap_or(0);
                    let mh = u32::try_from(m.bottom - m.top).unwrap_or(0);
                    mw > 0 && mh > 0 && (width > mw || height > mh)
                } else {
                    false
                }
            };
            TEARING.store(
                !no_tearing && !oversized && asked.is_ok() && tearing.as_bool(),
                Ordering::Relaxed,
            );
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: buffers(),
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: swap_chain_flags().0 as u32,
                ..Default::default()
            };
            let swap_chain = factory
                .CreateSwapChainForHwnd(&self.queues[crate::queues::GRAPHICS], hwnd, &desc, None, None)?
                .cast::<IDXGISwapChain3>()?;
            crate::hdr::apply_swap_chain(&swap_chain, format);
            crate::shown::watch(&swap_chain);
            self.tag_back_buffers(&swap_chain);
            // DXGI's own Alt+Enter puts the swap chain into its full-screen
            // state, where a flip-model swap chain presents nothing until
            // its buffers are made again for the screen; ours follow the
            // title's picture. The layer takes the key itself
            // ([`alt_enter`]). Address the proxy directly, even if GetParent
            // reports the plain factory or fails.
            if let Err(e) = factory.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER) {
                tracing::warn!(error = %e, "window: could not disable Alt+Enter on the swap chain factory");
            }
            if plain.as_raw() != factory.as_raw()
                && let Err(e) = plain.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER)
            {
                tracing::warn!(error = %e, "window: could not disable Alt+Enter on the system DXGI factory");
            }
            SWAPCHAIN_SIZE.store(
                (u64::from(width) << 32) | u64::from(height),
                Ordering::Release,
            );
            let again = SHOWN_IN.swap(hwnd.0 as usize, Ordering::AcqRel) == hwnd.0 as usize;
            // Apply startup window mode asynchronously via PostMessageW to the
            // window thread so we never deadlock the Win32 message loop from
            // the render thread. Defaults to borderless fullscreen unless
            // windowed was requested via settings or LARP_DISPLAY_MODE. A
            // window that had a swap chain before stays as it is.
            let asked = DISPLAY_ASKED.load(Ordering::Acquire);
            let env_mode = std::env::var("LARP_DISPLAY_MODE").ok();
            if again {
                tracing::info!("display mode: as it was");
            } else if startup_borderless(asked, env_mode.as_deref()) {
                let _ = PostMessageW(
                    Some(hwnd),
                    WM_APP_BORDERLESS,
                    WPARAM(usize::from(ASKED_BORDERLESS)),
                    LPARAM(0),
                );
                tracing::info!("display mode: borderless fullscreen queued");
            } else {
                tracing::info!("display mode: windowed");
            }
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(
                width,
                height,
                format = format.0,
                tearing = TEARING.load(Ordering::Relaxed),
                vsync = vsync_requested(),
                sync_interval = present_params().0,
                "swap chain: presenting to a window"
            );
            self.log_video_memory("right after the swap chain is made");
            Ok(Presenter {
                swap_chain,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                paced: std::collections::VecDeque::new(),
                hwnd,
                meter: Meter::new(),
                replaced: false,
            })
        }
    }
}
