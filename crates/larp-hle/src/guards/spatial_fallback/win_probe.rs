use std::ffi::c_void;
use std::sync::atomic::Ordering;

use windows::Win32::Foundation::PROPERTYKEY;
use windows::Win32::Media::Audio::{
    DEVICE_STATE_ACTIVE, IMMDevice, IMMDeviceEnumerator, ISpatialAudioClient,
    MMDeviceEnumerator, eRender,
};
use windows::Win32::System::Com::StructuredStorage::PropVariantClear;
use windows::Win32::System::Com::{CLSCTX_ALL, CoCreateInstance, CoTaskMemFree, STGM_READ};
use windows::Win32::System::Variant::{VT_LPWSTR, VT_UI4};
use windows::core::{GUID, Interface};

use super::{
    CandidateInfo, FORCE_STEREO_ADDR, SpatialInitFn, SpatialStep,
    headphones_flag_for_form_factor, may_reenter, rank_fallback_candidates,
    retry_with_force_stereo,
};

/// `PKEY_Device_FriendlyName`.
const PKEY_DEVICE_FRIENDLY_NAME: PROPERTYKEY = PROPERTYKEY {
    fmtid: GUID::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0),
    pid: 14,
};

/// `PKEY_AudioEndpoint_FormFactor`.
const PKEY_AUDIO_ENDPOINT_FORM_FACTOR: PROPERTYKEY = PROPERTYKEY {
    fmtid: GUID::from_u128(0x1da5d803_d492_4edd_8c23_e0c0ffee7f0e),
    pid: 0,
};

struct DeviceProbe {
    id: Option<String>,
    friendly_name: Option<String>,
    form_factor: Option<u32>,
    spatial: SpatialStep,
}

/// The endpoint id (`IMMDevice::GetId`), if readable.
///
/// # Safety
/// `device` must be a valid COM `IMMDevice` interface pointer.
unsafe fn device_id(device: &IMMDevice) -> Option<String> {
    // SAFETY: valid COM interface; `GetId` allocates with CoTaskMemAlloc.
    unsafe {
        device.GetId().ok().and_then(|pwstr| {
            if pwstr.is_null() {
                return None;
            }
            let s = pwstr.to_string().ok();
            CoTaskMemFree(Some(pwstr.0 as *const c_void));
            s
        })
    }
}

/// The endpoint id of the title's `IMMDevice*`, if it is not null and
/// says one.
///
/// # Safety
/// `device` is null or a valid `IMMDevice` for the duration of the call.
pub(super) unsafe fn endpoint_id(device: *mut c_void) -> Option<String> {
    // SAFETY: per the caller; borrowed, so no reference is released.
    let borrowed = unsafe { IMMDevice::from_raw_borrowed(&device) }?;
    // SAFETY: as above.
    unsafe { device_id(borrowed) }
}

/// Probes an `IMMDevice` for diagnostics and spatial capability.
///
/// # Safety
/// `device` must be a valid COM `IMMDevice` interface pointer.
unsafe fn probe_device(device: &IMMDevice) -> DeviceProbe {
    // SAFETY: as above.
    let id = unsafe { device_id(device) };

    let mut friendly_name = None;
    let mut form_factor = None;
    // SAFETY: read-only property store; PROPVARIANTs cleared after reading.
    if let Ok(store) = unsafe { device.OpenPropertyStore(STGM_READ) } {
        if let Ok(mut val) = unsafe { store.GetValue(&PKEY_DEVICE_FRIENDLY_NAME) } {
            // SAFETY: `val` is an initialized PROPVARIANT returned by `GetValue`.
            unsafe {
                let inner = &val.Anonymous.Anonymous;
                if inner.vt == VT_LPWSTR && !inner.Anonymous.pwszVal.is_null() {
                    friendly_name = inner.Anonymous.pwszVal.to_string().ok();
                }
                let _ = PropVariantClear(&mut val);
            }
        }
        if let Ok(mut val) = unsafe { store.GetValue(&PKEY_AUDIO_ENDPOINT_FORM_FACTOR) } {
            // SAFETY: `val` is an initialized PROPVARIANT returned by `GetValue`.
            unsafe {
                let inner = &val.Anonymous.Anonymous;
                if inner.vt == VT_UI4 {
                    form_factor = Some(inner.Anonymous.ulVal);
                }
                let _ = PropVariantClear(&mut val);
            }
        }
    }

    // Only check that at least one format exists. The first format need
    // not be the one the title selects, especially on a stereo retry.
    // SAFETY: probing ISpatialAudioClient on the endpoint.
    let spatial = unsafe {
        match device.Activate::<ISpatialAudioClient>(CLSCTX_ALL, None) {
            Err(e) => SpatialStep::ActivateFailed(e.code().0 as u32),
            Ok(client) => match client.GetSupportedAudioObjectFormatEnumerator() {
                Err(e) => SpatialStep::EnumeratorFailed(e.code().0 as u32),
                Ok(enumerator) => match enumerator.GetCount() {
                    Err(e) => SpatialStep::GetCountFailed(e.code().0 as u32),
                    Ok(0) => SpatialStep::EmptyFormats,
                    Ok(format_count) => SpatialStep::FormatsAvailable { format_count },
                },
            },
        }
    };

    DeviceProbe {
        id,
        friendly_name,
        form_factor,
        spatial,
    }
}

/// Diagnoses the failed selected endpoint and attempts recovery via
/// force-stereo retry and active physical endpoint fallback.
///
/// # Safety
/// Called from `hook_spatial_init` with the title's live arguments.
pub(super) unsafe fn recover_spatial_init(
    orig: SpatialInitFn,
    this: *mut c_void,
    device: *mut c_void,
    headphones: u32,
    device_changed: u32,
    config: *const c_void,
    started: std::time::Instant,
) -> u32 {
    // SAFETY (each `may_reenter`): `this` is the title's manager, as the
    // initializer was given it.
    if !unsafe { may_reenter(this) } {
        return 0;
    }
    let force_stereo_ptr = FORCE_STEREO_ADDR.load(Ordering::Acquire) as *mut u8;
    let mut failed_id: Option<String> = None;

    // SAFETY: the caller owns this IMMDevice for the duration of the call.
    if let Some(borrowed) = unsafe { IMMDevice::from_raw_borrowed(&device) } {
        let probe = unsafe { probe_device(borrowed) };
        let (failing_step, hr, fmt_count) = probe.spatial.summary();
        let hr_desc = match hr {
            Some(code) => format!("0x{code:08x}"),
            None => "unavailable".to_string(),
        };
        tracing::warn!(
            endpoint = probe.friendly_name.as_deref().unwrap_or("<unknown>"),
            endpoint_id = probe.id.as_deref().unwrap_or("<unknown>"),
            form_factor = ?probe.form_factor,
            failing_step,
            hresult = %hr_desc,
            spatial_formats = fmt_count,
            "audio: spatial init failed on selected endpoint"
        );

        // Same-device stereo retry if ISpatialAudioClient itself works.
        if probe.spatial.ready() {
            if !unsafe { may_reenter(this) } {
                return 0;
            }
            let ret = unsafe {
                retry_with_force_stereo(force_stereo_ptr, || {
                    orig(this, device, headphones, device_changed, config)
                })
            };
            if ret & 0xFF != 0 {
                tracing::info!(
                    endpoint = probe.friendly_name.as_deref().unwrap_or("<unknown>"),
                    headphones = super::logged_flag(headphones),
                    device_changed = super::logged_flag(device_changed),
                    init_us = started.elapsed().as_micros() as u64,
                    "audio: recovered spatial audio on selected endpoint with force_stereo=1"
                );
                return ret;
            }
        }

        failed_id = probe.id;
    } else {
        tracing::warn!("audio: spatial init failed with null IMMDevice");
    }

    // Enumerate active render endpoints and try viable spatial fallbacks.
    let Ok(enumerator) = (unsafe {
        CoCreateInstance::<_, IMMDeviceEnumerator>(&MMDeviceEnumerator, None, CLSCTX_ALL)
    }) else {
        tracing::warn!("audio: spatial fallback could not create IMMDeviceEnumerator");
        return 0;
    };
    let Ok(collection) =
        (unsafe { enumerator.EnumAudioEndpoints(eRender, DEVICE_STATE_ACTIVE) })
    else {
        tracing::warn!("audio: spatial fallback could not enumerate active render endpoints");
        return 0;
    };
    let count = unsafe { collection.GetCount() }.unwrap_or(0);
    if count == 0 {
        return 0;
    }

    let mut devices: Vec<IMMDevice> = Vec::with_capacity(count as usize);
    let mut candidates: Vec<CandidateInfo> = Vec::with_capacity(count as usize);
    for i in 0..count {
        let Ok(dev) = (unsafe { collection.Item(i) }) else {
            continue;
        };
        if dev.as_raw() == device {
            continue;
        }
        let probe = unsafe { probe_device(&dev) };
        let index = devices.len();
        candidates.push(CandidateInfo {
            index,
            id: probe.id,
            friendly_name: probe.friendly_name,
            form_factor: probe.form_factor,
            spatial_ok: probe.spatial.ready(),
            format_count: probe.spatial.format_count(),
        });
        devices.push(dev);
    }

    let order = rank_fallback_candidates(&candidates, failed_id.as_deref());
    for idx in order {
        let dev = &devices[idx];
        let info = &candidates[idx];
        let fallback_headphones = headphones_flag_for_form_factor(info.form_factor, headphones);
        let raw = dev.as_raw();
        if !unsafe { may_reenter(this) } {
            return 0;
        }
        // SAFETY: `dev` stays alive for the duration of `orig`; if the
        // title retains it, COM AddRef owns its reference.
        let ret = unsafe { orig(this, raw, fallback_headphones, device_changed, config) };
        if ret & 0xFF != 0 {
            tracing::info!(
                endpoint = info.friendly_name.as_deref().unwrap_or("<unknown>"),
                endpoint_id = info.id.as_deref().unwrap_or("<unknown>"),
                form_factor = ?info.form_factor,
                headphones = super::logged_flag(fallback_headphones),
                device_changed = super::logged_flag(device_changed),
                init_us = started.elapsed().as_micros() as u64,
                "audio: recovered spatial audio using fallback endpoint"
            );
            return ret;
        }
        if !unsafe { may_reenter(this) } {
            return 0;
        }
        let stereo_ret = unsafe {
            retry_with_force_stereo(force_stereo_ptr, || {
                orig(this, raw, fallback_headphones, device_changed, config)
            })
        };
        if stereo_ret & 0xFF != 0 {
            tracing::info!(
                endpoint = info.friendly_name.as_deref().unwrap_or("<unknown>"),
                endpoint_id = info.id.as_deref().unwrap_or("<unknown>"),
                form_factor = ?info.form_factor,
                headphones = super::logged_flag(fallback_headphones),
                device_changed = super::logged_flag(device_changed),
                init_us = started.elapsed().as_micros() as u64,
                "audio: recovered spatial audio using fallback endpoint with force_stereo=1"
            );
            return stereo_ret;
        }
    }

    0
}
