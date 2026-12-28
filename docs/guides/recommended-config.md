# Recommended Configuration

vikings-larp runs only on Windows with an NVIDIA RTX card. Its defaults are meant for **8 GB of VRAM or more** and **6-core to 16-core+ CPUs**. Most users do not need any manual environment variables.

---

## 1. Built-In Engine Defaults

You do **not** need to set these manually — they are on by default (all remain overridable via environment variables):

- **Draw distance (`draw_scale`) at `100%`:** matches the title's intended draw distance out of the box (still configurable in the launcher if you have CPU and VRAM headroom).
- **Pipeline retention (`LARP_KEEP_GRAPHICS_PIPELINES=drawn`):** keeps compiled graphics pipelines in RAM once drawn and releases unused ones. This is already the smallest choice: `0` means the same. `base` and `all` keep more, while at least 4 GiB of RAM (`LARP_KEEP_MIN_FREE_MB`) and 3 GiB of VRAM are free.
- **Automatic CPU worker scaling (`LARP_SUBRENDER_WORKERS=auto`):** uses **8 recording workers** on CPUs with **16+ logical threads** (automatically synchronizing title async compute off safely) and **5 workers** below 16 threads. Set `LARP_SUBRENDER_WORKERS=5` to keep 5 workers explicitly.
- **Smoothness defaults:** hybrid P/E-core thread policy (`HybridAuto`), spin-then-yield lock handling, queue submissions on a thread of their own (`LARP_SUBMIT_AHEAD`, `=0` turns it off), and `LARP_REFLEX_FRAME_LIMIT=0` so Reflex does not fight the frame cap.
- **8–12 GB VRAM safety:** refusal parking (`LARP_REFUSAL_PARK=1`), `< 10 GiB` alias-pool sharing, bounded single-retry OOM commit give-back, `< 15 GiB` texheap-hole guard, and `< 9.5 GiB` Ray Reconstruction deferral under Frame Generation.
- **Visual & stability guards:** live pre-DLSS `mip_bias` rewriting, DLSS SR/RR transparency masking, automatic DLSS-G pause while F10 is open, visual clamps against broken `[untested]` shadow/VRS/foliage toggles, and crash/WDDM paging-stall watchdogs.
- **Submission & memory fast paths:** `LARP_HEAP_DIRECT`, `LARP_OBJECT_DEDUP`, `LARP_TEXTURE_AT_CACHE`, `LARP_MIP_HEAP_INDEX`, `LARP_DSTORAGE_PREFETCH`, `LARP_RT_BATCH_COPIES`, `LARP_RT_PARALLEL`, and lock-free 64 KiB shadow radix table (`LARP_SHADOW_RADIX`).

*(Experimental flags — `VODKA_SCOPED_BARRIERS`, `LARP_TWIN_OPT`, `LARP_FINITE_BLOOM`, `LARP_DEFER_LISTS`, `LARP_QUAD_VARIANT_WAIT` — are **off by default** and opt-in only. `LARP_TWIN_FAST` and `LARP_HEAP_RECOVER` act by themselves only in limited cases unless you set them.)*

---

## 2. Optional Environment Variables (`LARP_*`)

| Variable | Recommended / Note | Purpose |
|---|---|---|
| `LARP_SUBRENDER_WORKERS` | `5` or `auto` | Override automatic 8/5 recording worker selection. Only when `vikings-larp.exe` is started directly: Play sets it from the launcher's **CPU Profile** |
| `LARP_SHADER_REPLACE` | `0` | Kill switch to disable all replacement shaders for troubleshooting. Only when `vikings-larp.exe` is started directly: Play sets the launcher's Shader Replacements folder |
| `LARP_PIPELINE_BANNER` | `startup` | Shows pipeline compilation progress at startup only |
| `LARP_HITCH_MS` | `65` *(default)* | Logs a detailed breakdown when a frame takes longer than this many ms (`0` to disable) |

---

## 3. Recommended Launcher Options (`vikings-larp-launcher.exe`)

- **Console Profile:** **Series X** on cards with 12 GB of VRAM or more, **Series S** below
- **PS5 Pro Preset:** safe on all tiers — automatically picks **medium** texture streaming below 14 GiB VRAM and keeps broken `[untested]` shadow/VRS/foliage options off
- **CPU Profile:** sets the recording workers and async compute for your processor. Choose **Custom** to set them yourself. Async compute works with five workers or fewer.

---

## 4. Recommended `settings.ini` Highlights

- **Keep `rt_directional_shadows = low`:** clean shadows without hair halos.
- **`rt_local_shadows` above `low`:** ray-traced shadows of street lamps and headlights, without the 8×8 blocks of earlier versions. It costs graphics time; `LARP_RT_LOCAL_SHADOWS_ABOVE_RETAIL=0` holds it at the game's own.
- **Keep `directional_screen_space_shadow_quality = 0`, `vrs_enabled = off`, `tree_tessellation_enabled = off`:** enforced by default to prevent shadow clipping, coarse 2×2 edges, and tree flicker.
- **Leave `local_shadow_quality` and `directional_shadow_quality` at `high`:** raising `local_shadow_quality` to `ultra` consumes ~1.8 GB extra static VRAM.
- **Texture streaming:** `medium` on 8–12 GB GPUs, `high` or `ultra` on 16 GB+ GPUs.

---

## 5. Windows Power Plan

Set Windows Power Plan to **High Performance** (`powercfg /setactive 8c5e7fda-e8bf-4a96-9a85-a6e23a8c635c`) for tighter frame-time consistency on desktop CPUs.
