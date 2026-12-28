//! The warm manifest: for each title pipeline made in an earlier run with the
//! same pipeline code, the name of its blob on disk (`super::blobs::name`), so that a
//! start after the first passes over a pipeline made only for its blob
//! (`super::make`, `Pending::make`) without translating its shaders or
//! describing its host pipeline (`HostPipeline::new`) to learn that name.
//!
//! Ported from LarpCity (`gamingwithhomie69/larpcity` `pipeline/manifest.rs`,
//! GPL-3.0-or-later) and adapted to VODKA's shader-cache identity and runtime
//! switches. Per-identity storage adapted from wh0am-i
//! (skuza-oss/vodka#1314). The identity by pipeline code and its trial ported
//! from Vodka Continued (`ClemEsBot1/vodka-continued` fc639879, GPL-3.0-or-later).
//!
//! A blob's name is a hash of the host description, which follows from the
//! title pipeline's key only for one state of everything between them: the
//! code that makes a name (translator, root signatures, the host's description
//! of the state; `build.rs`, [`PIPELINE_CODE`]), the translation's settings
//! ([`translation_settings`]), the
//! screen effects left out (`crate::shader_cache::postfx_asked`), the
//! shader replacements, the static samplers' places (`super::samplers`), the
//! host's D3D12 runtime and the environment's switches. The file holds a hash
//! of all of them ([`Parts`]); each identity has its own file and its header
//! must still match. A name with this run's own sampler places is never
//! kept ([`note`]). A pipeline passed over by the manifest still has its blob
//! checked on disk (`super::blobs::on_disk`), so a missing or deleted blob is
//! made as before.
//!
//! An update that leaves that code alone keeps the manifest. What the list of
//! sources in `build.rs` misses is caught by a [`Trial`]: every run describes a
//! few hundred of the listed pipelines after all, and drops the whole manifest
//! if their names are others. A wrong entry costs a warm-up, never a picture:
//! only pipelines made for their blob alone are passed over, and one that a
//! draw asks for is always described. `LARP_WARM_ACROSS_UPDATES=0` keeps the
//! manifest for one executable only and tries nothing, as before.
//!
//! Each `warm-manifest-v2-<identity>.bin` beside the blobs holds [`MAGIC`], the
//! identity (32 bytes), then records in strictly increasing key order. Each
//! record pairs a 16-byte title pipeline key with a 16-byte blob name. The
//! final 32 bytes are the BLAKE3 digest of the header and all records. A
//! damaged manifest is discarded in full because even an incorrect name can
//! refer to a usable blob for a different pipeline. When entries change,
//! `super::blobs::save_created` publishes the whole file by atomic rename.
//!
//! `LARP_WARM_MANIFEST` (read as `larp_core::switch::word_in` reads a word):
//! unset, empty, `1`, `on`, `true` or `yes` on; `0`, `off`, `false` or `no`
//! off; `verify` makes each pipeline the manifest would pass over anyway and
//! warns of an entry whose name differs. Any other value warns and is on.

use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Mutex, Once, OnceLock};

use larp_shader::emit::Strips;

const FILE_PREFIX: &str = "warm-manifest-v2-";
/// Keep a few configurations across upgrades without accumulating a file per executable forever.
const KEEP_MANIFESTS: usize = 8;
const MAGIC: &[u8; 8] = b"VICMAN02";
/// The first of the identity's parts: a change of the format or of what a
/// name follows from changes it.
const VERSION: &[u8] = b"warm-manifest-v2";
const IDENTITY: usize = 32;
const HEADER: usize = MAGIC.len() + IDENTITY;
const RECORD: usize = 32;
/// The digest of the sources a blob's name follows from (`build.rs`).
const PIPELINE_CODE: &str = env!("LARP_PIPELINE_CODE");

/// Variables of these names change nothing a blob's name follows from:
/// runtime knobs, logging, UI/presentation toggles, stall and crash
/// diagnostics, and this switch itself.
const RUNTIME_ONLY: &[&str] = &[
    // Profile storage is independent of pipeline descriptions. The actual
    // post-processing settings are hashed separately in identity_now.
    "LARP_DATA_DIR",
    // Set by the launcher from its own options (`process.rs`), so changing one
    // of them must not cost a cold start. The game's folder and the output's
    // size (`apps/larp`, `mods.rs`), the bias of the samplers the title makes
    // (`mip_bias`; static samplers are untouched), and which libraries of
    // NVIDIA's are loaded, from where (`streamline`, `framewarp::mfg`).
    // Adapted from Vodka Continued (hombagay via skuzadev, d00d4e7b,
    // GPL-3.0-or-later).
    "LARP_GAME_DIR",
    "LARP_RESOLUTION",
    "LARP_ULTRAWIDE",
    "LARP_MIP_BIAS",
    "LARP_STREAMLINE_DIR",
    "LARP_DLSS_INT8",
    "LARP_DLSS_INT8_DIR",
    "LARP_MFG_UNLOCKER",
    "LARP_UPLOAD_ARENA_SHARED",
    "LARP_UPLOAD_ARENA_AHEAD",
    "LARP_UPLOAD_IDLE_CURRENT",
    "LARP_HEAP_GROW_ONE",
    "LARP_LIST_STATE_REUSE",
    "LARP_PC_HEAPS_QUICK",
    "LARP_UPLOAD_HEAP_RETAIN",
    "LARP_UPLOAD_SPARES_SMALL",
    "LARP_HOST_RAM_FLOOR_MB",
    "LARP_ASYNC_RESIDENT",
    "LARP_MIPS_READ_POOL",
    "LARP_ADAPTIVE_MIP_LIMITS",
    "LARP_TEXTURE_ALLOC_INFO_CACHE",
    "LARP_TEXTURE_AT_CACHE",
    "LARP_TEXHEAP_FAST_SEARCH",
    "LARP_TEXHEAP_AHEAD",
    "LARP_CARD_HEAP_MB",
    "LARP_TEX_BLOCK_MB",
    "LARP_RECORD_PRIORITY",
    "LARP_TITLE_PRIORITY_MAX",
    "LARP_CORES",
    "LARP_JOB_CORES",
    "LARP_AUDIO_CORES",
    "LARP_AUDIO_LOGICAL_CAP",
    "LARP_AUDIO_MMCSS",
    "LARP_AUDIO_TIMING",
    "LARP_THIN_PRIORITY",
    "LARP_THIN_CORES",
    "LARP_THIN_THREADS",
    "LARP_THIN_EARLY_PRIORITY",
    "LARP_THIN_LARGEST_FIRST",
    "LARP_THIN_STREAM_YIELD",
    "LARP_THIN_TRACE_MS",
    "LARP_THIN_QUANTUM",
    "LARP_THIN_BACKLOG",
    // The indirect clamp is compiled at run time (indirect.rs), not a title pipeline blob.
    "LARP_INDIRECT_HEADROOM",
    "LARP_CULL_TRACE",
    "LARP_PSO_BIND_TRACE_US",
    "LARP_PSO_PREBIND",
    "LARP_PSO_PREBIND_DRAW",
    "LARP_BG_ECORES",
    // When the device is made, not which one (`host::make_device_ahead`).
    "LARP_DEVICE_AHEAD",
    "LARP_PIPELINE_BANNER",
    // Scheduling and input switches do not change a PSO (hodenbaer #1201).
    "LARP_PIPELINE_WORKERS",
    "LARP_PIPELINE_RECOVERY",
    // How a submission is split for the queue (`host::sendprep`).
    "LARP_SEND_AS_PREPARED",
    "LARP_SEND_AS_PREPARED_PARTS",
    "LARP_SEND_AS_PREPARED_MIN_WEIGHT",
    "LARP_DEFER_CLOSE",
    "VODKA_BATCH_DETILE",
    "LARP_SYNC_LOG",
    "LARP_NV_COMPILER_PRIO",
    "LARP_LAZY_PIPELINES",
    "LARP_LAZY_DRAWN_REPLAY",
    "LARP_CUT_PSO_PRELOAD",
    "LARP_WARM_SIBLINGS",
    // Read by the shader preparation alone (`apps/larp`, `translate/prepare.rs`).
    "LARP_PREPARE_ALL_FILES",
    "LARP_PREPARE_STALL_S",
    "LARP_PREPARE_TRIM",
    // The same keys and descriptions, found instead of made again (`super::repeats`).
    "LARP_CREATE_REPEATS",
    "LARP_IN_WORLD_PIPELINE_WORKERS",
    "LARP_HITCH_MS",
    "LARP_RR_PREWARM_SR",
    "LARP_RR_FRESH_FRAMES",
    "LARP_KEEP_MIN_FREE_MB",
    "LARP_BUDGET_ZERO_AT_CLOSE",
    "LARP_W4_STAGE_ELIDE",
    "LARP_W4_PLACED_SRV_CACHE",
    "LARP_OPT_RT_PREBUILD_MEMO",
    "LARP_OPT_RT_KEPT_PLACE",
    "LARP_OPT_RT_LIVE_LEAN",
    "LARP_OPT_RT_NO_POSITIONS",
    "LARP_OPT_RT_ONE_READ",
    "LARP_OPT_RT_SAID_LOCAL",
    "LARP_SMT_POLICY",
    "LARP_LARGE_PAGES",
    "LARP_BURST_PROMOTE",
    "LARP_SUBMIT_PRELUDE_MERGE",
    "LARP_NR_GUARDRAILS",
    "LARP_NR_AHEAD",
    "LARP_INSTANCE_LIST_GUARD",
    "LARP_RT_BATCH_COPIES",
    "LARP_RT_PARALLEL",
    "LARP_MIP_HEAP_INDEX",
    "LARP_DSTORAGE_PREFETCH",
    "LARP_EARLY_SENDS_SIGNAL",
    "LARP_SMOOTH_FRAME_PACING",
    "LARP_SUBMIT_AHEAD_SEND_AS_PREPARED",
    "LARP_SUBMIT_AHEAD_PREWAIT",
    "LARP_LATE_MOST",
    // Our own passes, compiled earlier.
    "LARP_RT_COMPILE_AHEAD",
    "LARP_INFLATE_CACHE_MB",
    "LARP_KEEP_GRAPHICS_PIPELINES",
    "LARP_DRIVER_CACHE_TRIM",
    "LARP_TILES_AFTER_COPIES",
    // Resource placement and which thread records the same command lists.
    "LARP_SHADOW_SLABS", "LARP_COPY_SLAB", "LARP_DEFER_LISTS", "LARP_ALLOCATOR_RESETS",
    "LARP_KEPT_MIPS_MB",
    "LARP_QUAD_PREWARM",
    "LARP_QUAD_VARIANT_WAIT",
    "LARP_PIPELINE_WAIT_MS",
    "LARP_LASTING_WAIT_S",
    "LARP_FRAME_WAITS_SHARED",
    "LARP_PIPELINE_HOLD_PRIORITY",
    "LARP_WORKER_STACK_MB",
    "LARP_LOG",
    "LARP_LOG_FILE",
    "LARP_CARD_TIMES", "LARP_CARD_TIMES_KINDS", "LARP_CARD_TIMES_SLOW", "LARP_CARD_AWAKE",
    // Private recording paths, sample position and pacing have no effect
    // on translated title shaders or the pipeline descriptions they use.
    "LARP_CAPTURE",
    "LARP_CAPTURE_FULLRES",
    "LARP_CAPTURE_WORLD",
    "LARP_CAPTURE_WORLD_EVERY",
    "LARP_CAPTURE_FRAMES",
    "LARP_REPLAY_CAPTURE",
    "LARP_REPLAY_AFTER",
    "LARP_REPLAY_LIVE",
    "LARP_REPLAY_UNPACED",
    "LARP_TABLE_REPLAY_CAPTURE",
    "LARP_TABLE_REPLAY_AFTER",
    "LARP_TRACY_FINE",
    "LARP_TRACY_WAIT",
    "LARP_WARM_MANIFEST",
    "LARP_WARM_ACROSS_UPDATES",
    // Linked stages from the disk are the bytes the translator gives.
    "LARP_LINK_CACHE",
    "LARP_STALL_S",
    "LARP_STACKS",
    "LARP_TITLE_WATCHDOG",
    "LARP_NODE_LOCK_PAIR",
    "LARP_SUBMIT_AHEAD",
    "LARP_RAW_SHADOWS",
    "LARP_RR_RAW",
    "LARP_RR_RAW_TITLE",
    "LARP_RR_RAW_KEEP",
    "LARP_RR_RAW_GUIDES",
    "LARP_RR_RAW_SPECMV",
    "LARP_RR_RAW_WORDS",
    "LARP_RR_RAW_GLASS_ALBEDO",
    "LARP_SUN_LEAF_SHADOWS",
    "LARP_HIDE_PIPELINE_BANNER",
    "LARP_GAME_LANGUAGE",
    "LARP_WEATHER_FIX",
    "LARP_WEATHER_LOCK_LIMIT",
    "LARP_RAIN_FIX",
    "LARP_VSYNC",
    "LARP_NO_TEARING",
    "LARP_PERF_OVERLAY",
    "LARP_PANEL_SCALE",
    "LARP_HDR_PAPER_WHITE",
    "LARP_HDR_MAX_NITS",
    "LARP_HDR_REFRESH",
    "LARP_OVERLAY_THEME",
    "LARP_DLSS_PRESET",
    // Frame pacing and memory reporting do not change pipeline descriptions.
    "LARP_FRAME_RATE",
    "LARP_MEM_LOG",
    // Input and prompts. Keep these exact so an unrelated new switch
    // still participates in the identity by default.
    "LARP_MOUSE_RAW_RECLAIM",
    "LARP_MOUSE_RAW_THREAD",
    "LARP_INPUT_SCRIPT",
    "LARP_KEYS_ON_EVENT",
    "LARP_PROMPTS",
    "LARP_MNK_BINDINGS",
    "LARP_DS_TRIGGERS",
    "LARP_DS_TRIGGER_STRENGTH",
    "LARP_DS_TRIGGER_RUMBLE",
    "LARP_DS_HAPTICS",
    "LARP_DS_LIGHTBAR",
    "LARP_DS_TOUCHPAD",
    "LARP_DS_SDL",
    // Store entitlements, the DirectStorage cap and queue/thread layout.
    "LARP_OWNED",
    "LARP_DSTORAGE_CACHE_GB",
    "LARP_DSTORAGE_PRIORITY",
    "LARP_INFLATE_STATS",
    "LARP_ARENA_KEEP",
    "LARP_SUBRENDER_WORKERS",
    "LARP_ASYNC_COMPUTE",
    "LARP_HEAP_DIRECT",
    "LARP_CUT_WAKE",
    "LARP_CUT_LEND",
    "LARP_OBJECT_DIRECT",
    "LARP_OBJECT_BLOCKS",
    "LARP_BARRIER_MERGE",
    "LARP_TRANSITION_RUNS",
    "LARP_COALESCE_LIST_BARRIERS",
    "LARP_COALESCE_REPEAT_BARRIERS",
    "LARP_STRIPED_SWEEP",
    "LARP_VIEW_STRIPES",
    "LARP_UPLOAD_TAILS",
    "LARP_SHED_DXIL",
    "LARP_COMPACT_TEXTURES",
    "LARP_COMPACT_TIMING",
    "LARP_GPU_DETILE",
    "LARP_DLSS_KEEP_SR",
    "LARP_UPSCALER_AHEAD",
    "LARP_DLSS_BIAS_MASK",
    // Which views of a table a bind makes with an end (`host` `ended_entries`).
    "LARP_HIT_RECORD_ENDS",
    "LARP_MMCSS_RELAY",
    "LARP_RELAY_CORES",
    "LARP_ALIAS_TILED",
    "LARP_ALIAS_SHARE",
    "LARP_ALIAS_OWN",
    "LARP_ALIAS_WHOLE",
    "LARP_ALIAS_MAP_WHOLE",
    "LARP_ALIAS_SHARE_MIN",
    // SDK discovery paths do not change the title's pipeline descriptions.
    "LARP_DLSS_PATH",
    "LARP_LATEWARP_PATH",
    // CPU scheduling, audio, streaming and promoted-stage cache knobs.
    "LARP_TWIN_FAST", "LARP_TWIN_OPT", "LARP_TWIN_SCOPED", "LARP_COPYBACK_OPT", "LARP_ASYNC_SCHED_OPT",
    "LARP_RT_BATCH_OPT", "LARP_MIPS_BURST_MIN", "LARP_MIPS_FRAME_BUDGET_MB",
    "LARP_DRIVER_CACHE_TRIM_PRESSURE", "LARP_PAGER_BG_DECOMMIT", "LARP_CARD_HEAP_PREFILL", "LARP_ALLOCATOR_LAZY_RESET",
    "LARP_DISABLE_ECOQOS",
    "LARP_SUBMIT_AHEAD_UNTHROTTLE",
    "LARP_DRAW_FAST_BINDINGS",
    "LARP_HEAP_FAST_DRAIN",
    "LARP_HEAP_DIRECT_STRIPES",
    "LARP_HEAP_DIRECT_LINES",
    "LARP_HEAP_DIRECT_POST_CUT",
    "LARP_THIN_TAKEOVER",
    "LARP_ADAPTIVE_SPIN",
    "LARP_DSTORAGE_PREFETCH_VIEWS",
    "LARP_GPU_DETILE_SCRATCH_AMPLE",
    "LARP_QUAD_VARIANT_WAIT_BOUNDED",
    "LARP_QUAD_VARIANT_WAIT_MS",
    "LARP_IN_WORLD_WORKERS_WIDE",
    "LARP_TWIN_STRIPS",
    "LARP_TWIN_VERSIONING",
    "LARP_VIEW_IDLE_FRAMES",
    "LARP_RESET_LET_GO",
    "LARP_WATCH_PARALLEL",
    "LARP_OBJECT_WATCH",
    "LARP_WATCH_PRUNE",
    "LARP_SHADOW_DYNAMIC_COPY",
    "LARP_HEAPFEED_COALESCE",
    "LARP_HEAPFEED_SMALL_MAX",
    "LARP_SUBRENDER_FIFO_RESERVE",
    "LARP_XMA_PRIORITY",
    "LARP_PROMOTED_STAGE_CACHE",
    "LARP_TEXEVENT_THREADS",
    "LARP_XMA_SIMD",
    "LARP_SUBRENDER_LPT",
    "LARP_SUBRENDER_FAST_POP",
    "LARP_SUBRENDER_A2_FIRST",
    "LARP_SUBRENDER_BOOST_PRIORITY",
    "LARP_LPT_HOIST_DEP",
    "LARP_LPT_DYNAMIC_POP",
    "LARP_LIGHTING_SPLIT",
    "LARP_LIGHTING_SPLIT_3WAY",
    "LARP_LIGHTING_SPLIT_4WAY",
    "LARP_LIGHTING_3WAY_SYNC",
    "LARP_LIGHTING_BOOST",
    "LARP_LIGHTING_PROF",
    "LARP_LIGHTING_REFLECTION_SYNC",
    "LARP_P11_SPLIT",
    "LARP_RT_PHASE_BOOST",
    // Swap-chain buffering and the flip queue's rebasing change
    // presentation only, never a pipeline description.
    "LARP_SWAP_BUFFERS",
    "LARP_FLIP_REBASE",
    "LARP_UPLOAD_OVERLAP",
    "LARP_BUFFER_COPY_UNGATED",
    "LARP_DEFER_POOL_RESET",
    "LARP_PLACED_RECLAIM",
    "LARP_SMALL_CARD_HEADROOM",
    "LARP_REFLEX_FRAME_LIMIT",
    // Host memory commit, allocator retirement and idle trimming of
    // `Pool::Bind` spares change memory residency only.
    "LARP_XMEM_LAZY_COMMIT",
    "LARP_ALLOCATOR_RETIRE",
    "LARP_SPARE_IDLE_TRIM",
    "LARP_DRIVER_CACHE_TRIM_AFTER_STARTUP",
    "LARP_IA_DEDUP",
    "LARP_PLACED_UNMAP_EVICT",
    "LARP_SHADOW_UNMAP_DROP",
    "LARP_OFF_GRID_VIEWS",
    "LARP_SLAB_REUSE",
    // Buffer sequencing, mip drains, write-combined demand, the
    // descriptor mirror, completion reaping, residency and DirectStorage
    // scheduling change runtime work only, never a pipeline description.
    "LARP_BUFFER_SEQ_ISOLATE",
    "LARP_MIPS_FAST_EMPTY_DRAIN",
    "LARP_WCDEMAND_FAST",
    "LARP_WC_KEEP",
    "LARP_OPT_RELEASE_HELD",
    "LARP_OPT_VIEW_MIRROR",
    "LARP_OPT_FAST_HEAP_TABLES",
    "LARP_HOST_BOUNDED_REAP",
    "LARP_RESIDENCY_PRIORITY",
    "LARP_DSTORAGE_FAST_EMPTY_PROBE",
    "LARP_DSTORAGE_SKIP_EMPTY_WAKE",
    "LARP_DSTORAGE_LOW_IO_PRIO",
    "LARP_DSTORAGE_MIP_NORMAL_PRIO",
    // Runtime GPU queue/barrier/allocator optimizations
    "LARP_S3_FAST_CLEAR",
    "LARP_ALLOCATOR_POOL_OPT",
    "LARP_ALLOCATOR_AFFINE",
    "LARP_TWIN_SKIP_CLEAN",
    "LARP_DEPTH_COPIES_AHEAD",
    "LARP_LAZY_DEPTH",
    "LARP_RT_BARRIER_COALESCE",
    "LARP_LIST_START_DEDUP",
    // VODKA v0.7.7 CPU/VRAM/RT/Audio/DStorage/FG ports.
    "LARP_SEND_AS_PREPARED_MAX_INFLIGHT",
    "LARP_PLACE_MOVE",
    "LARP_COPY_ADMIT_RESERVE_MB",
    "LARP_COPY_SLAB_BUDGET",
    "LARP_COPY_SLAB_BINS",
    "LARP_COPY_SLAB_REUSE",
    "LARP_BIND_SPARE_TRIM",
    "LARP_IDLE_INDIRECT_CAP_MB",
    "LARP_ASYNC_CLOSE",
    "LARP_NR_DIRECT_LEGACY",
    "LARP_NR_ENCODE_ONE_TAP",
    "LARP_ASYNC_PRELUDE_SPLIT",
    "LARP_CARD_CLOCK",
    "LARP_HEAP_SCATTER",
    "LARP_PRELUDE_UPLOADS",
    "LARP_HEAP_GAP",
    "LARP_DSTORAGE_STORE_ZLIB",
    "LARP_DSTORAGE_ZLIB_CAP_MB",
    "LARP_INFLATE",
    "LARP_DSTORAGE_CACHE_CHECK",
    "LARP_STAGED_MEMO",
    "LARP_TRANSIENT_TABLE_CACHE",
    "LARP_BUNDLE_RECORD_CACHE",
    "LARP_DSP_SIMD",
    "LARP_COALESCE_MIXED_BARRIERS",
    "LARP_HEAP_PASS_DEFER_WAIT",
    "LARP_ENTRY_BUSY_DIRECT",
    "LARP_RT_COMPACT_PREBUILT",
    "LARP_RT_COMPACT_MOST",
    "LARP_RT_SLAB_HEAPS",
    "LARP_RT_REBUILD_SCRATCH",
    "LARP_CARD_HEAPS_FIT",
    "LARP_DISCARD_ZERO",
    "LARP_EXPOSURE_UAV_BARRIER",
    "LARP_HAIR_SNAPSHOT",
    // LMB v0.7.0 and other runtime-only switches (none change a pipeline description).
    "LARP_GATHER_BARRIERS",
    // How many groups a dispatch asks, not the program they run.
    "LARP_MERGED_GROUPS",
    "LARP_BIND_PLAN",
    "LARP_DESC_BATCH_32",
    "LARP_CONST_RAW_SRV_CACHE",
    // How many groups its records ask, not the program they run.
    "LARP_PAIRED_GROUPS",
    "LARP_PLACED_WORDS_FAST",
    "LARP_DLSS_SANITIZE",
    "LARP_DLSS_SANITIZE_FILL",
    "LARP_RR_FOLD_CLEAN",
    "LARP_SUBMIT_AHEAD_WAIT",
    "LARP_VRAM_TRIM",
    "LARP_OVERLAY_PAD_CHORD",
    "LARP_ACHIEVEMENTS",
    "LARP_RESIDENCY_RECLAIM",
    "LARP_FIRST_LOAD_HEADROOM_MB",
    "LARP_FIRST_PERSON_WATCH",
    "LARP_INDIRECT_ADAPTIVE_SPLIT",
    "LARP_SPLIT_FIT",
    "LARP_CLAMP_REUSE",
    "LARP_SL_REFLEX_MARKERS_OPT",
    "LARP_SL_REFLEX_SLEEP",
    "LARP_FRAME_CATCH_UP",
    "LARP_GEOMETRY_CHUNK_MB",
    "LARP_MODS_DISABLE_JOB_HOOKS",
    "LARP_PATCH_INSERTQ",
    "LARP_TEXTURE_BIAS",
    "LARP_HDR_BRIGHTNESS",
    "LARP_HELD_RUN_MERGE",
    "LARP_DS_SPEAKER",
    "LARP_DS_BT_SPEAKER",
    "LARP_DS_SPEAKER_GAIN_DB",
    "LARP_DS_POLICE_RADIO",
    "LARP_DS_PS5_FEEL",
    // More runtime-only switches (none change a pipeline description).
    "LARP_THIN_WAIT_HELP",
    "LARP_COLD_PSO_EVICT",
    "LARP_COLD_PSO_AFTER_S",
    "LARP_SHORT_SLEEP_HIRES",
    // LMB v0.6.3: store provenance, deep barriers, uber-spec, slabs, heap-ahead, RAM trim, NVAPI, untile.
    "LARP_PROMOTED_SRV_EXACT",
    "LARP_STORE_PROVENANCE",
    "LARP_MESH_KEEPS_EPOCH",
    "LARP_DEEP_BARRIERS",
    "LARP_COPY_BATCH_BARRIERS",
    "LARP_TWIN_GIVE_LATE",
    "LARP_UBER_DUMP",
    "LARP_UBER_PRECOMPILED_DIR",
    "LARP_HOST_OFFLOCK_PREP",
    "LARP_WDDM_BATCH",
    "LARP_NODE_WAIT_S",
    "LARP_V2_DESC_FAST",
    "LARP_DESC_LEND",
    "LARP_DESC_WAIT_MS",
    "LARP_DESC_HOLD",
    "LARP_V2_BIND_DEDUP",
    "LARP_STAGE_FAST",
    "LARP_FAST_BIND",
    "LARP_TABLE_MEMO",
    "LARP_COPY_MEMO",
    "LARP_DRAW_BYTE_VIEWS_CACHE",
    "LARP_HEAP_AHEAD",
    "LARP_HEAP_SLOT_FOLLOW",
    "LARP_HEAP_PASS_CLAIM",
    "LARP_WIDE_SMALL",
    "LARP_BUFFER_AHEAD",
    "LARP_COPY_SLABS",
    "LARP_ONE_MAKER",
    "LARP_CARD_POOL",
    "LARP_RT_HEAP_LEND",
    "LARP_DIRECT_SLAB",
    "LARP_RT_RECORD_SCRATCH",
    "LARP_RT_PARALLEL_BLAS",
    "LARP_RT_LIVE_CACHE",
    "LARP_RT_FAST_READ",
    "LARP_OPT_FEED_KEEP_UPLOAD",
    "LARP_HEAPFEED_FAST_COPY",
    "LARP_RAM_TRIM",
    "LARP_GPU_UNTILE_SW4KB",
    "LARP_CVV",
    // LMB: HUD-less, RR hit distance, pacing, SL tag grace, inline copyback.
    "LARP_SL_TAG_DROP_GRACE",
    "LARP_FRAME_CAP",
    "LARP_UNFOCUSED_FPS",
    "LARP_ANISO_16",
    "LARP_SAMPLER_ONE_TAP",
    "LARP_COPYBACK_INLINE",
    "LARP_COPYBACK_STAGED",
    // LMB v0.6.3: CPU locks, streaming, RT, bubbles, packfile.
    "LARP_D3D_BG_WORK",
    "LARP_IN_PLAY_WORKERS",
    // Which asked-for pipeline is made next, by which worker and at what priority.
    "LARP_IN_PLAY_RESERVED_WORKER",
    "LARP_PIPELINE_LANES",
    "LARP_LATE_PIPELINES_FIRST",
    "LARP_SHADOW_WAIT",
    "LARP_DRAWN_KEEP_RUNS",
    "LARP_TTAS_SPINFIX",
    "LARP_JOB_FUTEX",
    "LARP_PHASE_AWARE_SPIN",
    "LARP_SYSDEP_EXACT_WAKE",
    "LARP_SYSDEP_LINKED_RECHECK",
    "LARP_JOIN_WAKE",
    "LARP_JOINWAKE_5DF640",
    "LARP_LOCK_SHARD",
    "LARP_SUBRENDER_UNLOCK_WAKE",
    "LARP_STREAM_POOL_12G",
    "LARP_STREAM_CAP_STEPS",
    "LARP_LOW_RAM_NEAR_MIPS",
    "LARP_PACKFILE_CACHE",
    "LARP_FILES_BUFFERED",
    "LARP_TEXEVENTS_OURS_ASYNC",
    "LARP_COPIED_VIEW_REMAKE",
    "LARP_TEX_UPLOAD_BOUND_MB",
    "LARP_BINK_POOL",
    "LARP_REFUSAL_PARK",
    "LARP_RT_TRANSIENT_POOL",
    "LARP_RT_LIVE_CHUNKED",
    "LARP_RT_FAST_BUILD_TLAS",
    "LARP_RT_PREFER_STATIC_TRACE",
    "LARP_RT_LEAN_BARRIERS",
    "LARP_RT_SPARE_SLABS",
    "LARP_BARRIERS_SORTED_RT",
    "LARP_UPLOAD_POOL",
    "LARP_CONSTANTS_ONCE",
    "LARP_PLANE_MAIN_HEAP",
    "LARP_ENDED_VIEW_SWEEP",
    "LARP_OPT_COPY_BATCH",
    "LARP_TWIN_ASKED_GATE",
    "LARP_HEAPFEED_SHARD_INFLIGHT",
    "LARP_HEAPFEED_FAST",
    "LARP_HEAP_MISSED_AGAIN",
    "LARP_OWNERLESS_VIEWS",
    "LARP_KEPT_AGAIN",
    "LARP_NEAR_BASE_TARGET",
    "LARP_RANGE_PATCH",
    "LARP_PROMO_FAST_USE_AT",
    "LARP_SINGLE_READ_STAND",
    "LARP_REGISTRY_READS_STAND",
    "LARP_DESCRIPTOR_STRIPES",
    "LARP_DESC_SHAPE_FAST",
    "LARP_HYDRATE_PSOS",
    // Tequila v0.4.0 runtime stability, pacing, VRAM & visual clamp switches
    "LARP_HEAP_RECOVER",
    "LARP_RR_FORCE",
    "LARP_RR_HIT_ONE",
    "LARP_RR_HIT_SHARED",
    "LARP_RR_WATER",
    "LARP_CHILD_GUARD",
    "LARP_MODS_KEEP_JOB_HOOKS",
    "LARP_RECSET_GUARD",
    "LARP_RT_ULTRA",
    "LARP_RT_EXPERIMENTAL",
    "LARP_RT_Q3_PROBES",
    "LARP_RT_TL_REFIT",
    "LARP_RT_TL_REFIT_EVERY",
    "LARP_MIPS_PRECREATE",
    "LARP_KEPT_FLOOR_MB",
    "LARP_SHADOW_RCU",
    "LARP_SHADOW_RADIX",
    "LARP_COMMIT_GIVE_BACK",
    "LARP_DLSS_MASK_COMBINE",
    "LARP_FAST_HEAP_PASS",
    "LARP_PARALLEL_HEAP_PASS",
    "LARP_HEAP_PASS_TRACE_MS",
    "LARP_HEAP_PASS_HELP",
    "LARP_OBJECT_SLAB",
    "LARP_OBJECT_ONCE",
    "LARP_TEXTURE_READY",
    "LARP_SLAB_AHEAD",
    "LARP_CARD_MAPPED_HEAPS",
    "LARP_RT_HEAP_BORROW",
    "LARP_COMMAND_MEMORY_AHEAD",
    "LARP_DEPTH_MEMORY_AHEAD",
    "LARP_NR_ROOM_FIRST",
    "LARP_TEXTURE_SLAB",
    "LARP_COLD_TARGETS",
    "LARP_PC_COPIES",
    "LARP_HITCH_STACKS",
    "LARP_RT_MISS_TRACE",
    "LARP_DLSS_COLOUR_CHECK",
    "LARP_SLOW_ZONES",
    "LARP_SLOW_ZONES_US",
    "LARP_KERNEL_ZONES",
    "LARP_AB",
    "LARP_FRAME_REPORTS",
    "LARP_COPY_WAIT_SPIN_US",
    "LARP_TICK_HOLD_MARGIN_US",
    "LARP_TICK_HOLD_KEEP",
    "LARP_TICK_HOLD_BY_FRAME",
    "LARP_TICK_HOLD_VSYNC",
    "LARP_TICK_HOLD_USEFUL",
    "LARP_TITLE_SETTINGS",
    "LARP_TEST_DEDICATED_MB",
    "LARP_HAIR_TILE_SHADOWS",
    "LARP_WATER_DISTURBER_ORDER",
    "LARP_TICK_HOLD_STEADY",
    "LARP_TICK_HOLD_TURN",
    "LARP_REFLEX_SIM_END",
    "LARP_TICK_HOLD_TIMES",
    "LARP_HEAP_HELD_SNAP",
    "LARP_SLOW_SUBMIT_MS",
    "LARP_TWIN_BATCH_BARRIERS",
    "LARP_TWIN_COALESCE",
    "LARP_TWIN_LEDGER",
    "LARP_RT_SUN_ABOVE_LOW",
    "LARP_RT_GI_ULTRA",
    "LARP_TREES_ABOVE_RETAIL",
    "LARP_THIN_LIGHT_ABOVE_RETAIL",
    "LARP_RT_LOCAL_SHADOWS_ABOVE_RETAIL",
    "LARP_SUN_SHADOWS_MEDIUM",
    "LARP_SUN_SHADOWS_ABOVE_MEDIUM",
    "LARP_SOFT_SHADOWS_LOW",
    "LARP_SOFT_SHADOWS_ABOVE_LOW",
    "LARP_SSS_ABOVE_OFF",
    "LARP_TITLE_MIP_BIAS",
    "LARP_VRS_ALLOW",
    "LARP_TREE_TESSELLATION_ALLOW",
    "LARP_VOLUMETRICS_UNCLAMPED_ALLOW",
    // Opt-in CPU-side title, loader and tupdate patches. None of
    // them changes a pipeline description (`LARP_SHADER_REPLACE_SKIP` does,
    // through `shader_replace::identity`, and stays out of this list; so does
    // `LARP_STEADY_SHADOW_EDGES` and `LARP_SHADOW_SMOOTHING`).
    "LARP_TLS_ELIDE",
    "LARP_TLS_KEEP_INDEX",
    "LARP_TLS_LEGACY_47118ED",
    "LARP_PSO_CACHE",
    "LARP_PSO_CACHE_VERIFY",
    "LARP_CAS_TO_LOCK_ADD",
    "LARP_RAGE_REFCOUNT_PATCH",
    "LARP_RT_COLLECTOR_PREFETCH",
    "LARP_FAST_SCAN_4D9D9F0",
    "LARP_FAST_SCAN_4DA9EC0",
    "LARP_DIV4_PATCH",
    "LARP_FAST_TANF",
    "LARP_RECORD_POOL",
    // Switches read only by CPU waits, audio, input, achievements,
    // texture decode, memory copies, frame pacing and the shader emitter's
    // diagnostics. None changes a pipeline description.
    "LARP_CS_SPIN_FLOOR",
    "LARP_WAIT_SPIN_US",
    "LARP_AUDIO_PACER_HIRES",
    "LARP_LOAD_POLL_US",
    "LARP_LOAD_HAND_OVER",
    "LARP_APU_AHEAD",
    "LARP_ASYNC_OPUS",
    "LARP_NATIVE_OPUS",
    "LARP_OPUS_AVX2_SILK",
    "LARP_ACHIEVEMENT_TOASTS",
    "LARP_ACHIEVEMENT_VOLUME",
    "LARP_ACHIEVEMENT_PROGRESS",
    "LARP_CONTROLLER_LED",
    "LARP_XBOX_LED",
    "LARP_BCPACK_STREAM",
    "LARP_SAFECOPY_SSE2_CUTOFF",
    "LARP_SAFECOPY_VEX128",
    "LARP_DLSS_RR_SCALE",
    "LARP_DLSS_RR_PRESET",
    "LARP_REFLEX_CPU_SLEEP",
    "LARP_SL_REFLEX_LIMIT",
    "LARP_RECORD_POOL_FALLBACK",
    "LARP_VERIFY",
    "LARP_PRINT_AFTER",
    "LARP_PASS_STATS",
    // Resource placement, streaming and command recording.
    "LARP_ALIAS_DIRECT",
    "LARP_ALIAS_HDR_PAIRS",
    "LARP_ALIAS_LET_GO",
    "LARP_ALIAS_OVERLAP_LIMIT",
    "LARP_ALIAS_RR_GUIDES",
    "LARP_ALIAS_TAKE_HEAP",
    "LARP_ARRAY_VIEWS",
    "LARP_BCPACK_OLD_BC7",
    "LARP_BUFFER_AHEAD_FRAME_MB",
    "LARP_BUFFER_AHEAD_FRAME_N",
    "LARP_BUFFER_AHEAD_IDLE_MB",
    "LARP_BUFFER_AHEAD_SKIP_MADE",
    "LARP_BUNDLE_RUNS",
    "LARP_BUNDLE_SUBRANGES",
    "LARP_BURY_LAG",
    "LARP_CACHE_DIR",
    "LARP_CARD_WAIT",
    "LARP_CARD_WAIT_BOUND_S",
    "LARP_COALESCE_SENDS",
    "LARP_COLD_SKIP",
    "LARP_COPY_ENHANCED_BARRIER",
    "LARP_COPY_SLABS_MB",
    "LARP_CULL_FIRST",
    "LARP_DIRTY_4K",
    "LARP_DROP_UNBUILT_RT",
    "LARP_DSTORAGE_WORKERS",
    "LARP_EPOCH_SHIFT",
    "LARP_FAST_VALUE_WATCH",
    "LARP_FILLED_LEVELS",
    "LARP_FILL_RUNS",
    "LARP_HEAPFEED_FAST_COPY_MIN",
    "LARP_HEAPFEED_FAST_COPY_SPIN_US",
    "LARP_HEAPFEED_FAST_COPY_THREADS",
    "LARP_HEAP_COALESCE",
    "LARP_KEPT_MIPS_AUTO_GB",
    "LARP_LIGHTING_4WAY_C_AFTER_A1",
    "LARP_LIGHT_REFRESH",
    "LARP_OBJECT_DEDUP",
    "LARP_ONE_QUEUE",
    "LARP_OPT_FEED_UNLOCKED",
    "LARP_OPT_FENCE_WAIT",
    "LARP_PLANE_RANGES",
    "LARP_POOL_PACK",
    "LARP_PROMOTED_SPLIT_GEN",
    "LARP_RESIDENCY_ALIAS_POOL",
    "LARP_RT_FAST_TRACE",
    "LARP_RT_POSITIONS_MB",
    "LARP_RT_WHOLE",
    "LARP_SHADOW_PAD_ELIDE",
    "LARP_SUBRENDER_A1_FIRST",
    "LARP_SWEEP",
    "LARP_TEXTURE_POLICY",
    "LARP_THIN_TAKEOVER_SLOW",
    "LARP_THROTTLE_NV_COMPILER",
    "LARP_UHD_PACK",
    "LARP_VB_SLOT_DIRTY",
    "LARP_VIEW_IDLE_VRAM",
    "LARP_WAIT_PIPELINES",
    "LARP_WIDE_PIN",
    // Audio, input, presentation and thread scheduling.
    "LARP_AUDIO_ASYNC",
    "LARP_AUDIO_BUFFER_MS",
    "LARP_AUDIO_PRIORITY",
    "LARP_BORDERLESS_COMPOSED",
    "LARP_BORDERLESS_EXACT",
    "LARP_BORDERLESS_STRETCH",
    "LARP_DENORMALS",
    "LARP_DISPLAY_MODE",
    "LARP_DLSS_JITTER",
    "LARP_DUALSENSE",
    "LARP_FG_HITCH_RESET",
    "LARP_FG_BEHIND_COMPUTE",
    "LARP_FG_HUDLESS",
    "LARP_FG_UI_ALPHA",
    "LARP_FG_PAIRS_IN_TURN",
    "LARP_FG_HUDLESS_KEEP",
    "LARP_HAPTICS_GAIN_DB",
    "LARP_HIDE_PAD_CURSOR",
    "LARP_HUDLESS_RING_GROWS",
    "LARP_JOBPOOL_SCALE",
    "LARP_JOBPOOL_WAIT",
    "LARP_JOIN_WAKE_MS",
    "LARP_MAIN_PRIO",
    "LARP_MFG_STREAMLINE_MOST",
    "LARP_OPUS",
    "LARP_OVERLAY_LEGACY",
    "LARP_PATCH_CLZERO",
    "LARP_PRIORITY_BOOST",
    "LARP_REFLEX",
    "LARP_RELAUNCHED_FROM",
    "LARP_SDL_PATH",
    "LARP_SL_BUFFERS",
    "LARP_SL_TAGS_LAST",
    "LARP_SL_ON_DEMAND",
    "LARP_FG_ONLY_GENERATED",
    "LARP_SYSDEP_RENDER_PARK",
    "LARP_TTAS_SPIN_CAP",
    "LARP_TURN_LIMIT",
    "LARP_UI_PLANE_4K",
    "LARP_HDR_UI_LIGHT",
    "LARP_VEH_FREELIST_GUARD",
    "LARP_VEH_LOCK",
    "LARP_WARP_HUDLESS",
    // LMB v0.8.0 + VODKA v0.9.0-rc.2 runtime-only switches (none change a pipeline description).
    "LARP_ASYNC_METER",
    "LARP_AUDIO_DEVICE_MS",
    "LARP_AUDIO_LOCK",
    "LARP_AUDIO_MIXER_DEMOTE",
    "LARP_AUDIO_PRIO",
    "LARP_BATCH_REMAKE",
    "LARP_CARRY_STREAM_ISOLATE",
    "LARP_DEFERRED_DRAIN",
    "LARP_DEPTH_READ_STICKY",
    "LARP_DESCRIPTOR_COARSE_STRIPES",
    "LARP_DLSS_SR_IDLE_RELEASE",
    "LARP_DRAW_BORROW_FED",
    "LARP_DRIVER_CACHE_WARM",
    "LARP_DSTORAGE_BARRIER_PRIO",
    "LARP_DSTORAGE_LAND_PROTECT",
    "LARP_DSTORAGE_SHIELD",
    "LARP_DSTORAGE_SCRATCH_SWAP",
    "LARP_DSTORAGE_TWO_HIT",
    "LARP_GUEST_LARGE_PAGES",
    "LARP_HEAP_DIRECT_SHARDED",
    "LARP_KEPT_RAM_GATE",
    "LARP_LOW_MEMORY",
    "LARP_MENU_FG_PAUSE",
    "LARP_MENU_PAINT_OFF_PRESENT",
    "LARP_FG_AHEAD",
    "LARP_PATCH_WAITS",
    "LARP_PIECE_ANSWERS",
    "LARP_PIECES_READ_IN_PLACE",
    "LARP_PIECES_FALL_BACK",
    "LARP_PIPELINE_KNOWN",
    "LARP_PLACED_DROP_EVICT",
    "LARP_POOL_CLEARABLE_UAV_RTV",
    "LARP_PSO_FIRST_BIND_LOCK",
    "LARP_RR_BRIEF_MISS",
    "LARP_RR_CUT_GUIDES",
    "LARP_RR_HOLD_FRAMES",
    "LARP_RR_MENU_PLAIN",
    "LARP_RR_PLAIN_AHEAD",
    "LARP_RT_FULL_TLAS",
    "LARP_SKIP_TITLE_CLWB",
    "LARP_STAND_PREFETCH",
    "LARP_STREAM_KEEP_COMMIT",
    "LARP_STREAM_POOL_16G_CAP",
    "LARP_SUBRENDER_DEFER_WAKE",
    "LARP_TEXEVENTS_DEFER_BLOCKED",
    "LARP_TEXEVENTS_WAIT_LOG",
    "LARP_THIN_EARLY_LARGE",
    "LARP_THIN_PRIORITY_HOLD",
    "LARP_THIN_TAIL_BOOST",
    "LARP_TRANSIENT_KEEP_ON_STREAM",
    "LARP_UNLOCK_COPY_OFFLOCK",
    "LARP_V2_NARROW_RT_BARRIERS",
    "LARP_VIEW_CACHE_HOST_KEY",
    "LARP_VIEW_FINISH_GUARD",
    "LARP_WINDOW_FENCE",
    "LARP_VEH_REALLOC_FREE",
    "LARP_VEHICLE_REPAIR_GUARD",
    "LARP_TEST_REPAIR_MS",
    "LARP_XMA_HOLD_MS",
    "LARP_XMA_REFILL",
    // Capture, tracing and runtime diagnostics.
    "LARP_AFTERMATH",
    "LARP_AFTERMATH_PATH",
    "LARP_ALIAS_POOL_DUMP",
    "LARP_ASK_WHY",
    "LARP_CAPTURE_SCENE",
    "LARP_CLZERO_STATS",
    "LARP_CUT_LOG",
    "LARP_D3D12_DRED",
    "LARP_DLSS_LOG",
    "LARP_DUMP_DRAW_BYTES",
    "LARP_DUMP_TARGETS",
    "LARP_FENCE_PATHS",
    "LARP_FRAME_BENCH",
    "LARP_FRAME_TIMES",
    // Moves the camera of a benchmark run (`larp_hle::benchroute`).
    "LARP_BENCH_ROUTE",
    "LARP_GAP_WAIT_ALL",
    "LARP_GPU_TIMING",
    "LARP_GUARD_HOT",
    "LARP_GUARD_RT_DISPATCH",
    "LARP_HAPTICS_LOG",
    "LARP_HEAP_CHECK",
    "LARP_JOBPOOL_LOG",
    "LARP_KEPT_CHECK",
    "LARP_KIND_LOOKUP_GUARD",
    "LARP_MAP_MARK",
    "LARP_LIST_TYPE_GUARD",
    "LARP_MIP_TRACE",
    "LARP_NAME_OBJECTS",
    "LARP_NOTE_BUFFERS",
    "LARP_PAD_EFFECTS_LOG",
    "LARP_PARACHUTE_GUARD",
    "LARP_SCRIPT_GUARD",
    "LARP_PIX",
    "LARP_POOL_FULL_GUARD",
    "LARP_RECORD",
    "LARP_RECORD_BACKLOG_MB",
    "LARP_RECORD_CHUNK_MB",
    "LARP_RECORD_CONSTANTS",
    "LARP_RECORD_COPIES",
    "LARP_RECORD_CROP",
    "LARP_RECORD_DEPTH",
    "LARP_RECORD_FIRST",
    "LARP_RECORD_FLASH",
    "LARP_RECORD_POOL_MB",
    "LARP_RECORD_RING_MB",
    "LARP_RECORD_TOGGLE_GB",
    "LARP_RR_PROBE",
    "LARP_RR_PROBE_DIR",
    "LARP_SHADER_NAMES",
    "LARP_SHADER_SAVE",
    "LARP_SHOWN_TIMES",
    "LARP_STREAMED_FINAL_CHECK",
    "LARP_TRACE_FOV",
    "LARP_VIEW_SHAPES",
    "LARP_VIEW_SHAPES_FRAMES",
    "LARP_WATCH_PICKS",
    "LARP_WCHEAP_FINAL_CHECK",
    "LARP_WRITERS",
];
/// Nor do those with these prefixes.
const RUNTIME_ONLY_PREFIXES: [&str; 3] = ["LARP_PRELOAD_", "LARP_LOG_", "LARP_FRAME_WARP"];

/// `LARP_WARM_MANIFEST`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Verify,
}

/// The words `LARP_WARM_MANIFEST` takes.
const WORDS: [&str; 9] = ["0", "off", "false", "no", "1", "on", "true", "yes", "verify"];

/// `LARP_WARM_MANIFEST`'s mode: on unless an off word or `verify`; a value
/// that is none of [`WORDS`] warns and is on.
fn parse_mode(value: Option<&OsStr>) -> Mode {
    let Some(raw) = value else { return Mode::On };
    let lossy = raw.to_string_lossy();
    let said = lossy.trim();
    if said.is_empty() {
        return Mode::On;
    }
    match WORDS.iter().copied().find(|w| w.eq_ignore_ascii_case(said)) {
        Some("0" | "off" | "false" | "no") => Mode::Off,
        Some("verify") => Mode::Verify,
        Some(_) => Mode::On,
        None => {
            tracing::warn!(
                "LARP_WARM_MANIFEST: {raw:?} is none of {}; ignored",
                WORDS.join(", ")
            );
            Mode::On
        }
    }
}

/// What `Pending::make` does with a pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Warm {
    /// Describes and makes it as without a manifest (`blobs::unless_on_disk`).
    Normal,
    /// Passes it over: its blob is on disk under the name the manifest has.
    Skip,
    /// Describes it as without a manifest and checks the name against it.
    Verify,
}

/// What `Pending::make` does with a pipeline made only for its blob
/// (`warming`), given whether the manifest has a name for it (`listed`) and
/// whether a blob of that name is on disk.
pub(crate) fn warm_decision(mode: Mode, warming: bool, listed: bool, on_disk: bool) -> Warm {
    if !warming || !listed || !on_disk {
        return Warm::Normal;
    }
    match mode {
        Mode::Off => Warm::Normal,
        Mode::On => Warm::Skip,
        Mode::Verify => Warm::Verify,
    }
}

/// Pipelines passed over by the manifest, and entries `verify` found wrong.
pub(crate) static SKIPPED: AtomicU64 = AtomicU64::new(0);
pub(crate) static MISMATCHED: AtomicU64 = AtomicU64::new(0);

type Entries = HashMap<[u8; 16], [u8; 16]>;

struct Loaded {
    mode: Mode,
    path: PathBuf,
    identity: [u8; IDENTITY],
    state: Mutex<State>,
    trial: Trial,
    trimmed: Once,
}

/// Checks a sample of the manifest in every run: the first
/// [`Trial::FIRST`] entries asked for and one in 256 of the rest, spread over
/// the whole startup queue by their keys. Each run takes others.
#[derive(Default)]
struct Trial {
    /// The first byte of the keys this run checks.
    slice: u8,
    asked: AtomicU64,
    checked: AtomicU64,
    wrong: AtomicU64,
    /// It failed: the entries were dropped, once.
    dropped: AtomicBool,
}

impl Trial {
    const FIRST: u64 = 64;

    fn new() -> Self {
        let now = std::time::UNIX_EPOCH.elapsed().map_or(0, |t| t.as_nanos());
        Self { slice: blake3::hash(&now.to_le_bytes()).as_bytes()[0], ..Self::default() }
    }

    fn takes(&self, key: &str) -> bool {
        self.asked.fetch_add(1, Ordering::Relaxed) < Self::FIRST
            || hex16(key).is_some_and(|key| key[0] == self.slice)
    }

    /// Counts a checked entry. Whether the manifest is of other code: at
    /// least four wrong, and one in fifty. A single entry can differ on its
    /// own, and is replaced on its own.
    fn fails(&self, right: bool) -> bool {
        let checked = self.checked.fetch_add(1, Ordering::Relaxed) + 1;
        let wrong = self.wrong.fetch_add(u64::from(!right), Ordering::Relaxed) + u64::from(!right);
        !right && wrong >= 4 && wrong * 50 >= checked
    }
}

struct State {
    entries: Entries,
    /// Changed since the file was read or written.
    dirty: bool,
}

static MANIFEST: OnceLock<Loaded> = OnceLock::new();
/// One save at a time, in the order their contents were taken.
static FLUSHING: Mutex<()> = Mutex::new(());

fn state(loaded: &Loaded) -> std::sync::MutexGuard<'_, State> {
    loaded.state.lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether an update that leaves the pipeline code alone keeps the manifest
/// (`LARP_WARM_ACROSS_UPDATES`, on unless `0`, `off`, `false` or `no`).
fn across_updates() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::renderopt::enabled_by_default("LARP_WARM_ACROSS_UPDATES"))
}

/// Reads the manifest of this pipeline code, if it is on (`make::listed`, before
/// the listed pipelines are queued; until then every pipeline is made as
/// without one).
pub(crate) fn load() {
    if MANIFEST.get().is_some() {
        return;
    }
    let mode = parse_mode(std::env::var_os("LARP_WARM_MANIFEST").as_deref());
    if mode == Mode::Off {
        tracing::info!("pipeline warm manifest: off (LARP_WARM_MANIFEST)");
        return;
    }
    let Some(dir) = super::blobs::entries_dir() else {
        tracing::debug!("pipeline warm manifest: off, the pipelines' blobs are not kept on disk");
        return;
    };
    let began = std::time::Instant::now();
    let Some(identity) = identity_now(dir) else { return };
    let (loaded, found) = load_from(dir, identity, mode);
    let count = state(&loaded).entries.len();
    if MANIFEST.set(loaded).is_err() {
        return;
    }
    let ms = began.elapsed().as_millis() as u64;
    if count > 0 {
        tracing::info!(
            entries = count,
            file = found,
            ?mode,
            ms,
            "pipeline warm manifest: loaded, pipelines with a blob on disk are passed over undescribed"
        );
    } else {
        tracing::info!(file = found, ?mode, ms, "pipeline warm manifest: no entries");
    }
}

fn manifest_path(dir: &Path, identity: &[u8; IDENTITY]) -> PathBuf {
    let hex = blake3::Hash::from_bytes(*identity).to_hex();
    dir.join(format!("{FILE_PREFIX}{hex}.bin"))
}

/// Rebuild missing or invalid manifests from the usual pipeline descriptions.
/// Leave both forms of unchecked v1 manifest untouched for downgrades.
fn load_from(dir: &Path, identity: [u8; IDENTITY], mode: Mode) -> (Loaded, &'static str) {
    let path = manifest_path(dir, &identity);
    let read = match std::fs::read(&path) {
        Ok(bytes) => decode(&bytes, &identity).ok_or("invalid manifest"),
        Err(e) if e.kind() == io::ErrorKind::NotFound => Err("none"),
        Err(e) => {
            tracing::warn!(error = %e, path = %path.display(), "pipeline warm manifest: not read, written anew");
            Err("unreadable")
        }
    };
    let (entries, found) = match read {
        Ok(entries) => {
            // A fully warm configuration can run for months without a
            // checkpoint. Count a successful load for retention too, once
            // per process. Read-only caches remain usable.
            if path.symlink_metadata().is_ok_and(|m| m.is_file())
                && let Ok(file) = File::options().write(true).open(&path)
            {
                let _ = file.set_modified(std::time::SystemTime::now());
            }
            (entries, "current")
        }
        Err(reason) => (Entries::new(), reason),
    };
    let state = Mutex::new(State { entries, dirty: false });
    (Loaded { mode, path, identity, state, trial: Trial::new(), trimmed: Once::new() }, found)
}

/// The mode of a loaded manifest; [`Mode::Off`] without one.
pub(crate) fn mode() -> Mode {
    MANIFEST.get().map_or(Mode::Off, |loaded| loaded.mode)
}

/// The blob's name the manifest has for the title pipeline with `key`.
pub(crate) fn expected(key: &str) -> Option<String> {
    let loaded = MANIFEST.get()?;
    let key = hex16(key)?;
    let name = *state(loaded).entries.get(&key)?;
    Some(to_hex(&name))
}

/// The title pipeline with `key` was made, loaded or passed over under the
/// blob's name `name` (`blobs::take_last_name`). A key or name that is not
/// 32 lower-case hex digits is not kept. A name that holds this run's own
/// static sampler places (`run_own`, `super::samplers::take_run_own`) is not
/// kept either, and drops the key's entry: a later run never reads that blob,
/// and would pass the pipeline over for an older one of another name.
pub(crate) fn note(key: &str, name: Option<String>, run_own: bool) {
    let Some(loaded) = MANIFEST.get() else { return };
    let mut state = state(loaded);
    if described_into(&mut state.entries, key, name.as_deref(), run_own) {
        state.dirty = true;
    }
}

/// [`note`] in `entries`; whether that changed them.
fn described_into(entries: &mut Entries, key: &str, name: Option<&str>, run_own: bool) -> bool {
    if run_own {
        return hex16(key).is_some_and(|key| entries.remove(&key).is_some());
    }
    name.is_some_and(|name| note_into(entries, key, name))
}

/// Puts `key`'s `name` in `entries`; whether that changed them.
fn note_into(entries: &mut Entries, key: &str, name: &str) -> bool {
    let (Some(key), Some(name)) = (hex16(key), hex16(name)) else { return false };
    entries.insert(key, name) != Some(name)
}

/// Drops the entry of the title pipeline with `key`.
pub(crate) fn forget(key: &str) {
    let (Some(loaded), Some(key)) = (MANIFEST.get(), hex16(key)) else { return };
    let mut state = state(loaded);
    if state.entries.remove(&key).is_some() {
        state.dirty = true;
    }
}

/// What [`warm_decision`] said, with [`Warm::Verify`] for the entries of the
/// [`Trial`].
pub(crate) fn tried(decision: Warm, key: &str) -> Warm {
    if decision == Warm::Skip && across_updates() && MANIFEST.get().is_some_and(|loaded| loaded.trial.takes(key)) {
        return Warm::Verify;
    }
    decision
}

/// [`Trial::fails`] for a manifest that is on, and then drops every entry,
/// once: the number dropped. The workers go on to note the right names.
fn tried_in_vain(loaded: &Loaded, right: bool) -> Option<usize> {
    if loaded.mode != Mode::On || !loaded.trial.fails(right) || loaded.trial.dropped.swap(true, Ordering::Relaxed) {
        return None;
    }
    let mut state = state(loaded);
    state.dirty = true;
    Some(std::mem::take(&mut state.entries).len())
}

/// Whether the name the pipeline with `key` was described under (`actual`)
/// is the one the manifest has; a mismatch is counted and said. Drops every
/// entry once the [`Trial`] fails.
pub(crate) fn verified(key: &str, expected: &str, actual: Option<&str>) -> bool {
    let right = actual == Some(expected);
    if let Some(entries) = MANIFEST.get().and_then(|loaded| tried_in_vain(loaded, right)) {
        tracing::warn!(entries, "pipeline warm manifest: its names are not this build's, made anew");
    }
    if right {
        return true;
    }
    let n = MISMATCHED.fetch_add(1, Ordering::Relaxed);
    if n < 16 {
        tracing::warn!(
            pipeline = key,
            expected,
            actual = actual.unwrap_or("none"),
            "pipeline warm manifest: an entry names another blob than the pipeline's, it is replaced"
        );
    }
    false
}

/// A change of the pipeline code can rebuild the manifest entirely from existing
/// blobs. Neither new blob writes nor new title creations are required.
pub(super) fn waiting() -> bool {
    MANIFEST.get().is_some_and(|loaded| state(loaded).dirty)
}

/// Writes the manifest if it changed (`blobs::save_created`): the number of
/// entries written, `None` without a manifest or a change. A failed write
/// is tried again at the next save.
pub(crate) fn flush() -> Option<io::Result<usize>> {
    flush_loaded(MANIFEST.get()?)
}

fn flush_loaded(loaded: &Loaded) -> Option<io::Result<usize>> {
    let _one = FLUSHING.lock().unwrap_or_else(|e| e.into_inner());
    let (count, mut bytes) = {
        let mut state = state(loaded);
        if !state.dirty {
            return None;
        }
        state.dirty = false;
        let entries = state.entries.iter().map(|(k, v)| (*k, *v));
        (entries.len(), snapshot(&loaded.identity, entries))
    };
    finish_snapshot(&mut bytes);
    match write_whole(&loaded.path, &bytes) {
        Ok(()) => {
            loaded.trimmed.call_once(|| trim_manifests(&loaded.path));
            tracing::debug!(
                entries = count,
                skipped = SKIPPED.load(Ordering::Relaxed),
                mismatched = MISMATCHED.load(Ordering::Relaxed),
                tried = loaded.trial.checked.load(Ordering::Relaxed),
                "pipeline warm manifest: written"
            );
            Some(Ok(count))
        }
        Err(e) => {
            state(loaded).dirty = true;
            Some(Err(e))
        }
    }
}

/// Retention only needs to recognize our own files. Reuse also requires the digest.
fn matches_header(header: &[u8; HEADER], identity: &[u8; IDENTITY]) -> bool {
    header.starts_with(MAGIC) && header[MAGIC.len()..] == identity[..]
}

/// Verify the entire snapshot before trusting any mapping.
fn decode(bytes: &[u8], identity: &[u8; IDENTITY]) -> Option<Entries> {
    let (body, digest) = bytes.split_last_chunk::<{ blake3::OUT_LEN }>()?;
    let (header, payload) = body.split_first_chunk::<HEADER>()?;
    let (records, tail) = payload.as_chunks::<RECORD>();
    if !matches_header(header, identity) || !tail.is_empty() || blake3::hash(body).as_bytes() != digest {
        return None;
    }
    let mut entries = Entries::with_capacity(records.len());
    let mut previous = None;
    for record in records {
        let (key, name) = record.split_first_chunk::<16>()?;
        if previous.is_some_and(|last| last >= key) {
            return None;
        }
        previous = Some(key);
        entries.insert(*key, name.try_into().ok()?);
    }
    Some(entries)
}

/// Copy the records directly into the file buffer while holding the state lock.
/// Allocate the digest space now so we can finish the snapshot in place.
fn snapshot(
    identity: &[u8; IDENTITY],
    entries: impl ExactSizeIterator<Item = ([u8; 16], [u8; 16])>,
) -> Vec<u8> {
    let end = HEADER + entries.len() * RECORD;
    let mut bytes = vec![0; end + blake3::OUT_LEN];
    bytes[..MAGIC.len()].copy_from_slice(MAGIC);
    bytes[MAGIC.len()..HEADER].copy_from_slice(identity);
    let (records, _) = bytes[HEADER..end].as_chunks_mut::<RECORD>();
    for (record, (key, name)) in records.iter_mut().zip(entries) {
        record[..16].copy_from_slice(&key);
        record[16..].copy_from_slice(&name);
    }
    bytes
}

/// Sort and hash after releasing the state lock. Reading each unique key
/// as big-endian preserves the v2 byte order without comparing blob names.
fn finish_snapshot(bytes: &mut [u8]) {
    let (body, digest) = bytes.split_at_mut(bytes.len() - blake3::OUT_LEN);
    let (records, tail) = body[HEADER..].as_chunks_mut::<RECORD>();
    debug_assert!(tail.is_empty());
    records.sort_unstable_by_key(|record| u128::from_be_bytes(*record.first_chunk().unwrap()));
    digest.copy_from_slice(blake3::hash(body).as_bytes());
}

/// Writes `bytes` to a temporary name beside `path`, renamed over it when
/// whole: the file under `path` is always a whole one.
fn write_whole(path: &Path, bytes: &[u8]) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let tmp = path.with_extension(format!("{}.tmp", std::process::id()));
    let written = File::create(&tmp)
        .and_then(|mut file| {
            file.write_all(bytes)?;
            file.sync_data()
        })
        .and_then(|()| std::fs::rename(&tmp, path));
    if written.is_err() {
        let _ = std::fs::remove_file(&tmp);
    }
    written
}

/// Best effort after the first successful publication. Keep this file and
/// the most recently used others. Never walk blob buckets or touch the
/// older formats, temporary files, links or a file whose header doesn't match.
fn trim_manifests(current: &Path) {
    let Some(dir) = current.parent() else { return };
    let Ok(files) = std::fs::read_dir(dir) else { return };
    let mut others: Vec<_> = files.flatten().filter_map(|file| {
        let name = file.file_name();
        let hex = name.to_str()?.strip_prefix(FILE_PREFIX)?.strip_suffix(".bin")?;
        let identity = *blake3::Hash::from_hex(hex).ok()?.as_bytes();
        let path = file.path();
        if path == current || path != manifest_path(dir, &identity) || !file.file_type().ok()?.is_file() {
            return None;
        }
        Some((file.metadata().ok()?.modified().ok()?, path, identity))
    }).collect();
    if others.len() < KEEP_MANIFESTS {
        return;
    }
    others.sort_unstable();
    let mut kept = 1;
    for (modified, path, identity) in others.into_iter().rev() {
        let mut header = [0; HEADER];
        if File::open(&path).and_then(|mut f| f.read_exact(&mut header)).is_err()
            || !matches_header(&header, &identity)
        {
            continue;
        }
        if kept < KEEP_MANIFESTS {
            kept += 1;
            continue;
        }
        // Another process may have replaced this manifest during the scan.
        if std::fs::symlink_metadata(&path).is_ok_and(|m| m.is_file() && m.modified().ok() == Some(modified)) {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// 32 lower-case hex digits as 16 bytes; `None` for anything else.
pub(super) fn hex16(text: &str) -> Option<[u8; 16]> {
    let digits = text.as_bytes();
    if digits.len() != 32 {
        return None;
    }
    let nibble = |c: u8| match c {
        b'0'..=b'9' => Some(c - b'0'),
        b'a'..=b'f' => Some(c - b'a' + 10),
        _ => None,
    };
    let mut bytes = [0u8; 16];
    for (byte, pair) in bytes.iter_mut().zip(digits.chunks_exact(2)) {
        *byte = (nibble(pair[0])? << 4) | nibble(pair[1])?;
    }
    Some(bytes)
}

pub(super) fn to_hex(bytes: &[u8; 16]) -> String {
    use std::fmt::Write;
    bytes.iter().fold(String::with_capacity(32), |mut text, b| {
        let _ = write!(text, "{b:02x}");
        text
    })
}

/// What a blob's name follows from, beyond the title pipeline's key.
#[derive(Clone)]
struct Parts {
    /// The blobs' folder (adapter, driver and PIX mode).
    dir: Vec<u8>,
    /// [`PIPELINE_CODE`]: the translator, the host's description of a pipeline
    /// and the other sources a name follows from; with the executable's hash
    /// behind it where a manifest is for one executable ([`across_updates`]).
    code: String,
    /// The translation's settings ([`translation_settings`]); its sources
    /// are in [`Parts::code`].
    translation: [u8; 32],
    /// The screen effects left out (`crate::shader_cache::postfx_asked`):
    /// given by the settings file, not the environment, they change the
    /// translation of the programs they strip and drop their replacements.
    postfx: Strips,
    diagnostics: bool,
    /// The shader replacements (`crate::shader_replace::identity`).
    replacements: [u8; 32],
    /// What the static samplers' places in a name are this run
    /// (`super::samplers::identity`): the list's, none, or this run's own.
    samplers: &'static [u8],
    /// The loaded D3D12 runtime's modules: path and bytes.
    modules: [Vec<u8>; 2],
    /// The host adapter's vendor and device and its user-mode driver's
    /// version (`super::blobs::driver`): a driver update leaves both D3D12
    /// modules as they were, but the driver refuses every blob made by the
    /// one before (`D3D12_ERROR_DRIVER_VERSION_MISMATCH`). Zeros if unknown.
    driver: [u8; 16],
    /// The `LARP_` variables that may change a description.
    env: Vec<(Vec<u8>, Vec<u8>)>,
}

impl Parts {
    fn identity(&self) -> [u8; IDENTITY] {
        let mut hash = blake3::Hasher::new();
        let mut part = |bytes: &[u8]| {
            hash.update(&(bytes.len() as u64).to_le_bytes());
            hash.update(bytes);
        };
        part(VERSION);
        part(&self.dir);
        part(self.code.as_bytes());
        part(&self.translation);
        let postfx = self.postfx;
        part(&[postfx.vignette, postfx.gradient, postfx.dof, postfx.heat_haze].map(u8::from));
        part(&[u8::from(self.diagnostics)]);
        part(&self.replacements);
        part(self.samplers);
        for module in &self.modules {
            part(module);
        }
        part(&self.driver);
        part(&(self.env.len() as u64).to_le_bytes());
        for (key, value) in &self.env {
            part(key);
            part(value);
        }
        *hash.finalize().as_bytes()
    }
}

/// [`Parts::code`], `None` if the executable has to be read for it and cannot be.
fn code_now(across_updates: bool) -> Option<String> {
    if across_updates {
        return Some(PIPELINE_CODE.to_owned());
    }
    match exe_hash() {
        Ok(exe) => Some(format!("{PIPELINE_CODE} {}", blake3::Hash::from_bytes(exe).to_hex())),
        Err(e) => {
            tracing::warn!(error = %e, "pipeline warm manifest: off, the executable cannot be read");
            None
        }
    }
}

/// This run's identity, `None` (no manifest) without a host or [`code_now`].
fn identity_now(dir: &Path) -> Option<[u8; IDENTITY]> {
    let code = code_now(across_updates())?;
    // Key the same active shadow variant as the pipeline workers. Without a
    // selected adapter there is no reliable replacement identity to reuse.
    crate::host::host()?;
    let parts = Parts {
        dir: dir.as_os_str().as_encoded_bytes().to_vec(),
        code,
        translation: translation_settings(),
        // The settings file is read before the title runs (`larp_hle::settings::load`),
        // so before its first pipeline loads the manifest (`make::listed`).
        postfx: crate::shader_cache::postfx_asked(),
        diagnostics: cfg!(feature = "diagnostics"),
        replacements: crate::shader_replace::identity(),
        // After the host is made: its device primes the samplers.
        samplers: super::samplers::identity(),
        modules: [module("d3d12.dll"), module("D3D12Core.dll")],
        driver: super::blobs::driver().identity(),
        env: blob_env(std::env::vars_os()),
    };
    Some(parts.identity())
}

/// The settings a translation runs with, matching `crate::shader_cache::build`.
fn translation_settings() -> [u8; 32] {
    translation_settings_for(larp_shader::emit::host_float_bits())
}

fn translation_settings_for(float_bits: u32) -> [u8; 32] {
    let mut hash = blake3::Hasher::new();
    hash.update(&larp_shader::emit::loop_limit().to_le_bytes());
    crate::descriptor::host::probe_view_limit();
    hash.update(&larp_shader::emit::view_heap_limit().to_le_bytes());
    hash.update(&larp_shader::emit::view_title_limit().to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::host_uses_wave32())]);
    hash.update(&larp_shader::emit::host_max_wave().to_le_bytes());
    hash.update(&float_bits.to_le_bytes());
    hash.update(&[u8::from(larp_shader::emit::host_nvidia())]);
    hash.update(&[u8::from(larp_shader::emit::host_native_16bit())]);
    hash.update(&larp_shader::emit::shader_opt().to_le_bytes());
    hash.update(&(larp_shader::SWITCHES.len() as u64).to_le_bytes());
    for name in larp_shader::SWITCHES {
        hash.update(&(name.len() as u64).to_le_bytes());
        hash.update(name.as_bytes());
        match std::env::var_os(name) {
            Some(value) => {
                let value = value.as_encoded_bytes();
                hash.update(&[1]);
                hash.update(&(value.len() as u64).to_le_bytes());
                hash.update(value);
            }
            None => {
                hash.update(&[0]);
            }
        }
    }
    *hash.finalize().as_bytes()
}

fn exe_hash() -> io::Result<[u8; 32]> {
    let file = File::open(std::env::current_exe()?)?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(file)?;
    Ok(*hash.finalize().as_bytes())
}

/// The loaded module `name`: its path and the bytes of its file, or that it
/// is not loaded.
fn module(name: &str) -> Vec<u8> {
    use std::os::windows::ffi::OsStringExt;
    use windows_sys::Win32::System::LibraryLoader::{GetModuleFileNameW, GetModuleHandleW};
    const ROOM: usize = 32_768;
    let mut out = name.as_bytes().to_vec();
    let wide: Vec<u16> = name.encode_utf16().chain(Some(0)).collect();
    // SAFETY: a terminated name; no reference is taken.
    let handle = unsafe { GetModuleHandleW(wide.as_ptr()) };
    if handle.is_null() {
        out.extend_from_slice(b": not loaded");
        return out;
    }
    let mut path = vec![0u16; ROOM];
    // SAFETY: a module's handle and a buffer of the length given.
    let length = unsafe { GetModuleFileNameW(handle, path.as_mut_ptr(), ROOM as u32) } as usize;
    let Some(path) = path.get(..length).filter(|p| !p.is_empty() && p.len() < ROOM) else {
        out.extend_from_slice(b": no path");
        return out;
    };
    let path = PathBuf::from(OsString::from_wide(path));
    out.extend_from_slice(b": ");
    out.extend_from_slice(path.as_os_str().as_encoded_bytes());
    match module_bytes(&path) {
        Ok(identity) => {
            out.push(1);
            out.extend_from_slice(&identity);
        }
        Err(e) => {
            out.push(0);
            out.extend_from_slice(format!(" unreadable {:?}", e.kind()).as_bytes());
        }
    }
    out
}

/// The bytes of the file at `path`, hashed: a replaced module changes this
/// even when its size and modification time are put back.
fn module_bytes(path: &Path) -> std::io::Result<[u8; 32]> {
    let mut file = File::open(path)?;
    let mut hash = blake3::Hasher::new();
    hash.update_reader(&mut file)?;
    Ok(*hash.finalize().as_bytes())
}

/// Whether the variable `key` may change what a pipeline is described as.
fn affects_blobs(key: &OsStr) -> bool {
    let key = key.to_string_lossy().to_ascii_uppercase();
    key.starts_with("LARP_")
        && !RUNTIME_ONLY.contains(&key.as_str())
        && !RUNTIME_ONLY_PREFIXES.iter().any(|prefix| key.starts_with(prefix))
}

/// Those of `vars` that [`affects_blobs`], sorted by name and value.
fn blob_env(vars: impl Iterator<Item = (OsString, OsString)>) -> Vec<(Vec<u8>, Vec<u8>)> {
    let mut env: Vec<_> = vars
        .filter(|(key, _)| affects_blobs(key))
        .map(|(key, value)| (key.as_encoded_bytes().to_vec(), value.as_encoded_bytes().to_vec()))
        .collect();
    env.sort();
    env
}

#[cfg(test)]
mod tests;
