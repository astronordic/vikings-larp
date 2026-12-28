//! The title's ray-tracing settings and its raw reflections.

// Adapted from larp-more-better v0.8.1 (Beer, GPL-3.0-or-later): `LARP_RR_RAW_TITLE=beer` boot
// arm for raw reflections under DLSS RR (off by default; every refusal leaves the stock path).
pub mod rrtitle;
// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later): always-on Q3 ray-tracing guards (NaN
// roughness/remap vectors, SR_UPSCALE/GI tier sync, SR_DESTROY double free) and opt-in RT tuning.
pub mod rtultra;
