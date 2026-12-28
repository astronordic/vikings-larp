//! The title's ray tracing on host structures, and its raw shadows and reflections.

pub mod bvh;
pub(crate) mod raw_shadows;
pub(crate) mod rrdecode;
pub(crate) mod rrhit;
// Beer RR (`LARP_RR_RAW_TITLE=beer`, off by default): driven by the draw path and
// the DLSS evaluate. The surface guide layers and the hooks/full title modes are
// not wired in Tequila, so parts of the module stay unused.
pub mod rrraw;
pub(crate) mod rt;
