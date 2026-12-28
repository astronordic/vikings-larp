//! Host copies of the title's textures, their streaming, views and samplers.

pub(crate) mod coldtargets;
pub(crate) mod depthahead;
pub(crate) mod detile_gpu;
pub(crate) mod formatviews;
pub(crate) mod keptagain;
pub(crate) mod mip_bias;
/// Streamed mip levels on the card, under handles (in the title's memory's place).
pub mod mips;
pub(crate) mod sampler;
pub mod texevents;
pub(crate) mod texture;
pub mod texture_policy;
pub(crate) mod untile_sw4kb;
