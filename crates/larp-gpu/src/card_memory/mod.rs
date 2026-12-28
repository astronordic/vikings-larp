//! The card's memory: its budget, and the heaps and slabs copies are cut from.

pub(crate) mod card_pool;
pub mod cardmem;
pub(crate) mod copyslab;
pub(crate) mod depthmem;
pub(crate) mod directslab;
pub(crate) mod heaps;
pub(crate) mod hostmem;
pub(crate) mod ownedslab;
pub(crate) mod poolheap;
pub(crate) mod ramtrim;
pub(crate) mod refill;
pub(crate) mod residency;
pub(crate) mod sparse;
pub(crate) mod staging;
pub(crate) mod texheap;
pub(crate) mod texslab;
