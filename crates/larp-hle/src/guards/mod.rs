//! Guards against faults in the title's own code.

// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later): guards freed composite child
// entities against null-vtable dereferences (`LARP_CHILD_GUARD=0` disables).
pub mod crashguard;
// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later): stops the title's 16-bit record-set
// cap truncation from writing below its buffer (`LARP_RECSET_GUARD=1|report|0`).
pub mod recguard;
pub mod repairguard;
// Ported from larpcity/larp v1.3.0 (#3179): rescues the title's spatial audio setup when the
// default endpoint refuses it, which otherwise leaves the game silent.
pub mod spatial_fallback;
