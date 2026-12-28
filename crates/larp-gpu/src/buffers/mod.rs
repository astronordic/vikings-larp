//! Host copies of the title's buffers and the descriptor tables that name them.

pub(crate) mod bufahead;
pub(crate) mod bufobj;
pub(crate) mod byteviews;
pub mod copyback;
pub(crate) mod fillclose;
pub(crate) mod hairtables;
pub(crate) mod halves;
pub(crate) mod heapahead;
pub mod heapfeed;
pub(crate) mod shadow;
/// The title's freed view slots, held back from its pool while lists in flight can name them.
pub mod slotfree;
pub mod tablefill;
