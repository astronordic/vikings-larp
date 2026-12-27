//! Offline conversion of the user's game data into host formats.
//!
//! Everything here runs on the user's machine, reads the user's files and
//! writes into the user's cache. Nothing produced here is ever committed:
//! derived data is still game data.
//!
//! A conversion is deterministic: bytes in, bytes out. Results are stored in
//! a content-addressed [`Cache`] keyed by converter id, converter version and
//! input bytes, so re-running the pipeline after a game update or a converter
//! fix only redoes what changed.

mod cache;
pub mod packfile;

pub use cache::{Cache, CacheKey};
