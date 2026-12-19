//! Clean-room, MIT-licensed inference implementation of a DeFormer-style
//! 12-stem music source separator, written only from `spec/SPEC.md`.
//!
//! No trained weights exist for this implementation; Meta's checkpoints are
//! not supported. [`DeFormer::random`] gives a runnable randomly initialised model.

#![allow(clippy::needless_range_loop)] // index-heavy numeric kernels read clearer with explicit indices

pub mod config;
#[cfg(feature = "gpu")]
pub mod gpu;
pub mod model;
pub mod ops;
pub mod separator;
pub mod stft;
pub mod wav;
pub mod weights;

pub use config::{Config, Variant, STEMS};
pub use model::{DeFormer, DebugFlags, Tensor};
pub use separator::{fold4, overlap_add, separate, ChunkModel, SeparateError};
