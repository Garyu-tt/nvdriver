//! Standalone experimental crate. Build with rustc --edition=2021 --test lib.rs.
#![no_std]
mod header;
pub use header::{header, Error, Header};
pub mod frame;
pub mod gemv;
pub mod mxfp4;
pub mod dictionary;
pub mod segment;
