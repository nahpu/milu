//! milu: deep learning training tools for NAHPU.
//!
//! The library holds the command line interface and the workflow runners behind it. Model
//! code, data loading, and weight storage come from the `nahpu_dl` crate of the NAHPU API.
pub mod cli;
pub mod core;
pub mod helper;
pub mod types;
