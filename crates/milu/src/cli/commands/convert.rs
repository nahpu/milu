//! `milu convert` arguments.
use std::path::PathBuf;

use clap::Args;

use crate::types::WeightFormatArg;

/// Arguments of `milu convert`.
#[derive(Args, Debug)]
pub struct ConvertArgs {
    /// Model package to convert.
    #[arg(short, long, help = "Model package to convert")]
    pub model: PathBuf,
    /// Target weight format.
    #[arg(long, value_enum, help = "Target weight format")]
    pub to: WeightFormatArg,
    /// Output package directory.
    #[arg(short, long, help = "Output package directory")]
    pub output_dir: PathBuf,
}
