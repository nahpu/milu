//! `milu embed` arguments.
use clap::Args;

use super::common::{DataArgs, ModelArgs, OutputArgs};
use crate::types::EmbeddingFormat;

/// Arguments of `milu embed`.
#[derive(Args, Debug)]
pub struct EmbedArgs {
    /// Model and device.
    #[command(flatten)]
    pub model: ModelArgs,
    /// Input data.
    #[command(flatten)]
    pub data: DataArgs,
    /// Keep raw vectors instead of scaling them to unit length.
    #[arg(long, help = "Keep raw vectors instead of scaling them to unit length")]
    pub no_normalize: bool,
    /// Output file format.
    #[arg(long, value_enum, default_value_t = EmbeddingFormat::Csv, help = "Output file format")]
    pub format: EmbeddingFormat,
    /// Output directory.
    #[command(flatten)]
    pub output: OutputArgs,
}
