//! `milu infer` arguments.
use clap::Args;

use super::common::{DataArgs, ModelArgs, OutputArgs};
use crate::types::PredictionFormat;

/// Arguments of `milu infer`.
#[derive(Args, Debug)]
pub struct InferArgs {
    /// Model and device.
    #[command(flatten)]
    pub model: ModelArgs,
    /// Input data.
    #[command(flatten)]
    pub data: DataArgs,
    /// Number of ranked labels per sample.
    #[arg(long, default_value_t = nahpu_dl::DEFAULT_TOP_K, help = "Number of ranked labels per sample")]
    pub top_k: usize,
    /// Output file format.
    #[arg(long, value_enum, default_value_t = PredictionFormat::Csv, help = "Output file format")]
    pub format: PredictionFormat,
    /// Output directory.
    #[command(flatten)]
    pub output: OutputArgs,
}
