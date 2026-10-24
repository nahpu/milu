//! `milu test` arguments.
use clap::Args;

use super::common::{DataArgs, ModelArgs, OutputArgs};

/// Arguments of `milu test`.
#[derive(Args, Debug)]
pub struct TestArgs {
    /// Model and device.
    #[command(flatten)]
    pub model: ModelArgs,
    /// Labeled data.
    #[command(flatten)]
    pub data: DataArgs,
    /// Column with the true labels or values, for tables.
    #[arg(short, long, help = "Column with the true labels or values in a table")]
    pub target: Option<String>,
    /// The `k` of top-k accuracy.
    #[arg(long, default_value_t = nahpu_dl::DEFAULT_TOP_K, help = "The k of top-k accuracy")]
    pub top_k: usize,
    /// Write the summary metrics into the model manifest.
    #[arg(long, help = "Write the summary metrics into the model manifest")]
    pub update_manifest: bool,
    /// Output directory.
    #[command(flatten)]
    pub output: OutputArgs,
}
