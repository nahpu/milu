//! Arguments shared by several subcommands.
use std::path::PathBuf;

use clap::Args;
use nahpu_dl::DeviceKind;

/// Default directory for test, inference, and embedding results.
pub const DEFAULT_RESULTS_DIR: &str = "milu_results";

/// Model and device selection.
#[derive(Args, Debug, Clone)]
pub struct ModelArgs {
    /// Model package directory.
    #[arg(short, long, help = "Model package directory")]
    pub model: PathBuf,
    /// Compute device.
    #[arg(
        long,
        default_value = "cpu",
        help = "Compute device: cpu, gpu, cuda, or cuda:N"
    )]
    pub device: DeviceKind,
    /// Samples per batch.
    #[arg(long, default_value_t = nahpu_dl::DEFAULT_BATCH_SIZE, help = "Samples per batch")]
    pub batch_size: usize,
}

/// Tabular input data.
#[derive(Args, Debug, Clone)]
pub struct DataArgs {
    /// CSV or TSV file with a header row.
    #[arg(short, long, help = "CSV or TSV file with a header row")]
    pub input: PathBuf,
    /// Column with sample identifiers.
    #[arg(
        long,
        help = "Column with sample identifiers; rows are numbered if unset"
    )]
    pub id_column: Option<String>,
}

/// Output location.
#[derive(Args, Debug, Clone)]
pub struct OutputArgs {
    /// Output directory.
    #[arg(short, long, default_value = DEFAULT_RESULTS_DIR, help = "Output directory")]
    pub output_dir: PathBuf,
}
