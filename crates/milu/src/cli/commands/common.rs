//! Arguments shared by several subcommands.
use std::path::PathBuf;

use clap::Args;
use nahpu_dl::DeviceKind;
use nahpu_dl::data::TaxonRank;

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

/// Input data: a CSV or TSV table, images, or an extracted NAHPU data package.
#[derive(Args, Debug, Clone)]
pub struct DataArgs {
    /// Input data.
    #[arg(
        short,
        long,
        help = "CSV/TSV table, image file, image directory, or extracted NAHPU data package"
    )]
    pub input: PathBuf,
    /// Column with sample identifiers, for tables.
    #[arg(
        long,
        help = "Column with sample identifiers in a table; rows are numbered if unset"
    )]
    pub id_column: Option<String>,
    /// Taxon rank used as the label, for NAHPU data packages.
    #[arg(
        long,
        default_value = "species",
        help = "Taxon rank used as the label in a NAHPU data package"
    )]
    pub rank: TaxonRank,
    /// Only use media of this category, for NAHPU data packages.
    #[arg(long, help = "Only use media of this category in a NAHPU data package")]
    pub media_category: Option<String>,
}

/// Output location.
#[derive(Args, Debug, Clone)]
pub struct OutputArgs {
    /// Output directory.
    #[arg(short, long, default_value = DEFAULT_RESULTS_DIR, help = "Output directory")]
    pub output_dir: PathBuf,
}
