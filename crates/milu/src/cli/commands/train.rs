//! `milu train` arguments.
use std::path::PathBuf;

use clap::{Args, Subcommand};
use nahpu_dl::DeviceKind;
use nahpu_dl::data::TaxonRank;

use crate::core::train::DEFAULT_MODEL_OUTPUT_DIR;
use crate::core::train::init::DEFAULT_CONFIG_NAME;
use crate::types::{ArchArg, TaskArg, WeightFormatArg};

/// `milu train` subcommands.
#[derive(Subcommand, Debug)]
pub enum TrainSubcommand {
    /// Write a training config to edit.
    #[command(name = "init", about = "Write a training config to edit")]
    Init(TrainInitArgs),
    /// Train from a config.
    #[command(name = "run", about = "Train from a config")]
    Run(TrainRunArgs),
}

/// Arguments of `milu train init`.
#[derive(Args, Debug)]
pub struct TrainInitArgs {
    /// Training data.
    #[arg(
        short,
        long,
        help = "CSV/TSV table, image folder (one sub-directory per class), or extracted NAHPU data package"
    )]
    pub input: PathBuf,
    /// Column to predict, for tables.
    #[arg(short, long, help = "Column to predict in a table")]
    pub target: Option<String>,
    /// Column with sample identifiers, for tables.
    #[arg(long, help = "Column with sample identifiers in a table")]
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
    /// Architecture for a new model; ignored with --base-model.
    #[arg(
        long,
        value_enum,
        help = "Architecture for a new model [default: mlp for tables, resnet18 for images]"
    )]
    pub arch: Option<ArchArg>,
    /// Input image size in pixels.
    #[arg(
        long,
        help = "Input image size in pixels [default: 224, or the base model's]"
    )]
    pub image_size: Option<u32>,
    /// Learning task.
    #[arg(long, value_enum, default_value_t = TaskArg::Classification, help = "Learning task")]
    pub task: TaskArg,
    /// Model package to fine-tune instead of training from scratch.
    #[arg(
        long,
        help = "Model package to fine-tune instead of training from scratch"
    )]
    pub base_model: Option<PathBuf>,
    /// Model name.
    #[arg(short, long, default_value = "model", help = "Model name")]
    pub name: String,
    /// Where to write the config.
    #[arg(short, long, default_value = DEFAULT_CONFIG_NAME, help = "Where to write the config")]
    pub config: PathBuf,
    /// Replace an existing config.
    #[arg(long, help = "Replace an existing config")]
    pub overwrite: bool,
}

/// Arguments of `milu train run`.
#[derive(Args, Debug)]
pub struct TrainRunArgs {
    /// Training config.
    #[arg(short, long, default_value = DEFAULT_CONFIG_NAME, help = "Training config")]
    pub config: PathBuf,
    /// Parent directory for the model package.
    #[arg(short, long, default_value = DEFAULT_MODEL_OUTPUT_DIR, help = "Parent directory for the model package")]
    pub output_dir: PathBuf,
    /// Weight formats to write; overrides the config.
    #[arg(
        long,
        value_enum,
        value_delimiter = ',',
        help = "Weight formats to write; overrides the config"
    )]
    pub formats: Vec<WeightFormatArg>,
    /// Compute device.
    #[arg(
        long,
        default_value = "cpu",
        help = "Compute device: cpu, gpu, cuda, or cuda:N"
    )]
    pub device: DeviceKind,
}
