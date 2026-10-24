//! `milu train` arguments.
use std::path::PathBuf;

use clap::{Args, Subcommand};
use nahpu_dl::DeviceKind;

use crate::core::train::DEFAULT_MODEL_OUTPUT_DIR;
use crate::core::train::init::DEFAULT_CONFIG_NAME;
use crate::types::{TaskArg, WeightFormatArg};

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
    #[arg(short, long, help = "Training CSV or TSV file")]
    pub input: PathBuf,
    /// Column to predict.
    #[arg(short, long, help = "Column to predict")]
    pub target: String,
    /// Column with sample identifiers.
    #[arg(long, help = "Column with sample identifiers")]
    pub id_column: Option<String>,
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
