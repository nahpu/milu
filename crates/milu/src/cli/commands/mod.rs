//! Command line arguments and subcommands.
pub mod common;
pub mod convert;
pub mod embed;
pub mod infer;
pub mod models;
pub mod test;
pub mod train;

use std::path::PathBuf;

use clap::{Parser, Subcommand, crate_authors, crate_description, crate_name, crate_version};

use convert::ConvertArgs;
use embed::EmbedArgs;
use infer::InferArgs;
use models::ModelsSubcommand;
use test::TestArgs;
use train::TrainSubcommand;

/// Top-level command line arguments.
#[derive(Parser, Debug)]
#[command(name = crate_name!(), version = crate_version!(), about = crate_description!(), author = crate_authors!())]
pub struct MiluCli {
    /// The subcommand to run.
    #[command(subcommand)]
    pub sub_cmd: MiluSubcommand,
    /// Directory for the log file.
    #[arg(
        long,
        default_value = "logs",
        global = true,
        help = "Directory for the log file"
    )]
    pub log_dir: PathBuf,
    /// Prefix of the log file name.
    #[arg(
        long,
        default_value = "milu",
        global = true,
        help = "Prefix of the log file name"
    )]
    pub log_prefix: String,
}

/// milu subcommands.
#[derive(Subcommand, Debug)]
pub enum MiluSubcommand {
    /// Fine-tune or train a model.
    #[command(subcommand, name = "train", about = "Fine-tune or train a model")]
    Train(TrainSubcommand),
    /// Evaluate a model on labeled data.
    #[command(name = "test", about = "Evaluate a model on labeled data")]
    Test(TestArgs),
    /// Predict labels or values.
    #[command(name = "infer", about = "Predict labels or values")]
    Infer(InferArgs),
    /// Extract embeddings.
    #[command(name = "embed", about = "Extract embeddings")]
    Embed(EmbedArgs),
    /// Inspect model packages.
    #[command(subcommand, name = "models", about = "Inspect model packages")]
    Models(ModelsSubcommand),
    /// Convert model weights to another format.
    #[command(name = "convert", about = "Convert model weights to another format")]
    Convert(ConvertArgs),
}
