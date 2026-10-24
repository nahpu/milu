//! `milu models` arguments.
use std::path::PathBuf;

use clap::{Args, Subcommand};

/// `milu models` subcommands.
#[derive(Subcommand, Debug)]
pub enum ModelsSubcommand {
    /// Show what a model package contains.
    #[command(name = "info", about = "Show what a model package contains")]
    Info(ModelInfoArgs),
}

/// Arguments of `milu models info`.
#[derive(Args, Debug)]
pub struct ModelInfoArgs {
    /// Model package directory.
    #[arg(short, long, help = "Model package directory")]
    pub model: PathBuf,
}
