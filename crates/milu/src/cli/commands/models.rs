//! `milu models` arguments.
use std::path::PathBuf;

use clap::{Args, Subcommand};

use crate::types::ArchArg;

/// `milu models` subcommands.
#[derive(Subcommand, Debug)]
pub enum ModelsSubcommand {
    /// List pretrained models available for download.
    #[command(name = "list", about = "List pretrained models available for download")]
    List,
    /// Download a pretrained model as a model package.
    #[command(
        name = "pull",
        about = "Download a pretrained model as a model package"
    )]
    Pull(PullArgs),
    /// Turn a torchvision or timm checkpoint into a model package.
    #[command(
        name = "import",
        about = "Turn a torchvision or timm checkpoint into a model package"
    )]
    Import(ImportArgs),
    /// Show what a model package contains.
    #[command(name = "info", about = "Show what a model package contains")]
    Info(ModelInfoArgs),
}

/// Arguments of `milu models pull`.
#[derive(Args, Debug)]
pub struct PullArgs {
    /// Pretrained model id from `milu models list`.
    #[arg(help = "Pretrained model id from `milu models list`")]
    pub id: String,
    /// Package directory; defaults to `out_models/<id>`.
    #[arg(short, long, help = "Package directory [default: out_models/<id>]")]
    pub output_dir: Option<PathBuf>,
    /// Keep the ImageNet classifier instead of producing an embedding model.
    #[arg(
        long,
        help = "Keep the ImageNet classifier instead of producing an embedding model"
    )]
    pub keep_classifier: bool,
}

/// Arguments of `milu models import`.
#[derive(Args, Debug)]
pub struct ImportArgs {
    /// Checkpoint file: .safetensors, .pth, .pt, or .bin.
    #[arg(
        short,
        long,
        help = "Checkpoint file: .safetensors, .pth, .pt, or .bin"
    )]
    pub weights: PathBuf,
    /// Architecture of the checkpoint.
    #[arg(long, value_enum, help = "Architecture of the checkpoint")]
    pub arch: ArchArg,
    /// Model name.
    #[arg(short, long, default_value = "pretrained", help = "Model name")]
    pub name: String,
    /// Package directory.
    #[arg(short, long, help = "Package directory")]
    pub output_dir: PathBuf,
    /// Keep the ImageNet classifier instead of producing an embedding model.
    #[arg(
        long,
        help = "Keep the ImageNet classifier instead of producing an embedding model"
    )]
    pub keep_classifier: bool,
    /// Center crop fraction the checkpoint was evaluated with.
    #[arg(
        long,
        default_value_t = 0.875,
        help = "Center crop fraction the checkpoint was evaluated with"
    )]
    pub crop_fraction: f32,
}

/// Arguments of `milu models info`.
#[derive(Args, Debug)]
pub struct ModelInfoArgs {
    /// Model package directory.
    #[arg(short, long, help = "Model package directory")]
    pub model: PathBuf,
}
