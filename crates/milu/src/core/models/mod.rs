//! `milu models`: lists, downloads, imports, and inspects model packages.
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use colored::Colorize;
use nahpu_dl::{
    Architecture, DeviceKind, ImagePreprocessing, ModelManifest, PRETRAINED_MODELS,
    PretrainedImport, PretrainedModel, Task, WeightFormat,
};

use crate::cli::commands::models::{ImportArgs, ModelInfoArgs, PullArgs};
use crate::core::train::DEFAULT_MODEL_OUTPUT_DIR;
use crate::helper::progress::CliProgress;
use crate::helper::{common, files};

/// Prints the pretrained models that can be downloaded.
pub fn list_pretrained() {
    common::print_header("Pretrained models");
    for model in PRETRAINED_MODELS {
        log::info!("{:14} {}", model.id.bold(), model.description);
        log::info!("{:14} https://huggingface.co/{}", "", model.repo);
    }
    log::info!("\nDownload one with `milu models pull <id>`");
}

/// Downloads a pretrained model and writes a model package.
pub struct ModelPull<'a> {
    /// Pretrained model id
    pub id: &'a str,
    /// Package directory
    pub output_dir: PathBuf,
    /// Keep the ImageNet classifier
    pub keep_classifier: bool,
}

impl<'a> ModelPull<'a> {
    /// Builds the step from command line arguments.
    pub fn from_arg(args: &'a PullArgs) -> Self {
        let output_dir = args
            .output_dir
            .clone()
            .unwrap_or_else(|| Path::new(DEFAULT_MODEL_OUTPUT_DIR).join(&args.id));
        Self {
            id: &args.id,
            output_dir,
            keep_classifier: args.keep_classifier,
        }
    }

    /// Downloads the checkpoint and converts it.
    ///
    /// # Errors
    ///
    /// Returns an error for an unknown id, a failed download, or a failed conversion.
    pub fn pull(&self) -> Result<()> {
        common::print_header("Pretrained model download");
        let model = PretrainedModel::find(self.id)
            .with_context(|| format!("Unknown model `{}`; run `milu models list`", self.id))?;
        common::print_field("Model", model.description);
        common::print_field("Source", model.url());
        let device = DeviceKind::Cpu.to_device()?;
        let progress = CliProgress::new();
        let package = model
            .pull(&self.output_dir, self.keep_classifier, &device, &progress)
            .with_context(|| format!("Failed to pull {}", self.id))?;
        common::print_field("Task", format!("{:?}", package.manifest().task));
        common::print_field(
            "Model package",
            self.output_dir.display().to_string().green(),
        );
        Ok(())
    }
}

/// Converts a local checkpoint into a model package.
pub struct ModelImport<'a> {
    /// Checkpoint file
    pub weights: &'a Path,
    /// Architecture of the checkpoint
    pub architecture: Architecture,
    /// Model name
    pub name: &'a str,
    /// Package directory
    pub output_dir: &'a Path,
    /// Keep the ImageNet classifier
    pub keep_classifier: bool,
    /// Center crop fraction
    pub crop_fraction: f32,
}

impl<'a> ModelImport<'a> {
    /// Builds the step from command line arguments.
    pub fn from_arg(args: &'a ImportArgs) -> Self {
        Self {
            weights: &args.weights,
            architecture: args.arch.to_architecture(0),
            name: &args.name,
            output_dir: &args.output_dir,
            keep_classifier: args.keep_classifier,
            crop_fraction: args.crop_fraction,
        }
    }

    /// Reads the checkpoint and writes the package.
    ///
    /// # Errors
    ///
    /// Returns an error when the checkpoint is missing, unsupported, or does not match the
    /// architecture.
    pub fn import(&self) -> Result<()> {
        common::print_header("Checkpoint import");
        files::check_file_exists(self.weights)?;
        ensure!(
            (0.0..=1.0).contains(&self.crop_fraction) && self.crop_fraction > 0.0,
            "--crop-fraction must be in (0, 1]"
        );
        let mut import = PretrainedImport::new(self.architecture.clone(), self.weights)
            .with_name(self.name)
            .with_preprocessing(ImagePreprocessing {
                crop_fraction: self.crop_fraction,
                ..Default::default()
            });
        if self.keep_classifier {
            import = import.with_classifier(None);
        }
        let device = DeviceKind::Cpu.to_device()?;
        let mut model = import
            .import(&device)
            .with_context(|| format!("Failed to import {}", self.weights.display()))?;
        model.save(self.output_dir, WeightFormat::Burnpack)?;
        common::print_field("Checkpoint", self.weights.display());
        common::print_field("Task", format!("{:?}", model.manifest().task));
        common::print_field(
            "Model package",
            self.output_dir.display().to_string().green(),
        );
        Ok(())
    }
}

/// Prints what a model package contains.
pub struct ModelInfo<'a> {
    /// Model package directory
    pub model_dir: &'a Path,
}

impl<'a> ModelInfo<'a> {
    /// Builds the step from command line arguments.
    pub fn from_arg(args: &'a ModelInfoArgs) -> Self {
        Self {
            model_dir: &args.model,
        }
    }

    /// Reads the manifest and prints it.
    ///
    /// # Errors
    ///
    /// Returns an error when the manifest cannot be read.
    pub fn show(&self) -> Result<()> {
        common::print_header("Model package");
        files::check_dir_exists(self.model_dir)?;
        let manifest = ModelManifest::from_dir(self.model_dir)
            .with_context(|| format!("Failed to read {}", self.model_dir.display()))?;
        print_manifest(&manifest);
        Ok(())
    }
}

fn print_manifest(manifest: &ModelManifest) {
    common::print_field("Name", &manifest.name);
    common::print_field("Modality", format!("{:?}", manifest.modality));
    common::print_field("Task", format!("{:?}", manifest.task));
    common::print_field(
        "Architecture",
        describe_architecture(&manifest.architecture),
    );
    common::print_field("Embedding size", manifest.embedding_dim);
    if manifest.task == Task::Classification {
        common::print_field("Classes", manifest.labels.len());
        // Long label lists (such as ImageNet's) would flood the terminal.
        if manifest.labels.len() <= 20 {
            common::print_field("Labels", manifest.labels.join(", "));
        }
    }
    if let Some(tabular) = &manifest.preprocessing.tabular {
        common::print_field("Features", tabular.feature_names.join(", "));
    }
    if let Some(image) = &manifest.preprocessing.image {
        common::print_field(
            "Image input",
            format!("{0}x{0} px, crop {1}", image.size, image.crop_fraction),
        );
    }
    common::print_field(
        "Weights",
        format!("{} ({:?})", manifest.weights.file, manifest.weights.format),
    );
    common::print_field("nahpu_dl version", &manifest.nahpu_dl_version);
    if let Some(base) = &manifest.provenance.base_model {
        common::print_field("Base model", base);
    }
    if let Some(created) = &manifest.provenance.created {
        common::print_field("Created", created);
    }
    for (name, value) in &manifest.metrics {
        common::print_field(name, format!("{value:.4}"));
    }
}

fn describe_architecture(architecture: &Architecture) -> String {
    match architecture {
        Architecture::Mlp {
            input_dim,
            hidden,
            dropout,
        } => format!("MLP {input_dim} -> {hidden:?}, dropout {dropout}"),
        Architecture::ResNet { depth } => format!("ResNet-{depth}"),
        Architecture::MobileNetV2 => "MobileNetV2".to_string(),
    }
}
