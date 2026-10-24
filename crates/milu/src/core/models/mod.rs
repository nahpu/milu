//! `milu models`: inspects model packages.
use std::path::Path;

use anyhow::{Context, Result};
use nahpu_dl::{Architecture, ModelManifest, Task};

use crate::cli::commands::models::ModelInfoArgs;
use crate::helper::{common, files};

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
        common::print_field("Labels", manifest.labels.join(", "));
    }
    if let Some(tabular) = &manifest.preprocessing.tabular {
        common::print_field("Features", tabular.feature_names.join(", "));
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
    }
}
