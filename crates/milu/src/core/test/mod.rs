//! `milu test`: evaluates a model on labeled data.
use std::path::Path;

use anyhow::{Context, Result};
use nahpu_dl::{DeviceKind, DlModel, Evaluator};

use crate::cli::commands::test::TestArgs;
use crate::helper::progress::CliProgress;
use crate::helper::{common, data, files};

pub mod reports;

use reports::EvaluationReport;

/// Evaluates a model package against labeled data.
pub struct ModelEvaluation<'a> {
    /// Model package directory
    pub model_dir: &'a Path,
    /// Labeled data file
    pub input: &'a Path,
    /// Column with sample identifiers
    pub id_column: Option<&'a str>,
    /// Column with the true labels or values
    pub target: &'a str,
    /// Compute device
    pub device: DeviceKind,
    /// Samples per batch
    pub batch_size: usize,
    /// The `k` of top-k accuracy
    pub top_k: usize,
    /// Write the summary metrics into the model manifest
    pub update_manifest: bool,
    /// Output directory
    pub output_dir: &'a Path,
}

impl<'a> ModelEvaluation<'a> {
    /// Builds the step from command line arguments.
    pub fn from_arg(args: &'a TestArgs) -> Self {
        Self {
            model_dir: &args.model.model,
            input: &args.data.input,
            id_column: args.data.id_column.as_deref(),
            target: &args.target,
            device: args.model.device,
            batch_size: args.model.batch_size,
            top_k: args.top_k,
            update_manifest: args.update_manifest,
            output_dir: &args.output.output_dir,
        }
    }

    /// Loads the model and data, evaluates, and writes the reports.
    ///
    /// # Errors
    ///
    /// Returns an error when the model or data cannot be read, or the reports cannot be
    /// written.
    pub fn evaluate(&self) -> Result<()> {
        common::print_header("Model evaluation");
        files::check_dir_exists(self.model_dir)?;
        let device = self.device.to_device()?;
        let mut model = DlModel::load(self.model_dir, &device)
            .with_context(|| format!("Failed to load {}", self.model_dir.display()))?;
        let dataset =
            data::read_labeled(model.manifest(), self.input, self.id_column, self.target)?;
        self.log_inputs(&model, dataset.len());
        let progress = CliProgress::new();
        let report = Evaluator::new(&model)
            .with_batch_size(self.batch_size)
            .with_top_k(self.top_k)
            .with_progress(&progress)
            .evaluate(&dataset)
            .context("Evaluation failed")?;
        files::create_dir(self.output_dir)?;
        EvaluationReport::new(&report, &model.manifest().name, self.output_dir).report()?;
        if self.update_manifest {
            model.manifest_mut().metrics = report.summary();
            model.manifest().write_to_dir(self.model_dir)?;
            log::info!("Updated the metrics in {}", self.model_dir.display());
        }
        Ok(())
    }

    fn log_inputs(&self, model: &DlModel, n_samples: usize) {
        common::print_field("Model", self.model_dir.display());
        common::print_field("Data", self.input.display());
        common::print_field("Samples", n_samples);
        common::print_field("Task", format!("{:?}", model.manifest().task));
        common::print_field("Device", self.device);
        log::info!("");
    }
}
