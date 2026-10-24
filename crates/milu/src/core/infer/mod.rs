//! `milu infer`: predicts labels or values.
use std::path::Path;

use anyhow::{Context, Result};
use nahpu_dl::{DeviceKind, DlModel, Predictor};

use crate::cli::commands::infer::InferArgs;
use crate::helper::data::DataSource;
use crate::helper::progress::CliProgress;
use crate::helper::{common, files};
use crate::types::PredictionFormat;

pub mod writer;

use writer::PredictionWriter;

/// Runs a model on unlabeled data and writes the predictions.
pub struct ModelInference<'a> {
    /// Model package directory
    pub model_dir: &'a Path,
    /// Input data
    pub data: DataSource<'a>,
    /// Compute device
    pub device: DeviceKind,
    /// Samples per batch
    pub batch_size: usize,
    /// Ranked labels per sample
    pub top_k: usize,
    /// Output file format
    pub format: PredictionFormat,
    /// Output directory
    pub output_dir: &'a Path,
}

impl<'a> ModelInference<'a> {
    /// Builds the step from command line arguments.
    pub fn from_arg(args: &'a InferArgs) -> Self {
        Self {
            model_dir: &args.model.model,
            data: DataSource::from_arg(&args.data),
            device: args.model.device,
            batch_size: args.model.batch_size,
            top_k: args.top_k,
            format: args.format,
            output_dir: &args.output.output_dir,
        }
    }

    /// Loads the model and data, predicts, and writes the results.
    ///
    /// # Errors
    ///
    /// Returns an error when the model or data cannot be read, or the output cannot be
    /// written.
    pub fn infer(&self) -> Result<()> {
        common::print_header("Model inference");
        files::check_dir_exists(self.model_dir)?;
        let device = self.device.to_device()?;
        let model = DlModel::load(self.model_dir, &device)
            .with_context(|| format!("Failed to load {}", self.model_dir.display()))?;
        let samples = self
            .data
            .read_samples(model.manifest())
            .with_context(|| format!("Failed to read {}", self.data.input.display()))?;
        common::print_field("Model", self.model_dir.display());
        common::print_field("Data", self.data.input.display());
        common::print_field("Samples", samples.len());
        common::print_field("Device", self.device);
        let progress = CliProgress::new();
        let predictions = Predictor::new(&model)
            .with_batch_size(self.batch_size)
            .with_top_k(self.top_k)
            .with_progress(&progress)
            .predict(&samples)
            .context("Prediction failed")?;
        files::create_dir(self.output_dir)?;
        let path = PredictionWriter::new(&predictions, self.output_dir, &model.manifest().name)
            .write(self.format)?;
        common::print_field("Output", path.display());
        Ok(())
    }
}
