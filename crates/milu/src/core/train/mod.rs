//! `milu train run`: fine-tunes or trains a model from a config.
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use nahpu_dl::data::TabularCsv;
use nahpu_dl::{
    Architecture, DeviceKind, FineTuneOutcome, FineTuner, LabeledDataset, WeightFormat,
};

use crate::cli::commands::train::TrainRunArgs;
use crate::helper::progress::CliProgress;
use crate::helper::{common, files};

pub mod configs;
pub mod init;
pub mod reports;

use configs::TrainConfig;
use reports::TrainingReport;

/// Default parent directory for trained model packages.
pub const DEFAULT_MODEL_OUTPUT_DIR: &str = "out_models";

/// Trains a model from a config file.
pub struct ModelTraining<'a> {
    /// Path to the training config file
    pub config_path: PathBuf,
    /// Parent output directory
    pub output_dir: &'a Path,
    /// Weight formats that override the config; empty keeps the config's
    pub formats: Vec<WeightFormat>,
    /// Compute device
    pub device: DeviceKind,
}

impl<'a> ModelTraining<'a> {
    /// Creates the step.
    pub fn new<P: AsRef<Path>>(config_path: P, output_dir: &'a Path, device: DeviceKind) -> Self {
        Self {
            config_path: config_path.as_ref().to_path_buf(),
            output_dir,
            formats: Vec::new(),
            device,
        }
    }

    /// Builds the step from command line arguments.
    pub fn from_arg(args: &'a TrainRunArgs) -> Self {
        Self {
            config_path: args.config.clone(),
            output_dir: &args.output_dir,
            formats: args.formats.iter().map(|f| f.to_weight_format()).collect(),
            device: args.device,
        }
    }

    /// Reads the config and data, trains, saves the model packages, and reports.
    ///
    /// # Errors
    ///
    /// Returns an error when the config or data is invalid, training fails, or the outputs
    /// cannot be written.
    pub fn train(&self) -> Result<()> {
        common::print_header("Model training");
        let mut config = self.parse_config()?;
        let dataset = self.read_dataset(&config)?;
        align_input_dim(&mut config, &dataset);
        self.log_inputs(&config, &dataset);
        let device = self.device.to_device()?;
        let progress = CliProgress::new();
        let mut outcome = FineTuner::new(config.model.clone())
            .with_progress(&progress)
            .fine_tune(&dataset, &device)
            .context("Training failed")?;
        let packages = self.save_packages(&config, &mut outcome)?;
        TrainingReport::new(&outcome, &packages).report()
    }

    fn parse_config(&self) -> Result<TrainConfig> {
        files::check_file_exists(&self.config_path)?;
        let mut config = TrainConfig::from_path(&self.config_path)?;
        if !self.formats.is_empty() {
            config.output.formats = self.formats.clone();
        }
        ensure!(
            !config.output.formats.is_empty(),
            "Set at least one weight format in [output] formats"
        );
        ensure!(
            !config.output.formats.contains(&WeightFormat::Onnx),
            "ONNX export is not supported yet; use burnpack or safetensors"
        );
        Ok(config)
    }

    fn read_dataset(&self, config: &TrainConfig) -> Result<LabeledDataset> {
        let dataset_config = &config.dataset;
        files::check_file_exists(&dataset_config.path)?;
        let mut reader = TabularCsv::new(&dataset_config.path)
            .with_delimiter(files::detect_delimiter(&dataset_config.path))
            .with_target_column(&dataset_config.target_column);
        if let Some(id) = &dataset_config.id_column {
            reader = reader.with_id_column(id);
        }
        if let Some(features) = &dataset_config.feature_columns {
            reader = reader.with_feature_columns(features.clone());
        }
        let dataset = reader
            .read_labeled(config.model.task)
            .with_context(|| format!("Failed to read {}", dataset_config.path.display()))?;
        if dataset.skipped_rows > 0 {
            log::warn!(
                "Skipped {} rows with no `{}` value",
                dataset.skipped_rows,
                dataset_config.target_column
            );
        }
        Ok(dataset)
    }

    fn log_inputs(&self, config: &TrainConfig, dataset: &LabeledDataset) {
        let model = &config.model;
        common::print_field("Config", self.config_path.display());
        common::print_field("Data", config.dataset.path.display());
        common::print_field("Samples", dataset.len());
        common::print_field("Features", dataset.feature_names.len());
        common::print_field("Task", format!("{:?}", model.task));
        if let Some(base) = &model.base_model {
            common::print_field("Base model", base.display());
        }
        common::print_field("Strategy", format!("{:?}", model.strategy));
        common::print_field("Max epochs", model.epochs);
        common::print_field("Device", self.device);
        log::info!("");
    }

    /// Saves one package per format: the first in `<output>/<name>`, the others in
    /// `<output>/<name>_<format>`.
    fn save_packages(
        &self,
        config: &TrainConfig,
        outcome: &mut FineTuneOutcome,
    ) -> Result<Vec<PathBuf>> {
        let name = &config.model.name;
        outcome.model.manifest_mut().provenance.dataset =
            Some(config.dataset.path.display().to_string());
        outcome.model.manifest_mut().provenance.created = Some(common::timestamp());
        config
            .output
            .formats
            .iter()
            .enumerate()
            .map(|(i, &format)| {
                let dir_name = match i {
                    0 => name.clone(),
                    _ => format!("{name}_{}", format.extension()),
                };
                let dir = self.output_dir.join(dir_name);
                outcome
                    .model
                    .save(&dir, format)
                    .with_context(|| format!("Failed to save {}", dir.display()))?;
                Ok(dir)
            })
            .collect()
    }
}

/// Matches the MLP input size to the feature count, which changes when features are edited.
fn align_input_dim(config: &mut TrainConfig, dataset: &LabeledDataset) {
    if let Some(Architecture::Mlp { input_dim, .. }) = &mut config.model.architecture {
        let n_features = dataset.feature_names.len();
        if *input_dim != n_features {
            log::warn!(
                "Setting MLP input_dim from {input_dim} to {n_features} to match the features"
            );
            *input_dim = n_features;
        }
    }
}
