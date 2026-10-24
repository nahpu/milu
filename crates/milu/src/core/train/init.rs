//! `milu train init`: writes a training config to edit.
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};
use nahpu_dl::{Architecture, FineTuneConfig, FineTuneStrategy};

use super::configs::{DatasetConfig, OutputConfig, TrainConfig};
use crate::cli::commands::train::TrainInitArgs;
use crate::helper::{common, files};
use crate::types::TaskArg;

/// Default training config file name.
pub const DEFAULT_CONFIG_NAME: &str = "milu_train.toml";

/// Default hidden layer widths for a new tabular model.
const DEFAULT_HIDDEN: [usize; 2] = [64, 32];

/// Default dropout for a new tabular model.
const DEFAULT_DROPOUT: f64 = 0.1;

/// Writes a training config from a data file.
pub struct TrainInit<'a> {
    /// Training data
    pub input: &'a Path,
    /// Column to predict
    pub target: &'a str,
    /// Column with sample identifiers
    pub id_column: Option<&'a str>,
    /// Learning task
    pub task: TaskArg,
    /// Model package to fine-tune
    pub base_model: Option<&'a Path>,
    /// Model name
    pub name: &'a str,
    /// Config path to write
    pub config_path: PathBuf,
    /// Replace an existing config
    pub overwrite: bool,
}

impl<'a> TrainInit<'a> {
    /// Builds the step from command line arguments.
    pub fn from_arg(args: &'a TrainInitArgs) -> Self {
        Self {
            input: &args.input,
            target: &args.target,
            id_column: args.id_column.as_deref(),
            task: args.task,
            base_model: args.base_model.as_deref(),
            name: &args.name,
            config_path: args.config.clone(),
            overwrite: args.overwrite,
        }
    }

    /// Reads the data header and writes the config.
    ///
    /// # Errors
    ///
    /// Returns an error when the data cannot be read, the target column is missing, or the
    /// config exists and `overwrite` is off.
    pub fn init(&self) -> Result<()> {
        common::print_header("Training config");
        self.check_paths()?;
        let features = self.read_features()?;
        let config = self.build_config(features);
        config.write(&self.config_path)?;
        self.print_summary(&config);
        Ok(())
    }

    fn check_paths(&self) -> Result<()> {
        files::check_file_exists(self.input)?;
        if let Some(base) = self.base_model {
            files::check_dir_exists(base)?;
        }
        ensure!(
            self.overwrite || !self.config_path.exists(),
            "{} exists; pass --overwrite to replace it",
            self.config_path.display()
        );
        Ok(())
    }

    /// Feature columns: every header except the id and target columns.
    fn read_features(&self) -> Result<Vec<String>> {
        let mut reader = csv::ReaderBuilder::new()
            .delimiter(files::detect_delimiter(self.input))
            .trim(csv::Trim::All)
            .from_path(self.input)
            .with_context(|| format!("Failed to read {}", self.input.display()))?;
        let headers = reader
            .headers()
            .with_context(|| format!("Failed to read the header of {}", self.input.display()))?;
        ensure!(
            headers.iter().any(|h| h == self.target),
            "Column `{}` not found in {}",
            self.target,
            self.input.display()
        );
        let features: Vec<String> = headers
            .iter()
            .filter(|&h| h != self.target && Some(h) != self.id_column)
            .map(str::to_string)
            .collect();
        ensure!(
            !features.is_empty(),
            "No feature columns besides the target"
        );
        Ok(features)
    }

    fn build_config(&self, features: Vec<String>) -> TrainConfig {
        let (architecture, strategy) = match self.base_model {
            Some(_) => (None, FineTuneStrategy::HeadOnly),
            None => (
                Some(Architecture::Mlp {
                    input_dim: features.len(),
                    hidden: DEFAULT_HIDDEN.to_vec(),
                    dropout: DEFAULT_DROPOUT,
                }),
                FineTuneStrategy::Full,
            ),
        };
        TrainConfig {
            milu_version: env!("CARGO_PKG_VERSION").to_string(),
            created: common::timestamp(),
            dataset: DatasetConfig {
                path: absolute(self.input),
                target_column: self.target.to_string(),
                id_column: self.id_column.map(str::to_string),
                feature_columns: Some(features),
            },
            model: FineTuneConfig {
                name: self.name.to_string(),
                task: self.task.to_task(),
                architecture,
                base_model: self.base_model.map(absolute),
                strategy,
                ..Default::default()
            },
            output: OutputConfig::default(),
        }
    }

    fn print_summary(&self, config: &TrainConfig) {
        let features = config
            .dataset
            .feature_columns
            .as_deref()
            .unwrap_or_default();
        common::print_field("Data", self.input.display());
        common::print_field("Target", self.target);
        common::print_field("Features", features.len());
        common::print_field("Config", self.config_path.display());
        log::info!(
            "\nEdit the config, then run `milu train run -c {}`",
            self.config_path.display()
        );
    }
}

/// Makes a path absolute so the config works from any directory.
fn absolute(path: &Path) -> PathBuf {
    std::path::absolute(path).unwrap_or_else(|_| path.to_path_buf())
}
