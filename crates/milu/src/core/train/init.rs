//! `milu train init`: writes a training config to edit.
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, bail, ensure};
use nahpu_dl::data::TaxonRank;
use nahpu_dl::{Architecture, FineTuneConfig, FineTuneStrategy, Task};

use super::configs::{DatasetConfig, OutputConfig, TrainConfig};
use crate::cli::commands::train::TrainInitArgs;
use crate::helper::data::InputKind;
use crate::helper::{common, files};
use crate::types::{ArchArg, TaskArg};

/// Default training config file name.
pub const DEFAULT_CONFIG_NAME: &str = "milu_train.toml";

/// Default architecture for new image models.
const DEFAULT_IMAGE_ARCH: ArchArg = ArchArg::Resnet18;

/// Writes a training config from a data source.
pub struct TrainInit<'a> {
    /// Training data
    pub input: &'a Path,
    /// Column to predict, for tables
    pub target: Option<&'a str>,
    /// Column with sample identifiers, for tables
    pub id_column: Option<&'a str>,
    /// Label rank, for NAHPU data packages
    pub rank: TaxonRank,
    /// Media category filter, for NAHPU data packages
    pub media_category: Option<&'a str>,
    /// Learning task
    pub task: TaskArg,
    /// Architecture for a new model
    pub arch: Option<ArchArg>,
    /// Input image size
    pub image_size: Option<u32>,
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
            target: args.target.as_deref(),
            id_column: args.id_column.as_deref(),
            rank: args.rank,
            media_category: args.media_category.as_deref(),
            task: args.task,
            arch: args.arch,
            image_size: args.image_size,
            base_model: args.base_model.as_deref(),
            name: &args.name,
            config_path: args.config.clone(),
            overwrite: args.overwrite,
        }
    }

    /// Inspects the data and writes the config.
    ///
    /// # Errors
    ///
    /// Returns an error when the data cannot be read, required options are missing or do not
    /// fit the data, or the config exists and `overwrite` is off.
    pub fn init(&self) -> Result<()> {
        common::print_header("Training config");
        self.check_paths()?;
        let kind = InputKind::detect(self.input)?;
        let (dataset, architecture) = match kind {
            InputKind::Table => self.table_dataset()?,
            InputKind::Images | InputKind::NahpuPackage => self.image_dataset(kind)?,
        };
        let config = self.build_config(dataset, architecture);
        config.write(&self.config_path)?;
        self.print_summary(&config, kind);
        Ok(())
    }

    fn check_paths(&self) -> Result<()> {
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

    fn table_dataset(&self) -> Result<(DatasetConfig, Option<Architecture>)> {
        let target = self.target.context("Set --target, the column to predict")?;
        let features = self.read_features(target)?;
        let arch = self.arch.unwrap_or(ArchArg::Mlp);
        ensure!(
            !arch.is_image(),
            "{arch:?} is an image architecture; tables use mlp"
        );
        let architecture = self.new_architecture(arch, features.len());
        let dataset = DatasetConfig::Csv {
            path: absolute(self.input),
            target_column: target.to_string(),
            id_column: self.id_column.map(str::to_string),
            feature_columns: Some(features),
        };
        Ok((dataset, architecture))
    }

    fn image_dataset(&self, kind: InputKind) -> Result<(DatasetConfig, Option<Architecture>)> {
        ensure!(
            self.input.is_dir(),
            "Training images must be a directory with one sub-directory per class"
        );
        ensure!(
            self.task == TaskArg::Classification,
            "Image models support classification only"
        );
        let arch = self.arch.unwrap_or(DEFAULT_IMAGE_ARCH);
        if !arch.is_image() {
            bail!("mlp takes tables; choose an image architecture such as resnet18");
        }
        let path = absolute(self.input);
        let dataset = match kind {
            InputKind::NahpuPackage => DatasetConfig::Nahpu {
                path,
                rank: self.rank,
                media_category: self.media_category.map(str::to_string),
            },
            InputKind::Images | InputKind::Table => DatasetConfig::ImageFolder { path },
        };
        Ok((dataset, self.new_architecture(arch, 0)))
    }

    /// The architecture of a new model, or `None` when fine-tuning a base model.
    fn new_architecture(&self, arch: ArchArg, input_dim: usize) -> Option<Architecture> {
        self.base_model
            .is_none()
            .then(|| arch.to_architecture(input_dim))
    }

    /// Feature columns: every header except the id and target columns.
    fn read_features(&self, target: &str) -> Result<Vec<String>> {
        let mut reader = csv::ReaderBuilder::new()
            .delimiter(files::detect_delimiter(self.input))
            .trim(csv::Trim::All)
            .from_path(self.input)
            .with_context(|| format!("Failed to read {}", self.input.display()))?;
        let headers = reader
            .headers()
            .with_context(|| format!("Failed to read the header of {}", self.input.display()))?;
        ensure!(
            headers.iter().any(|h| h == target),
            "Column `{target}` not found in {}",
            self.input.display()
        );
        let features: Vec<String> = headers
            .iter()
            .filter(|&h| h != target && Some(h) != self.id_column)
            .map(str::to_string)
            .collect();
        ensure!(
            !features.is_empty(),
            "No feature columns besides the target"
        );
        Ok(features)
    }

    fn build_config(
        &self,
        dataset: DatasetConfig,
        architecture: Option<Architecture>,
    ) -> TrainConfig {
        let strategy = match self.base_model {
            Some(_) => FineTuneStrategy::HeadOnly,
            None => FineTuneStrategy::Full,
        };
        TrainConfig {
            milu_version: env!("CARGO_PKG_VERSION").to_string(),
            created: common::timestamp(),
            dataset,
            model: FineTuneConfig {
                name: self.name.to_string(),
                task: self.task.to_task(),
                architecture,
                base_model: self.base_model.map(absolute),
                image_size: self.image_size,
                strategy,
                ..Default::default()
            },
            output: OutputConfig::default(),
        }
    }

    fn print_summary(&self, config: &TrainConfig, kind: InputKind) {
        common::print_field("Data", self.input.display());
        common::print_field("Data type", format!("{kind:?}"));
        if let DatasetConfig::Csv {
            target_column,
            feature_columns,
            ..
        } = &config.dataset
        {
            common::print_field("Target", target_column);
            common::print_field("Features", feature_columns.as_ref().map_or(0, Vec::len));
        }
        common::print_field("Config", self.config_path.display());
        let from_scratch = config.model.base_model.is_none();
        if from_scratch && config.model.task == Task::Classification && kind != InputKind::Table {
            log::warn!(
                "Training an image model from scratch needs many images. Fine-tuning a \
                 pretrained model usually works better: run `milu models pull resnet18`, then \
                 `milu train init` again with --base-model out_models/resnet18"
            );
        }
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
