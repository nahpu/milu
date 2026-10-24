//! Training config file.
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use nahpu_dl::{FineTuneConfig, WeightFormat};
use serde::{Deserialize, Serialize};

/// Contents of a training config (`milu_train.toml`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TrainConfig {
    /// Version of milu that wrote the config.
    pub milu_version: String,
    /// When the config was written.
    pub created: String,
    /// Training data.
    pub dataset: DatasetConfig,
    /// Model and training settings, passed to `nahpu_dl`.
    pub model: FineTuneConfig,
    /// What to write after training.
    #[serde(default)]
    pub output: OutputConfig,
}

impl TrainConfig {
    /// Reads a config file. A relative dataset path is resolved against the config's
    /// directory, so configs can be moved together with their data.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be read or parsed.
    pub fn from_path(path: &Path) -> Result<Self> {
        let text = fs::read_to_string(path)
            .with_context(|| format!("Failed to read config {}", path.display()))?;
        let mut config: Self = toml::from_str(&text)
            .with_context(|| format!("Failed to parse config {}", path.display()))?;
        if config.dataset.path.is_relative()
            && let Some(parent) = path.parent()
        {
            config.dataset.path = parent.join(&config.dataset.path);
        }
        Ok(config)
    }

    /// Writes the config as TOML.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be written.
    pub fn write(&self, path: &Path) -> Result<()> {
        let text = toml::to_string_pretty(self).context("Failed to serialize the config")?;
        fs::write(path, text).with_context(|| format!("Failed to write {}", path.display()))
    }
}

/// Training data location and columns.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DatasetConfig {
    /// CSV or TSV file with a header row.
    pub path: PathBuf,
    /// Column to predict.
    pub target_column: String,
    /// Column with sample identifiers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id_column: Option<String>,
    /// Feature columns, in order. All other columns are used when unset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub feature_columns: Option<Vec<String>>,
}

/// Output settings.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OutputConfig {
    /// Weight formats to write. The first one goes in the main package directory.
    pub formats: Vec<WeightFormat>,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            formats: vec![WeightFormat::Burnpack],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_round_trip_resolves_relative_dataset() {
        let dir = tempfile::tempdir().unwrap();
        let config = TrainConfig {
            milu_version: "0.1.0".to_string(),
            created: "now".to_string(),
            dataset: DatasetConfig {
                path: PathBuf::from("data.csv"),
                target_column: "species".to_string(),
                id_column: None,
                feature_columns: Some(vec!["length".to_string()]),
            },
            model: FineTuneConfig::default(),
            output: OutputConfig::default(),
        };
        let path = dir.path().join("train.toml");
        config.write(&path).unwrap();
        let read = TrainConfig::from_path(&path).unwrap();
        assert_eq!(read.dataset.path, dir.path().join("data.csv"));
        assert_eq!(read.model, config.model);
    }
}
