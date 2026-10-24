//! Training config file.
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use nahpu_dl::data::{ImageFolder, NahpuPackage, TaxonRank};
use nahpu_dl::{FineTuneConfig, LabeledDataset, Task, WeightFormat};
use serde::{Deserialize, Serialize};

use crate::helper::data::tabular_reader;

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
        let dataset_path = config.dataset.path_mut();
        if dataset_path.is_relative()
            && let Some(parent) = path.parent()
        {
            *dataset_path = parent.join(&dataset_path);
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

/// Training data: a table, an image folder, or a NAHPU data package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum DatasetConfig {
    /// CSV or TSV table with a header row.
    Csv {
        /// Table file.
        path: PathBuf,
        /// Column to predict.
        target_column: String,
        /// Column with sample identifiers.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id_column: Option<String>,
        /// Feature columns, in order. All other columns are used when unset.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        feature_columns: Option<Vec<String>>,
    },
    /// Directory with one sub-directory of images per class.
    ImageFolder {
        /// Root directory.
        path: PathBuf,
    },
    /// Extracted NAHPU data package; images are labeled by specimen taxon.
    Nahpu {
        /// Package directory.
        path: PathBuf,
        /// Taxon rank used as the label.
        #[serde(default)]
        rank: TaxonRank,
        /// Only use media of this category.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        media_category: Option<String>,
    },
}

impl DatasetConfig {
    /// The data location.
    pub fn path(&self) -> &Path {
        match self {
            Self::Csv { path, .. } | Self::ImageFolder { path } | Self::Nahpu { path, .. } => path,
        }
    }

    fn path_mut(&mut self) -> &mut PathBuf {
        match self {
            Self::Csv { path, .. } | Self::ImageFolder { path } | Self::Nahpu { path, .. } => path,
        }
    }

    /// Reads the labeled dataset.
    ///
    /// # Errors
    ///
    /// Returns an error when the data cannot be read or has no labels.
    pub fn read(&self, task: Task) -> Result<LabeledDataset> {
        let dataset = match self {
            Self::Csv {
                path,
                target_column,
                id_column,
                feature_columns,
            } => {
                let mut reader =
                    tabular_reader(path, id_column.as_deref()).with_target_column(target_column);
                if let Some(features) = feature_columns {
                    reader = reader.with_feature_columns(features.clone());
                }
                reader.read_labeled(task)?
            }
            Self::ImageFolder { path } => ImageFolder::new(path).read_labeled()?,
            Self::Nahpu {
                path,
                rank,
                media_category,
            } => {
                let mut package = NahpuPackage::new(path).with_rank(*rank);
                if let Some(category) = media_category {
                    package = package.with_media_category(category);
                }
                package.read_labeled()?
            }
        };
        Ok(dataset)
    }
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
            dataset: DatasetConfig::Csv {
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
        assert_eq!(read.dataset.path(), dir.path().join("data.csv"));
        assert_eq!(read.model, config.model);
    }
}
