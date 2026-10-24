//! Reading input data for the workflow steps.
use std::path::Path;

use anyhow::{Context, Result, bail, ensure};
use nahpu_dl::data::{ImageFolder, NahpuPackage, TabularCsv, TaxonRank, is_image_path};
use nahpu_dl::{LabeledDataset, Modality, ModelManifest, Sample};

use super::files;
use crate::cli::commands::common::DataArgs;

/// Kind of input data, detected from the path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InputKind {
    /// CSV or TSV table.
    Table,
    /// An image file, or a directory of images.
    Images,
    /// An extracted NAHPU data package.
    NahpuPackage,
}

impl InputKind {
    /// Detects the kind of input at `path`.
    ///
    /// # Errors
    ///
    /// Returns an error when `path` does not exist.
    pub fn detect(path: &Path) -> Result<Self> {
        ensure!(path.exists(), "Input not found: {}", path.display());
        if path.is_dir() {
            return Ok(if NahpuPackage::is_package(path) {
                Self::NahpuPackage
            } else {
                Self::Images
            });
        }
        Ok(if is_image_path(path) {
            Self::Images
        } else {
            Self::Table
        })
    }

    /// The model modality this input feeds.
    pub fn modality(self) -> Modality {
        match self {
            Self::Table => Modality::Tabular,
            Self::Images | Self::NahpuPackage => Modality::Image,
        }
    }
}

/// Where input data is and how to read it.
#[derive(Debug, Clone)]
pub struct DataSource<'a> {
    /// Input path
    pub input: &'a Path,
    /// Column with sample identifiers, for tables
    pub id_column: Option<&'a str>,
    /// Label rank, for NAHPU data packages
    pub rank: TaxonRank,
    /// Media category filter, for NAHPU data packages
    pub media_category: Option<&'a str>,
}

impl<'a> DataSource<'a> {
    /// Builds a source from command line arguments.
    pub fn from_arg(args: &'a DataArgs) -> Self {
        Self {
            input: &args.input,
            id_column: args.id_column.as_deref(),
            rank: args.rank,
            media_category: args.media_category.as_deref(),
        }
    }

    /// Reads unlabeled samples in the form the model expects.
    ///
    /// # Errors
    ///
    /// Returns an error when the input is missing, does not fit the model, or cannot be read.
    pub fn read_samples(&self, manifest: &ModelManifest) -> Result<Vec<Sample>> {
        let kind = self.check_kind(manifest)?;
        let samples = match kind {
            InputKind::Table => tabular_reader(self.input, self.id_column)
                .read_samples(model_features(manifest)?)?,
            InputKind::Images => ImageFolder::new(self.input).read_samples()?,
            InputKind::NahpuPackage => self.nahpu_package().read_samples()?,
        };
        Ok(samples)
    }

    /// Reads labeled samples. Tables need `target`, the label column; image folders take
    /// labels from sub-directory names; NAHPU packages from the specimen taxon at `rank`.
    ///
    /// # Errors
    ///
    /// Returns an error when the input is missing, does not fit the model, lacks labels, or
    /// cannot be read.
    pub fn read_labeled(
        &self,
        manifest: &ModelManifest,
        target: Option<&str>,
    ) -> Result<LabeledDataset> {
        let kind = self.check_kind(manifest)?;
        let dataset = match kind {
            InputKind::Table => {
                let target = target.context("Set --target, the column with the true values")?;
                tabular_reader(self.input, self.id_column)
                    .with_target_column(target)
                    .with_feature_columns(model_features(manifest)?.to_vec())
                    .read_labeled(manifest.task)?
            }
            InputKind::Images => ImageFolder::new(self.input).read_labeled()?,
            InputKind::NahpuPackage => self.nahpu_package().read_labeled()?,
        };
        Ok(dataset)
    }

    fn check_kind(&self, manifest: &ModelManifest) -> Result<InputKind> {
        let kind = InputKind::detect(self.input)?;
        ensure!(
            kind.modality() == manifest.modality,
            "Model `{}` takes {:?} input, but {} is {:?} data",
            manifest.name,
            manifest.modality,
            self.input.display(),
            kind.modality()
        );
        Ok(kind)
    }

    /// A NAHPU package reader with this source's rank and media filter.
    pub fn nahpu_package(&self) -> NahpuPackage {
        let package = NahpuPackage::new(self.input).with_rank(self.rank);
        match self.media_category {
            Some(category) => package.with_media_category(category),
            None => package,
        }
    }
}

/// A CSV reader with the delimiter picked from the file extension.
pub fn tabular_reader(input: &Path, id_column: Option<&str>) -> TabularCsv {
    let reader = TabularCsv::new(input).with_delimiter(files::detect_delimiter(input));
    match id_column {
        Some(column) => reader.with_id_column(column),
        None => reader,
    }
}

fn model_features(manifest: &ModelManifest) -> Result<&[String]> {
    match &manifest.preprocessing.tabular {
        Some(tabular) => Ok(&tabular.feature_names),
        None => bail!("Model `{}` has no tabular feature list", manifest.name),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_input_kind() {
        let dir = tempfile::tempdir().unwrap();
        let table = dir.path().join("data.csv");
        std::fs::write(&table, "a\n1\n").unwrap();
        let photo = dir.path().join("photo.jpg");
        std::fs::write(&photo, "").unwrap();
        assert_eq!(InputKind::detect(&table).unwrap(), InputKind::Table);
        assert_eq!(InputKind::detect(&photo).unwrap(), InputKind::Images);
        assert_eq!(InputKind::detect(dir.path()).unwrap(), InputKind::Images);
        std::fs::write(dir.path().join("nahpu-project.json"), "{}").unwrap();
        assert_eq!(
            InputKind::detect(dir.path()).unwrap(),
            InputKind::NahpuPackage
        );
        assert!(InputKind::detect(&dir.path().join("absent")).is_err());
    }
}
