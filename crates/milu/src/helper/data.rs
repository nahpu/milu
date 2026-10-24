//! Reading input data for the workflow steps.
use std::path::Path;

use anyhow::{Context, Result};
use nahpu_dl::data::TabularCsv;
use nahpu_dl::{LabeledDataset, ModelManifest, Sample};

use super::files;

/// Reads unlabeled samples in the model's feature order.
///
/// # Errors
///
/// Returns an error when the file is missing or does not have the model's feature columns.
pub fn read_samples(
    manifest: &ModelManifest,
    input: &Path,
    id_column: Option<&str>,
) -> Result<Vec<Sample>> {
    files::check_file_exists(input)?;
    let feature_names = model_features(manifest)?;
    tabular_reader(input, id_column)
        .read_samples(feature_names)
        .with_context(|| format!("Failed to read {}", input.display()))
}

/// Reads labeled samples in the model's feature order.
///
/// # Errors
///
/// Returns an error when the file is missing, lacks the target or feature columns, or has
/// invalid values.
pub fn read_labeled(
    manifest: &ModelManifest,
    input: &Path,
    id_column: Option<&str>,
    target: &str,
) -> Result<LabeledDataset> {
    files::check_file_exists(input)?;
    let feature_names = model_features(manifest)?.to_vec();
    tabular_reader(input, id_column)
        .with_target_column(target)
        .with_feature_columns(feature_names)
        .read_labeled(manifest.task)
        .with_context(|| format!("Failed to read {}", input.display()))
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
    manifest
        .preprocessing
        .tabular
        .as_ref()
        .map(|tabular| tabular.feature_names.as_slice())
        .with_context(|| {
            format!(
                "Model `{}` takes {:?} input; only tabular data is supported so far",
                manifest.name, manifest.modality
            )
        })
}
