//! Prediction output files.
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use nahpu_dl::{Prediction, PredictionOutput};

use crate::core::train::reports::write_json;
use crate::helper::files;
use crate::types::PredictionFormat;

/// Writes predictions to a file.
pub struct PredictionWriter<'a> {
    /// Predictions to write
    pub predictions: &'a [Prediction],
    /// Output directory
    pub output_dir: &'a Path,
    /// Model name, used as the file name prefix
    pub model_name: &'a str,
}

impl<'a> PredictionWriter<'a> {
    /// Creates a writer.
    pub fn new(predictions: &'a [Prediction], output_dir: &'a Path, model_name: &'a str) -> Self {
        Self {
            predictions,
            output_dir,
            model_name,
        }
    }

    /// Writes `<model>_predictions.<csv|json>` and returns its path.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be written.
    pub fn write(&self, format: PredictionFormat) -> Result<PathBuf> {
        match format {
            PredictionFormat::Csv => self.write_csv(),
            PredictionFormat::Json => {
                let path = self.path("json");
                write_json(&path, &self.predictions)?;
                Ok(path)
            }
        }
    }

    fn path(&self, extension: &str) -> PathBuf {
        files::generate_output_path(
            self.output_dir,
            &format!("{}_predictions.{extension}", self.model_name),
        )
    }

    /// Classifiers get `id,label,score,top_k` with top-k as `label:score` pairs joined by
    /// `;`; regressors get `id,value`.
    fn write_csv(&self) -> Result<PathBuf> {
        let path = self.path("csv");
        let mut writer = csv::Writer::from_path(&path)
            .with_context(|| format!("Failed to create {}", path.display()))?;
        match self.predictions.first().map(|p| &p.output) {
            Some(PredictionOutput::Value { .. }) => writer.write_record(["id", "value"])?,
            _ => writer.write_record(["id", "label", "score", "top_k"])?,
        }
        for prediction in self.predictions {
            writer.write_record(csv_row(prediction))?;
        }
        writer.flush()?;
        Ok(path)
    }
}

fn csv_row(prediction: &Prediction) -> Vec<String> {
    match &prediction.output {
        PredictionOutput::Class {
            label,
            score,
            top_k,
        } => {
            let ranked: Vec<String> = top_k
                .iter()
                .map(|class| format!("{}:{:.6}", class.label, class.score))
                .collect();
            vec![
                prediction.id.clone(),
                label.clone(),
                format!("{score:.6}"),
                ranked.join(";"),
            ]
        }
        PredictionOutput::Value { value } => vec![prediction.id.clone(), value.to_string()],
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nahpu_dl::ClassScore;

    #[test]
    fn test_csv_row_formats_top_k() {
        let prediction = Prediction {
            id: "A".to_string(),
            output: PredictionOutput::Class {
                label: "Mus".to_string(),
                score: 0.75,
                top_k: vec![
                    ClassScore {
                        label: "Mus".to_string(),
                        score: 0.75,
                    },
                    ClassScore {
                        label: "Rattus".to_string(),
                        score: 0.25,
                    },
                ],
            },
        };
        assert_eq!(
            csv_row(&prediction),
            vec!["A", "Mus", "0.750000", "Mus:0.750000;Rattus:0.250000"]
        );
    }
}
