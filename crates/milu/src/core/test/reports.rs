//! Evaluation report files.
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use nahpu_dl::{ClassificationMetrics, EvalReport};

use crate::core::train::reports::{print_metrics, write_json};
use crate::helper::{common, files};

/// Writes and prints an evaluation.
pub struct EvaluationReport<'a> {
    /// The evaluation
    pub report: &'a EvalReport,
    /// Model name, used as the file name prefix
    pub model_name: &'a str,
    /// Output directory
    pub output_dir: &'a Path,
}

impl<'a> EvaluationReport<'a> {
    /// Creates a report.
    pub fn new(report: &'a EvalReport, model_name: &'a str, output_dir: &'a Path) -> Self {
        Self {
            report,
            model_name,
            output_dir,
        }
    }

    /// Writes `<model>_test_report.json`, plus per-class and confusion matrix CSVs for
    /// classifiers, then prints the headline metrics.
    ///
    /// # Errors
    ///
    /// Returns an error when a file cannot be written.
    pub fn report(&self) -> Result<()> {
        let json_path = self.path("test_report.json");
        write_json(&json_path, self.report)?;
        let mut written = vec![json_path];
        if let EvalReport::Classification(metrics) = self.report {
            written.push(self.write_per_class(metrics)?);
            written.push(self.write_confusion_matrix(metrics)?);
        }
        common::print_header("Evaluation summary");
        print_metrics(self.report);
        for path in written {
            common::print_field("Output", path.display());
        }
        Ok(())
    }

    fn path(&self, suffix: &str) -> PathBuf {
        files::generate_output_path(self.output_dir, &format!("{}_{suffix}", self.model_name))
    }

    fn write_per_class(&self, metrics: &ClassificationMetrics) -> Result<PathBuf> {
        let path = self.path("per_class.csv");
        let mut writer = csv::Writer::from_path(&path)
            .with_context(|| format!("Failed to create {}", path.display()))?;
        writer.write_record(["label", "precision", "recall", "f1", "support"])?;
        for class in &metrics.per_class {
            writer.write_record([
                class.label.clone(),
                class.precision.to_string(),
                class.recall.to_string(),
                class.f1.to_string(),
                class.support.to_string(),
            ])?;
        }
        writer.flush()?;
        Ok(path)
    }

    /// Rows are true labels, columns are predicted labels.
    fn write_confusion_matrix(&self, metrics: &ClassificationMetrics) -> Result<PathBuf> {
        let path = self.path("confusion_matrix.csv");
        let mut writer = csv::Writer::from_path(&path)
            .with_context(|| format!("Failed to create {}", path.display()))?;
        let labels: Vec<&str> = metrics.per_class.iter().map(|c| c.label.as_str()).collect();
        let header = std::iter::once("true\\predicted").chain(labels.iter().copied());
        writer.write_record(header)?;
        for (label, row) in labels.iter().zip(&metrics.confusion_matrix) {
            let cells = std::iter::once(label.to_string()).chain(row.iter().map(usize::to_string));
            writer.write_record(cells)?;
        }
        writer.flush()?;
        Ok(path)
    }
}
