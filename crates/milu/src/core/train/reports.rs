//! Training summaries.
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use colored::Colorize;
use nahpu_dl::{EpochStats, EvalReport, FineTuneOutcome};

use crate::helper::common;

/// Name of the per-epoch history file written into the model package.
pub const HISTORY_FILE_NAME: &str = "training_history.csv";

/// Name of the test report written into the model package.
pub const TEST_REPORT_FILE_NAME: &str = "test_report.json";

/// Writes and prints the results of a training run.
pub struct TrainingReport<'a> {
    /// Training outcome
    pub outcome: &'a FineTuneOutcome,
    /// Model package directories, one per weight format
    pub packages: &'a [PathBuf],
}

impl<'a> TrainingReport<'a> {
    /// Creates a report.
    pub fn new(outcome: &'a FineTuneOutcome, packages: &'a [PathBuf]) -> Self {
        Self { outcome, packages }
    }

    /// Writes the history and test report into the main package, then prints a summary.
    ///
    /// # Errors
    ///
    /// Returns an error when a report file cannot be written.
    pub fn report(&self) -> Result<()> {
        if let Some(dir) = self.packages.first() {
            write_history(&dir.join(HISTORY_FILE_NAME), &self.outcome.history)?;
            if let Some(report) = &self.outcome.test_report {
                write_json(&dir.join(TEST_REPORT_FILE_NAME), report)?;
            }
        }
        self.print_summary();
        Ok(())
    }

    fn print_summary(&self) {
        let outcome = self.outcome;
        log::info!("");
        common::print_header("Training summary");
        common::print_field("Train samples", outcome.split.train.len());
        common::print_field("Validation samples", outcome.split.valid.len());
        common::print_field("Test samples", outcome.split.test.len());
        common::print_field("Epochs run", outcome.history.len());
        common::print_field("Best epoch", outcome.best_epoch);
        match &outcome.test_report {
            Some(report) => print_metrics(report),
            None => log::warn!("No test split; the model was not evaluated"),
        }
        for package in self.packages {
            common::print_field("Model package", package.display().to_string().green());
        }
    }
}

/// Prints the headline metrics of an evaluation.
pub fn print_metrics(report: &EvalReport) {
    for (name, value) in report.summary() {
        common::print_field(&name, format!("{value:.4}"));
    }
}

fn write_history(path: &Path, history: &[EpochStats]) -> Result<()> {
    let mut writer = csv::Writer::from_path(path)
        .with_context(|| format!("Failed to create {}", path.display()))?;
    writer.write_record(["epoch", "train_loss", "valid_loss"])?;
    for stats in history {
        let valid = stats.valid_loss.map(|v| v.to_string()).unwrap_or_default();
        writer.write_record([stats.epoch.to_string(), stats.train_loss.to_string(), valid])?;
    }
    writer.flush()?;
    Ok(())
}

/// Writes a value as pretty JSON.
///
/// # Errors
///
/// Returns an error when the file cannot be written.
pub fn write_json<T: serde::Serialize>(path: &Path, value: &T) -> Result<()> {
    let text = serde_json::to_string_pretty(value).context("Failed to serialize the report")?;
    std::fs::write(path, text).with_context(|| format!("Failed to write {}", path.display()))
}
