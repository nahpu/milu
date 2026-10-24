//! Shared enums for command options.
use clap::ValueEnum;
use serde::{Deserialize, Serialize};

/// File format for predictions.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum PredictionFormat {
    /// One row per sample with the top label, score, and ranked alternatives.
    #[default]
    Csv,
    /// The full prediction list as JSON.
    Json,
}

/// File format for embeddings.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum EmbeddingFormat {
    /// One row per sample: the id, then one column per dimension.
    #[default]
    Csv,
    /// One JSON object per line with `id` and `vector`.
    Jsonl,
}

/// Weight format, mirrored from `nahpu_dl` so clap can parse it.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum WeightFormatArg {
    /// Burn's native format.
    #[default]
    Burnpack,
    /// Hugging Face SafeTensors.
    Safetensors,
    /// Open Neural Network Exchange. Not supported yet.
    Onnx,
}

impl WeightFormatArg {
    /// Converts to the `nahpu_dl` type.
    pub fn to_weight_format(self) -> nahpu_dl::WeightFormat {
        match self {
            Self::Burnpack => nahpu_dl::WeightFormat::Burnpack,
            Self::Safetensors => nahpu_dl::WeightFormat::Safetensors,
            Self::Onnx => nahpu_dl::WeightFormat::Onnx,
        }
    }
}

/// Learning task, mirrored from `nahpu_dl` so clap can parse it.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum TaskArg {
    /// Predict a class label.
    #[default]
    Classification,
    /// Predict a numeric value.
    Regression,
}

impl TaskArg {
    /// Converts to the `nahpu_dl` type.
    pub fn to_task(self) -> nahpu_dl::Task {
        match self {
            Self::Classification => nahpu_dl::Task::Classification,
            Self::Regression => nahpu_dl::Task::Regression,
        }
    }
}
