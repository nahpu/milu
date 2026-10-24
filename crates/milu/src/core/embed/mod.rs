//! `milu embed`: extracts embeddings.
use std::path::Path;

use anyhow::{Context, Result};
use nahpu_dl::{DeviceKind, DlModel, Embedder};

use crate::cli::commands::embed::EmbedArgs;
use crate::helper::data::DataSource;
use crate::helper::progress::CliProgress;
use crate::helper::{common, files};
use crate::types::EmbeddingFormat;

pub mod writer;

use writer::EmbeddingWriter;

/// Extracts embeddings from data and writes them.
pub struct EmbeddingExtraction<'a> {
    /// Model package directory
    pub model_dir: &'a Path,
    /// Input data
    pub data: DataSource<'a>,
    /// Compute device
    pub device: DeviceKind,
    /// Samples per batch
    pub batch_size: usize,
    /// Scale vectors to unit length
    pub normalize: bool,
    /// Output file format
    pub format: EmbeddingFormat,
    /// Output directory
    pub output_dir: &'a Path,
}

impl<'a> EmbeddingExtraction<'a> {
    /// Builds the step from command line arguments.
    pub fn from_arg(args: &'a EmbedArgs) -> Self {
        Self {
            model_dir: &args.model.model,
            data: DataSource::from_arg(&args.data),
            device: args.model.device,
            batch_size: args.model.batch_size,
            normalize: !args.no_normalize,
            format: args.format,
            output_dir: &args.output.output_dir,
        }
    }

    /// Loads the model and data, embeds, and writes the vectors.
    ///
    /// # Errors
    ///
    /// Returns an error when the model or data cannot be read, or the output cannot be
    /// written.
    pub fn embed(&self) -> Result<()> {
        common::print_header("Embedding extraction");
        files::check_dir_exists(self.model_dir)?;
        let device = self.device.to_device()?;
        let model = DlModel::load(self.model_dir, &device)
            .with_context(|| format!("Failed to load {}", self.model_dir.display()))?;
        let samples = self
            .data
            .read_samples(model.manifest())
            .with_context(|| format!("Failed to read {}", self.data.input.display()))?;
        common::print_field("Model", self.model_dir.display());
        common::print_field("Data", self.data.input.display());
        common::print_field("Samples", samples.len());
        common::print_field("Dimensions", model.manifest().embedding_dim);
        common::print_field("Device", self.device);
        let progress = CliProgress::new();
        let embeddings = Embedder::new(&model)
            .with_batch_size(self.batch_size)
            .with_normalize(self.normalize)
            .with_progress(&progress)
            .embed(&samples)
            .context("Embedding failed")?;
        files::create_dir(self.output_dir)?;
        let path = EmbeddingWriter::new(&embeddings, self.output_dir, &model.manifest().name)
            .write(self.format)?;
        common::print_field("Output", path.display());
        Ok(())
    }
}
