//! Embedding output files.
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use nahpu_dl::Embedding;

use crate::helper::files;
use crate::types::EmbeddingFormat;

/// Writes embeddings to a file.
pub struct EmbeddingWriter<'a> {
    /// Embeddings to write
    pub embeddings: &'a [Embedding],
    /// Output directory
    pub output_dir: &'a Path,
    /// Model name, used as the file name prefix
    pub model_name: &'a str,
}

impl<'a> EmbeddingWriter<'a> {
    /// Creates a writer.
    pub fn new(embeddings: &'a [Embedding], output_dir: &'a Path, model_name: &'a str) -> Self {
        Self {
            embeddings,
            output_dir,
            model_name,
        }
    }

    /// Writes `<model>_embeddings.<csv|jsonl>` and returns its path.
    ///
    /// # Errors
    ///
    /// Returns an error when the file cannot be written.
    pub fn write(&self, format: EmbeddingFormat) -> Result<PathBuf> {
        match format {
            EmbeddingFormat::Csv => self.write_csv(),
            EmbeddingFormat::Jsonl => self.write_jsonl(),
        }
    }

    fn path(&self, extension: &str) -> PathBuf {
        files::generate_output_path(
            self.output_dir,
            &format!("{}_embeddings.{extension}", self.model_name),
        )
    }

    /// Columns: `id, dim_0, dim_1, ...`.
    fn write_csv(&self) -> Result<PathBuf> {
        let path = self.path("csv");
        let mut writer = csv::Writer::from_path(&path)
            .with_context(|| format!("Failed to create {}", path.display()))?;
        let n_dims = self.embeddings.first().map_or(0, |e| e.vector.len());
        let header =
            std::iter::once("id".to_string()).chain((0..n_dims).map(|i| format!("dim_{i}")));
        writer.write_record(header)?;
        for embedding in self.embeddings {
            let values = embedding.vector.iter().map(f32::to_string);
            writer.write_record(std::iter::once(embedding.id.clone()).chain(values))?;
        }
        writer.flush()?;
        Ok(path)
    }

    fn write_jsonl(&self) -> Result<PathBuf> {
        let path = self.path("jsonl");
        let file =
            File::create(&path).with_context(|| format!("Failed to create {}", path.display()))?;
        let mut writer = BufWriter::new(file);
        for embedding in self.embeddings {
            serde_json::to_writer(&mut writer, embedding)?;
            writeln!(writer)?;
        }
        writer.flush()?;
        Ok(path)
    }
}
