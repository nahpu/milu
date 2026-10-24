//! `milu convert`: rewrites model weights in another format.
use std::path::Path;

use anyhow::{Context, Result};
use nahpu_dl::{DeviceKind, DlModel, WeightFormat};

use crate::cli::commands::convert::ConvertArgs;
use crate::helper::{common, files};

/// Converts a model package to another weight format.
pub struct WeightConversion<'a> {
    /// Source model package
    pub model_dir: &'a Path,
    /// Target format
    pub format: WeightFormat,
    /// Output package directory
    pub output_dir: &'a Path,
}

impl<'a> WeightConversion<'a> {
    /// Builds the step from command line arguments.
    pub fn from_arg(args: &'a ConvertArgs) -> Self {
        Self {
            model_dir: &args.model,
            format: args.to.to_weight_format(),
            output_dir: &args.output_dir,
        }
    }

    /// Loads the package and saves it in the target format.
    ///
    /// # Errors
    ///
    /// Returns an error when the package cannot be loaded or the format is not supported.
    pub fn convert(&self) -> Result<()> {
        common::print_header("Weight conversion");
        files::check_dir_exists(self.model_dir)?;
        // Conversion only copies tensors, so the CPU backend is always enough.
        let device = DeviceKind::Cpu.to_device()?;
        let mut model = DlModel::load(self.model_dir, &device)
            .with_context(|| format!("Failed to load {}", self.model_dir.display()))?;
        let source = model.manifest().weights.format;
        let weights = model
            .save(self.output_dir, self.format)
            .with_context(|| format!("Failed to write {}", self.output_dir.display()))?;
        common::print_field(
            "Source",
            format!("{} ({source:?})", self.model_dir.display()),
        );
        common::print_field("Output", weights.display());
        Ok(())
    }
}
