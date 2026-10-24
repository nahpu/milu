//! Command line interface for milu.
use std::time::Instant;

use anyhow::Result;
use clap::Parser;

use commands::models::ModelsSubcommand;
use commands::train::TrainSubcommand;
use commands::{MiluCli, MiluSubcommand};

use crate::core::convert::WeightConversion;
use crate::core::embed::EmbeddingExtraction;
use crate::core::infer::ModelInference;
use crate::core::models::{self as model_steps, ModelImport, ModelInfo, ModelPull};
use crate::core::test::ModelEvaluation;
use crate::core::train::ModelTraining;
use crate::core::train::init::TrainInit;
use crate::helper::{common, logs};

pub mod commands;

/// Parsed command line, ready to run.
pub struct Cli {
    /// Parsed arguments.
    pub command: MiluCli,
}

impl Default for Cli {
    fn default() -> Self {
        Self::new()
    }
}

impl Cli {
    /// Parses the process arguments.
    pub fn new() -> Self {
        Self {
            command: MiluCli::parse(),
        }
    }

    /// Runs the selected subcommand.
    ///
    /// # Errors
    ///
    /// Returns the first error of the subcommand.
    pub fn parse(&self) -> Result<()> {
        let time = Instant::now();
        let log_path = logs::init_logger(&self.command.log_dir, &self.command.log_prefix)?;
        common::print_welcome_header();
        self.match_subcommand()?;
        log::info!("");
        common::print_field("Log file", log_path.display());
        common::print_execution_time(time.elapsed());
        Ok(())
    }

    fn match_subcommand(&self) -> Result<()> {
        match &self.command.sub_cmd {
            MiluSubcommand::Train(TrainSubcommand::Init(args)) => TrainInit::from_arg(args).init(),
            MiluSubcommand::Train(TrainSubcommand::Run(args)) => {
                ModelTraining::from_arg(args).train()
            }
            MiluSubcommand::Test(args) => ModelEvaluation::from_arg(args).evaluate(),
            MiluSubcommand::Infer(args) => ModelInference::from_arg(args).infer(),
            MiluSubcommand::Embed(args) => EmbeddingExtraction::from_arg(args).embed(),
            MiluSubcommand::Models(subcommand) => match subcommand {
                ModelsSubcommand::List => {
                    model_steps::list_pretrained();
                    Ok(())
                }
                ModelsSubcommand::Pull(args) => ModelPull::from_arg(args).pull(),
                ModelsSubcommand::Import(args) => ModelImport::from_arg(args).import(),
                ModelsSubcommand::Info(args) => ModelInfo::from_arg(args).show(),
            },
            MiluSubcommand::Convert(args) => WeightConversion::from_arg(args).convert(),
        }
    }
}
