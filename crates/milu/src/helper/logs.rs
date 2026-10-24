//! Logger that writes to the terminal and to a log file.
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use anyhow::{Context, Result};
use log::{Level, LevelFilter, Log, Metadata, Record};

const LOG_EXTENSION: &str = "log";

/// Starts logging to stderr and to `<dir>/<prefix>.log`. Returns the log file path.
///
/// # Errors
///
/// Returns an error when the log directory or file cannot be created, or when a logger is
/// already set.
pub fn init_logger(dir: &Path, prefix: &str) -> Result<PathBuf> {
    fs::create_dir_all(dir)
        .with_context(|| format!("Failed to create log directory {}", dir.display()))?;
    let path = dir.join(format!("{prefix}.{LOG_EXTENSION}"));
    let file = File::create(&path)
        .with_context(|| format!("Failed to create log file {}", path.display()))?;
    let logger = MiluLogger {
        file: Mutex::new(file),
    };
    log::set_boxed_logger(Box::new(logger)).context("Failed to start the logger")?;
    log::set_max_level(LevelFilter::Info);
    Ok(path)
}

struct MiluLogger {
    file: Mutex<File>,
}

impl Log for MiluLogger {
    fn enabled(&self, metadata: &Metadata) -> bool {
        metadata.level() <= Level::Info
    }

    fn log(&self, record: &Record) {
        if !self.enabled(record.metadata()) {
            return;
        }
        // Library crates (Burn, CubeCL) log internals that only clutter the output.
        if !record.target().starts_with("milu") {
            return;
        }
        match record.level() {
            Level::Error => eprintln!("Error: {}", record.args()),
            Level::Warn => eprintln!("Warning: {}", record.args()),
            _ => eprintln!("{}", record.args()),
        }
        if let Ok(mut file) = self.file.lock() {
            let timestamp = chrono::Local::now().format("%Y-%m-%d %H:%M:%S");
            // A failed log write must not abort the run; the terminal copy is still shown.
            let _ = writeln!(file, "{timestamp} [{}] {}", record.level(), record.args());
        }
    }

    fn flush(&self) {
        if let Ok(mut file) = self.file.lock() {
            let _ = file.flush();
        }
    }
}
