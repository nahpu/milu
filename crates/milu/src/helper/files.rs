//! File and path helpers.
use std::fs;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, ensure};

/// Returns an error when `path` is not an existing file.
///
/// # Errors
///
/// Returns an error naming the missing file.
pub fn check_file_exists(path: &Path) -> Result<()> {
    ensure!(path.is_file(), "File not found: {}", path.display());
    Ok(())
}

/// Returns an error when `path` is not an existing directory.
///
/// # Errors
///
/// Returns an error naming the missing directory.
pub fn check_dir_exists(path: &Path) -> Result<()> {
    ensure!(path.is_dir(), "Directory not found: {}", path.display());
    Ok(())
}

/// Creates `dir` and its parents.
///
/// # Errors
///
/// Returns an error when the directory cannot be created.
pub fn create_dir(dir: &Path) -> Result<()> {
    fs::create_dir_all(dir).with_context(|| format!("Failed to create {}", dir.display()))
}

/// Picks the CSV delimiter from the file extension: tab for `.tsv` and `.tab`, comma otherwise.
pub fn detect_delimiter(path: &Path) -> u8 {
    let extension = path
        .extension()
        .and_then(|ext| ext.to_str())
        .map(str::to_ascii_lowercase);
    match extension.as_deref() {
        Some("tsv" | "tab") => b'\t',
        _ => b',',
    }
}

/// Joins a file name onto an output directory.
pub fn generate_output_path(dir: &Path, file_name: &str) -> PathBuf {
    dir.join(file_name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_delimiter() {
        assert_eq!(detect_delimiter(Path::new("data.TSV")), b'\t');
        assert_eq!(detect_delimiter(Path::new("data.csv")), b',');
        assert_eq!(detect_delimiter(Path::new("data")), b',');
    }
}
