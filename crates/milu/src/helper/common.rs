//! Headers, footers, and other common terminal output.
use std::time::Duration;

use colored::Colorize;

const LINE_LENGTH: usize = 80;

/// Prints the program name, version, and start time.
pub fn print_welcome_header() {
    let name = format!("milu v{}", env!("CARGO_PKG_VERSION"));
    log::info!("{}", name.bold());
    log::info!("{}", env!("CARGO_PKG_DESCRIPTION"));
    log::info!("Started at {}\n", timestamp());
}

/// Prints a section header, such as the name of the running step.
pub fn print_header(text: &str) {
    let padding = LINE_LENGTH.saturating_sub(text.len() + 2) / 2;
    let line = "=".repeat(padding);
    log::info!("{} {} {}", line, text.cyan().bold(), line);
}

/// Prints a `key: value` line with aligned keys.
pub fn print_field(key: &str, value: impl std::fmt::Display) {
    log::info!("{key:18}: {value}");
}

/// Prints the total execution time.
pub fn print_execution_time(elapsed: Duration) {
    let seconds = elapsed.as_secs();
    let text = format!(
        "{:02}:{:02}:{:02}.{:03}",
        seconds / 3600,
        seconds % 3600 / 60,
        seconds % 60,
        elapsed.subsec_millis()
    );
    print_field("Execution time", text);
}

/// Local time formatted for logs and model provenance.
pub fn timestamp() -> String {
    chrono::Local::now().format("%Y-%m-%d %H:%M:%S").to_string()
}
