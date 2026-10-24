//! Progress bars for `nahpu_dl` operations.
use std::time::Duration;

use indicatif::{ProgressBar, ProgressStyle};
use nahpu_dl::ProgressReporter;

const TICK_INTERVAL: Duration = Duration::from_millis(150);

/// Shows `nahpu_dl` progress as a terminal progress bar.
#[derive(Debug, Default)]
pub struct CliProgress {
    bar: std::sync::Mutex<Option<ProgressBar>>,
}

impl CliProgress {
    /// Creates a reporter with no active bar.
    pub fn new() -> Self {
        Self::default()
    }

    fn with_bar(&self, f: impl FnOnce(&ProgressBar)) {
        if let Ok(guard) = self.bar.lock()
            && let Some(bar) = guard.as_ref()
        {
            f(bar);
        }
    }
}

impl ProgressReporter for CliProgress {
    fn start(&self, stage: &str, total: usize) {
        let bar = ProgressBar::new(total as u64);
        bar.enable_steady_tick(TICK_INTERVAL);
        bar.set_style(
            ProgressStyle::default_bar()
                .template(
                    "{spinner} {prefix} [{elapsed_precise}] [{bar:30.cyan/blue}] {pos}/{len} {msg}",
                )
                .expect("the progress template is a valid constant")
                .progress_chars("=> "),
        );
        bar.set_prefix(stage.to_string());
        if let Ok(mut guard) = self.bar.lock() {
            *guard = Some(bar);
        }
    }

    fn advance(&self, steps: usize) {
        self.with_bar(|bar| bar.inc(steps as u64));
    }

    fn message(&self, message: &str) {
        self.with_bar(|bar| bar.set_message(message.to_string()));
    }

    fn finish(&self) {
        if let Ok(mut guard) = self.bar.lock()
            && let Some(bar) = guard.take()
        {
            bar.finish_and_clear();
        }
    }
}
