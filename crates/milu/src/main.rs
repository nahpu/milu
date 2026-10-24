use milu::cli::Cli;

fn main() {
    if let Err(error) = Cli::new().parse() {
        // The logger may have failed to start, in which case log macros print nothing.
        if log::max_level() == log::LevelFilter::Off {
            eprintln!("Error: {error:#}");
        } else {
            log::error!("{error:#}");
        }
        std::process::exit(1);
    }
}
