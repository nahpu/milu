# AGENTS.md

Guidance for AI coding agents working in this repository.

## Project

milu is a set of deep learning (DL) training tools for NAHPU. It simplifies custom model training and fine-tuning for NAHPU DL features. It belongs to the NAHPU ecosystem, whose tools are named after deer and their close relatives.

The project is at an early stage. New code should follow the layout and style below.

## Git policy

- **Do not commit, and do not push.** Agents must not run `git commit`, `git push`, `git tag`, `git merge`, `git rebase`, or any command that rewrites history or changes remote state.
- Leave all changes uncommitted in the working tree for the maintainer to review and commit.
- Read-only git commands (`git status`, `git diff`, `git log`, `git show`) are fine.

## Repository layout

milu is a Cargo workspace. Each crate lives under `crates/`:

```text
milu/
├── Cargo.toml          # [workspace] members = ["crates/..."], resolver = "3"
├── CHANGELOG.md        # release notes; "Upcoming Release" section at top
├── README.md
├── .github/workflows/  # test.yml, release.yml
└── crates/
    ├── milu/           # core library + CLI binary
    │   ├── src/
    │   │   ├── main.rs # thin entry point: `Cli::new().parse()`
    │   │   ├── lib.rs  # `pub mod cli; pub mod core; pub mod helper; pub mod types;`
    │   │   ├── cli/    # clap definitions; one file per subcommand in cli/commands/
    │   │   ├── core/   # functionality, one module per workflow step
    │   │   ├── helper/ # shared utilities (files, configs, common output)
    │   │   └── types/  # shared enums and data types
    │   └── tests/data/ # test fixtures
    └── milu-<name>/    # small, focused crates (for example, a logger or a single backend)
```

- The main binary stays thin. Logic belongs in `core/`, and argument parsing belongs in `cli/`.
- Each workflow step in `core/<step>/` has a `mod.rs` (runner), an `init.rs` (sets up configs), a `configs.rs` (config types and defaults), a `reports.rs` (summaries), and one file per backend.
- Add a new sub-crate as `crates/milu-<name>` and register it in the workspace `members`.

## Toolchain

- Use **Rust edition 2024** for every crate, with `resolver = "3"` in the workspace.
- Use the latest stable toolchain. Set `rust-version` in each `Cargo.toml` to the minimum supported version.
- Put shared dependency versions and package metadata in the root `Cargo.toml`, under `[workspace.dependencies]` and `[workspace.package]`. Crates inherit them with `dep.workspace = true` and `edition.workspace = true`.
- Package metadata: `license = "MIT"`, `repository = "https://github.com/hhandika/milu"`.

## Coding style

### Module structure

Order each file as follows:

1. `use` imports, grouped and separated by blank lines: `std`, then external crates, then `crate::`, then `super::`. Merge paths with nested braces (`use std::path::{Path, PathBuf};`).
2. `pub mod` declarations.
3. Constants, such as defaults for output names: `pub const DEFAULT_MODEL_OUTPUT_DIR: &str = "out_models";`.
4. Types and their `impl` blocks.
5. `#[cfg(test)] mod tests` at the bottom.

### Types and constructors

- Give runner structs a doc comment on every field:

  ```rust
  pub struct ModelTraining<'a> {
      /// Path to the training config file
      pub config_path: PathBuf,
      /// Parent output directory
      pub output_dir: &'a Path,
      /// Runner options
      pub runner: RunnerOptions,
  }
  ```

- Provide named constructors: `new(...)`, `from_arg(&args)` to build from CLI arguments, and `from_config_path(...)` to build from a config file. Each one returns `Self`. Implement `Default` when a sensible default exists.
- Accept paths generically with `P: AsRef<Path>`, then store an owned `PathBuf` or a borrowed `&'a Path`.
- Give each struct one public entry method (for example `train()` or `fine_tune()`) that runs private helper methods step by step: parse the config, log inputs, check paths, run, report.
- Derive the traits that types need, in this order: `#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]`. Use plain enums for choices such as tasks, formats or methods, and handle them with exhaustive `match`.

### Naming

- `snake_case` for functions and modules, `UpperCamelCase` for types, `SCREAMING_SNAKE_CASE` for constants.
- Name methods after their action: `parse_config`, `check_path_exists`, `generate_output_path`, `print_header`.
- Follow the [Rust API Guidelines](https://rust-lang.github.io/api-guidelines/naming.html) for conversions: `as_`, `to_`, `into_`, `from_`.

### Error handling

- Return `Result` from fallible functions. Propagate errors with `?`.
- Application code uses `anyhow::Result` with `.context("...")` or `.with_context(|| ...)`. Library-style sub-crates define typed errors with `thiserror`.
- Do not use `unwrap()` or `expect()` outside tests, except where an invariant guarantees success. In that case, explain the invariant in the `expect` message.
- Do not `panic!` on user input or I/O errors. Report the error and exit with a non-zero code from `main`.

### Output and logging

- Log with the `log` macros (`log::info!`, `log::warn!`, `log::error!`). Do not use `println!` in library code.
- Show progress with `indicatif` spinners or bars. Color terminal output with `colored`.
- Use `rayon` for data-parallel work. Do not hard-code thread counts; detect them or let the user override them.

### Documentation

- Give each crate a `//!` header in `lib.rs`.
- Document every public item with `///`. Add `# Errors` and `# Panics` sections where they apply.
- Write comments that explain why something is done, not what the code does.

### General best practices

- Pass borrowed data (`&str`, `&Path`, `&[T]`) instead of owned data, unless the function needs ownership.
- Prefer iterators and combinators over manual index loops.
- Keep functions small and focused. Split a function once it handles more than one step.
- Keep the code cross-platform (Linux, macOS, Windows). Build paths with `Path::join`, never with string concatenation. Gate platform-specific dependencies with `[target.'cfg(...)'.dependencies]`.
- Minimize dependencies. Do not add runtime dependencies on interpreters or workflow managers; aim for a single self-contained executable.
- Do not use `unsafe` unless it is required. Each `unsafe` block needs a `// SAFETY:` comment.

## Testing

- Put unit tests in a `#[cfg(test)] mod tests` block in the same file. Put integration tests in `crates/<crate>/tests/`, and fixtures in `tests/data/`.
- Use temporary directories for test output. Never write into the source tree.
- Name tests after the behavior they check, for example `test_parse_config_missing_field`.

## Build and check

```bash
cargo fmt --all
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo doc --workspace --no-deps
```

Before handing work back, run `cargo fmt`, `cargo clippy` and `cargo test`, and report any failures as they are. CI runs on Ubuntu, Windows and macOS.

When behavior changes for users, add an entry under "Upcoming Release" in `CHANGELOG.md`.
