//! Runs the milu binary through a full workflow on a small fixture.
use std::path::{Path, PathBuf};
use std::process::Command;

const FIXTURE: &str = "tests/data/skulls.csv";

fn milu(dir: &Path, args: &[&str]) {
    let output = Command::new(env!("CARGO_BIN_EXE_milu"))
        .current_dir(dir)
        .args(args)
        .args(["--log-dir", "logs"])
        .output()
        .expect("the milu binary runs");
    assert!(
        output.status.success(),
        "milu {args:?} failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join(FIXTURE)
}

#[test]
fn test_train_test_infer_embed_convert() {
    let dir = tempfile::tempdir().unwrap();
    let data = fixture();
    let data = data.to_str().unwrap();

    milu(
        dir.path(),
        &[
            "train",
            "init",
            "-i",
            data,
            "-t",
            "genus",
            "--id-column",
            "catalog",
            "-n",
            "skulls",
        ],
    );
    let config = dir.path().join("milu_train.toml");
    let text = std::fs::read_to_string(&config).unwrap();
    assert!(text.contains("skull_length"));
    // Short run to keep the test fast.
    std::fs::write(&config, text.replace("epochs = 50", "epochs = 30")).unwrap();

    milu(
        dir.path(),
        &["train", "run", "--formats", "burnpack,safetensors"],
    );
    let package = dir.path().join("out_models/skulls");
    assert!(package.join("manifest.toml").is_file());
    assert!(package.join("model.bpk").is_file());
    assert!(package.join("training_history.csv").is_file());
    assert!(
        dir.path()
            .join("out_models/skulls_safetensors/model.safetensors")
            .is_file()
    );

    let model = package.to_str().unwrap();
    milu(
        dir.path(),
        &[
            "test",
            "-m",
            model,
            "-i",
            data,
            "-t",
            "genus",
            "--id-column",
            "catalog",
            "--update-manifest",
        ],
    );
    let report =
        std::fs::read_to_string(dir.path().join("milu_results/skulls_test_report.json")).unwrap();
    let report: serde_json::Value = serde_json::from_str(&report).unwrap();
    assert!(report["accuracy"].as_f64().unwrap() >= 0.9, "{report}");
    assert!(
        dir.path()
            .join("milu_results/skulls_confusion_matrix.csv")
            .is_file()
    );
    let manifest = std::fs::read_to_string(package.join("manifest.toml")).unwrap();
    assert!(manifest.contains("accuracy"));

    milu(
        dir.path(),
        &["infer", "-m", model, "-i", data, "--id-column", "catalog"],
    );
    let predictions =
        std::fs::read_to_string(dir.path().join("milu_results/skulls_predictions.csv")).unwrap();
    assert!(predictions.starts_with("id,label,score,top_k"));
    assert_eq!(predictions.lines().count(), 61);

    milu(
        dir.path(),
        &["embed", "-m", model, "-i", data, "--format", "jsonl"],
    );
    let embeddings =
        std::fs::read_to_string(dir.path().join("milu_results/skulls_embeddings.jsonl")).unwrap();
    assert_eq!(embeddings.lines().count(), 60);

    milu(dir.path(), &["models", "info", "-m", model]);
    milu(
        dir.path(),
        &[
            "convert",
            "-m",
            model,
            "--to",
            "safetensors",
            "-o",
            "converted",
        ],
    );
    assert!(dir.path().join("converted/model.safetensors").is_file());
}

#[test]
fn test_missing_config_fails() {
    let dir = tempfile::tempdir().unwrap();
    let status = Command::new(env!("CARGO_BIN_EXE_milu"))
        .current_dir(dir.path())
        .args(["train", "run", "-c", "absent.toml", "--log-dir", "logs"])
        .output()
        .unwrap()
        .status;
    assert!(!status.success());
}
