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

/// Reddish and bluish PNGs in `root/<class>/`.
fn write_image_folder(root: &Path, n: u32) {
    for (class, base) in [("red", [200u8, 40, 40]), ("blue", [40u8, 40, 200])] {
        let dir = root.join(class);
        std::fs::create_dir_all(&dir).unwrap();
        for i in 0..n {
            let image = image::RgbImage::from_fn(40, 40, |x, y| {
                let noise = ((x * 7 + y * 13 + i * 31) % 40) as u8;
                image::Rgb([base[0] + noise, base[1] + noise, base[2] + noise])
            });
            image.save(dir.join(format!("{class}_{i}.png"))).unwrap();
        }
    }
}

/// A NAHPU data package with two identified specimen photos.
fn write_nahpu_package(dir: &Path) {
    let project = serde_json::json!({
        "records": {
            "specimen": [
                {"uuid": "s1", "speciesID": 1, "museumID": "MVZ 1"},
                {"uuid": "s2", "speciesID": 2, "museumID": "MVZ 2"}
            ],
            "taxonomy": [
                {"id": 1, "genus": "Rattus", "specificEpithet": "rattus"},
                {"id": 2, "genus": "Mus", "specificEpithet": "musculus"}
            ],
            "media": [
                {"primaryId": 1, "category": "specimen"},
                {"primaryId": 2, "category": "specimen"}
            ],
            "specimenMedia": [
                {"specimenUuid": "s1", "mediaId": 1},
                {"specimenUuid": "s2", "mediaId": 2}
            ]
        },
        "media": [
            {"sourceId": "media:1", "archivePath": "media/1-a.png"},
            {"sourceId": "media:2", "archivePath": "media/2-b.png"}
        ]
    });
    std::fs::create_dir_all(dir.join("media")).unwrap();
    std::fs::write(dir.join("nahpu-project.json"), project.to_string()).unwrap();
    for name in ["1-a.png", "2-b.png"] {
        image::RgbImage::from_pixel(40, 40, image::Rgb([90, 120, 30]))
            .save(dir.join("media").join(name))
            .unwrap();
    }
}

#[test]
fn test_image_train_test_infer_embed() {
    let dir = tempfile::tempdir().unwrap();
    write_image_folder(&dir.path().join("photos"), 6);
    milu(
        dir.path(),
        &[
            "train",
            "init",
            "-i",
            "photos",
            "--arch",
            "mobilenet_v2",
            "--image-size",
            "32",
            "-n",
            "colors",
        ],
    );
    let config = dir.path().join("milu_train.toml");
    let text = std::fs::read_to_string(&config).unwrap();
    assert!(text.contains("type = \"image_folder\""), "{text}");
    assert!(text.contains("type = \"mobilenet_v2\""), "{text}");
    std::fs::write(&config, text.replace("epochs = 50", "epochs = 1")).unwrap();
    milu(dir.path(), &["train", "run"]);

    let model = "out_models/colors";
    milu(dir.path(), &["test", "-m", model, "-i", "photos"]);
    assert!(
        dir.path()
            .join("milu_results/colors_confusion_matrix.csv")
            .is_file()
    );
    milu(
        dir.path(),
        &["infer", "-m", model, "-i", "photos/red/red_0.png"],
    );
    let predictions =
        std::fs::read_to_string(dir.path().join("milu_results/colors_predictions.csv")).unwrap();
    assert!(
        predictions
            .lines()
            .nth(1)
            .unwrap()
            .starts_with("red_0.png,")
    );

    write_nahpu_package(&dir.path().join("package"));
    milu(dir.path(), &["embed", "-m", model, "-i", "package"]);
    let embeddings =
        std::fs::read_to_string(dir.path().join("milu_results/colors_embeddings.csv")).unwrap();
    let ids: Vec<&str> = embeddings
        .lines()
        .skip(1)
        .map(|line| line.split(',').next().unwrap())
        .collect();
    assert_eq!(ids, vec!["MVZ 1:1", "MVZ 2:2"]);

    milu(
        dir.path(),
        &[
            "train",
            "init",
            "-i",
            "package",
            "--rank",
            "genus",
            "-c",
            "nahpu.toml",
            "--base-model",
            model,
        ],
    );
    let text = std::fs::read_to_string(dir.path().join("nahpu.toml")).unwrap();
    assert!(
        text.contains("type = \"nahpu\"") && text.contains("rank = \"genus\""),
        "{text}"
    );
    assert!(text.contains("strategy = \"head_only\""), "{text}");
}

#[test]
fn test_models_list() {
    let dir = tempfile::tempdir().unwrap();
    milu(dir.path(), &["models", "list"]);
}
