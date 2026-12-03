use std::{path::PathBuf, process::Command};

#[test]
fn layout_cli_reports_normative_bytes() {
    let artifact = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let output = Command::new(env!("CARGO_BIN_EXE_ultravec-kv"))
        .arg("layout")
        .arg(artifact.join("configs/layout-smoke.json"))
        .arg("2048")
        .output()
        .expect("run layout CLI");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let json: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(json["k_row_bytes"], 29);
    assert_eq!(json["v_row_bytes"], 19);
    assert!(json["serialized_metadata_bytes"].as_u64().unwrap() > 0);
    assert!(json["runtime_metadata_bytes"].as_u64().unwrap() > 0);
}
