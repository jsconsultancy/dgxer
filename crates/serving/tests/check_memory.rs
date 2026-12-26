//! `dgx-serve-cuda --check-memory` on a checkpoint that is not of the binary's model. CPU only: the binary exits
//! before any GPU call.

use std::path::Path;
use std::process::Command;

/// The stderr of the binary's `--check-memory` run on `checkpoint`, which must fail. The packed file does not exist.
fn refusal(checkpoint: &Path) -> String {
    let out = Command::new(env!("CARGO_BIN_EXE_dgx-serve-cuda"))
        .args(["--check-memory", "--vision", "--packed", "/nowhere/x.dgxw", "--checkpoint"])
        .arg(checkpoint)
        .env("CUDA_VISIBLE_DEVICES", "")
        .output()
        .unwrap();
    assert!(!out.status.success(), "{}", String::from_utf8_lossy(&out.stdout));
    String::from_utf8_lossy(&out.stderr).into_owned()
}

#[test]
fn check_memory_refuses_another_models_checkpoint_as_a_start_does() {
    let Some(real) = dgx_model::default_checkpoint_dir() else {
        println!("skipped: set DGX_CHECKPOINT to this build's checkpoint");
        return;
    };
    // The checkpoint as it is, linked, but for one size in its config. The folder's name is the revision.
    let top = std::env::temp_dir().join(format!("dgx-check-memory-{}", std::process::id()));
    let other = top.join(real.file_name().unwrap());
    std::fs::create_dir_all(&other).unwrap();
    for entry in std::fs::read_dir(&real).unwrap() {
        let entry = entry.unwrap();
        if entry.file_name() != "config.json" {
            std::os::unix::fs::symlink(entry.path(), other.join(entry.file_name())).unwrap();
        }
    }
    let mut config: serde_json::Value = serde_json::from_slice(&std::fs::read(real.join("config.json")).unwrap()).unwrap();
    let size = &mut config["text_config"]["hidden_size"];
    *size = serde_json::json!(size.as_u64().expect("text_config.hidden_size") / 2);
    std::fs::write(other.join("config.json"), serde_json::to_vec(&config).unwrap()).unwrap();

    let (as_it_is, changed) = (refusal(&real), refusal(&other));
    std::fs::remove_dir_all(&top).unwrap();
    assert!(changed.contains("checkpoint shapes") && changed.contains("hidden_size"), "{changed}");
    assert!(!as_it_is.contains("hidden_size"), "{as_it_is}");
    // With its weights, the real one gets past the model check and stops at the packed file that does not exist. A
    // checkpoint of metadata only is refused for its missing tensors.
    let weights = std::fs::read_dir(&real).unwrap().any(|e| e.unwrap().path().extension().is_some_and(|x| x == "safetensors"));
    if weights {
        assert!(!as_it_is.contains("checkpoint shapes") && as_it_is.contains("x.dgxw"), "{as_it_is}");
    }
    println!("{changed}");
}
