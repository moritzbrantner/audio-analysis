//! Finds models that are already in a local cache. Nothing here downloads.
//!
//! `moenarch-model-runtime` owns this lookup from its next release on
//! (`hugging_face_model_dirs`); this module goes away once that version is used.

use std::env::var_os;
use std::ffi::OsString;
use std::path::{Path, PathBuf};

/// Directories that may hold `model_id`, best match first.
///
/// An explicit `model_dir` replaces the Hugging Face hub cache. The first entry
/// is the searched root itself, for a directory that holds exactly one model.
/// Then come the `org--name` layout, the snapshot `refs/main` names, and every
/// other cached snapshot.
pub(crate) fn model_dir_candidates(model_dir: Option<&Path>, model_id: &str) -> Vec<PathBuf> {
    let Some(root) = model_dir
        .map(Path::to_path_buf)
        .or_else(|| hub_cache_from(var_os("HF_HOME"), var_os("HOME")))
    else {
        return Vec::new();
    };
    let flat_id = model_id.replace('/', "--");
    let repo = root.join(format!("models--{flat_id}"));
    let snapshots = repo.join("snapshots");
    let mut candidates = vec![root.clone(), root.join(&flat_id)];
    if let Ok(snapshot) = std::fs::read_to_string(repo.join("refs/main")) {
        candidates.push(snapshots.join(snapshot.trim()));
    }
    if let Ok(entries) = std::fs::read_dir(&snapshots) {
        candidates.extend(entries.flatten().map(|entry| entry.path()));
    }
    candidates
}

/// `HF_HOME/hub`, else `$HOME/.cache/huggingface/hub`.
fn hub_cache_from(hf_home: Option<OsString>, home: Option<OsString>) -> Option<PathBuf> {
    hf_home
        .map(PathBuf::from)
        .or_else(|| home.map(|home| PathBuf::from(home).join(".cache/huggingface")))
        .map(|hf_home| hf_home.join("hub"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hf_home_wins_over_home() {
        let var = |value: &str| Some(OsString::from(value));
        assert_eq!(
            hub_cache_from(var("/hf"), var("/home/me")),
            Some(PathBuf::from("/hf/hub"))
        );
        assert_eq!(
            hub_cache_from(None, var("/home/me")),
            Some(PathBuf::from("/home/me/.cache/huggingface/hub"))
        );
        assert_eq!(hub_cache_from(None, None), None);
    }

    #[test]
    fn candidates_prefer_the_snapshot_named_by_refs_main() {
        let root = tempfile::tempdir().unwrap();
        let repo = root.path().join("models--org--name");
        for snapshot in ["aaa", "bbb"] {
            std::fs::create_dir_all(repo.join("snapshots").join(snapshot)).unwrap();
        }
        std::fs::create_dir_all(repo.join("refs")).unwrap();
        std::fs::write(repo.join("refs/main"), "bbb\n").unwrap();

        let candidates = model_dir_candidates(Some(root.path()), "org/name");

        assert_eq!(
            candidates[..3],
            [
                root.path().to_path_buf(),
                root.path().join("org--name"),
                repo.join("snapshots/bbb"),
            ]
        );
        assert!(candidates[3..].contains(&repo.join("snapshots/aaa")));
    }
}
