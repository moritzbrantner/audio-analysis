//! A model bundle on disk, as the native F5 and Vocos paths read it.

use std::fs;
use std::path::{Path, PathBuf};

use model_runtime::{ModelBundleManifest, ModelFileRequest, ModelPreset};

pub(crate) struct LocalBundle<'a> {
    family: &'static str,
    path: &'a Path,
    manifest: Option<ModelBundleManifest>,
}

impl<'a> LocalBundle<'a> {
    /// `family` names the model in error messages.
    pub(crate) fn open(family: &'static str, path: &'a Path) -> Result<Self, String> {
        if !path.exists() {
            return Err(format!(
                "{family} bundle path `{}` does not exist",
                path.display()
            ));
        }
        if !path.is_dir() {
            return Err(format!(
                "{family} bundle path `{}` must be a directory",
                path.display()
            ));
        }
        Ok(Self {
            family,
            path,
            manifest: load_manifest(path)?,
        })
    }

    /// The local path of a repository file: where the manifest put it, else directly in the bundle
    /// or in its `files` directory.
    pub(crate) fn file(&self, remote_path: &str) -> Result<PathBuf, String> {
        let from_manifest = self
            .manifest
            .as_ref()
            .and_then(|manifest| manifest.files.get(remote_path))
            .map(|file| self.path.join(&file.local_path));
        from_manifest
            .into_iter()
            .chain([
                self.path.join(remote_path),
                self.path.join("files").join(remote_path),
            ])
            .find(|path| path.exists())
            .ok_or_else(|| {
                format!(
                    "{} bundle `{}` is missing required file `{remote_path}`",
                    self.family,
                    self.path.display()
                )
            })
    }
}

/// The files a preset cannot do without.
pub(crate) fn required_preset_files(preset: ModelPreset) -> Vec<String> {
    preset
        .spec()
        .files
        .into_iter()
        .filter_map(|file| match file {
            ModelFileRequest::Required(path) => Some(path),
            ModelFileRequest::Optional(_) | ModelFileRequest::FirstAvailable(_) => None,
        })
        .collect()
}

fn load_manifest(bundle: &Path) -> Result<Option<ModelBundleManifest>, String> {
    let manifest_path = bundle.join("manifest.json");
    if !manifest_path.exists() {
        return Ok(None);
    }
    let raw = fs::read_to_string(&manifest_path).map_err(|error| {
        format!(
            "failed to read model bundle manifest `{}`: {error}",
            manifest_path.display()
        )
    })?;
    serde_json::from_str(&raw).map(Some).map_err(|error| {
        format!(
            "failed to parse model bundle manifest `{}`: {error}",
            manifest_path.display()
        )
    })
}
