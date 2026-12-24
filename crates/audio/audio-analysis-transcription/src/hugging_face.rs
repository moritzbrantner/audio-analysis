//! What the Whisper and alignment model lookups share about Hugging Face models.

#[cfg(feature = "model-bundles")]
use std::fmt::Display;
#[cfg(feature = "model-bundles")]
use std::path::Path;

/// Whether the value has the `owner/repository` form.
pub(crate) fn is_repo_id(value: &str) -> bool {
    let mut parts = value.split('/');
    matches!((parts.next(), parts.next(), parts.next()), (Some(owner), Some(repo), None) if !owner.is_empty() && !repo.is_empty())
}

/// A quiet downloader that stores models in `model_dir` or the default Hugging Face cache.
#[cfg(feature = "model-bundles")]
pub(crate) fn downloader(model_dir: Option<&Path>) -> model_runtime::HuggingFaceDownloader {
    let downloader = model_runtime::HuggingFaceDownloader::new().progress(false);
    match model_dir {
        Some(model_dir) => downloader.cache_dir(model_dir.to_path_buf()),
        None => downloader,
    }
}

/// Setup error for a model that is neither cached nor downloadable. `kind` names the model's role.
#[cfg(feature = "model-bundles")]
pub(crate) fn missing_model_error(
    kind: &str,
    model_id: &str,
    required_files: &[&str],
    model_dir: Option<&Path>,
    cache_only: bool,
    source: Option<&dyn Display>,
) -> media_core::DetectError {
    let model_dir = model_dir
        .map(|path| path.display().to_string())
        .unwrap_or_else(|| "<default huggingface cache>".to_string());
    let source = source
        .map(|source| format!(": {source}"))
        .unwrap_or_default();
    crate::setup_error(format!(
        "failed to resolve {kind} `{model_id}`; required files: {}; --model-dir={model_dir}; cache-only={cache_only}{source}",
        required_files.join(", ")
    ))
}
