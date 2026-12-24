//! Labelled reference recordings and the search over their embeddings.

use std::collections::BTreeMap;

use audio_contracts::{DetectError, Result};

use crate::embedding::{AudioEmbedding, AudioEmbeddingExtractor};

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
/// Data type for audio reference.
pub struct AudioReference {
    id: String,
    label: String,
    embeddings: Vec<AudioEmbedding>,
    attributes: BTreeMap<String, String>,
}

impl AudioReference {
    /// Creates a new value.
    pub fn new(id: impl Into<String>, label: impl Into<String>) -> Self {
        Self {
            id: id.into(),
            label: label.into(),
            embeddings: Vec::new(),
            attributes: BTreeMap::new(),
        }
    }

    /// Returns this value with embedding.
    pub fn with_embedding(mut self, embedding: AudioEmbedding) -> Result<Self> {
        self.add_embedding(embedding)?;
        Ok(self)
    }

    /// Returns this value with samples.
    pub fn with_samples<E: AudioEmbeddingExtractor>(
        mut self,
        samples: &[f32],
        sample_rate: u32,
        extractor: &E,
    ) -> Result<Self> {
        self.add_samples(samples, sample_rate, extractor)?;
        Ok(self)
    }

    /// Returns attribute.
    pub fn attribute(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.attributes.insert(key.into(), value.into());
        self
    }

    /// Adds add embedding to this value.
    pub fn add_embedding(&mut self, embedding: AudioEmbedding) -> Result<()> {
        if let Some(dimensions) = self.dimensions() {
            if dimensions != embedding.dimensions() {
                return Err(DetectError::InvalidArgument(format!(
                    "audio reference `{}` has mixed embedding dimensions: {} != {}",
                    self.id,
                    dimensions,
                    embedding.dimensions()
                )));
            }
        }
        self.embeddings.push(embedding);
        Ok(())
    }

    /// Adds add samples to this value.
    pub fn add_samples<E: AudioEmbeddingExtractor>(
        &mut self,
        samples: &[f32],
        sample_rate: u32,
        extractor: &E,
    ) -> Result<()> {
        self.add_embedding(extractor.embed_samples(samples, sample_rate)?)
    }

    /// Returns identifier.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Returns label.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// Returns embeddings.
    pub fn embeddings(&self) -> &[AudioEmbedding] {
        &self.embeddings
    }

    /// Returns attributes.
    pub fn attributes(&self) -> &BTreeMap<String, String> {
        &self.attributes
    }

    /// Returns dimensions.
    pub fn dimensions(&self) -> Option<usize> {
        self.embeddings.first().map(AudioEmbedding::dimensions)
    }
}

#[derive(Debug, Clone, Default, PartialEq)]
/// Data type for audio reference library.
pub struct AudioReferenceLibrary {
    references: BTreeMap<String, AudioReference>,
    dimensions: Option<usize>,
}

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
/// Data type for audio reference library snapshot.
pub struct AudioReferenceLibrarySnapshot {
    /// The version value.
    pub version: u32,
    /// The dimensions value.
    pub dimensions: Option<usize>,
    /// The references value.
    pub references: Vec<AudioReference>,
}

impl AudioReferenceLibrary {
    /// Creates a new value.
    pub fn new() -> Self {
        Self::default()
    }

    /// Adds add reference to this value.
    pub fn add_reference(&mut self, reference: AudioReference) -> Result<()> {
        if reference.id().is_empty() {
            return Err(DetectError::InvalidArgument(
                "audio reference id must not be empty".to_string(),
            ));
        }
        if reference.label().is_empty() {
            return Err(DetectError::InvalidArgument(
                "audio reference label must not be empty".to_string(),
            ));
        }
        let dimensions = reference.dimensions().ok_or_else(|| {
            DetectError::InvalidArgument(format!(
                "audio reference `{}` must contain at least one embedding",
                reference.id()
            ))
        })?;
        self.validate_dimensions(dimensions)?;
        if self.references.contains_key(reference.id()) {
            return Err(DetectError::InvalidArgument(
                "duplicate audio reference id".to_string(),
            ));
        }
        self.dimensions = Some(dimensions);
        self.references
            .insert(reference.id().to_string(), reference);
        Ok(())
    }

    /// Adds add reference embedding to this value.
    pub fn add_reference_embedding(
        &mut self,
        id: impl Into<String>,
        label: impl Into<String>,
        embedding: AudioEmbedding,
    ) -> Result<()> {
        self.add_reference(AudioReference::new(id, label).with_embedding(embedding)?)
    }

    /// Adds add reference samples to this value.
    pub fn add_reference_samples<E: AudioEmbeddingExtractor>(
        &mut self,
        id: impl Into<String>,
        label: impl Into<String>,
        samples: &[f32],
        sample_rate: u32,
        extractor: &E,
    ) -> Result<()> {
        self.add_reference(AudioReference::new(id, label).with_samples(
            samples,
            sample_rate,
            extractor,
        )?)
    }

    /// Adds add sample to this value.
    pub fn add_sample(&mut self, id: &str, embedding: AudioEmbedding) -> Result<()> {
        self.validate_dimensions(embedding.dimensions())?;
        let reference = self.references.get_mut(id).ok_or_else(|| {
            DetectError::InvalidArgument(format!("unknown audio reference id `{id}`"))
        })?;
        reference.add_embedding(embedding)
    }

    /// Adds add sample from samples to this value.
    pub fn add_sample_from_samples<E: AudioEmbeddingExtractor>(
        &mut self,
        id: &str,
        samples: &[f32],
        sample_rate: u32,
        extractor: &E,
    ) -> Result<()> {
        self.add_sample(id, extractor.embed_samples(samples, sample_rate)?)
    }

    /// Returns reference.
    pub fn reference(&self, id: &str) -> Option<&AudioReference> {
        self.references.get(id)
    }

    /// Returns references.
    pub fn references(&self) -> impl Iterator<Item = &AudioReference> {
        self.references.values()
    }

    /// Returns len.
    pub fn len(&self) -> usize {
        self.references.len()
    }

    /// Returns whether is empty.
    pub fn is_empty(&self) -> bool {
        self.references.is_empty()
    }

    /// Returns dimensions.
    pub fn dimensions(&self) -> Option<usize> {
        self.dimensions
    }

    /// Converts this value to snapshot.
    pub fn to_snapshot(&self) -> AudioReferenceLibrarySnapshot {
        AudioReferenceLibrarySnapshot {
            version: 1,
            dimensions: self.dimensions,
            references: self.references.values().cloned().collect(),
        }
    }

    /// Builds this value from snapshot.
    pub fn from_snapshot(snapshot: AudioReferenceLibrarySnapshot) -> Result<Self> {
        if snapshot.version != 1 {
            return Err(DetectError::InvalidArgument(format!(
                "unsupported audio reference library snapshot version `{}`",
                snapshot.version
            )));
        }
        let mut library = Self::new();
        for reference in snapshot.references {
            library.add_reference(reference)?;
        }
        if snapshot.dimensions.is_some() && snapshot.dimensions != library.dimensions {
            return Err(DetectError::InvalidArgument(
                "audio reference library snapshot dimensions did not match references".to_string(),
            ));
        }
        Ok(library)
    }

    /// Converts this value to JSON string.
    pub fn to_json_string(&self) -> Result<String> {
        serde_json::to_string_pretty(&self.to_snapshot())
            .map_err(|err| DetectError::Source(err.to_string()))
    }

    /// Builds this value from JSON str.
    pub fn from_json_str(json: &str) -> Result<Self> {
        let snapshot = serde_json::from_str::<AudioReferenceLibrarySnapshot>(json)
            .map_err(|err| DetectError::Source(err.to_string()))?;
        Self::from_snapshot(snapshot)
    }

    /// Returns search.
    pub fn search(
        &self,
        embedding: &AudioEmbedding,
        options: &AudioMatchOptions,
    ) -> Result<Vec<AudioRecognitionMatch>> {
        options.validate()?;
        self.validate_dimensions(embedding.dimensions())?;
        let mut matches = Vec::new();
        for reference in self.references.values() {
            let Some(score) = best_reference_score(reference, embedding)? else {
                continue;
            };
            if score < options.min_score {
                continue;
            }
            matches.push(AudioRecognitionMatch {
                reference_id: reference.id().to_string(),
                label: reference.label().to_string(),
                score,
                attributes: reference.attributes().clone(),
            });
        }
        matches.sort_by(|left, right| {
            right
                .score
                .total_cmp(&left.score)
                .then_with(|| left.reference_id.cmp(&right.reference_id))
        });
        matches.truncate(options.max_results);
        Ok(matches)
    }

    fn validate_dimensions(&self, dimensions: usize) -> Result<()> {
        if let Some(expected) = self.dimensions {
            if expected != dimensions {
                return Err(DetectError::InvalidArgument(format!(
                    "audio embedding dimensions differ from reference library: {dimensions} != {expected}"
                )));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
/// Data type for audio match options.
pub struct AudioMatchOptions {
    /// The min score value.
    pub min_score: f32,
    /// The max results value.
    pub max_results: usize,
}

impl AudioMatchOptions {
    /// Creates a new value.
    pub fn new(min_score: f32) -> Result<Self> {
        let options = Self {
            min_score,
            ..Self::default()
        };
        options.validate()?;
        Ok(options)
    }

    /// Returns max results.
    pub fn max_results(mut self, value: usize) -> Self {
        self.max_results = value;
        self
    }

    fn validate(&self) -> Result<()> {
        if !self.min_score.is_finite() || !(-1.0..=1.0).contains(&self.min_score) {
            return Err(DetectError::InvalidArgument(
                "minimum audio recognition score must be finite and between -1.0 and 1.0"
                    .to_string(),
            ));
        }
        if self.max_results == 0 {
            return Err(DetectError::InvalidArgument(
                "max audio recognition results must be greater than zero".to_string(),
            ));
        }
        Ok(())
    }
}

impl Default for AudioMatchOptions {
    fn default() -> Self {
        Self {
            min_score: 0.85,
            max_results: 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for audio recognition match.
pub struct AudioRecognitionMatch {
    /// The reference identifier value.
    pub reference_id: String,
    /// Label assigned to this value.
    pub label: String,
    /// Score assigned to this value.
    pub score: f32,
    /// The attributes value.
    pub attributes: BTreeMap<String, String>,
}

#[derive(Debug, Clone, PartialEq)]
/// Data type for audio similarity.
pub struct AudioSimilarity {
    /// Score assigned to this value.
    pub score: f32,
}

/// Returns compare audio samples.
pub fn compare_audio_samples<E: AudioEmbeddingExtractor>(
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
    extractor: &E,
) -> Result<AudioSimilarity> {
    let left = extractor.embed_samples(left, sample_rate)?;
    let right = extractor.embed_samples(right, sample_rate)?;
    Ok(AudioSimilarity {
        score: left.cosine_similarity(&right)?,
    })
}

fn best_reference_score(
    reference: &AudioReference,
    embedding: &AudioEmbedding,
) -> Result<Option<f32>> {
    let mut best = None;
    for reference_embedding in reference.embeddings() {
        let score = reference_embedding.cosine_similarity(embedding)?;
        best = Some(best.map(|value: f32| value.max(score)).unwrap_or(score));
    }
    Ok(best)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{embedder, sine};

    #[test]
    fn embedding_validation_rejects_empty_non_finite_and_mismatched_dimensions() {
        assert!(AudioEmbedding::new(Vec::<f32>::new()).is_err());
        assert!(AudioEmbedding::new(vec![f32::NAN]).is_err());
        assert!(AudioEmbedding::new(vec![0.0, 0.0]).is_err());
        let left = AudioEmbedding::new(vec![1.0, 0.0]).unwrap();
        let right = AudioEmbedding::new(vec![1.0, 0.0, 0.0]).unwrap();
        assert!(left.cosine_similarity(&right).is_err());
    }

    #[test]
    fn compares_similar_audio_above_different_audio() {
        let extractor = embedder();
        let a = sine(440.0, 8_000, 0.5);
        let b = sine(445.0, 8_000, 0.5);
        let c = sine(1_600.0, 8_000, 0.5);

        let similar = compare_audio_samples(&a, &b, 8_000, &extractor).unwrap();
        let different = compare_audio_samples(&a, &c, 8_000, &extractor).unwrap();

        assert!(similar.score > different.score);
    }

    #[test]
    fn reference_library_searches_nearest_sample() {
        let extractor = embedder();
        let mut library = AudioReferenceLibrary::new();
        library
            .add_reference_samples(
                "low",
                "Low tone",
                &sine(220.0, 8_000, 0.5),
                8_000,
                &extractor,
            )
            .unwrap();
        library
            .add_reference_samples(
                "high",
                "High tone",
                &sine(1_600.0, 8_000, 0.5),
                8_000,
                &extractor,
            )
            .unwrap();
        let query = extractor
            .embed_samples(&sine(225.0, 8_000, 0.5), 8_000)
            .unwrap();

        let matches = library
            .search(&query, &AudioMatchOptions::default())
            .unwrap();

        assert_eq!(matches[0].reference_id, "low");
    }

    #[test]
    fn reference_library_rejects_duplicate_and_mixed_dimensions() {
        let mut library = AudioReferenceLibrary::new();
        library
            .add_reference_embedding("a", "A", AudioEmbedding::new(vec![1.0, 0.0]).unwrap())
            .unwrap();
        assert!(library
            .add_reference_embedding(
                "a",
                "Duplicate",
                AudioEmbedding::new(vec![1.0, 0.0]).unwrap()
            )
            .is_err());
        assert!(library
            .add_reference_embedding("b", "B", AudioEmbedding::new(vec![1.0, 0.0, 0.0]).unwrap())
            .is_err());
        let mut reference = AudioReference::new("mixed", "Mixed")
            .with_embedding(AudioEmbedding::new(vec![1.0, 0.0]).unwrap())
            .unwrap();
        assert!(reference
            .add_embedding(AudioEmbedding::new(vec![1.0, 0.0, 0.0]).unwrap())
            .is_err());
    }

    #[test]
    fn match_options_validate_score_range_and_result_count() {
        assert!(AudioMatchOptions::new(-1.1).is_err());
        assert!(AudioMatchOptions::new(1.1).is_err());
        assert!(AudioMatchOptions::new(f32::NAN).is_err());

        let mut library = AudioReferenceLibrary::new();
        library
            .add_reference_embedding("a", "A", AudioEmbedding::new(vec![1.0, 0.0]).unwrap())
            .unwrap();
        let query = AudioEmbedding::new(vec![1.0, 0.0]).unwrap();
        assert!(library
            .search(
                &query,
                &AudioMatchOptions {
                    min_score: -1.0,
                    max_results: 0,
                },
            )
            .is_err());
    }

    #[test]
    fn search_order_is_deterministic_for_equal_scores() {
        let mut library = AudioReferenceLibrary::new();
        library
            .add_reference_embedding("b", "B", AudioEmbedding::new(vec![1.0, 0.0]).unwrap())
            .unwrap();
        library
            .add_reference_embedding("a", "A", AudioEmbedding::new(vec![1.0, 0.0]).unwrap())
            .unwrap();
        let matches = library
            .search(
                &AudioEmbedding::new(vec![1.0, 0.0]).unwrap(),
                &AudioMatchOptions {
                    min_score: -1.0,
                    max_results: 2,
                },
            )
            .unwrap();
        assert_eq!(matches[0].reference_id, "a");
        assert_eq!(matches[1].reference_id, "b");
    }

    #[test]
    fn adding_extra_sample_improves_match() {
        let extractor = embedder();
        let mut library = AudioReferenceLibrary::new();
        library
            .add_reference_samples("tone", "Tone", &sine(220.0, 8_000, 0.5), 8_000, &extractor)
            .unwrap();
        let query = extractor
            .embed_samples(&sine(440.0, 8_000, 0.5), 8_000)
            .unwrap();
        let before = library
            .search(
                &query,
                &AudioMatchOptions {
                    min_score: -1.0,
                    max_results: 1,
                },
            )
            .unwrap()[0]
            .score;

        library
            .add_sample_from_samples("tone", &sine(440.0, 8_000, 0.5), 8_000, &extractor)
            .unwrap();
        let after = library
            .search(
                &query,
                &AudioMatchOptions {
                    min_score: -1.0,
                    max_results: 1,
                },
            )
            .unwrap()[0]
            .score;

        assert!(after > before);
    }

    #[test]
    fn reference_library_round_trips_through_json_snapshot() {
        let extractor = embedder();
        let mut library = AudioReferenceLibrary::new();
        library
            .add_reference_samples("a4", "A4", &sine(440.0, 8_000, 0.25), 8_000, &extractor)
            .unwrap();
        let json = library.to_json_string().unwrap();
        let restored = AudioReferenceLibrary::from_json_str(&json).unwrap();
        assert_eq!(restored.len(), 1);
        assert_eq!(restored.dimensions(), library.dimensions());
        assert_eq!(restored.reference("a4").unwrap().label(), "A4");
    }
}
