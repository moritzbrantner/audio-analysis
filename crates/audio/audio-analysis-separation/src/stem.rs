//! Stem names and the stem layouts of the supported models.

use std::fmt::{Display, Formatter};
use std::str::FromStr;

use media_core::{DetectError, Result};

use crate::demucs::SeparationOutputFormat;

#[derive(
    Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, serde::Serialize, serde::Deserialize,
)]
/// Variants describing stem.
pub enum Stem {
    /// The vocals variant.
    Vocals,
    /// The drums variant.
    Drums,
    /// The bass variant.
    Bass,
    /// The other variant.
    Other,
    /// The guitar variant.
    Guitar,
    /// The piano variant.
    Piano,
    /// The no vocals variant.
    NoVocals,
    /// The custom variant.
    Custom(String),
}

impl Stem {
    /// Borrows this value as a str.
    pub fn as_str(&self) -> &str {
        match self {
            Self::Vocals => "vocals",
            Self::Drums => "drums",
            Self::Bass => "bass",
            Self::Other => "other",
            Self::Guitar => "guitar",
            Self::Piano => "piano",
            Self::NoVocals => "no_vocals",
            Self::Custom(value) => value.as_str(),
        }
    }

    /// Returns residual for.
    pub fn residual_for(primary: &Stem) -> Stem {
        match primary {
            Self::Vocals => Self::NoVocals,
            stem => Self::Custom(format!("no_{}", stem.as_str())),
        }
    }

    /// Returns file name.
    pub fn file_name(&self, format: &SeparationOutputFormat) -> String {
        format!("{}.{}", self.as_str(), format.extension())
    }
}

impl Display for Stem {
    fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Stem {
    type Err = DetectError;

    fn from_str(input: &str) -> Result<Self> {
        let normalized = input.trim().to_ascii_lowercase().replace('-', "_");
        if normalized.is_empty() {
            return Err(DetectError::InvalidArgument(
                "stem must not be empty".to_string(),
            ));
        }
        Ok(match normalized.as_str() {
            "vocals" => Self::Vocals,
            "drums" => Self::Drums,
            "bass" => Self::Bass,
            "other" => Self::Other,
            "guitar" => Self::Guitar,
            "piano" => Self::Piano,
            "no_vocals" => Self::NoVocals,
            _ => Self::Custom(normalized),
        })
    }
}

#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
/// Variants describing stem layout.
pub enum StemLayout {
    /// The four stem variant.
    FourStem,
    /// The six stem variant.
    SixStem,
    /// The two stem variant.
    TwoStem {
        /// The primary value for this variant.
        primary: Stem,
        /// The residual value for this variant.
        residual: Stem,
    },
    /// The custom variant.
    Custom(Vec<Stem>),
}

impl StemLayout {
    /// Returns stems.
    pub fn stems(&self) -> Vec<Stem> {
        match self {
            Self::FourStem => vec![Stem::Vocals, Stem::Drums, Stem::Bass, Stem::Other],
            Self::SixStem => vec![
                Stem::Vocals,
                Stem::Drums,
                Stem::Bass,
                Stem::Other,
                Stem::Guitar,
                Stem::Piano,
            ],
            Self::TwoStem { primary, residual } => vec![primary.clone(), residual.clone()],
            Self::Custom(stems) => stems.clone(),
        }
    }

    pub(crate) fn validate(&self) -> Result<()> {
        if let Self::Custom(stems) = self {
            if stems.is_empty() {
                return Err(DetectError::InvalidArgument(
                    "custom stem layout must contain at least one stem".to_string(),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stem_parsing_normalizes_known_and_custom_values() {
        assert_eq!("vocals".parse::<Stem>().unwrap(), Stem::Vocals);
        assert_eq!("no-vocals".parse::<Stem>().unwrap(), Stem::NoVocals);
        assert_eq!(
            " Lead-Guitar ".parse::<Stem>().unwrap(),
            Stem::Custom("lead_guitar".to_string())
        );
        assert!(" ".parse::<Stem>().is_err());
    }
}
