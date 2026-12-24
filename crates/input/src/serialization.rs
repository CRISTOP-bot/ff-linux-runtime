use std::fmt;
use std::fs;
use std::path::Path;

use crate::profiles::InputProfile;

#[derive(Debug)]
pub enum ProfileError {
    Io(std::io::Error),
    Encode(String),
    Decode(String),
}

impl fmt::Display for ProfileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "profile I/O error: {e}"),
            Self::Encode(m) => write!(f, "profile encode error: {m}"),
            Self::Decode(m) => write!(f, "profile decode error: {m}"),
        }
    }
}

impl std::error::Error for ProfileError {}

impl From<std::io::Error> for ProfileError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

pub fn profile_to_toml(profile: &InputProfile) -> Result<String, ProfileError> {
    toml::to_string_pretty(profile).map_err(|e| ProfileError::Encode(e.to_string()))
}

pub fn profile_from_toml(text: &str) -> Result<InputProfile, ProfileError> {
    toml::from_str(text).map_err(|e| ProfileError::Decode(e.to_string()))
}

pub fn save_profile(profile: &InputProfile, path: &Path) -> Result<(), ProfileError> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    // Write-then-rename keeps autosave from corrupting a profile on crash.
    let temporary = path.with_extension("toml.tmp");
    fs::write(&temporary, profile_to_toml(profile)?)?;
    fs::rename(&temporary, path)?;
    Ok(())
}

pub fn load_profile(path: &Path) -> Result<InputProfile, ProfileError> {
    profile_from_toml(&fs::read_to_string(path)?)
}
