use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::bindings::{
    Action, Binding, Conflict, MouseButton, NormalizedPoint, NormalizedSize, Trigger,
};

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Sensitivity {
    pub horizontal: f32,
    pub vertical: f32,
    pub ads_horizontal: f32,
    pub ads_vertical: f32,
    #[serde(default)]
    pub invert_y: bool,
}

impl Default for Sensitivity {
    fn default() -> Self {
        Self {
            horizontal: 1.0,
            vertical: 1.0,
            ads_horizontal: 0.6,
            ads_vertical: 0.6,
            invert_y: false,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct InputProfile {
    pub name: String,
    #[serde(default = "default_version")]
    pub version: u32,
    #[serde(default)]
    pub sensitivity: Sensitivity,
    #[serde(default = "default_deadzone")]
    pub joystick_deadzone: f32,
    #[serde(default = "default_radius")]
    pub joystick_radius: f32,
    pub bindings: Vec<Binding>,
}

const fn default_version() -> u32 {
    1
}
const fn default_deadzone() -> f32 {
    0.15
}
const fn default_radius() -> f32 {
    0.08
}

impl InputProfile {
    /// Generic shooter layout. Positions are starting points for the visual
    /// editor, not extracted game data.
    #[must_use]
    pub fn default_profile() -> Self {
        let binding = |id: &str,
                       label: &str,
                       trigger: Trigger,
                       action: Action,
                       x: f32,
                       y: f32,
                       w: f32,
                       h: f32| Binding {
            id: id.to_owned(),
            label: label.to_owned(),
            trigger,
            action,
            position: NormalizedPoint::new(x, y),
            size: NormalizedSize::new(w, h),
            enabled: true,
        };
        Self {
            name: "Default".to_owned(),
            version: 1,
            sensitivity: Sensitivity::default(),
            joystick_deadzone: default_deadzone(),
            joystick_radius: default_radius(),
            bindings: vec![
                binding(
                    "move",
                    "Move (WASD)",
                    Trigger::keyboard("W"),
                    Action::Joystick,
                    0.16,
                    0.72,
                    0.20,
                    0.34,
                ),
                binding(
                    "camera",
                    "Camera",
                    Trigger::Mouse(MouseButton::Left),
                    Action::CameraDrag,
                    0.65,
                    0.45,
                    0.50,
                    0.70,
                ),
                binding(
                    "fire",
                    "Fire",
                    Trigger::Mouse(MouseButton::Right),
                    Action::TouchButton,
                    0.88,
                    0.68,
                    0.11,
                    0.19,
                ),
                binding(
                    "jump",
                    "Jump",
                    Trigger::keyboard("Space"),
                    Action::TouchButton,
                    0.92,
                    0.48,
                    0.08,
                    0.14,
                ),
                binding(
                    "crouch",
                    "Crouch",
                    Trigger::keyboard("C"),
                    Action::ToggleTouch,
                    0.84,
                    0.50,
                    0.07,
                    0.12,
                ),
                binding(
                    "reload",
                    "Reload",
                    Trigger::keyboard("R"),
                    Action::Tap,
                    0.76,
                    0.78,
                    0.07,
                    0.12,
                ),
                binding(
                    "interact",
                    "Interact",
                    Trigger::keyboard("F"),
                    Action::Tap,
                    0.68,
                    0.62,
                    0.08,
                    0.14,
                ),
                binding(
                    "sprint",
                    "Sprint",
                    Trigger::keyboard("ShiftLeft"),
                    Action::TouchButton,
                    0.10,
                    0.50,
                    0.08,
                    0.14,
                ),
                binding(
                    "map",
                    "Map",
                    Trigger::keyboard("M"),
                    Action::Tap,
                    0.93,
                    0.10,
                    0.07,
                    0.12,
                ),
                binding(
                    "inventory",
                    "Inventory",
                    Trigger::keyboard("Tab"),
                    Action::Tap,
                    0.07,
                    0.10,
                    0.07,
                    0.12,
                ),
            ],
        }
    }

    /// All detectable conflicts. Overlapping camera/joystick areas are not
    /// reported because they legitimately cover large HUD regions.
    #[must_use]
    pub fn conflicts(&self) -> Vec<Conflict> {
        let mut conflicts = Vec::new();
        let mut ids = HashSet::new();
        let mut by_trigger: HashMap<Trigger, Vec<String>> = HashMap::new();
        for binding in &self.bindings {
            if !ids.insert(binding.id.clone()) {
                conflicts.push(Conflict::DuplicateId {
                    id: binding.id.clone(),
                });
            }
            if binding.enabled && binding.action != Action::Joystick {
                by_trigger
                    .entry(binding.trigger.clone())
                    .or_default()
                    .push(binding.id.clone());
            }
            if !binding.position.is_inside_hud() {
                conflicts.push(Conflict::OutOfBounds {
                    binding_id: binding.id.clone(),
                });
            }
            if binding.size.width <= 0.0
                || binding.size.height <= 0.0
                || binding.size.width > 1.0
                || binding.size.height > 1.0
            {
                conflicts.push(Conflict::InvalidSize {
                    binding_id: binding.id.clone(),
                });
            }
        }
        for (trigger, binding_ids) in by_trigger {
            if binding_ids.len() > 1 {
                conflicts.push(Conflict::DuplicateTrigger {
                    trigger,
                    binding_ids,
                });
            }
        }
        let buttons: Vec<&Binding> = self
            .bindings
            .iter()
            .filter(|b| {
                b.enabled
                    && matches!(
                        b.action,
                        Action::TouchButton | Action::Tap | Action::ToggleTouch
                    )
            })
            .collect();
        for (i, first) in buttons.iter().enumerate() {
            for second in &buttons[i + 1..] {
                if first.overlaps(second) {
                    conflicts.push(Conflict::OverlappingTouchAreas {
                        first: first.id.clone(),
                        second: second.id.clone(),
                    });
                }
            }
        }
        conflicts
    }

    pub fn restore_defaults(&mut self) {
        *self = Self::default_profile();
    }
}

/// Filesystem-backed collection of profiles (`<name>.toml` per profile).
pub struct ProfileManager {
    directory: PathBuf,
}

impl ProfileManager {
    pub fn new(directory: impl Into<PathBuf>) -> std::io::Result<Self> {
        let directory = directory.into();
        fs::create_dir_all(&directory)?;
        Ok(Self { directory })
    }

    fn path_for(&self, name: &str) -> PathBuf {
        let safe: String = name
            .chars()
            .map(|c| {
                if c.is_alphanumeric() || c == '-' || c == '_' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        self.directory.join(format!("{safe}.toml"))
    }

    pub fn list(&self) -> std::io::Result<Vec<String>> {
        let mut names = Vec::new();
        for entry in fs::read_dir(&self.directory)? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "toml") {
                if let Some(stem) = path.file_stem() {
                    names.push(stem.to_string_lossy().into_owned());
                }
            }
        }
        names.sort();
        Ok(names)
    }

    pub fn save(
        &self,
        profile: &InputProfile,
    ) -> Result<PathBuf, crate::serialization::ProfileError> {
        let path = self.path_for(&profile.name);
        crate::serialization::save_profile(profile, &path)?;
        Ok(path)
    }

    pub fn load(&self, name: &str) -> Result<InputProfile, crate::serialization::ProfileError> {
        crate::serialization::load_profile(&self.path_for(name))
    }

    pub fn duplicate(
        &self,
        source_name: &str,
        new_name: &str,
    ) -> Result<InputProfile, crate::serialization::ProfileError> {
        let mut profile = self.load(source_name)?;
        new_name.clone_into(&mut profile.name);
        self.save(&profile)?;
        Ok(profile)
    }

    pub fn import(
        &self,
        source: &Path,
    ) -> Result<InputProfile, crate::serialization::ProfileError> {
        let profile = crate::serialization::load_profile(source)?;
        self.save(&profile)?;
        Ok(profile)
    }

    pub fn export(
        &self,
        name: &str,
        destination: &Path,
    ) -> Result<(), crate::serialization::ProfileError> {
        let profile = self.load(name)?;
        crate::serialization::save_profile(&profile, destination)
    }
}
