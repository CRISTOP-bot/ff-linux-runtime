use serde::{Deserialize, Serialize};

/// Position in HUD space: (0,0) top-left, (1,1) bottom-right.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedPoint {
    pub x: f32,
    pub y: f32,
}

impl NormalizedPoint {
    #[must_use]
    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
    #[must_use]
    pub fn clamped(self) -> Self {
        Self {
            x: self.x.clamp(0.0, 1.0),
            y: self.y.clamp(0.0, 1.0),
        }
    }
    #[must_use]
    pub fn is_inside_hud(self) -> bool {
        (0.0..=1.0).contains(&self.x) && (0.0..=1.0).contains(&self.y)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct NormalizedSize {
    pub width: f32,
    pub height: f32,
}

impl NormalizedSize {
    #[must_use]
    pub const fn new(width: f32, height: f32) -> Self {
        Self { width, height }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum MouseButton {
    Left,
    Right,
    Middle,
    Back,
    Forward,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Trigger {
    /// Normalised key name, e.g. "W", "Space", "`ShiftLeft`", "F".
    Keyboard(String),
    Mouse(MouseButton),
    MouseWheelUp,
    MouseWheelDown,
}

impl Trigger {
    #[must_use]
    pub fn keyboard(name: &str) -> Self {
        Self::Keyboard(crate::keyboard::normalize_key_name(name))
    }
}

/// What a trigger does in touch space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum Action {
    /// Press-and-hold touch at the binding position.
    TouchButton,
    /// One tap (down+up) at the binding position.
    Tap,
    /// Virtual joystick anchored at the binding position; direction comes
    /// from the WASD-style key set in the profile.
    Joystick,
    /// Mouse movement drags a touch starting at the binding position
    /// (camera control).
    CameraDrag,
    /// Toggle a held touch on/off with each press.
    ToggleTouch,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Binding {
    pub id: String,
    pub label: String,
    pub trigger: Trigger,
    pub action: Action,
    pub position: NormalizedPoint,
    pub size: NormalizedSize,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

const fn default_true() -> bool {
    true
}

impl Binding {
    #[must_use]
    pub fn contains(&self, point: NormalizedPoint) -> bool {
        let half_w = self.size.width / 2.0;
        let half_h = self.size.height / 2.0;
        (point.x - self.position.x).abs() <= half_w && (point.y - self.position.y).abs() <= half_h
    }

    #[must_use]
    pub fn overlaps(&self, other: &Self) -> bool {
        (self.position.x - other.position.x).abs() < (self.size.width + other.size.width) / 2.0
            && (self.position.y - other.position.y).abs()
                < (self.size.height + other.size.height) / 2.0
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Conflict {
    DuplicateTrigger {
        trigger: Trigger,
        binding_ids: Vec<String>,
    },
    DuplicateId {
        id: String,
    },
    OutOfBounds {
        binding_id: String,
    },
    InvalidSize {
        binding_id: String,
    },
    OverlappingTouchAreas {
        first: String,
        second: String,
    },
}

impl std::fmt::Display for Conflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DuplicateTrigger {
                trigger,
                binding_ids,
            } => {
                write!(
                    f,
                    "trigger {trigger:?} is bound more than once: {}",
                    binding_ids.join(", ")
                )
            }
            Self::DuplicateId { id } => write!(f, "duplicate binding id: {id}"),
            Self::OutOfBounds { binding_id } => {
                write!(f, "binding {binding_id} is outside the HUD area")
            }
            Self::InvalidSize { binding_id } => {
                write!(
                    f,
                    "binding {binding_id} has a non-positive or oversized area"
                )
            }
            Self::OverlappingTouchAreas { first, second } => {
                write!(f, "touch areas {first} and {second} overlap")
            }
        }
    }
}
