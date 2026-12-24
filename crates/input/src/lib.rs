//! Customizable keyboard/mouse to touch mapping.
//!
//! This crate is the testable core of the control editor: profiles,
//! bindings, conflict detection, editor operations (move/resize/add/remove),
//! TOML import/export, and conversion of physical input into touch events.
//! The visual editor (dragging controls over a HUD representation) is a GUI
//! milestone built on top of [`editor::Editor`]; it is not simulated here.

pub mod bindings;
pub mod editor;
pub mod keyboard;
pub mod mouse;
pub mod profiles;
pub mod serialization;
pub mod touch;

pub use bindings::{
    Action, Binding, Conflict, MouseButton, NormalizedPoint, NormalizedSize, Trigger,
};
pub use editor::Editor;
pub use profiles::{InputProfile, ProfileManager, Sensitivity};
pub use touch::{InputMapper, TouchEvent, TouchPhase};
