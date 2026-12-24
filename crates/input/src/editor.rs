use std::path::PathBuf;

use crate::bindings::{Binding, Conflict, NormalizedPoint, NormalizedSize};
use crate::profiles::InputProfile;
use crate::serialization::{save_profile, ProfileError};

/// Editor model behind the visual HUD editor. Every mutation optionally
/// autosaves. Dragging in the GUI calls `move_binding` with normalised
/// coordinates; resizing calls `resize_binding`.
pub struct Editor {
    pub profile: InputProfile,
    autosave_path: Option<PathBuf>,
    pub snap_grid: Option<f32>,
}

impl Editor {
    #[must_use]
    pub fn new(profile: InputProfile) -> Self {
        Self {
            profile,
            autosave_path: None,
            snap_grid: None,
        }
    }

    #[must_use]
    pub fn with_autosave(mut self, path: PathBuf) -> Self {
        self.autosave_path = Some(path);
        self
    }

    fn autosave(&self) -> Result<(), ProfileError> {
        match &self.autosave_path {
            Some(path) => save_profile(&self.profile, path),
            None => Ok(()),
        }
    }

    fn snapped(&self, value: f32) -> f32 {
        match self.snap_grid {
            Some(grid) if grid > 0.0 => (value / grid).round() * grid,
            _ => value,
        }
    }

    pub fn move_binding(
        &mut self,
        id: &str,
        position: NormalizedPoint,
    ) -> Result<bool, ProfileError> {
        let position =
            NormalizedPoint::new(self.snapped(position.x), self.snapped(position.y)).clamped();
        let Some(binding) = self.profile.bindings.iter_mut().find(|b| b.id == id) else {
            return Ok(false);
        };
        binding.position = position;
        self.autosave()?;
        Ok(true)
    }

    pub fn resize_binding(&mut self, id: &str, size: NormalizedSize) -> Result<bool, ProfileError> {
        let Some(binding) = self.profile.bindings.iter_mut().find(|b| b.id == id) else {
            return Ok(false);
        };
        binding.size =
            NormalizedSize::new(size.width.clamp(0.01, 1.0), size.height.clamp(0.01, 1.0));
        self.autosave()?;
        Ok(true)
    }

    pub fn add_binding(&mut self, binding: Binding) -> Result<(), ProfileError> {
        self.profile.bindings.push(binding);
        self.autosave()
    }

    pub fn remove_binding(&mut self, id: &str) -> Result<bool, ProfileError> {
        let before = self.profile.bindings.len();
        self.profile.bindings.retain(|b| b.id != id);
        let removed = self.profile.bindings.len() != before;
        if removed {
            self.autosave()?;
        }
        Ok(removed)
    }

    pub fn restore_defaults(&mut self) -> Result<(), ProfileError> {
        let name = self.profile.name.clone();
        self.profile.restore_defaults();
        self.profile.name = name;
        self.autosave()
    }

    #[must_use]
    pub fn conflicts(&self) -> Vec<Conflict> {
        self.profile.conflicts()
    }

    /// Topmost binding at a HUD point (last drawn wins), for GUI picking.
    #[must_use]
    pub fn binding_at(&self, point: NormalizedPoint) -> Option<&Binding> {
        self.profile
            .bindings
            .iter()
            .rev()
            .find(|b| b.enabled && b.contains(point))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bindings::{Action, MouseButton, Trigger};
    use crate::serialization::{profile_from_toml, profile_to_toml};
    use crate::touch::{InputMapper, TouchPhase};

    #[test]
    fn default_profile_has_no_conflicts() {
        let profile = InputProfile::default_profile();
        assert!(profile.conflicts().is_empty(), "{:?}", profile.conflicts());
    }

    #[test]
    fn duplicate_trigger_is_a_conflict() {
        let mut profile = InputProfile::default_profile();
        profile.bindings.push(Binding {
            id: "fire2".into(),
            label: "Fire 2".into(),
            trigger: Trigger::Mouse(MouseButton::Right),
            action: Action::TouchButton,
            position: NormalizedPoint::new(0.5, 0.5),
            size: NormalizedSize::new(0.05, 0.05),
            enabled: true,
        });
        assert!(profile
            .conflicts()
            .iter()
            .any(|c| matches!(c, Conflict::DuplicateTrigger { .. })));
    }

    #[test]
    fn toml_round_trip() {
        let profile = InputProfile::default_profile();
        let text = profile_to_toml(&profile).expect("encode");
        let decoded = profile_from_toml(&text).expect("decode");
        assert_eq!(decoded, profile);
    }

    #[test]
    fn editor_moves_and_clamps() {
        let mut editor = Editor::new(InputProfile::default_profile());
        assert!(editor
            .move_binding("fire", NormalizedPoint::new(2.0, -1.0))
            .expect("move"));
        let fire = editor
            .profile
            .bindings
            .iter()
            .find(|b| b.id == "fire")
            .expect("fire exists");
        assert_eq!(fire.position, NormalizedPoint::new(1.0, 0.0));
    }

    #[test]
    fn wasd_produces_joystick_touch() {
        let mut mapper = InputMapper::new(InputProfile::default_profile());
        let events = mapper.key_down("w");
        assert!(events.iter().any(|e| e.phase == TouchPhase::Down));
        let events = mapper.key_up("w");
        assert!(events.iter().any(|e| e.phase == TouchPhase::Up));
    }

    #[test]
    fn fire_button_press_and_release() {
        let mut mapper = InputMapper::new(InputProfile::default_profile());
        let down = mapper.mouse_button(MouseButton::Right, true);
        assert_eq!(down.len(), 1);
        assert_eq!(down[0].phase, TouchPhase::Down);
        let up = mapper.mouse_button(MouseButton::Right, false);
        assert_eq!(up.len(), 1);
        assert_eq!(up[0].phase, TouchPhase::Up);
        assert_eq!(down[0].pointer_id, up[0].pointer_id);
    }
}
