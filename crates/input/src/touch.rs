use std::collections::{HashMap, HashSet};

use crate::bindings::{Action, MouseButton, NormalizedPoint, Trigger};
use crate::keyboard::wasd_vector;
use crate::mouse::camera_delta;
use crate::profiles::InputProfile;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TouchPhase {
    Down,
    Move,
    Up,
}

/// A synthetic touch in normalised HUD coordinates. The runtime turns these
/// into Android `MotionEvent`s through its input compatibility layer; this
/// crate only defines and produces them.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TouchEvent {
    pub pointer_id: u32,
    pub phase: TouchPhase,
    pub position: NormalizedPoint,
}

/// Stateful mapper from physical input to touch events for one profile.
pub struct InputMapper {
    profile: InputProfile,
    pressed_keys: HashSet<String>,
    active_pointers: HashMap<String, u32>,
    toggled_on: HashSet<String>,
    next_pointer_id: u32,
    aiming: bool,
    camera_position: Option<NormalizedPoint>,
}

impl InputMapper {
    #[must_use]
    pub fn new(profile: InputProfile) -> Self {
        Self {
            profile,
            pressed_keys: HashSet::new(),
            active_pointers: HashMap::new(),
            toggled_on: HashSet::new(),
            next_pointer_id: 1,
            aiming: false,
            camera_position: None,
        }
    }

    pub fn set_aiming(&mut self, aiming: bool) {
        self.aiming = aiming;
    }

    fn allocate_pointer(&mut self, binding_id: &str) -> u32 {
        if let Some(id) = self.active_pointers.get(binding_id) {
            return *id;
        }
        let id = self.next_pointer_id;
        self.next_pointer_id += 1;
        self.active_pointers.insert(binding_id.to_owned(), id);
        id
    }

    fn release_pointer(&mut self, binding_id: &str) -> Option<u32> {
        self.active_pointers.remove(binding_id)
    }

    pub fn key_down(&mut self, key: &str) -> Vec<TouchEvent> {
        let key = crate::keyboard::normalize_key_name(key);
        if !self.pressed_keys.insert(key.clone()) {
            return Vec::new(); // key repeat
        }
        let mut events = Vec::new();
        for binding in self.profile.bindings.clone() {
            if !binding.enabled || binding.trigger != Trigger::Keyboard(key.clone()) {
                continue;
            }
            match binding.action {
                Action::TouchButton => {
                    let pointer_id = self.allocate_pointer(&binding.id);
                    events.push(TouchEvent {
                        pointer_id,
                        phase: TouchPhase::Down,
                        position: binding.position,
                    });
                }
                Action::Tap => {
                    let pointer_id = self.allocate_pointer(&binding.id);
                    events.push(TouchEvent {
                        pointer_id,
                        phase: TouchPhase::Down,
                        position: binding.position,
                    });
                    events.push(TouchEvent {
                        pointer_id,
                        phase: TouchPhase::Up,
                        position: binding.position,
                    });
                    self.release_pointer(&binding.id);
                }
                Action::ToggleTouch => {
                    if self.toggled_on.remove(&binding.id) {
                        if let Some(pointer_id) = self.release_pointer(&binding.id) {
                            events.push(TouchEvent {
                                pointer_id,
                                phase: TouchPhase::Up,
                                position: binding.position,
                            });
                        }
                    } else {
                        self.toggled_on.insert(binding.id.clone());
                        let pointer_id = self.allocate_pointer(&binding.id);
                        events.push(TouchEvent {
                            pointer_id,
                            phase: TouchPhase::Down,
                            position: binding.position,
                        });
                    }
                }
                Action::Joystick | Action::CameraDrag => {}
            }
        }
        events.extend(self.joystick_events());
        events
    }

    pub fn key_up(&mut self, key: &str) -> Vec<TouchEvent> {
        let key = crate::keyboard::normalize_key_name(key);
        self.pressed_keys.remove(&key);
        let mut events = Vec::new();
        for binding in self.profile.bindings.clone() {
            if !binding.enabled || binding.trigger != Trigger::Keyboard(key.clone()) {
                continue;
            }
            if binding.action == Action::TouchButton {
                if let Some(pointer_id) = self.release_pointer(&binding.id) {
                    events.push(TouchEvent {
                        pointer_id,
                        phase: TouchPhase::Up,
                        position: binding.position,
                    });
                }
            }
        }
        events.extend(self.joystick_events());
        events
    }

    pub fn mouse_button(&mut self, button: MouseButton, pressed: bool) -> Vec<TouchEvent> {
        let mut events = Vec::new();
        for binding in self.profile.bindings.clone() {
            if !binding.enabled || binding.trigger != Trigger::Mouse(button) {
                continue;
            }
            match binding.action {
                Action::TouchButton | Action::CameraDrag => {
                    if pressed {
                        let pointer_id = self.allocate_pointer(&binding.id);
                        if binding.action == Action::CameraDrag {
                            self.camera_position = Some(binding.position);
                        }
                        events.push(TouchEvent {
                            pointer_id,
                            phase: TouchPhase::Down,
                            position: binding.position,
                        });
                    } else if let Some(pointer_id) = self.release_pointer(&binding.id) {
                        if binding.action == Action::CameraDrag {
                            self.camera_position = None;
                        }
                        events.push(TouchEvent {
                            pointer_id,
                            phase: TouchPhase::Up,
                            position: binding.position,
                        });
                    }
                }
                Action::Tap if pressed => {
                    let pointer_id = self.allocate_pointer(&binding.id);
                    events.push(TouchEvent {
                        pointer_id,
                        phase: TouchPhase::Down,
                        position: binding.position,
                    });
                    events.push(TouchEvent {
                        pointer_id,
                        phase: TouchPhase::Up,
                        position: binding.position,
                    });
                    self.release_pointer(&binding.id);
                }
                _ => {}
            }
        }
        events
    }

    /// Mouse movement while a camera-drag binding is held. When no camera
    /// binding is held this is a no-op; a future always-on camera mode is a
    /// profile option, not hidden behaviour.
    pub fn mouse_move(
        &mut self,
        dx_pixels: f32,
        dy_pixels: f32,
        viewport_width: f32,
        viewport_height: f32,
    ) -> Vec<TouchEvent> {
        let Some(current) = self.camera_position else {
            return Vec::new();
        };
        let (dx, dy) = camera_delta(
            dx_pixels,
            dy_pixels,
            &self.profile.sensitivity,
            self.aiming,
            viewport_width,
            viewport_height,
        );
        let next = NormalizedPoint::new(current.x + dx, current.y + dy).clamped();
        self.camera_position = Some(next);
        let pointer_id = self
            .profile
            .bindings
            .iter()
            .find(|b| b.action == Action::CameraDrag)
            .and_then(|b| self.active_pointers.get(&b.id).copied())
            .unwrap_or(0);
        vec![TouchEvent {
            pointer_id,
            phase: TouchPhase::Move,
            position: next,
        }]
    }

    fn joystick_events(&mut self) -> Vec<TouchEvent> {
        let Some(binding) = self
            .profile
            .bindings
            .iter()
            .find(|b| b.enabled && b.action == Action::Joystick)
            .cloned()
        else {
            return Vec::new();
        };
        let (x, y) = wasd_vector(&|key| self.pressed_keys.contains(key));
        let magnitude = (x * x + y * y).sqrt();
        if magnitude < self.profile.joystick_deadzone {
            if let Some(pointer_id) = self.release_pointer(&binding.id) {
                return vec![TouchEvent {
                    pointer_id,
                    phase: TouchPhase::Up,
                    position: binding.position,
                }];
            }
            return Vec::new();
        }
        let radius = self.profile.joystick_radius;
        let position = NormalizedPoint::new(
            binding.position.x + x * radius,
            binding.position.y + y * radius,
        )
        .clamped();
        let already_active = self.active_pointers.contains_key(&binding.id);
        let pointer_id = self.allocate_pointer(&binding.id);
        vec![TouchEvent {
            pointer_id,
            phase: if already_active {
                TouchPhase::Move
            } else {
                TouchPhase::Down
            },
            position,
        }]
    }
}
