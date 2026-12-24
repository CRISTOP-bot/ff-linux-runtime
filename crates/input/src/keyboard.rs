/// Normalise a key name so profiles are stable across layouts/tools.
/// Single letters become uppercase; common aliases map to canonical names.
#[must_use]
pub fn normalize_key_name(name: &str) -> String {
    let trimmed = name.trim();
    if trimmed.chars().count() == 1 {
        return trimmed.to_uppercase();
    }
    match trimmed.to_ascii_lowercase().as_str() {
        "space" | "spacebar" => "Space".to_owned(),
        "shift" | "shiftleft" | "lshift" => "ShiftLeft".to_owned(),
        "shiftright" | "rshift" => "ShiftRight".to_owned(),
        "ctrl" | "control" | "controlleft" | "lctrl" => "ControlLeft".to_owned(),
        "alt" | "altleft" | "lalt" => "AltLeft".to_owned(),
        "esc" | "escape" => "Escape".to_owned(),
        "enter" | "return" => "Enter".to_owned(),
        "tab" => "Tab".to_owned(),
        other => {
            let mut chars = other.chars();
            match chars.next() {
                Some(first) => first.to_uppercase().collect::<String>() + chars.as_str(),
                None => String::new(),
            }
        }
    }
}

/// Movement vector from a WASD-style key set. `pressed` receives normalised
/// key names. Returns (x, y) in [-1, 1] with diagonals normalised.
#[must_use]
pub fn wasd_vector(pressed: &dyn Fn(&str) -> bool) -> (f32, f32) {
    let mut x = 0.0f32;
    let mut y = 0.0f32;
    if pressed("A") {
        x -= 1.0;
    }
    if pressed("D") {
        x += 1.0;
    }
    if pressed("W") {
        y -= 1.0;
    }
    if pressed("S") {
        y += 1.0;
    }
    let len = (x * x + y * y).sqrt();
    if len > 1.0 {
        (x / len, y / len)
    } else {
        (x, y)
    }
}
