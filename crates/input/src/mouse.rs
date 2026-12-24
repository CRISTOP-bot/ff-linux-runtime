use crate::profiles::Sensitivity;

/// Convert raw mouse deltas into a camera drag delta in HUD space.
/// Horizontal/vertical and aim-down-sights sensitivities are independent.
#[must_use]
pub fn camera_delta(
    dx_pixels: f32,
    dy_pixels: f32,
    sensitivity: &Sensitivity,
    aiming: bool,
    viewport_width: f32,
    viewport_height: f32,
) -> (f32, f32) {
    let (sx, sy) = if aiming {
        (sensitivity.ads_horizontal, sensitivity.ads_vertical)
    } else {
        (sensitivity.horizontal, sensitivity.vertical)
    };
    let width = viewport_width.max(1.0);
    let height = viewport_height.max(1.0);
    let x = dx_pixels * sx / width;
    let mut y = dy_pixels * sy / height;
    if sensitivity.invert_y {
        y = -y;
    }
    (x, y)
}
