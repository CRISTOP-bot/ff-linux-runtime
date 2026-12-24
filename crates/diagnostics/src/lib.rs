//! Linux host diagnostics and frame telemetry.
//!
//! Diagnostics read only stable kernel interfaces (`/proc`, `/sys`,
//! `/etc/os-release`) and well-known graphics/audio discovery locations.
//! Anything that cannot be determined is reported as `None`/absent rather
//! than guessed.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;
use std::time::Duration;

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HostReport {
    pub os_name: Option<String>,
    pub os_version: Option<String>,
    pub kernel_release: Option<String>,
    pub architecture: &'static str,
    pub cpu_model: Option<String>,
    pub cpu_cores: Option<usize>,
    pub memory_total_kib: Option<u64>,
    pub memory_available_kib: Option<u64>,
    pub gpus: Vec<GpuInfo>,
    pub vulkan_icds: Vec<String>,
    pub opengl_libraries: Vec<String>,
    pub display_server: Option<String>,
    pub pipewire_socket_present: bool,
    pub pulse_socket_present: bool,
    pub page_size_bytes: Option<u64>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GpuInfo {
    pub card: String,
    pub vendor_id: Option<String>,
    pub device_id: Option<String>,
    pub driver: Option<String>,
}

fn read_trimmed(path: impl AsRef<Path>) -> Option<String> {
    fs::read_to_string(path)
        .ok()
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

fn parse_os_release(text: &str) -> BTreeMap<String, String> {
    text.lines()
        .filter_map(|line| {
            let (key, value) = line.split_once('=')?;
            Some((
                key.trim().to_owned(),
                value.trim().trim_matches('"').to_owned(),
            ))
        })
        .collect()
}

fn parse_meminfo(text: &str) -> (Option<u64>, Option<u64>) {
    let mut total = None;
    let mut available = None;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        match (parts.next(), parts.next()) {
            (Some("MemTotal:"), Some(v)) => total = v.parse().ok(),
            (Some("MemAvailable:"), Some(v)) => available = v.parse().ok(),
            _ => {}
        }
    }
    (total, available)
}

fn cpu_model_and_cores(text: &str) -> (Option<String>, Option<usize>) {
    let mut model = None;
    let mut cores = 0usize;
    for line in text.lines() {
        if line.starts_with("processor") {
            cores += 1;
        }
        if model.is_none() && line.starts_with("model name") {
            model = line
                .split_once(':')
                .map(|(_, v)| v.trim().to_owned())
                .filter(|v| !v.is_empty());
        }
        // ARM boards often expose "Model" / "Hardware" instead.
        if model.is_none() && (line.starts_with("Model") || line.starts_with("Hardware")) {
            model = line
                .split_once(':')
                .map(|(_, v)| v.trim().to_owned())
                .filter(|v| !v.is_empty());
        }
    }
    (model, (cores > 0).then_some(cores))
}

fn discover_gpus() -> Vec<GpuInfo> {
    let mut gpus = Vec::new();
    let Ok(entries) = fs::read_dir("/sys/class/drm") else {
        return gpus;
    };
    let mut cards: Vec<_> = entries
        .flatten()
        .map(|e| e.file_name().to_string_lossy().into_owned())
        .filter(|name| {
            name.starts_with("card")
                && name[4..].chars().all(|c| c.is_ascii_digit())
                && !name[4..].is_empty()
        })
        .collect();
    cards.sort();
    for card in cards {
        let device = format!("/sys/class/drm/{card}/device");
        let driver = fs::read_link(format!("{device}/driver"))
            .ok()
            .and_then(|p| p.file_name().map(|n| n.to_string_lossy().into_owned()));
        gpus.push(GpuInfo {
            vendor_id: read_trimmed(format!("{device}/vendor")),
            device_id: read_trimmed(format!("{device}/device")),
            driver,
            card,
        });
    }
    gpus
}

fn discover_vulkan_icds() -> Vec<String> {
    let mut icds = Vec::new();
    for dir in [
        "/usr/share/vulkan/icd.d",
        "/usr/local/share/vulkan/icd.d",
        "/etc/vulkan/icd.d",
    ] {
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().into_owned();
                if name.ends_with(".json") {
                    icds.push(format!("{dir}/{name}"));
                }
            }
        }
    }
    icds.sort();
    icds.dedup();
    icds
}

fn discover_opengl_libraries() -> Vec<String> {
    [
        "/usr/lib/x86_64-linux-gnu/libEGL.so.1",
        "/usr/lib/x86_64-linux-gnu/libGLESv2.so.2",
        "/usr/lib64/libEGL.so.1",
        "/usr/lib64/libGLESv2.so.2",
        "/usr/lib/libEGL.so.1",
        "/usr/lib/libGLESv2.so.2",
        "/usr/lib/aarch64-linux-gnu/libEGL.so.1",
        "/usr/lib/aarch64-linux-gnu/libGLESv2.so.2",
    ]
    .into_iter()
    .filter(|path| Path::new(path).exists())
    .map(str::to_owned)
    .collect()
}

fn runtime_socket_present(name: &str) -> bool {
    std::env::var_os("XDG_RUNTIME_DIR").is_some_and(|dir| Path::new(&dir).join(name).exists())
}

fn page_size_bytes() -> Option<u64> {
    // /proc/self/smaps exposes KernelPageSize in KiB on Linux.
    let text = fs::read_to_string("/proc/self/smaps").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("KernelPageSize:") {
            let kib: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kib * 1024);
        }
    }
    None
}

#[must_use]
pub fn host_report() -> HostReport {
    let os_release = read_trimmed("/etc/os-release")
        .map(|text| parse_os_release(&text))
        .unwrap_or_default();
    let (memory_total_kib, memory_available_kib) = read_trimmed("/proc/meminfo")
        .map(|text| parse_meminfo(&text))
        .unwrap_or_default();
    let (cpu_model, cpu_cores) = read_trimmed("/proc/cpuinfo")
        .map(|text| cpu_model_and_cores(&text))
        .unwrap_or_default();
    let display_server = if std::env::var_os("WAYLAND_DISPLAY").is_some() {
        Some("wayland".to_owned())
    } else if std::env::var_os("DISPLAY").is_some() {
        Some("x11".to_owned())
    } else {
        None
    };

    HostReport {
        os_name: os_release.get("NAME").cloned(),
        os_version: os_release.get("VERSION_ID").cloned(),
        kernel_release: read_trimmed("/proc/sys/kernel/osrelease"),
        architecture: std::env::consts::ARCH,
        cpu_model,
        cpu_cores,
        memory_total_kib,
        memory_available_kib,
        gpus: discover_gpus(),
        vulkan_icds: discover_vulkan_icds(),
        opengl_libraries: discover_opengl_libraries(),
        display_server,
        pipewire_socket_present: runtime_socket_present("pipewire-0"),
        pulse_socket_present: runtime_socket_present("pulse/native"),
        page_size_bytes: page_size_bytes(),
    }
}

impl HostReport {
    /// Human-readable, reproducible report. Missing data is explicit.
    #[must_use]
    pub fn render(&self) -> String {
        fn show(value: Option<&String>) -> &str {
            value.map_or("not detected", String::as_str)
        }
        let mut out = String::new();
        out.push_str(&format!(
            "OS: {} {}\n",
            show(self.os_name.as_ref()),
            show(self.os_version.as_ref())
        ));
        out.push_str(&format!("Kernel: {}\n", show(self.kernel_release.as_ref())));
        out.push_str(&format!("Architecture: {}\n", self.architecture));
        out.push_str(&format!(
            "CPU: {} ({} cores)\n",
            show(self.cpu_model.as_ref()),
            self.cpu_cores
                .map_or_else(|| "not detected".into(), |c| c.to_string())
        ));
        out.push_str(&format!(
            "RAM: {} MiB total, {} MiB available\n",
            self.memory_total_kib
                .map_or_else(|| "not detected".into(), |k| (k / 1024).to_string()),
            self.memory_available_kib
                .map_or_else(|| "not detected".into(), |k| (k / 1024).to_string())
        ));
        if self.gpus.is_empty() {
            out.push_str("GPU: not detected via /sys/class/drm\n");
        } else {
            for gpu in &self.gpus {
                out.push_str(&format!(
                    "GPU {}: vendor={} device={} driver={}\n",
                    gpu.card,
                    show(gpu.vendor_id.as_ref()),
                    show(gpu.device_id.as_ref()),
                    show(gpu.driver.as_ref())
                ));
            }
        }
        out.push_str(&format!(
            "Vulkan ICDs: {}\n",
            if self.vulkan_icds.is_empty() {
                "none found".to_owned()
            } else {
                self.vulkan_icds.join(", ")
            }
        ));
        out.push_str(&format!(
            "OpenGL ES libraries: {}\n",
            if self.opengl_libraries.is_empty() {
                "none found".to_owned()
            } else {
                self.opengl_libraries.join(", ")
            }
        ));
        out.push_str(&format!(
            "Display server: {}\n",
            show(self.display_server.as_ref())
        ));
        out.push_str(&format!(
            "PipeWire socket: {}\n",
            if self.pipewire_socket_present {
                "present"
            } else {
                "not detected"
            }
        ));
        out.push_str(&format!(
            "PulseAudio socket: {}\n",
            if self.pulse_socket_present {
                "present"
            } else {
                "not detected"
            }
        ));
        out.push_str(&format!(
            "Page size: {}\n",
            self.page_size_bytes
                .map_or_else(|| "not detected".into(), |b| format!("{b} bytes"))
        ));
        out
    }
}

/// Process resource snapshot from `/proc/self`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcessSnapshot {
    pub resident_kib: Option<u64>,
    pub user_ticks: Option<u64>,
    pub system_ticks: Option<u64>,
}

#[must_use]
pub fn process_snapshot() -> ProcessSnapshot {
    let resident_kib = read_trimmed("/proc/self/status").and_then(|text| {
        text.lines().find_map(|line| {
            line.strip_prefix("VmRSS:")?
                .split_whitespace()
                .next()?
                .parse()
                .ok()
        })
    });
    // /proc/self/stat fields 14/15 are utime/stime. The comm field may
    // contain spaces/parentheses, so parse after the final ')'.
    let (user_ticks, system_ticks) = read_trimmed("/proc/self/stat")
        .and_then(|text| {
            let after = text.rsplit_once(')')?.1;
            let fields: Vec<&str> = after.split_whitespace().collect();
            // fields[0] is state (field 3); utime is field 14 => index 11.
            Some((fields.get(11)?.parse().ok(), fields.get(12)?.parse().ok()))
        })
        .unwrap_or_default();
    ProcessSnapshot {
        resident_kib,
        user_ticks,
        system_ticks,
    }
}

/// Rolling frame-time statistics.
///
/// "1% low" here means the FPS corresponding to the 99th-percentile frame
/// time, and "0.1% low" the 99.9th percentile. The definition is stated
/// because different tools compute lows differently.
#[derive(Debug, Clone)]
pub struct FrameStats {
    capacity: usize,
    frame_times_ms: Vec<f64>,
    next: usize,
    total_frames: u64,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FrameSummary {
    pub frames: u64,
    pub average_fps: f64,
    pub mean_frame_ms: f64,
    pub p50_frame_ms: f64,
    pub p99_frame_ms: f64,
    pub p999_frame_ms: f64,
    pub one_percent_low_fps: f64,
    pub point_one_percent_low_fps: f64,
    pub worst_frame_ms: f64,
}

impl FrameStats {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            frame_times_ms: Vec::with_capacity(capacity.max(1)),
            next: 0,
            total_frames: 0,
        }
    }

    pub fn record(&mut self, frame_time: Duration) {
        let ms = frame_time.as_secs_f64() * 1000.0;
        if !ms.is_finite() || ms < 0.0 {
            return;
        }
        if self.frame_times_ms.len() < self.capacity {
            self.frame_times_ms.push(ms);
        } else {
            self.frame_times_ms[self.next] = ms;
            self.next = (self.next + 1) % self.capacity;
        }
        self.total_frames += 1;
    }

    #[must_use]
    pub fn summary(&self) -> Option<FrameSummary> {
        if self.frame_times_ms.is_empty() {
            return None;
        }
        let mut sorted = self.frame_times_ms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        let percentile = |p: f64| -> f64 {
            let rank = (p / 100.0) * (sorted.len() as f64 - 1.0);
            let low = rank.floor() as usize;
            let high = rank.ceil() as usize;
            if low == high {
                sorted[low]
            } else {
                sorted[low] + (sorted[high] - sorted[low]) * (rank - low as f64)
            }
        };
        let mean = sorted.iter().sum::<f64>() / sorted.len() as f64;
        let p99 = percentile(99.0);
        let p999 = percentile(99.9);
        let fps = |ms: f64| if ms > 0.0 { 1000.0 / ms } else { 0.0 };
        Some(FrameSummary {
            frames: self.total_frames,
            average_fps: fps(mean),
            mean_frame_ms: mean,
            p50_frame_ms: percentile(50.0),
            p99_frame_ms: p99,
            p999_frame_ms: p999,
            one_percent_low_fps: fps(p99),
            point_one_percent_low_fps: fps(p999),
            worst_frame_ms: *sorted.last().unwrap_or(&0.0),
        })
    }
}

impl Default for FrameStats {
    fn default() -> Self {
        Self::new(4096)
    }
}

/// Performance profile: a documented engineering target, not a promise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerformanceProfile {
    /// Lowest settings, frame cap for thermal/battery stability.
    Potato,
    /// Balanced default for the AMD A9-9425 / Radeon R5 reference machine.
    Balanced,
    /// Highest settings the host can sustain.
    Quality,
}

impl PerformanceProfile {
    #[must_use]
    pub const fn target_fps(self) -> u32 {
        match self {
            Self::Potato => 30,
            Self::Balanced => 40,
            Self::Quality => 60,
        }
    }

    #[must_use]
    pub const fn render_scale_percent(self) -> u32 {
        match self {
            Self::Potato => 50,
            Self::Balanced => 75,
            Self::Quality => 100,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_os_release_and_meminfo() {
        let os = parse_os_release("NAME=\"Debian GNU/Linux\"\nVERSION_ID=\"12\"\n");
        assert_eq!(os["NAME"], "Debian GNU/Linux");
        let (total, available) =
            parse_meminfo("MemTotal:       16384000 kB\nMemAvailable:    8192000 kB\n");
        assert_eq!(total, Some(16_384_000));
        assert_eq!(available, Some(8_192_000));
    }

    #[test]
    fn frame_stats_percentiles() {
        let mut stats = FrameStats::new(1000);
        for _ in 0..980 {
            stats.record(Duration::from_millis(10));
        }
        for _ in 0..20 {
            stats.record(Duration::from_millis(50));
        }
        let summary = stats.summary().expect("summary");
        assert_eq!(summary.frames, 1000);
        assert!((summary.p50_frame_ms - 10.0).abs() < 0.001);
        assert!(summary.p99_frame_ms > 10.0);
        assert!(summary.one_percent_low_fps < summary.average_fps);
        assert!((summary.worst_frame_ms - 50.0).abs() < 0.001);
    }

    #[test]
    fn host_report_renders_without_panicking() {
        let report = host_report();
        assert_ne!(report.render(), "");
        assert_eq!(report.architecture, std::env::consts::ARCH);
    }
}
