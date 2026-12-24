//! Pure, safe subset of Bionic-style behaviour that needs no host.
//!
//! Everything here is in-memory and deterministic. In particular,
//! `arc4random` is *not* faked: without a wired entropy source it returns
//! an error.

use std::collections::HashMap;

/// Android log priorities (`android/log.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum LogPriority {
    Unknown = 0,
    Default = 1,
    Verbose = 2,
    Debug = 3,
    Info = 4,
    Warn = 5,
    Error = 6,
    Fatal = 7,
    Silent = 8,
}

impl LogPriority {
    #[must_use]
    pub fn from_i32(value: i32) -> Option<Self> {
        Some(match value {
            0 => Self::Unknown,
            1 => Self::Default,
            2 => Self::Verbose,
            3 => Self::Debug,
            4 => Self::Info,
            5 => Self::Warn,
            6 => Self::Error,
            7 => Self::Fatal,
            8 => Self::Silent,
            _ => return None,
        })
    }

    #[must_use]
    pub const fn as_char(self) -> char {
        match self {
            Self::Verbose => 'V',
            Self::Debug => 'D',
            Self::Info => 'I',
            Self::Warn => 'W',
            Self::Error => 'E',
            Self::Fatal => 'F',
            Self::Silent => 'S',
            Self::Unknown | Self::Default => '?',
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LogEntry {
    pub priority: LogPriority,
    pub tag: String,
    pub message: String,
}

impl LogEntry {
    #[must_use]
    pub fn render(&self) -> String {
        format!("{}/{}: {}", self.priority.as_char(), self.tag, self.message)
    }
}

/// Bounded in-memory log, standing in for logd during early bring-up.
#[derive(Debug)]
pub struct LogBuffer {
    capacity: usize,
    entries: Vec<LogEntry>,
    dropped: u64,
}

impl LogBuffer {
    #[must_use]
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: Vec::new(),
            dropped: 0,
        }
    }

    /// `__android_log_print` equivalent: formats one entry into the buffer
    /// and returns the rendered byte length, like the real function returns
    /// a positive value on success. `Silent` entries are discarded.
    pub fn android_log_print(&mut self, priority: LogPriority, tag: &str, message: &str) -> usize {
        if priority == LogPriority::Silent {
            return 0;
        }
        let entry = LogEntry {
            priority,
            tag: tag.to_owned(),
            message: message.to_owned(),
        };
        let rendered_len = entry.render().len();
        if self.entries.len() >= self.capacity {
            self.entries.remove(0);
            self.dropped += 1;
        }
        self.entries.push(entry);
        rendered_len
    }

    #[must_use]
    pub fn entries(&self) -> &[LogEntry] {
        &self.entries
    }

    #[must_use]
    pub fn dropped(&self) -> u64 {
        self.dropped
    }
}

impl Default for LogBuffer {
    fn default() -> Self {
        Self::new(1024)
    }
}

/// Configurable device API level (`android_get_device_api_level`).
/// This is configuration, not device spoofing: it must reflect the API
/// surface the runtime actually provides.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DeviceApiLevel(pub u32);

impl DeviceApiLevel {
    #[must_use]
    pub const fn android_get_device_api_level(self) -> u32 {
        self.0
    }
}

impl Default for DeviceApiLevel {
    fn default() -> Self {
        // Free Fire's current minSdk; the runtime provides no API surface
        // yet, so this is a placeholder default, clearly configurable.
        Self(21)
    }
}

/// Android property limits (historical Bionic values).
pub const PROP_NAME_MAX: usize = 32;
pub const PROP_VALUE_MAX: usize = 92;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PropertyError {
    NameTooLong,
    ValueTooLong,
    InvalidName,
}

impl std::fmt::Display for PropertyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NameTooLong => write!(f, "property name exceeds {PROP_NAME_MAX} bytes"),
            Self::ValueTooLong => write!(f, "property value exceeds {PROP_VALUE_MAX} bytes"),
            Self::InvalidName => write!(f, "property name is empty or contains NUL"),
        }
    }
}

impl std::error::Error for PropertyError {}

/// In-memory `__system_property_get/set`. Not shared with other processes
/// and not the Android property area; values must not impersonate a real
/// device for integrity purposes.
#[derive(Debug, Default)]
pub struct SystemProperties {
    values: HashMap<String, String>,
}

impl SystemProperties {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set(&mut self, name: &str, value: &str) -> Result<(), PropertyError> {
        if name.is_empty() || name.contains('\0') {
            return Err(PropertyError::InvalidName);
        }
        if name.len() >= PROP_NAME_MAX {
            return Err(PropertyError::NameTooLong);
        }
        if value.len() >= PROP_VALUE_MAX {
            return Err(PropertyError::ValueTooLong);
        }
        self.values.insert(name.to_owned(), value.to_owned());
        Ok(())
    }

    #[must_use]
    pub fn get(&self, name: &str) -> Option<&str> {
        self.values.get(name).map(String::as_str)
    }

    /// Bionic semantics: copies the value into `buffer`, NUL-terminates,
    /// and returns the value length (0 when the property does not exist).
    pub fn get_into(&self, name: &str, buffer: &mut [u8]) -> usize {
        let Some(value) = self.get(name) else {
            if let Some(first) = buffer.first_mut() {
                *first = 0;
            }
            return 0;
        };
        let bytes = value.as_bytes();
        let copy = bytes.len().min(buffer.len().saturating_sub(1));
        buffer[..copy].copy_from_slice(&bytes[..copy]);
        if copy < buffer.len() {
            buffer[copy] = 0;
        }
        bytes.len()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EntropyError;

impl std::fmt::Display for EntropyError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("no entropy source is wired into the runtime yet")
    }
}

impl std::error::Error for EntropyError {}

/// Refuses to fake randomness. Wire this to host `getrandom` when the
/// syscall bridge exists; until then callers get an honest error.
pub fn arc4random() -> Result<u32, EntropyError> {
    Err(EntropyError)
}

pub fn arc4random_buf(_buffer: &mut [u8]) -> Result<(), EntropyError> {
    Err(EntropyError)
}

/// `strerror` for common errno values. Unknown values say so.
#[must_use]
pub fn strerror(errno: i32) -> &'static str {
    match errno {
        0 => "Success",
        1 => "Operation not permitted",
        2 => "No such file or directory",
        4 => "Interrupted system call",
        5 => "Input/output error",
        9 => "Bad file descriptor",
        11 => "Resource temporarily unavailable",
        12 => "Cannot allocate memory",
        13 => "Permission denied",
        14 => "Bad address",
        20 => "Not a directory",
        21 => "Is a directory",
        22 => "Invalid argument",
        24 => "Too many open files",
        28 => "No space left on device",
        32 => "Broken pipe",
        36 => "File name too long",
        38 => "Function not implemented",
        39 => "Directory not empty",
        40 => "Too many levels of symbolic links",
        95 => "Operation not supported",
        98 => "Address already in use",
        104 => "Connection reset by peer",
        110 => "Connection timed out",
        111 => "Connection refused",
        _ => "Unknown error",
    }
}

/// Linux/Android clock ids.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockId {
    Realtime,
    Monotonic,
    ProcessCpuTime,
    ThreadCpuTime,
    MonotonicRaw,
    RealtimeCoarse,
    MonotonicCoarse,
    Boottime,
}

impl ClockId {
    #[must_use]
    pub fn from_linux_id(id: i32) -> Option<Self> {
        Some(match id {
            0 => Self::Realtime,
            1 => Self::Monotonic,
            2 => Self::ProcessCpuTime,
            3 => Self::ThreadCpuTime,
            4 => Self::MonotonicRaw,
            5 => Self::RealtimeCoarse,
            6 => Self::MonotonicCoarse,
            7 => Self::Boottime,
            _ => return None,
        })
    }

    #[must_use]
    pub const fn to_linux_id(self) -> i32 {
        match self {
            Self::Realtime => 0,
            Self::Monotonic => 1,
            Self::ProcessCpuTime => 2,
            Self::ThreadCpuTime => 3,
            Self::MonotonicRaw => 4,
            Self::RealtimeCoarse => 5,
            Self::MonotonicCoarse => 6,
            Self::Boottime => 7,
        }
    }
}

/// BSD `strlcpy`: copies at most `dst.len() - 1` bytes plus NUL and returns
/// the full source length, so truncation is detectable (`ret >= dst.len()`).
pub fn strlcpy(dst: &mut [u8], src: &[u8]) -> usize {
    if !dst.is_empty() {
        let copy = src.len().min(dst.len() - 1);
        dst[..copy].copy_from_slice(&src[..copy]);
        dst[copy] = 0;
    }
    src.len()
}

/// BSD `strlcat`: appends to the NUL-terminated string in `dst`.
pub fn strlcat(dst: &mut [u8], src: &[u8]) -> usize {
    let existing = dst.iter().position(|&b| b == 0).unwrap_or(dst.len());
    if existing < dst.len() {
        let room = dst.len() - existing - 1;
        let copy = src.len().min(room);
        dst[existing..existing + copy].copy_from_slice(&src[..copy]);
        dst[existing + copy] = 0;
    }
    existing + src.len()
}

/// Stored abort message (`android_set_abort_message`).
#[derive(Debug, Default)]
pub struct AbortMessage {
    message: Option<String>,
}

impl AbortMessage {
    pub fn set(&mut self, message: &str) {
        self.message = Some(message.to_owned());
    }

    #[must_use]
    pub fn get(&self) -> Option<&str> {
        self.message.as_deref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn log_buffer_formats_and_bounds() {
        let mut log = LogBuffer::new(2);
        assert!(log.android_log_print(LogPriority::Info, "FF", "hola") > 0);
        log.android_log_print(LogPriority::Error, "FF", "fallo");
        log.android_log_print(LogPriority::Warn, "FF", "tercero");
        assert_eq!(log.entries().len(), 2);
        assert_eq!(log.dropped(), 1);
        assert_eq!(log.entries()[0].render(), "E/FF: fallo");
        assert_eq!(log.android_log_print(LogPriority::Silent, "FF", "x"), 0);
        assert_eq!(LogPriority::from_i32(4), Some(LogPriority::Info));
        assert_eq!(LogPriority::from_i32(99), None);
    }

    #[test]
    fn properties_round_trip_with_limits() {
        let mut props = SystemProperties::new();
        props.set("ro.build.version.sdk", "34").expect("set");
        assert_eq!(props.get("ro.build.version.sdk"), Some("34"));
        let mut buffer = [0xffu8; 8];
        assert_eq!(props.get_into("ro.build.version.sdk", &mut buffer), 2);
        assert_eq!(&buffer[..3], b"34\0");
        assert_eq!(props.get_into("no.existe", &mut buffer), 0);
        assert_eq!(buffer[0], 0);
        assert_eq!(
            props.set(&"x".repeat(PROP_NAME_MAX), "v"),
            Err(PropertyError::NameTooLong)
        );
        assert_eq!(
            props.set("ok", &"v".repeat(PROP_VALUE_MAX)),
            Err(PropertyError::ValueTooLong)
        );
        assert_eq!(props.set("", "v"), Err(PropertyError::InvalidName));
    }

    #[test]
    fn arc4random_refuses_to_fake() {
        assert_eq!(arc4random(), Err(EntropyError));
        let mut buf = [0u8; 4];
        assert_eq!(arc4random_buf(&mut buf), Err(EntropyError));
        assert_eq!(buf, [0; 4]);
    }

    #[test]
    fn strerror_and_clocks() {
        assert_eq!(strerror(2), "No such file or directory");
        assert_eq!(strerror(13), "Permission denied");
        assert_eq!(strerror(9999), "Unknown error");
        assert_eq!(ClockId::from_linux_id(1), Some(ClockId::Monotonic));
        assert_eq!(ClockId::Boottime.to_linux_id(), 7);
        assert_eq!(ClockId::from_linux_id(42), None);
        assert_eq!(DeviceApiLevel(34).android_get_device_api_level(), 34);
    }

    #[test]
    fn strlcpy_strlcat_truncation_is_detectable() {
        let mut dst = [0u8; 6];
        assert_eq!(strlcpy(&mut dst, b"hola mundo"), 10);
        assert_eq!(&dst, b"hola \0");
        let mut dst = *b"ab\0\0\0\0\0\0";
        assert_eq!(strlcat(&mut dst, b"cdefgh"), 8);
        assert_eq!(&dst, b"abcdefg\0".as_slice());
    }
}
