//! ELF inspection and load-plan validation.
//!
//! This crate parses ELF32/ELF64 headers, program headers and the dynamic
//! section (`DT_NEEDED`, `DT_SONAME`, `DT_INTERP`, `DT_FLAGS_1`, …) and
//! validates whether a library could be mapped by a future loader.
//!
//! It deliberately does **not** map or execute foreign code yet. Executing
//! ARM code on x86_64 requires instruction translation; executing same-arch
//! Android code requires a Bionic-compatible environment. Both are separate,
//! explicitly tracked milestones — nothing here simulates them.

use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElfError {
    Invalid(String),
    Unsupported(String),
}

impl fmt::Display for ElfError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(m) => write!(f, "invalid ELF: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported ELF: {m}"),
        }
    }
}

impl std::error::Error for ElfError {}

pub type Result<T> = std::result::Result<T, ElfError>;

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(ElfError::Invalid(message.into()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ElfClass {
    Elf32,
    Elf64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Endianness {
    Little,
    Big,
}

/// `e_machine` values that matter for Android/Linux compatibility work.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Machine {
    X86,
    X86_64,
    Arm,
    Aarch64,
    Riscv,
    Other(u16),
}

impl Machine {
    #[must_use]
    pub const fn from_e_machine(value: u16) -> Self {
        match value {
            3 => Self::X86,
            62 => Self::X86_64,
            40 => Self::Arm,
            183 => Self::Aarch64,
            243 => Self::Riscv,
            other => Self::Other(other),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::X86 => "x86",
            Self::X86_64 => "x86_64",
            Self::Arm => "arm",
            Self::Aarch64 => "aarch64",
            Self::Riscv => "riscv",
            Self::Other(_) => "other",
        }
    }

    /// Direct execution on this host architecture (`std::env::consts::ARCH`)
    /// is only possible when the instruction sets match. A 32-bit x86
    /// library on x86_64 additionally needs a 32-bit address space and
    /// 32-bit compatibility libraries, so it is not "native" here.
    #[must_use]
    pub fn runs_natively_on(self, host_arch: &str) -> bool {
        matches!(
            (self, host_arch),
            (Self::X86_64, "x86_64")
                | (Self::Aarch64, "aarch64")
                | (Self::Arm, "arm")
                | (Self::X86, "x86")
                | (Self::Riscv, "riscv64")
        )
    }
}

impl fmt::Display for Machine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Other(v) => write!(f, "machine({v})"),
            other => f.write_str(other.as_str()),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Segment {
    pub kind: u32,
    pub flags: u32,
    pub offset: u64,
    pub virtual_address: u64,
    pub file_size: u64,
    pub memory_size: u64,
    pub alignment: u64,
}

impl Segment {
    pub const PT_LOAD: u32 = 1;
    pub const PT_DYNAMIC: u32 = 2;
    pub const PT_INTERP: u32 = 3;
    pub const PT_TLS: u32 = 7;
    pub const PT_GNU_RELRO: u32 = 0x6474_e552;
    pub const PT_GNU_STACK: u32 = 0x6474_e551;

    #[must_use]
    pub const fn is_load(&self) -> bool {
        self.kind == Self::PT_LOAD
    }
    #[must_use]
    pub const fn readable(&self) -> bool {
        self.flags & 4 != 0
    }
    #[must_use]
    pub const fn writable(&self) -> bool {
        self.flags & 2 != 0
    }
    #[must_use]
    pub const fn executable(&self) -> bool {
        self.flags & 1 != 0
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DynamicInfo {
    pub needed: Vec<String>,
    pub soname: Option<String>,
    pub runpath: Option<String>,
    pub rpath: Option<String>,
    pub flags: u64,
    pub flags_1: u64,
    pub has_text_relocations: bool,
    pub symbol_table_address: Option<u64>,
    pub string_table_address: Option<u64>,
    pub hash_address: Option<u64>,
    pub gnu_hash_address: Option<u64>,
    pub init_array_address: Option<u64>,
    pub init_array_size: u64,
    pub fini_array_address: Option<u64>,
    pub fini_array_size: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ElfInfo {
    pub class: ElfClass,
    pub endianness: Endianness,
    pub os_abi: u8,
    pub elf_type: u16,
    pub machine: Machine,
    pub entry_point: u64,
    pub flags: u32,
    pub interpreter: Option<String>,
    pub segments: Vec<Segment>,
    pub dynamic: DynamicInfo,
    /// Highest `PT_LOAD` virtual end; a loader must reserve at least this span.
    pub load_span: u64,
    /// Largest `PT_LOAD` alignment (page-size compatibility signal).
    pub max_load_alignment: u64,
    pub has_tls: bool,
    pub executable_stack: bool,
}

impl ElfInfo {
    #[must_use]
    pub fn is_shared_object(&self) -> bool {
        self.elf_type == 3 // ET_DYN
    }

    /// Android system libraries this object expects the platform to provide.
    /// Everything else in `DT_NEEDED` must come from the APK itself.
    #[must_use]
    pub fn android_system_dependencies(&self) -> Vec<&str> {
        self.dynamic
            .needed
            .iter()
            .map(String::as_str)
            .filter(|name| is_android_system_library(name))
            .collect()
    }

    #[must_use]
    pub fn bundled_dependencies(&self) -> Vec<&str> {
        self.dynamic
            .needed
            .iter()
            .map(String::as_str)
            .filter(|name| !is_android_system_library(name))
            .collect()
    }
}

/// Public NDK / commonly exposed Android system libraries. Presence in this
/// list means "the compatibility layer must provide it"; it does not mean
/// the implementation exists yet.
#[must_use]
pub fn is_android_system_library(name: &str) -> bool {
    matches!(
        name,
        "libc.so"
            | "libm.so"
            | "libdl.so"
            | "liblog.so"
            | "libandroid.so"
            | "libEGL.so"
            | "libGLESv1_CM.so"
            | "libGLESv2.so"
            | "libGLESv3.so"
            | "libvulkan.so"
            | "libOpenSLES.so"
            | "libaaudio.so"
            | "libmediandk.so"
            | "libjnigraphics.so"
            | "libz.so"
            | "libstdc++.so"
            | "libcamera2ndk.so"
            | "libnativewindow.so"
            | "libsync.so"
            | "libbinder_ndk.so"
            | "libneuralnetworks.so"
            | "libOpenMAXAL.so"
            | "libGLESv3.so.1"
    )
}

struct Reader<'a> {
    bytes: &'a [u8],
    little: bool,
}

impl Reader<'_> {
    fn u16(&self, offset: usize) -> Result<u16> {
        let s = self
            .bytes
            .get(offset..offset + 2)
            .ok_or_else(|| ElfError::Invalid(format!("truncated at {offset}")))?;
        Ok(if self.little {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    }
    fn u32(&self, offset: usize) -> Result<u32> {
        let s = self
            .bytes
            .get(offset..offset + 4)
            .ok_or_else(|| ElfError::Invalid(format!("truncated at {offset}")))?;
        Ok(if self.little {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    }
    fn u64(&self, offset: usize) -> Result<u64> {
        let s = self
            .bytes
            .get(offset..offset + 8)
            .ok_or_else(|| ElfError::Invalid(format!("truncated at {offset}")))?;
        Ok(if self.little {
            u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
        } else {
            u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]])
        })
    }
}

pub fn parse_elf(bytes: &[u8]) -> Result<ElfInfo> {
    if bytes.len() < 16 || &bytes[0..4] != b"\x7fELF" {
        return invalid("missing ELF magic");
    }
    let class = match bytes[4] {
        1 => ElfClass::Elf32,
        2 => ElfClass::Elf64,
        other => return Err(ElfError::Unsupported(format!("ELF class {other}"))),
    };
    let (endianness, little) = match bytes[5] {
        1 => (Endianness::Little, true),
        2 => (Endianness::Big, false),
        other => return Err(ElfError::Unsupported(format!("ELF data encoding {other}"))),
    };
    let reader = Reader { bytes, little };
    let os_abi = bytes[7];
    let elf_type = reader.u16(16)?;
    let machine = Machine::from_e_machine(reader.u16(18)?);

    let (entry_point, phoff, flags, phentsize, phnum) = match class {
        ElfClass::Elf64 => (
            reader.u64(24)?,
            reader.u64(32)? as usize,
            reader.u32(48)?,
            reader.u16(54)? as usize,
            reader.u16(56)? as usize,
        ),
        ElfClass::Elf32 => (
            u64::from(reader.u32(24)?),
            reader.u32(28)? as usize,
            reader.u32(36)?,
            reader.u16(42)? as usize,
            reader.u16(44)? as usize,
        ),
    };
    if phnum > 4096 {
        return invalid(format!("implausible program header count {phnum}"));
    }
    let expected_phentsize = match class {
        ElfClass::Elf64 => 56,
        ElfClass::Elf32 => 32,
    };
    if phnum > 0 && phentsize < expected_phentsize {
        return invalid(format!("program header entry size {phentsize} too small"));
    }

    let mut segments = Vec::with_capacity(phnum);
    for i in 0..phnum {
        let at = phoff + i * phentsize;
        let segment = match class {
            ElfClass::Elf64 => Segment {
                kind: reader.u32(at)?,
                flags: reader.u32(at + 4)?,
                offset: reader.u64(at + 8)?,
                virtual_address: reader.u64(at + 16)?,
                file_size: reader.u64(at + 32)?,
                memory_size: reader.u64(at + 40)?,
                alignment: reader.u64(at + 48)?,
            },
            ElfClass::Elf32 => Segment {
                kind: reader.u32(at)?,
                offset: u64::from(reader.u32(at + 4)?),
                virtual_address: u64::from(reader.u32(at + 8)?),
                file_size: u64::from(reader.u32(at + 16)?),
                memory_size: u64::from(reader.u32(at + 20)?),
                flags: reader.u32(at + 24)?,
                alignment: u64::from(reader.u32(at + 28)?),
            },
        };
        segments.push(segment);
    }

    let interpreter = segments
        .iter()
        .find(|s| s.kind == Segment::PT_INTERP)
        .and_then(|s| {
            let start = s.offset as usize;
            let end = start.checked_add(s.file_size as usize)?;
            let raw = bytes.get(start..end)?;
            let end = raw.iter().position(|&b| b == 0).unwrap_or(raw.len());
            Some(String::from_utf8_lossy(&raw[..end]).into_owned())
        });

    let dynamic = parse_dynamic(bytes, &reader, class, &segments)?;
    let load_span = segments
        .iter()
        .filter(|s| s.is_load())
        .map(|s| s.virtual_address.saturating_add(s.memory_size))
        .max()
        .unwrap_or(0);
    let max_load_alignment = segments
        .iter()
        .filter(|s| s.is_load())
        .map(|s| s.alignment)
        .max()
        .unwrap_or(0);
    let has_tls = segments.iter().any(|s| s.kind == Segment::PT_TLS);
    let executable_stack = segments
        .iter()
        .any(|s| s.kind == Segment::PT_GNU_STACK && s.executable());

    Ok(ElfInfo {
        class,
        endianness,
        os_abi,
        elf_type,
        machine,
        entry_point,
        flags,
        interpreter,
        segments,
        dynamic,
        load_span,
        max_load_alignment,
        has_tls,
        executable_stack,
    })
}

fn virtual_to_offset(segments: &[Segment], address: u64) -> Option<usize> {
    segments.iter().filter(|s| s.is_load()).find_map(|s| {
        if address >= s.virtual_address && address < s.virtual_address + s.file_size {
            Some((s.offset + (address - s.virtual_address)) as usize)
        } else {
            None
        }
    })
}

fn read_c_string(bytes: &[u8], offset: usize) -> Option<String> {
    let raw = bytes.get(offset..)?;
    let end = raw.iter().position(|&b| b == 0)?;
    Some(String::from_utf8_lossy(&raw[..end]).into_owned())
}

fn parse_dynamic(
    bytes: &[u8],
    reader: &Reader<'_>,
    class: ElfClass,
    segments: &[Segment],
) -> Result<DynamicInfo> {
    let mut info = DynamicInfo::default();
    let Some(segment) = segments.iter().find(|s| s.kind == Segment::PT_DYNAMIC) else {
        return Ok(info);
    };
    let entry_size = match class {
        ElfClass::Elf64 => 16,
        ElfClass::Elf32 => 8,
    };
    let count = (segment.file_size as usize) / entry_size;
    if count > 100_000 {
        return invalid("implausible dynamic entry count");
    }

    // First pass: collect raw tags; string-valued tags need DT_STRTAB, which
    // may appear after them.
    let mut raw: Vec<(i64, u64)> = Vec::with_capacity(count);
    let mut strtab_address = None;
    for i in 0..count {
        let at = segment.offset as usize + i * entry_size;
        let (tag, value) = match class {
            ElfClass::Elf64 => (reader.u64(at)? as i64, reader.u64(at + 8)?),
            ElfClass::Elf32 => (
                i64::from(reader.u32(at)? as i32),
                u64::from(reader.u32(at + 4)?),
            ),
        };
        if tag == 0 {
            break;
        }
        if tag == 5 {
            strtab_address = Some(value);
        }
        raw.push((tag, value));
    }
    info.string_table_address = strtab_address;
    let strtab_offset = strtab_address.and_then(|addr| virtual_to_offset(segments, addr));
    let string_at =
        |index: u64| -> Option<String> { read_c_string(bytes, strtab_offset? + index as usize) };

    for (tag, value) in raw {
        match tag {
            1 => {
                if let Some(name) = string_at(value) {
                    info.needed.push(name);
                }
            }
            14 => info.soname = string_at(value),
            15 => info.rpath = string_at(value),
            29 => info.runpath = string_at(value),
            30 => info.flags = value,
            0x6fff_fffb => info.flags_1 = value,
            22 => info.has_text_relocations = true,
            6 => info.symbol_table_address = Some(value),
            4 => info.hash_address = Some(value),
            0x6fff_ef65 => info.gnu_hash_address = Some(value),
            25 => info.init_array_address = Some(value),
            27 => info.init_array_size = value,
            26 => info.fini_array_address = Some(value),
            28 => info.fini_array_size = value,
            _ => {}
        }
    }
    Ok(info)
}

/// A validated plan for mapping an ELF object. Producing the plan is real
/// work; performing the mapping is a later milestone and is not faked here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LoadPlan {
    pub machine: Machine,
    pub reserve_bytes: u64,
    pub load_segments: usize,
    pub writable_executable_segments: usize,
    pub blockers: Vec<String>,
}

#[must_use]
pub fn plan_load(info: &ElfInfo, host_arch: &str, host_page_size: u64) -> LoadPlan {
    let mut blockers = Vec::new();
    if !info.machine.runs_natively_on(host_arch) {
        blockers.push(format!(
            "{} code cannot execute directly on {host_arch}; instruction translation is required",
            info.machine
        ));
    }
    if !info.is_shared_object() {
        blockers.push(format!(
            "ELF type {} is not ET_DYN; Android native libraries are shared objects",
            info.elf_type
        ));
    }
    if info.dynamic.has_text_relocations {
        blockers.push("DT_TEXTREL present; text relocations are not supported".into());
    }
    if info.max_load_alignment > 0 && info.max_load_alignment < host_page_size {
        // Not fatal on Linux, but Android 16 KiB-page devices reject this.
        blockers.push(format!(
            "max PT_LOAD alignment {} is below host page size {host_page_size}",
            info.max_load_alignment
        ));
    }
    let writable_executable_segments = info
        .segments
        .iter()
        .filter(|s| s.is_load() && s.writable() && s.executable())
        .count();
    if writable_executable_segments > 0 {
        blockers.push(format!(
            "{writable_executable_segments} writable+executable PT_LOAD segment(s)"
        ));
    }
    LoadPlan {
        machine: info.machine,
        reserve_bytes: info.load_span,
        load_segments: info.segments.iter().filter(|s| s.is_load()).count(),
        writable_executable_segments,
        blockers,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Minimal ELF64 shared object with one `PT_LOAD` and a `PT_DYNAMIC` that
    /// needs libc.so and libunity.so.
    fn synthetic_elf64(machine: u16) -> Vec<u8> {
        let mut bytes = vec![0u8; 0x1000];
        bytes[0..4].copy_from_slice(b"\x7fELF");
        bytes[4] = 2; // ELF64
        bytes[5] = 1; // little endian
        bytes[6] = 1; // version
        bytes[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        bytes[18..20].copy_from_slice(&machine.to_le_bytes());
        bytes[32..40].copy_from_slice(&64u64.to_le_bytes()); // phoff
        bytes[52..54].copy_from_slice(&64u16.to_le_bytes()); // ehsize
        bytes[54..56].copy_from_slice(&56u16.to_le_bytes()); // phentsize
        bytes[56..58].copy_from_slice(&2u16.to_le_bytes()); // phnum

        // PT_LOAD covering the whole file at vaddr 0.
        let ph = 64;
        bytes[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
        bytes[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes()); // R+X
        bytes[ph + 32..ph + 40].copy_from_slice(&0x1000u64.to_le_bytes());
        bytes[ph + 40..ph + 48].copy_from_slice(&0x1000u64.to_le_bytes());
        bytes[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes());

        // PT_DYNAMIC at file offset 0x200.
        let ph2 = ph + 56;
        bytes[ph2..ph2 + 4].copy_from_slice(&2u32.to_le_bytes());
        bytes[ph2 + 4..ph2 + 8].copy_from_slice(&6u32.to_le_bytes());
        bytes[ph2 + 8..ph2 + 16].copy_from_slice(&0x200u64.to_le_bytes());
        bytes[ph2 + 16..ph2 + 24].copy_from_slice(&0x200u64.to_le_bytes());
        bytes[ph2 + 32..ph2 + 40].copy_from_slice(&(5 * 16u64).to_le_bytes());
        bytes[ph2 + 40..ph2 + 48].copy_from_slice(&(5 * 16u64).to_le_bytes());

        // String table at 0x300: "\0libc.so\0libunity.so\0libtest.so\0"
        let strings = b"\0libc.so\0libunity.so\0libtest.so\0";
        bytes[0x300..0x300 + strings.len()].copy_from_slice(strings);

        let dynamic: [(i64, u64); 5] = [
            (5, 0x300), // DT_STRTAB
            (1, 1),     // DT_NEEDED libc.so
            (1, 9),     // DT_NEEDED libunity.so
            (14, 21),   // DT_SONAME libtest.so
            (0, 0),     // DT_NULL
        ];
        for (i, (tag, value)) in dynamic.iter().enumerate() {
            let at = 0x200 + i * 16;
            bytes[at..at + 8].copy_from_slice(&tag.to_le_bytes());
            bytes[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn parses_dynamic_dependencies() {
        let info = parse_elf(&synthetic_elf64(183)).expect("elf parses");
        assert_eq!(info.machine, Machine::Aarch64);
        assert_eq!(info.dynamic.needed, vec!["libc.so", "libunity.so"]);
        assert_eq!(info.dynamic.soname.as_deref(), Some("libtest.so"));
        assert_eq!(info.android_system_dependencies(), vec!["libc.so"]);
        assert_eq!(info.bundled_dependencies(), vec!["libunity.so"]);
    }

    #[test]
    fn arm_on_x86_is_a_blocker_not_a_success() {
        let info = parse_elf(&synthetic_elf64(183)).expect("elf parses");
        let plan = plan_load(&info, "x86_64", 4096);
        assert!(plan
            .blockers
            .iter()
            .any(|b| b.contains("instruction translation")));
    }

    #[test]
    fn rejects_non_elf() {
        assert!(parse_elf(b"not an elf at all").is_err());
    }
}
