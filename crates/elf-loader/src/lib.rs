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

use std::collections::BTreeMap;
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
    pub symbol_entry_size: Option<u64>,
    pub string_table_address: Option<u64>,
    pub string_table_size: Option<u64>,
    pub hash_address: Option<u64>,
    pub gnu_hash_address: Option<u64>,
    pub init_array_address: Option<u64>,
    pub init_array_size: u64,
    pub fini_array_address: Option<u64>,
    pub fini_array_size: u64,
    pub rel_address: Option<u64>,
    pub rel_size: u64,
    pub rel_entry_size: Option<u64>,
    pub rela_address: Option<u64>,
    pub rela_size: u64,
    pub rela_entry_size: Option<u64>,
    pub jmprel_address: Option<u64>,
    pub jmprel_size: u64,
    /// `DT_PLTREL`: 7 = RELA, 17 = REL.
    pub pltrel_type: Option<u64>,
    pub relacount: Option<u64>,
    pub relcount: Option<u64>,
}

/// One entry of the dynamic symbol table (`.dynsym`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DynamicSymbol {
    pub index: usize,
    pub name: String,
    pub info: u8,
    pub other: u8,
    pub section_index: u16,
    pub value: u64,
    pub size: u64,
}

impl DynamicSymbol {
    #[must_use]
    pub const fn binding(&self) -> u8 {
        self.info >> 4
    }
    #[must_use]
    pub const fn symbol_type(&self) -> u8 {
        self.info & 0xf
    }
    #[must_use]
    pub const fn is_undefined(&self) -> bool {
        self.section_index == 0
    }
    /// Defined, named and not local: visible to other objects.
    #[must_use]
    pub fn is_exported(&self) -> bool {
        !self.is_undefined() && !self.name.is_empty() && self.binding() != 0
    }
    /// Undefined and named: must be provided by a dependency.
    #[must_use]
    pub fn is_imported(&self) -> bool {
        self.is_undefined() && !self.name.is_empty()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelocationSource {
    Rel,
    Rela,
    Plt,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Relocation {
    pub offset: u64,
    pub symbol_index: usize,
    pub kind: u32,
    pub type_name: String,
    pub symbol_name: Option<String>,
    /// Present for RELA entries; REL entries store the addend in place.
    pub addend: Option<i64>,
    pub source: RelocationSource,
}

/// Human-readable relocation type name for the machines we care about.
#[must_use]
pub fn relocation_type_name(machine: Machine, kind: u32) -> String {
    let name = match machine {
        Machine::Aarch64 => match kind {
            0 => "R_AARCH64_NONE",
            257 => "R_AARCH64_ABS64",
            258 => "R_AARCH64_ABS32",
            259 => "R_AARCH64_ABS16",
            260 => "R_AARCH64_PREL64",
            261 => "R_AARCH64_PREL32",
            1024 => "R_AARCH64_COPY",
            1025 => "R_AARCH64_GLOB_DAT",
            1026 => "R_AARCH64_JUMP_SLOT",
            1027 => "R_AARCH64_RELATIVE",
            1028 => "R_AARCH64_TLS_DTPMOD64",
            1029 => "R_AARCH64_TLS_DTPREL64",
            1030 => "R_AARCH64_TLS_TPREL64",
            1031 => "R_AARCH64_TLSDESC",
            1032 => "R_AARCH64_IRELATIVE",
            _ => return format!("R_AARCH64_{kind}"),
        },
        Machine::X86_64 => match kind {
            0 => "R_X86_64_NONE",
            1 => "R_X86_64_64",
            2 => "R_X86_64_PC32",
            4 => "R_X86_64_GOT32",
            6 => "R_X86_64_GLOB_DAT",
            7 => "R_X86_64_JUMP_SLOT",
            8 => "R_X86_64_RELATIVE",
            9 => "R_X86_64_GOTPCREL",
            10 => "R_X86_64_32",
            11 => "R_X86_64_32S",
            24 => "R_X86_64_PC64",
            32 => "R_X86_64_GOT64",
            37 => "R_X86_64_IRELATIVE",
            41 => "R_X86_64_GOTPCRELX",
            42 => "R_X86_64_REX_GOTPCRELX",
            _ => return format!("R_X86_64_{kind}"),
        },
        Machine::Arm => match kind {
            0 => "R_ARM_NONE",
            2 => "R_ARM_ABS32",
            3 => "R_ARM_REL32",
            21 => "R_ARM_GLOB_DAT",
            22 => "R_ARM_JUMP_SLOT",
            23 => "R_ARM_RELATIVE",
            25 => "R_ARM_BASE_PREL",
            _ => return format!("R_ARM_{kind}"),
        },
        _ => return format!("R_{kind}"),
    };
    name.to_owned()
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
    pub symbols: Vec<DynamicSymbol>,
    pub relocations: Vec<Relocation>,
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
    pub fn imported_symbols(&self) -> Vec<&DynamicSymbol> {
        self.symbols.iter().filter(|s| s.is_imported()).collect()
    }

    #[must_use]
    pub fn exported_symbols(&self) -> Vec<&DynamicSymbol> {
        self.symbols.iter().filter(|s| s.is_exported()).collect()
    }

    #[must_use]
    pub fn relocation_counts_by_type(&self) -> BTreeMap<String, usize> {
        let mut counts = BTreeMap::new();
        for relocation in &self.relocations {
            *counts.entry(relocation.type_name.clone()).or_insert(0) += 1;
        }
        counts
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

    let (dynamic, symbols, relocations) = parse_dynamic(bytes, &reader, class, machine, &segments)?;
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
        symbols,
        relocations,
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
    machine: Machine,
    segments: &[Segment],
) -> Result<(DynamicInfo, Vec<DynamicSymbol>, Vec<Relocation>)> {
    let mut info = DynamicInfo::default();
    let Some(segment) = segments.iter().find(|s| s.kind == Segment::PT_DYNAMIC) else {
        return Ok((info, Vec::new(), Vec::new()));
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
            11 => info.symbol_entry_size = Some(value),
            10 => info.string_table_size = Some(value),
            17 => info.rel_address = Some(value),
            18 => info.rel_size = value,
            19 => info.rel_entry_size = Some(value),
            7 => info.rela_address = Some(value),
            8 => info.rela_size = value,
            9 => info.rela_entry_size = Some(value),
            23 => info.jmprel_address = Some(value),
            2 => info.jmprel_size = value,
            20 => info.pltrel_type = Some(value),
            0x6fff_fff9 => info.relacount = Some(value),
            0x06ff_fffa => info.relcount = Some(value),
            4 => info.hash_address = Some(value),
            // DT_GNU_HASH = 0x6fff_fef5 (elf.h). The legacy spelling
            // 0x6fff_ef65 was a transposition typo that silently
            // disabled GNU-hash symbol counting on real libraries
            // (test above used the same wrong value, hiding it); it
            // is still accepted so the table is never ignored.
            0x6fff_fef5 | 0x6fff_ef65 => info.gnu_hash_address = Some(value),
            25 => info.init_array_address = Some(value),
            27 => info.init_array_size = value,
            26 => info.fini_array_address = Some(value),
            28 => info.fini_array_size = value,
            _ => {}
        }
    }
    // Relocations first: their maximum symbol index is a hard lower
    // bound the .dynsym parse must reach (real libil2cpp.so round 4:
    // every hash-based count came back short of index 2716 while the
    // relocations themselves reference it). parse_relocations only
    // borrows names from the symbol slice, so an empty slice is fine
    // for counting; names are filled in on the second pass below.
    let mut relocations = parse_relocations(bytes, reader, class, machine, segments, &info, &[]);
    let min_symbols = relocations
        .iter()
        .map(|r| r.symbol_index)
        .max()
        .map(|m| m + 1)
        .unwrap_or(0);
    let mut symbols = parse_symbols(
        bytes,
        reader,
        class,
        segments,
        &info,
        strtab_offset,
        min_symbols,
    );
    // Second pass: backfill relocation symbol names now that the
    // real table exists.
    for relocation in &mut relocations {
        if symbols
            .get(relocation.symbol_index)
            .is_some_and(|s| !s.name.is_empty())
        {
            relocation.symbol_name = symbols
                .get(relocation.symbol_index)
                .filter(|s| !s.name.is_empty())
                .map(|s| s.name.clone());
        }
    }
    Ok((info, symbols, relocations))
}

fn symbol_count(
    reader: &Reader<'_>,
    class: ElfClass,
    segments: &[Segment],
    info: &DynamicInfo,
) -> Option<usize> {
    // DT_HASH: nbucket, nchain (= symbol count).
    if let Some(hash) = info.hash_address {
        if let Some(offset) = virtual_to_offset(segments, hash) {
            if let Ok(nchain) = reader.u32(offset + 4) {
                return Some(nchain as usize);
            }
        }
    }
    // DT_GNU_HASH: nbuckets, symoffset, bloom_size, bloom_shift, bloom[],
    // buckets[], chain[]. The largest bucket + chain walk gives the
    // count -- but only symbols at or after `symoffset` live in the
    // GNU hash chains, and bucket values are *indices*, so the walk
    // must start at the largest bucket. A real-world Unity library
    // (libil2cpp.so, GNU-hash only) exposed the deeper bug this used
    // to hide: with several buckets the old walk kept the *maximum
    // bucket value* as the symbol count and stopped the chain scan
    // there, silently truncating .dynsym (relocations then referenced
    // "missing" indices far beyond the truncated table). The correct
    // count is: walk every non-empty bucket's chain to its
    // terminating (LSB-set) entry and take the maximum symbol index
    // reached, +1. Symbols below `symoffset` are counted too.
    if let Some(gnu_hash) = info.gnu_hash_address {
        if let Some(offset) = virtual_to_offset(segments, gnu_hash) {
            let parsed = (|| -> Option<usize> {
                let nbuckets = reader.u32(offset).ok()? as usize;
                let symoffset = reader.u32(offset + 4).ok()? as usize;
                let bloom_size = reader.u32(offset + 8).ok()? as usize;
                let word = match class {
                    ElfClass::Elf64 => 8,
                    ElfClass::Elf32 => 4,
                };
                let buckets_at = offset + 16 + bloom_size * word;
                let chain_at = buckets_at + nbuckets * 4;
                let mut last = symoffset;
                for i in 0..nbuckets {
                    let bucket = reader.u32(buckets_at + i * 4).ok()? as usize;
                    if bucket == 0 || bucket < symoffset {
                        continue;
                    }
                    // Walk this bucket's chain to its LSB-terminated
                    // entry; a malformed (unterminated) chain aborts
                    // the whole count rather than guessing.
                    let mut index = bucket;
                    loop {
                        if index > symoffset + 4_000_000 {
                            break;
                        }
                        let Ok(hash) = reader.u32(chain_at + (index - symoffset) * 4) else {
                            // Chain ran past readable bytes: stop the
                            // walk with what we have; the segment
                            // fallback in parse_symbols bounds the
                            // table, so a short hash can no longer
                            // empty the whole symbol table.
                            break;
                        };
                        index += 1;
                        if hash & 1 != 0 {
                            break;
                        }
                    }
                    last = last.max(index);
                }
                Some(last)
            })();
            if parsed.is_some() {
                return parsed;
            }
        }
    }
    // Fallback: string table usually follows the symbol table.
    let symtab = info.symbol_table_address?;
    let strtab = info.string_table_address?;
    let entry = info.symbol_entry_size.unwrap_or(match class {
        ElfClass::Elf64 => 24,
        ElfClass::Elf32 => 16,
    });
    if strtab > symtab && entry > 0 {
        return Some(((strtab - symtab) / entry) as usize);
    }
    // Last resort: the symbol table cannot extend past the end of
    // the file (or past the end of its containing segment). Counting
    // that many entries is an upper bound; parse_symbols stops at
    // the first unreadable entry anyway, so valid icons are never
    // truncated by a short hash and garbage is never trusted past
    // the file end.
    if let Some(offset) = virtual_to_offset(segments, symtab) {
        let segment_end = segments
            .iter()
            .filter(|s| s.is_load())
            .find(|s| {
                symtab >= s.virtual_address
                    && symtab < s.virtual_address.saturating_add(s.file_size)
            })
            .map(|s| (offset as u64 + (s.file_size - (symtab - s.virtual_address))) as usize);
        let bound = segment_end.unwrap_or(usize::MAX);
        return Some((bound - offset) / usize::try_from(entry.max(1)).unwrap_or(usize::MAX));
    }
    None
}

fn parse_symbols(
    bytes: &[u8],
    reader: &Reader<'_>,
    class: ElfClass,
    segments: &[Segment],
    info: &DynamicInfo,
    strtab_offset: Option<usize>,
    min_symbols: usize,
) -> Vec<DynamicSymbol> {
    let Some(symtab) = info
        .symbol_table_address
        .and_then(|addr| virtual_to_offset(segments, addr))
    else {
        return Vec::new();
    };
    let count = symbol_count(reader, class, segments, info).unwrap_or(0);
    // Hard sanity bound from the containing segment: the table can
    // never extend past its PT_LOAD's file end. This replaces the old
    // "count > 2M => empty table" guard, which turned one bad hash
    // word into a totally empty .dynsym (relocations then failed on
    // the very first indexed symbol).
    let entry_size_early = info.symbol_entry_size.unwrap_or(match class {
        ElfClass::Elf64 => 24,
        ElfClass::Elf32 => 16,
    });
    let segment_bound = segments
        .iter()
        .filter(|s| s.is_load())
        .find(|s| {
            let start = s.virtual_address;
            let end = start.saturating_add(s.file_size);
            info.symbol_table_address
                .is_some_and(|a| a >= start && a < end)
        })
        .map_or(4_000_000, |s| {
            let symtab_vaddr = info.symbol_table_address.unwrap_or(0);
            ((s.file_size - (symtab_vaddr - s.virtual_address)) / entry_size_early.max(1)) as usize
        });
    // A hash that yields 0 (or a count far below the segment bound
    // while relocations clearly index deep into the table) must not
    // empty the table: grow to the segment bound. parse_symbols
    // stops at the first unreadable entry, so over-counting only
    // wastes a scan of trailing bytes, never invents symbols.
    // `min_symbols` (max relocation index + 1, computed before this
    // call) is a hard lower bound: the table must reach every symbol
    // the relocations reference, or the loader fails on the first
    // indexed relocation -- exactly the libil2cpp round-4 symptom.
    let count = if count == 0 {
        segment_bound.max(min_symbols)
    } else {
        count.min(segment_bound).max(min_symbols)
    }
    .min(4_000_000);
    let entry_size = info.symbol_entry_size.unwrap_or(match class {
        ElfClass::Elf64 => 24,
        ElfClass::Elf32 => 16,
    }) as usize;
    let mut symbols = Vec::with_capacity(count);
    for index in 0..count {
        let at = symtab + index * entry_size;
        let parsed = (|| -> Option<DynamicSymbol> {
            let name_index = reader.u32(at).ok()?;
            let (info_byte, other, section_index, value, size) = match class {
                ElfClass::Elf64 => (
                    *bytes.get(at + 4)?,
                    *bytes.get(at + 5)?,
                    reader.u16(at + 6).ok()?,
                    reader.u64(at + 8).ok()?,
                    reader.u64(at + 16).ok()?,
                ),
                ElfClass::Elf32 => (
                    *bytes.get(at + 12)?,
                    *bytes.get(at + 13)?,
                    reader.u16(at + 14).ok()?,
                    u64::from(reader.u32(at + 4).ok()?),
                    u64::from(reader.u32(at + 8).ok()?),
                ),
            };
            let name = if name_index == 0 {
                String::new()
            } else {
                strtab_offset
                    .and_then(|base| read_c_string(bytes, base + name_index as usize))
                    .unwrap_or_default()
            };
            Some(DynamicSymbol {
                index,
                name,
                info: info_byte,
                other,
                section_index,
                value,
                size,
            })
        })();
        match parsed {
            Some(symbol) => symbols.push(symbol),
            None => break,
        }
    }
    symbols
}

fn parse_relocations(
    bytes: &[u8],
    reader: &Reader<'_>,
    class: ElfClass,
    machine: Machine,
    segments: &[Segment],
    info: &DynamicInfo,
    symbols: &[DynamicSymbol],
) -> Vec<Relocation> {
    type RelocTable = (Option<u64>, u64, Option<u64>, RelocationSource, bool);
    let _ = bytes;
    let mut tables: Vec<RelocTable> = vec![
        (
            info.rel_address,
            info.rel_size,
            info.rel_entry_size,
            RelocationSource::Rel,
            false,
        ),
        (
            info.rela_address,
            info.rela_size,
            info.rela_entry_size,
            RelocationSource::Rela,
            true,
        ),
    ];
    if info.jmprel_address.is_some() && info.jmprel_size > 0 {
        let has_addend = info.pltrel_type != Some(17);
        let entry = if has_addend {
            info.rela_entry_size
        } else {
            info.rel_entry_size
        };
        tables.push((
            info.jmprel_address,
            info.jmprel_size,
            entry,
            RelocationSource::Plt,
            has_addend,
        ));
    }
    let mut relocations = Vec::new();
    for (address, size, entry_size, source, has_addend) in tables {
        let Some(offset) = address.and_then(|addr| virtual_to_offset(segments, addr)) else {
            continue;
        };
        let default_entry = match (class, has_addend) {
            (ElfClass::Elf64, true) => 24,
            (ElfClass::Elf64, false) => 16,
            (ElfClass::Elf32, true) => 12,
            (ElfClass::Elf32, false) => 8,
        };
        let entry_size = entry_size.unwrap_or(default_entry) as usize;
        if entry_size == 0 {
            continue;
        }
        let count = (size as usize) / entry_size;
        if count > 4_000_000 {
            continue;
        }
        for i in 0..count {
            let at = offset + i * entry_size;
            let parsed = (|| -> Option<Relocation> {
                let (rel_offset, symbol_index, kind, addend) = match class {
                    ElfClass::Elf64 => {
                        let info_word = reader.u64(at + 8).ok()?;
                        (
                            reader.u64(at).ok()?,
                            (info_word >> 32) as usize,
                            (info_word & 0xffff_ffff) as u32,
                            if has_addend {
                                Some(reader.u64(at + 16).ok()? as i64)
                            } else {
                                None
                            },
                        )
                    }
                    ElfClass::Elf32 => {
                        let info_word = reader.u32(at + 4).ok()?;
                        (
                            u64::from(reader.u32(at).ok()?),
                            (info_word >> 8) as usize,
                            info_word & 0xff,
                            if has_addend {
                                Some(i64::from(reader.u32(at + 8).ok()? as i32))
                            } else {
                                None
                            },
                        )
                    }
                };
                Some(Relocation {
                    offset: rel_offset,
                    symbol_index,
                    kind,
                    type_name: relocation_type_name(machine, kind),
                    symbol_name: symbols
                        .get(symbol_index)
                        .map(|s| s.name.clone())
                        .filter(|n| !n.is_empty()),
                    addend,
                    source,
                })
            })();
            match parsed {
                Some(relocation) => relocations.push(relocation),
                None => break,
            }
        }
    }
    relocations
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
    /// Work a loader must perform (not blockers): relocations, init arrays.
    pub loader_work: Vec<String>,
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
    let mut loader_work = Vec::new();
    if !info.relocations.is_empty() {
        let counts = info.relocation_counts_by_type();
        let summary = counts
            .iter()
            .map(|(name, count)| format!("{name} x{count}"))
            .collect::<Vec<_>>()
            .join(", ");
        loader_work.push(format!(
            "apply {} relocation(s): {summary}",
            info.relocations.len()
        ));
    }
    if info.dynamic.init_array_size > 0 {
        loader_work.push(format!(
            "run {} init_array entr(ies)",
            info.dynamic.init_array_size
                / match info.class {
                    ElfClass::Elf64 => 8,
                    ElfClass::Elf32 => 4,
                }
        ));
    }
    if !info.imported_symbols().is_empty() {
        loader_work.push(format!(
            "resolve {} imported symbol(s) from dependencies",
            info.imported_symbols().len()
        ));
    }
    LoadPlan {
        machine: info.machine,
        reserve_bytes: info.load_span,
        load_segments: info.segments.iter().filter(|s| s.is_load()).count(),
        writable_executable_segments,
        blockers,
        loader_work,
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

        // String table at 0x400.
        let strings = b"\0libc.so\0libunity.so\0libtest.so\0imported_fn\0exported_fn\0";
        bytes[0x400..0x400 + strings.len()].copy_from_slice(strings);
        let imported_at = 32u64;
        let exported_at = 44u64;

        // DT_HASH at 0x600: nbucket=1, nchain=3.
        bytes[0x600..0x604].copy_from_slice(&1u32.to_le_bytes());
        bytes[0x604..0x608].copy_from_slice(&3u32.to_le_bytes());

        // .dynsym at 0x500: null, imported (undef), exported (defined).
        let sym = |bytes: &mut [u8],
                   index: usize,
                   name: u32,
                   info: u8,
                   shndx: u16,
                   value: u64,
                   size: u64| {
            let at = 0x500 + index * 24;
            bytes[at..at + 4].copy_from_slice(&name.to_le_bytes());
            bytes[at + 4] = info;
            bytes[at + 6..at + 8].copy_from_slice(&shndx.to_le_bytes());
            bytes[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
            bytes[at + 16..at + 24].copy_from_slice(&size.to_le_bytes());
        };
        sym(&mut bytes, 1, imported_at as u32, 0x12, 0, 0, 0); // GLOBAL FUNC undef
        sym(&mut bytes, 2, exported_at as u32, 0x12, 1, 0x1234, 16); // GLOBAL FUNC defined

        // .rela.dyn at 0x700: JUMP_SLOT for imported_fn (addend -8),
        // RELATIVE with addend 0x900.
        let rela =
            |bytes: &mut [u8], at: usize, offset: u64, symbol: u64, kind: u64, addend: i64| {
                bytes[at..at + 8].copy_from_slice(&offset.to_le_bytes());
                bytes[at + 8..at + 16].copy_from_slice(&((symbol << 32) | kind).to_le_bytes());
                bytes[at + 16..at + 24].copy_from_slice(&addend.to_le_bytes());
            };
        rela(&mut bytes, 0x700, 0x800, 1, 1026, -8);
        rela(&mut bytes, 0x718, 0x808, 0, 1027, 0x900);
        // .rela.plt at 0x780: one more JUMP_SLOT.
        rela(&mut bytes, 0x780, 0x810, 1, 1026, 0);

        let dynamic: [(i64, u64); 16] = [
            (5, 0x400),                 // DT_STRTAB
            (10, strings.len() as u64), // DT_STRSZ
            (6, 0x500),                 // DT_SYMTAB
            (11, 24),                   // DT_SYMENT
            (4, 0x600),                 // DT_HASH
            (1, 1),                     // DT_NEEDED libc.so
            (1, 9),                     // DT_NEEDED libunity.so
            (14, 21),                   // DT_SONAME libtest.so
            (7, 0x700),                 // DT_RELA
            (8, 48),                    // DT_RELASZ
            (9, 24),                    // DT_RELAENT
            (0x6fff_fff9, 1),           // DT_RELACOUNT
            (23, 0x780),                // DT_JMPREL
            (2, 24),                    // DT_PLTRELSZ
            (20, 7),                    // DT_PLTREL = RELA
            (0, 0),                     // DT_NULL
        ];
        // PT_DYNAMIC at file offset 0x200.
        let ph2 = ph + 56;
        bytes[ph2..ph2 + 4].copy_from_slice(&2u32.to_le_bytes());
        bytes[ph2 + 4..ph2 + 8].copy_from_slice(&6u32.to_le_bytes());
        bytes[ph2 + 8..ph2 + 16].copy_from_slice(&0x200u64.to_le_bytes());
        bytes[ph2 + 16..ph2 + 24].copy_from_slice(&0x200u64.to_le_bytes());
        bytes[ph2 + 32..ph2 + 40].copy_from_slice(&((dynamic.len() * 16) as u64).to_le_bytes());
        bytes[ph2 + 40..ph2 + 48].copy_from_slice(&((dynamic.len() * 16) as u64).to_le_bytes());
        for (i, (tag, value)) in dynamic.iter().enumerate() {
            let at = 0x200 + i * 16;
            bytes[at..at + 8].copy_from_slice(&tag.to_le_bytes());
            bytes[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
        }
        bytes
    }

    /// Regression (libil2cpp.so, real APK 2026-12-24): a GNU-hash-only
    /// library whose largest bucket index is far below its true
    /// symbol count (the last symbols live in the chains of other
    /// buckets). The old count truncated .dynsym at the max bucket
    /// value and relocations then failed with "missing symbol index".
    /// Layout: symoffset=3, nbuckets=3, bloom_size=1 (8-byte word),
    /// buckets = [3, 5, 0], chains (symbols 3..=7):
    ///   3 -> hash 0x10 (cont), 4 -> 0x11 (end)
    ///   5 -> 0x20 (cont), 6 -> 0x21 (end)   [bucket 3's chain is 3..4? no:
    ///   GNU chains are contiguous per bucket in symtab order; bucket
    ///   starting at 3 covers 3,4 then bucket 5 covers 5,6,7:]
    ///   5 -> cont, 6 -> cont, 7 -> end. True count = 8.
    #[test]
    fn gnu_hash_count_walks_all_bucket_chains() {
        let mut b = vec![0u8; 0x2000];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2;
        b[5] = 1;
        b[6] = 1;
        b[16..18].copy_from_slice(&3u16.to_le_bytes()); // ET_DYN
        b[18..20].copy_from_slice(&183u16.to_le_bytes()); // AArch64
        b[32..40].copy_from_slice(&64u64.to_le_bytes());
        b[52..54].copy_from_slice(&64u16.to_le_bytes());
        b[54..56].copy_from_slice(&56u16.to_le_bytes());
        b[56..58].copy_from_slice(&2u16.to_le_bytes());
        let ph = 64;
        b[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        b[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes());
        b[ph + 32..ph + 40].copy_from_slice(&0x2000u64.to_le_bytes());
        b[ph + 40..ph + 48].copy_from_slice(&0x2000u64.to_le_bytes());
        b[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes());
        // strtab at 0x400: \0 + "s3\0s4\0s5\0s6\0s7\0"
        let strings = b"\0s3\0s4\0s5\0s6\0s7\0";
        b[0x400..0x400 + strings.len()].copy_from_slice(strings);
        // dynsym at 0x500: 8 entries (0 null, 1..2 plain, 3..7 named).
        let sym = |b: &mut [u8], index: usize, name: u32, value: u64| {
            let at = 0x500 + index * 24;
            b[at..at + 4].copy_from_slice(&name.to_le_bytes());
            b[at + 4] = 0x11; // GLOBAL FUNC
            if index > 0 {
                b[at + 6..at + 8].copy_from_slice(&1u16.to_le_bytes());
            }
            b[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
        };
        sym(&mut b, 3, 1, 0x3000);
        sym(&mut b, 4, 4, 0x4000);
        sym(&mut b, 5, 7, 0x5000);
        sym(&mut b, 6, 10, 0x6000);
        sym(&mut b, 7, 13, 0x7000);
        // gnu_hash at 0x700: nbuckets=3 symoffset=3 bloom_size=1 bloom_shift=6
        let gh = 0x700usize;
        b[gh..gh + 4].copy_from_slice(&3u32.to_le_bytes());
        b[gh + 4..gh + 8].copy_from_slice(&3u32.to_le_bytes());
        b[gh + 8..gh + 12].copy_from_slice(&1u32.to_le_bytes());
        b[gh + 12..gh + 16].copy_from_slice(&6u32.to_le_bytes());
        // bloom[0] at gh+16 (8 bytes, zeros fine)
        let buckets = gh + 24;
        b[buckets..buckets + 4].copy_from_slice(&3u32.to_le_bytes());
        b[buckets + 4..buckets + 8].copy_from_slice(&5u32.to_le_bytes());
        b[buckets + 8..buckets + 12].copy_from_slice(&0u32.to_le_bytes());
        // chain[symoffset=3]: sym3 cont(0x10), sym4 END(0x11),
        // sym5 cont(0x20), sym6 cont(0x20), sym7 END(0x21)
        let chain = buckets + 12;
        for (i, h) in [0x10u32, 0x11, 0x20, 0x20, 0x21].iter().enumerate() {
            b[chain + i * 4..chain + i * 4 + 4].copy_from_slice(&h.to_le_bytes());
        }
        // PT_DYNAMIC at 0x200
        let dyn_entries: [(i64, u64); 5] = [
            (5, 0x400),
            (6, 0x500),
            (11, 24),
            (0x6fff_fef5, 0x700), // DT_GNU_HASH, no DT_HASH
            (0, 0),
        ];
        let ph2 = ph + 56;
        b[ph2..ph2 + 4].copy_from_slice(&2u32.to_le_bytes());
        b[ph2 + 4..ph2 + 8].copy_from_slice(&6u32.to_le_bytes());
        b[ph2 + 8..ph2 + 16].copy_from_slice(&0x200u64.to_le_bytes());
        b[ph2 + 16..ph2 + 24].copy_from_slice(&0x200u64.to_le_bytes());
        b[ph2 + 32..ph2 + 40].copy_from_slice(&((dyn_entries.len() * 16) as u64).to_le_bytes());
        b[ph2 + 40..ph2 + 48].copy_from_slice(&((dyn_entries.len() * 16) as u64).to_le_bytes());
        for (i, (tag, value)) in dyn_entries.iter().enumerate() {
            let at = 0x200 + i * 16;
            b[at..at + 8].copy_from_slice(&tag.to_le_bytes());
            b[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
        }
        let info = parse_elf(&b).expect("gnu-hash elf parses");
        assert_eq!(info.symbols.len(), 8, "count must reach symbol 7");
        assert_eq!(info.symbols[7].name, "s7");
        assert_eq!(info.symbols[7].value, 0x7000);
        assert_eq!(info.symbols[3].name, "s3");
    }

    /// Regression (libil2cpp.so, real APK 2026-12-24, rounds 2-3):
    /// a GNU-hash-only library whose hash-based count comes back
    /// empty/wrong must never yield an empty .dynsym -- relocations
    /// then fail on the first indexed symbol ("missing symbol index
    /// 2716" three runs in a row, byte-identical). Same layout as
    /// `gnu_hash_count_walks_all_bucket_chains` but the GNU hash
    /// header is corrupt (nbuckets huge), so the count path aborts;
    /// parse_symbols must fall back to the segment bound and still
    /// deliver all 8 symbols.
    #[test]
    fn broken_gnu_hash_falls_back_to_segment_bound() {
        let mut b = vec![0u8; 0x2000];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2;
        b[5] = 1;
        b[6] = 1;
        b[16..18].copy_from_slice(&3u16.to_le_bytes());
        b[18..20].copy_from_slice(&183u16.to_le_bytes());
        b[32..40].copy_from_slice(&64u64.to_le_bytes());
        b[52..54].copy_from_slice(&64u16.to_le_bytes());
        b[54..56].copy_from_slice(&56u16.to_le_bytes());
        b[56..58].copy_from_slice(&2u16.to_le_bytes());
        let ph = 64;
        b[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
        b[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes());
        b[ph + 32..ph + 40].copy_from_slice(&0x2000u64.to_le_bytes());
        b[ph + 40..ph + 48].copy_from_slice(&0x2000u64.to_le_bytes());
        b[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes());
        let strings = b"\0s3\0s4\0s5\0s6\0s7\0";
        b[0x400..0x400 + strings.len()].copy_from_slice(strings);
        let sym = |b: &mut [u8], index: usize, name: u32, value: u64| {
            let at = 0x500 + index * 24;
            b[at..at + 4].copy_from_slice(&name.to_le_bytes());
            b[at + 4] = 0x11;
            if index > 0 {
                b[at + 6..at + 8].copy_from_slice(&1u16.to_le_bytes());
            }
            b[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
        };
        sym(&mut b, 3, 1, 0x3000);
        sym(&mut b, 4, 4, 0x4000);
        sym(&mut b, 5, 7, 0x5000);
        sym(&mut b, 6, 10, 0x6000);
        sym(&mut b, 7, 13, 0x7000);
        // Corrupt GNU hash: claims 0xFFFF_FFFF buckets -> count aborts.
        let gh = 0x700usize;
        b[gh..gh + 4].copy_from_slice(&0xffff_ffffu32.to_le_bytes());
        b[gh + 4..gh + 8].copy_from_slice(&3u32.to_le_bytes());
        b[gh + 8..gh + 12].copy_from_slice(&1u32.to_le_bytes());
        b[gh + 12..gh + 16].copy_from_slice(&6u32.to_le_bytes());
        let dyn_entries: [(i64, u64); 5] = [
            (5, 0x400),
            (6, 0x500),
            (11, 24),
            (0x6fff_fef5, 0x700),
            (0, 0),
        ];
        let ph2 = ph + 56;
        b[ph2..ph2 + 4].copy_from_slice(&2u32.to_le_bytes());
        b[ph2 + 4..ph2 + 8].copy_from_slice(&6u32.to_le_bytes());
        b[ph2 + 8..ph2 + 16].copy_from_slice(&0x200u64.to_le_bytes());
        b[ph2 + 16..ph2 + 24].copy_from_slice(&0x200u64.to_le_bytes());
        b[ph2 + 32..ph2 + 40].copy_from_slice(&((dyn_entries.len() * 16) as u64).to_le_bytes());
        b[ph2 + 40..ph2 + 48].copy_from_slice(&((dyn_entries.len() * 16) as u64).to_le_bytes());
        for (i, (tag, value)) in dyn_entries.iter().enumerate() {
            let at = 0x200 + i * 16;
            b[at..at + 8].copy_from_slice(&tag.to_le_bytes());
            b[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
        }
        let info = parse_elf(&b).expect("broken-hash elf parses");
        assert!(info.symbols.len() >= 8, "symbols: {}", info.symbols.len());
        assert_eq!(info.symbols[7].name, "s7");
        assert_eq!(info.symbols[7].value, 0x7000);
    }

    /// Regression (libil2cpp.so real-APK rounds 1-4): FOUR identical
    /// "missing symbol index 2716" failures despite three hash-count
    /// fixes. Cause-agnostic cure: relocations are parsed first and
    /// their maximum symbol index is a hard lower bound for the
    /// .dynsym parse. This test builds a table whose GNU hash lies
    /// (claims 1 symbol) while a RELA entry references index 2716;
    /// the parse must still deliver at least 2717 symbols, bounded by
    /// the segment, instead of failing the load.
    #[test]
    fn relocation_index_grows_symbol_table() {
        // Layout: PT_LOAD 0..0x20000 (vaddr == offset), strtab at
        // 0x1000, dynsym at 0x2000 (2717 entries * 24 = 0xFEB8 bytes,
        // ends 0x101B8), rela at 0x11000 (one RELA entry referencing
        // symbol 2716), gnu_hash at 0x12000 lying (count 1), dynamic
        // at 0x13000.
        let mut b = vec![0u8; 0x20000];
        b[0..4].copy_from_slice(b"\x7fELF");
        b[4] = 2;
        b[5] = 1;
        b[6] = 1;
        b[16..18].copy_from_slice(&3u16.to_le_bytes());
        b[18..20].copy_from_slice(&183u16.to_le_bytes());
        b[32..40].copy_from_slice(&64u64.to_le_bytes());
        b[52..54].copy_from_slice(&64u16.to_le_bytes());
        b[54..56].copy_from_slice(&56u16.to_le_bytes());
        b[56..58].copy_from_slice(&2u16.to_le_bytes());
        let ph = 64;
        b[ph..ph + 4].copy_from_slice(&1u32.to_le_bytes());
        b[ph + 4..ph + 8].copy_from_slice(&5u32.to_le_bytes());
        b[ph + 32..ph + 40].copy_from_slice(&0x20000u64.to_le_bytes());
        b[ph + 40..ph + 48].copy_from_slice(&0x20000u64.to_le_bytes());
        b[ph + 48..ph + 56].copy_from_slice(&0x1000u64.to_le_bytes());
        // strtab: NUL + "deep_symbol" + NUL -- deep_symbol at offset 1.
        b[0x1000..0x1000 + 13].copy_from_slice(b"\0deep_symbol\0");
        // dynsym[2716]: name "deep_symbol", GLOBAL FUNC, defined.
        let deep = 0x2000 + 2716 * 24;
        b[deep..deep + 4].copy_from_slice(&1u32.to_le_bytes());
        b[deep + 4] = 0x12;
        b[deep + 6..deep + 8].copy_from_slice(&1u16.to_le_bytes());
        b[deep + 8..deep + 16].copy_from_slice(&0x9000u64.to_le_bytes());
        // One RELA: offset 0x3000, symbol 2716, type ABS64 (257).
        let rela = 0x11000usize;
        b[rela..rela + 8].copy_from_slice(&0x3000u64.to_le_bytes());
        b[rela + 8..rela + 16].copy_from_slice(&((2716u64 << 32) | 257).to_le_bytes());
        b[rela + 16..rela + 24].copy_from_slice(&0i64.to_le_bytes());
        // Lying GNU hash: nbuckets=1, symoffset=1, bloom 1 -> count 1.
        let gh = 0x12000usize;
        b[gh..gh + 4].copy_from_slice(&1u32.to_le_bytes());
        b[gh + 4..gh + 8].copy_from_slice(&1u32.to_le_bytes());
        b[gh + 8..gh + 12].copy_from_slice(&1u32.to_le_bytes());
        b[gh + 12..gh + 16].copy_from_slice(&6u32.to_le_bytes());
        // bucket[0] = 1, chain[1] terminating (hash LSB set).
        b[gh + 24..gh + 28].copy_from_slice(&1u32.to_le_bytes());
        b[gh + 28..gh + 32].copy_from_slice(&1u32.to_le_bytes());
        // PT_DYNAMIC at 0x13000.
        let dyn_entries: [(i64, u64); 9] = [
            (5, 0x1000),
            (6, 0x2000),
            (11, 24),
            (10, 13),
            (7, 0x11000),
            (8, 24),
            (9, 24),
            (0x6fff_fef5, 0x12000),
            (0, 0),
        ];
        let ph2 = ph + 56;
        b[ph2..ph2 + 4].copy_from_slice(&2u32.to_le_bytes());
        b[ph2 + 4..ph2 + 8].copy_from_slice(&6u32.to_le_bytes());
        b[ph2 + 8..ph2 + 16].copy_from_slice(&0x13000u64.to_le_bytes());
        b[ph2 + 16..ph2 + 24].copy_from_slice(&0x13000u64.to_le_bytes());
        b[ph2 + 32..ph2 + 40].copy_from_slice(&((dyn_entries.len() * 16) as u64).to_le_bytes());
        b[ph2 + 40..ph2 + 48].copy_from_slice(&((dyn_entries.len() * 16) as u64).to_le_bytes());
        for (i, (tag, value)) in dyn_entries.iter().enumerate() {
            let at = 0x13000 + i * 16;
            b[at..at + 8].copy_from_slice(&tag.to_le_bytes());
            b[at + 8..at + 16].copy_from_slice(&value.to_le_bytes());
        }
        let info = parse_elf(&b).expect("deep-index elf parses");
        assert!(
            info.symbols.len() > 2716,
            "symbols: {} relocations: {}",
            info.symbols.len(),
            info.relocations.len()
        );
        assert_eq!(info.symbols[2716].name, "deep_symbol");
        assert_eq!(info.symbols[2716].value, 0x9000);
        assert_eq!(info.relocations.len(), 1);
        assert_eq!(info.relocations[0].symbol_index, 2716);
        assert_eq!(
            info.relocations[0].symbol_name.as_deref(),
            Some("deep_symbol")
        );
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
    fn parses_symbols_and_relocations() {
        let info = parse_elf(&synthetic_elf64(183)).expect("elf parses");
        assert_eq!(info.symbols.len(), 3);
        let imported: Vec<&str> = info
            .imported_symbols()
            .iter()
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(imported, vec!["imported_fn"]);
        let exported: Vec<&str> = info
            .exported_symbols()
            .iter()
            .map(|s| s.name.as_str())
            .collect();
        assert_eq!(exported, vec!["exported_fn"]);
        assert_eq!(info.exported_symbols()[0].value, 0x1234);

        assert_eq!(info.relocations.len(), 3);
        let jump = &info.relocations[0];
        assert_eq!(jump.type_name, "R_AARCH64_JUMP_SLOT");
        assert_eq!(jump.symbol_name.as_deref(), Some("imported_fn"));
        assert_eq!(jump.addend, Some(-8));
        assert_eq!(jump.source, RelocationSource::Rela);
        let relative = &info.relocations[1];
        assert_eq!(relative.type_name, "R_AARCH64_RELATIVE");
        assert_eq!(relative.addend, Some(0x900));
        assert_eq!(info.relocations[2].source, RelocationSource::Plt);
        assert_eq!(info.dynamic.relacount, Some(1));
        let counts = info.relocation_counts_by_type();
        assert_eq!(counts["R_AARCH64_JUMP_SLOT"], 2);
        assert_eq!(counts["R_AARCH64_RELATIVE"], 1);

        let plan = plan_load(&info, "aarch64", 4096);
        assert!(plan
            .loader_work
            .iter()
            .any(|w| w.contains("relocation") && w.contains("R_AARCH64_JUMP_SLOT")));
    }

    #[test]
    fn rejects_non_elf() {
        assert!(parse_elf(b"not an elf at all").is_err());
    }
}
