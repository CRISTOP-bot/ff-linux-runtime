//! Read-only APK inspection.
//!
//! An APK is a ZIP archive containing, among other things, a binary
//! `AndroidManifest.xml`, DEX bytecode and ABI-specific ELF shared libraries.
//! This crate parses the ZIP central directory (including ZIP64), extracts
//! stored/DEFLATE entries with CRC verification, decodes the subset of binary
//! XML needed for package metadata, and reads DEX headers.
//!
//! It never modifies the APK, executes code from it, or attempts to bypass
//! signature, integrity or anti-cheat checks.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs;
use std::io::Read;
use std::path::Path;

use flate2::read::DeflateDecoder;

/// Maximum entries accepted from one archive. Real split APKs are far below
/// this; the bound exists to fail closed on hostile/corrupt input.
pub const MAX_ENTRIES: usize = 200_000;
/// Maximum size of one extracted entry (512 MiB).
pub const MAX_ENTRY_BYTES: u64 = 512 * 1024 * 1024;

#[derive(Debug)]
pub enum ApkError {
    Io(std::io::Error),
    Invalid(String),
    Unsupported(String),
    NotFound(String),
}

impl fmt::Display for ApkError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(e) => write!(f, "I/O error: {e}"),
            Self::Invalid(m) => write!(f, "invalid APK: {m}"),
            Self::Unsupported(m) => write!(f, "unsupported APK feature: {m}"),
            Self::NotFound(m) => write!(f, "entry not found: {m}"),
        }
    }
}

impl std::error::Error for ApkError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Io(e) => Some(e),
            _ => None,
        }
    }
}

impl From<std::io::Error> for ApkError {
    fn from(value: std::io::Error) -> Self {
        Self::Io(value)
    }
}

pub type Result<T> = std::result::Result<T, ApkError>;

fn invalid<T>(message: impl Into<String>) -> Result<T> {
    Err(ApkError::Invalid(message.into()))
}

/// Android native-code ABI names as they appear under `lib/<abi>/`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Abi {
    Arm64V8a,
    ArmeabiV7a,
    Armeabi,
    X86,
    X86_64,
    Riscv64,
    #[default]
    Unknown,
}

impl Abi {
    #[must_use]
    pub fn from_dir_name(name: &str) -> Self {
        match name {
            "arm64-v8a" => Self::Arm64V8a,
            "armeabi-v7a" => Self::ArmeabiV7a,
            "armeabi" => Self::Armeabi,
            "x86" => Self::X86,
            "x86_64" => Self::X86_64,
            "riscv64" => Self::Riscv64,
            _ => Self::Unknown,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Arm64V8a => "arm64-v8a",
            Self::ArmeabiV7a => "armeabi-v7a",
            Self::Armeabi => "armeabi",
            Self::X86 => "x86",
            Self::X86_64 => "x86_64",
            Self::Riscv64 => "riscv64",
            Self::Unknown => "unknown",
        }
    }

    /// Whether code for this ABI can execute directly on `host_arch`
    /// (`std::env::consts::ARCH` spelling) without instruction translation.
    #[must_use]
    pub fn runs_natively_on(self, host_arch: &str) -> bool {
        matches!(
            (self, host_arch),
            (Self::Arm64V8a, "aarch64")
                | (Self::ArmeabiV7a | Self::Armeabi, "arm")
                | (Self::X86, "x86")
                | (Self::X86_64, "x86_64")
                | (Self::Riscv64, "riscv64")
        )
    }
}

impl fmt::Display for Abi {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ApkEntry {
    pub name: String,
    pub compression_method: u16,
    pub compressed_size: u64,
    pub uncompressed_size: u64,
    pub crc32: u32,
    pub local_header_offset: u64,
    pub external_attributes: u32,
}

impl ApkEntry {
    #[must_use]
    pub fn is_directory(&self) -> bool {
        self.name.ends_with('/')
    }

    /// Path traversal / absolute path check. Entries are never extracted to
    /// disk by this crate, but downstream code must know which names are
    /// unsafe to materialise.
    #[must_use]
    pub fn has_unsafe_path(&self) -> bool {
        self.name.starts_with('/')
            || self.name.starts_with('\\')
            || self
                .name
                .split(['/', '\\'])
                .any(|part| part == ".." || part.contains(':'))
    }

    #[must_use]
    pub fn native_library(&self) -> Option<(Abi, &str)> {
        let rest = self.name.strip_prefix("lib/")?;
        let (abi, file) = rest.split_once('/')?;
        if file.ends_with(".so") && !file.contains('/') {
            Some((Abi::from_dir_name(abi), file))
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ManifestInfo {
    pub package: Option<String>,
    pub version_code: Option<String>,
    pub version_name: Option<String>,
    pub min_sdk: Option<String>,
    pub target_sdk: Option<String>,
    pub compile_sdk: Option<String>,
    pub split: Option<String>,
    pub permissions: Vec<String>,
    pub activities: Vec<String>,
    pub services: Vec<String>,
    pub receivers: Vec<String>,
    pub providers: Vec<String>,
    pub uses_features: Vec<String>,
    pub uses_libraries: Vec<String>,
    pub meta_data_names: Vec<String>,
    pub application_class: Option<String>,
    pub debuggable: Option<String>,
    pub extract_native_libs: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DexInfo {
    pub entry: String,
    pub version: String,
    pub file_size: u32,
    pub header_size: u32,
    pub endian_tag: u32,
    pub string_ids: u32,
    pub type_ids: u32,
    pub proto_ids: u32,
    pub field_ids: u32,
    pub method_ids: u32,
    pub class_defs: u32,
    pub data_size: u32,
}

#[derive(Debug, Clone, Default)]
pub struct ApkReport {
    pub entry_count: usize,
    pub compressed_bytes: u64,
    pub uncompressed_bytes: u64,
    pub has_manifest: bool,
    pub has_resources_arsc: bool,
    pub has_apk_signing_block: bool,
    pub dex_entries: Vec<String>,
    pub asset_entries: usize,
    pub resource_entries: usize,
    pub native_libraries: BTreeMap<Abi, Vec<String>>,
    pub duplicate_entries: Vec<String>,
    pub unsafe_paths: Vec<String>,
    pub manifest: Option<ManifestInfo>,
    pub dex: Vec<DexInfo>,
    pub warnings: Vec<String>,
}

impl ApkReport {
    #[must_use]
    pub fn abis(&self) -> Vec<Abi> {
        self.native_libraries.keys().copied().collect()
    }
}

/// An APK held in memory. Free Fire split APKs are hundreds of MiB; callers
/// that only need the directory listing should be aware this keeps the whole
/// archive resident. A streaming reader is future work, documented as such.
#[derive(Debug)]
pub struct ApkArchive {
    bytes: Vec<u8>,
    entries: Vec<ApkEntry>,
    has_apk_signing_block: bool,
}

impl ApkArchive {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let bytes = fs::read(path)?;
        Self::from_bytes(bytes)
    }

    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        let (cd_offset, cd_size, entry_count) = locate_central_directory(&bytes)?;
        let cd_end = cd_offset
            .checked_add(cd_size)
            .ok_or_else(|| ApkError::Invalid("central directory overflow".into()))?;
        if cd_end > bytes.len() as u64 {
            return invalid("central directory extends past end of file");
        }
        if entry_count > MAX_ENTRIES as u64 {
            return invalid(format!("too many entries: {entry_count}"));
        }

        let mut entries = Vec::with_capacity(entry_count as usize);
        let mut pos = cd_offset as usize;
        for _ in 0..entry_count {
            let entry = parse_central_entry(&bytes, pos)?;
            pos += entry.1;
            entries.push(entry.0);
        }

        // The APK Signing Block, when present, sits immediately before the
        // central directory and ends with the magic "APK Sig Block 42".
        let has_apk_signing_block = cd_offset >= 24 && {
            let start = cd_offset as usize - 24;
            &bytes[start + 8..start + 24] == b"APK Sig Block 42"
        };

        Ok(Self {
            bytes,
            entries,
            has_apk_signing_block,
        })
    }

    #[must_use]
    pub fn entries(&self) -> &[ApkEntry] {
        &self.entries
    }

    #[must_use]
    pub fn entry(&self, name: &str) -> Option<&ApkEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Extract one entry, verifying size and CRC-32. Supports stored (0)
    /// and DEFLATE (8), which cover APKs produced by Android tooling.
    pub fn extract(&self, name: &str) -> Result<Vec<u8>> {
        let entry = self
            .entry(name)
            .ok_or_else(|| ApkError::NotFound(name.to_owned()))?;
        self.extract_entry(entry)
    }

    pub fn extract_entry(&self, entry: &ApkEntry) -> Result<Vec<u8>> {
        if entry.uncompressed_size > MAX_ENTRY_BYTES {
            return Err(ApkError::Unsupported(format!(
                "entry {} is {} bytes, above the {} byte safety limit",
                entry.name, entry.uncompressed_size, MAX_ENTRY_BYTES
            )));
        }
        let data = local_entry_data(&self.bytes, entry)?;
        let out = match entry.compression_method {
            0 => data.to_vec(),
            8 => {
                let mut decoder = DeflateDecoder::new(data);
                let mut buf = Vec::with_capacity(entry.uncompressed_size as usize);
                decoder
                    .by_ref()
                    .take(MAX_ENTRY_BYTES + 1)
                    .read_to_end(&mut buf)?;
                buf
            }
            other => {
                return Err(ApkError::Unsupported(format!(
                    "compression method {other} for {}",
                    entry.name
                )));
            }
        };
        if out.len() as u64 != entry.uncompressed_size {
            return invalid(format!(
                "{} extracted to {} bytes, expected {}",
                entry.name,
                out.len(),
                entry.uncompressed_size
            ));
        }
        let crc = crc32(&out);
        if crc != entry.crc32 {
            return invalid(format!(
                "{} CRC mismatch: computed {crc:08x}, stored {:08x}",
                entry.name, entry.crc32
            ));
        }
        Ok(out)
    }

    /// Build a compatibility-oriented report. Manifest/DEX parse failures
    /// become warnings instead of aborting the whole inspection.
    #[must_use]
    pub fn report(&self) -> ApkReport {
        let mut report = ApkReport {
            entry_count: self.entries.len(),
            has_apk_signing_block: self.has_apk_signing_block,
            ..ApkReport::default()
        };
        let mut seen = BTreeSet::new();
        for entry in &self.entries {
            report.compressed_bytes += entry.compressed_size;
            report.uncompressed_bytes += entry.uncompressed_size;
            if !seen.insert(entry.name.clone()) {
                report.duplicate_entries.push(entry.name.clone());
            }
            if entry.has_unsafe_path() {
                report.unsafe_paths.push(entry.name.clone());
            }
            match entry.name.as_str() {
                "AndroidManifest.xml" => report.has_manifest = true,
                "resources.arsc" => report.has_resources_arsc = true,
                _ => {}
            }
            if is_dex_entry(&entry.name) {
                report.dex_entries.push(entry.name.clone());
            }
            if entry.name.starts_with("assets/") {
                report.asset_entries += 1;
            }
            if entry.name.starts_with("res/") {
                report.resource_entries += 1;
            }
            if let Some((abi, file)) = entry.native_library() {
                report
                    .native_libraries
                    .entry(abi)
                    .or_default()
                    .push(file.to_owned());
            }
        }
        for libs in report.native_libraries.values_mut() {
            libs.sort();
        }
        report.dex_entries.sort();

        if report.has_manifest {
            match self
                .extract("AndroidManifest.xml")
                .and_then(|b| parse_binary_manifest(&b))
            {
                Ok(manifest) => report.manifest = Some(manifest),
                Err(e) => report.warnings.push(format!("manifest: {e}")),
            }
        }
        for dex_name in &report.dex_entries {
            match self
                .extract(dex_name)
                .and_then(|b| parse_dex_header(dex_name, &b))
            {
                Ok(info) => report.dex.push(info),
                Err(e) => report.warnings.push(format!("{dex_name}: {e}")),
            }
        }
        report
    }
}

// ---------------------------------------------------------------------------
// Split APK sets (base + configuration/feature/asset splits)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SplitInfo {
    pub index: usize,
    /// Value of the manifest `split` attribute; `None` for the base APK.
    pub split_name: Option<String>,
    pub is_base: bool,
    pub package: Option<String>,
    pub version_code: Option<String>,
    pub version_name: Option<String>,
    pub entry_count: usize,
    pub native_libraries: BTreeMap<Abi, Vec<String>>,
    pub dex_files: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DuplicateNativeLibrary {
    pub abi: Abi,
    pub library: String,
    pub archive_indices: Vec<usize>,
}

#[derive(Debug, Clone, Default)]
pub struct ApkSetReport {
    pub package: Option<String>,
    pub version_code: Option<String>,
    pub version_name: Option<String>,
    pub base_index: Option<usize>,
    pub base_manifest: Option<ManifestInfo>,
    pub splits: Vec<SplitInfo>,
    /// Union of native libraries across all archives, deduplicated.
    pub native_libraries: BTreeMap<Abi, Vec<String>>,
    pub duplicate_native_libraries: Vec<DuplicateNativeLibrary>,
    pub total_dex_files: usize,
    pub total_class_defs: u64,
    pub total_entries: usize,
    pub warnings: Vec<String>,
}

impl ApkSetReport {
    #[must_use]
    pub fn abis(&self) -> Vec<Abi> {
        self.native_libraries.keys().copied().collect()
    }
}

/// A base APK plus its splits, treated as one logical application.
#[derive(Debug, Default)]
pub struct ApkSet {
    archives: Vec<ApkArchive>,
}

impl ApkSet {
    #[must_use]
    pub fn new(archives: Vec<ApkArchive>) -> Self {
        Self { archives }
    }

    pub fn push(&mut self, archive: ApkArchive) {
        self.archives.push(archive);
    }

    #[must_use]
    pub fn archives(&self) -> &[ApkArchive] {
        &self.archives
    }

    /// Combined report. Inconsistencies become warnings; nothing is hidden.
    #[must_use]
    pub fn report(&self) -> ApkSetReport {
        let mut report = ApkSetReport::default();
        if self.archives.is_empty() {
            report.warnings.push("empty APK set".into());
            return report;
        }
        let reports: Vec<ApkReport> = self.archives.iter().map(ApkArchive::report).collect();

        // Base = archive whose manifest has no `split` attribute.
        let mut base_candidates: Vec<usize> = Vec::new();
        for (index, apk_report) in reports.iter().enumerate() {
            match &apk_report.manifest {
                Some(manifest) if manifest.split.is_none() => base_candidates.push(index),
                Some(_) => {}
                None => report
                    .warnings
                    .push(format!("archive {index}: manifest not parsed")),
            }
        }
        match base_candidates.len() {
            0 => report
                .warnings
                .push("no base APK found (every archive declares a split)".into()),
            1 => report.base_index = Some(base_candidates[0]),
            n => {
                report.base_index = Some(base_candidates[0]);
                report.warnings.push(format!(
                    "{n} archives look like base APKs; using index {}",
                    base_candidates[0]
                ));
            }
        }
        let reference_index = report.base_index.unwrap_or(0);
        if let Some(manifest) = &reports[reference_index].manifest {
            report.package.clone_from(&manifest.package);
            report.version_code.clone_from(&manifest.version_code);
            report.version_name.clone_from(&manifest.version_name);
            report.base_manifest = Some(manifest.clone());
        }

        // Library -> archives providing it, for duplicate detection.
        let mut providers: BTreeMap<(Abi, String), Vec<usize>> = BTreeMap::new();
        for (index, apk_report) in reports.iter().enumerate() {
            report.total_entries += apk_report.entry_count;
            report.total_dex_files += apk_report.dex_entries.len();
            report.total_class_defs += apk_report
                .dex
                .iter()
                .map(|d| u64::from(d.class_defs))
                .sum::<u64>();
            for warning in &apk_report.warnings {
                report.warnings.push(format!("archive {index}: {warning}"));
            }
            let manifest = apk_report.manifest.as_ref();
            if let Some(manifest) = manifest {
                if manifest.package != report.package {
                    report.warnings.push(format!(
                        "archive {index}: package {:?} differs from base {:?}",
                        manifest.package, report.package
                    ));
                }
                if manifest.version_code != report.version_code {
                    report.warnings.push(format!(
                        "archive {index}: versionCode {:?} differs from base {:?}",
                        manifest.version_code, report.version_code
                    ));
                }
                if manifest.version_name != report.version_name {
                    report.warnings.push(format!(
                        "archive {index}: versionName {:?} differs from base {:?}",
                        manifest.version_name, report.version_name
                    ));
                }
            }
            for (abi, libraries) in &apk_report.native_libraries {
                for library in libraries {
                    providers
                        .entry((*abi, library.clone()))
                        .or_default()
                        .push(index);
                    let union = report.native_libraries.entry(*abi).or_default();
                    if !union.contains(library) {
                        union.push(library.clone());
                    }
                }
            }
            report.splits.push(SplitInfo {
                index,
                split_name: manifest.and_then(|m| m.split.clone()),
                is_base: report.base_index == Some(index),
                package: manifest.and_then(|m| m.package.clone()),
                version_code: manifest.and_then(|m| m.version_code.clone()),
                version_name: manifest.and_then(|m| m.version_name.clone()),
                entry_count: apk_report.entry_count,
                native_libraries: apk_report.native_libraries.clone(),
                dex_files: apk_report.dex_entries.len(),
            });
        }
        for libraries in report.native_libraries.values_mut() {
            libraries.sort();
        }
        for ((abi, library), indices) in providers {
            if indices.len() > 1 {
                report
                    .duplicate_native_libraries
                    .push(DuplicateNativeLibrary {
                        abi,
                        library,
                        archive_indices: indices,
                    });
            }
        }
        report
    }
}

fn is_dex_entry(name: &str) -> bool {
    // classes.dex, classes2.dex, ... at archive root.
    let Some(stem) = name.strip_suffix(".dex") else {
        return false;
    };
    if name.contains('/') {
        return false;
    }
    stem == "classes"
        || stem
            .strip_prefix("classes")
            .is_some_and(|n| !n.is_empty() && n.bytes().all(|b| b.is_ascii_digit()))
}

fn read_u16(bytes: &[u8], offset: usize) -> Result<u16> {
    bytes
        .get(offset..offset + 2)
        .map(|s| u16::from_le_bytes([s[0], s[1]]))
        .ok_or_else(|| ApkError::Invalid(format!("truncated at offset {offset}")))
}

fn read_u32(bytes: &[u8], offset: usize) -> Result<u32> {
    bytes
        .get(offset..offset + 4)
        .map(|s| u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        .ok_or_else(|| ApkError::Invalid(format!("truncated at offset {offset}")))
}

fn read_u64(bytes: &[u8], offset: usize) -> Result<u64> {
    bytes
        .get(offset..offset + 8)
        .map(|s| u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
        .ok_or_else(|| ApkError::Invalid(format!("truncated at offset {offset}")))
}

/// Returns (central directory offset, size, entry count).
fn locate_central_directory(bytes: &[u8]) -> Result<(u64, u64, u64)> {
    if bytes.len() < 22 {
        return invalid("file too small to be a ZIP/APK");
    }
    // EOCD is at most 22 + 65535 bytes of comment from the end.
    let search_start = bytes.len().saturating_sub(22 + 65_535);
    let mut eocd = None;
    for i in (search_start..=bytes.len() - 22).rev() {
        if &bytes[i..i + 4] == b"PK\x05\x06" {
            let comment_len = read_u16(bytes, i + 20)? as usize;
            if i + 22 + comment_len == bytes.len() {
                eocd = Some(i);
                break;
            }
        }
    }
    let eocd =
        eocd.ok_or_else(|| ApkError::Invalid("end of central directory not found".into()))?;

    let mut count = u64::from(read_u16(bytes, eocd + 10)?);
    let mut size = u64::from(read_u32(bytes, eocd + 12)?);
    let mut offset = u64::from(read_u32(bytes, eocd + 16)?);

    if count == 0xffff || size == 0xffff_ffff || offset == 0xffff_ffff {
        // ZIP64: locator (20 bytes) immediately precedes the EOCD.
        if eocd < 20 || &bytes[eocd - 20..eocd - 16] != b"PK\x06\x07" {
            return invalid("ZIP64 locator missing");
        }
        let record_offset = read_u64(bytes, eocd - 20 + 8)? as usize;
        if bytes.get(record_offset..record_offset + 4) != Some(b"PK\x06\x06") {
            return invalid("ZIP64 end of central directory record missing");
        }
        count = read_u64(bytes, record_offset + 32)?;
        size = read_u64(bytes, record_offset + 40)?;
        offset = read_u64(bytes, record_offset + 48)?;
    }
    Ok((offset, size, count))
}

fn parse_central_entry(bytes: &[u8], pos: usize) -> Result<(ApkEntry, usize)> {
    if bytes.get(pos..pos + 4) != Some(b"PK\x01\x02") {
        return invalid(format!("bad central directory signature at {pos}"));
    }
    let method = read_u16(bytes, pos + 10)?;
    let crc32 = read_u32(bytes, pos + 16)?;
    let mut compressed = u64::from(read_u32(bytes, pos + 20)?);
    let mut uncompressed = u64::from(read_u32(bytes, pos + 24)?);
    let name_len = read_u16(bytes, pos + 28)? as usize;
    let extra_len = read_u16(bytes, pos + 30)? as usize;
    let comment_len = read_u16(bytes, pos + 32)? as usize;
    let external_attributes = read_u32(bytes, pos + 38)?;
    let mut local_offset = u64::from(read_u32(bytes, pos + 42)?);

    let name_start = pos + 46;
    let name_bytes = bytes
        .get(name_start..name_start + name_len)
        .ok_or_else(|| ApkError::Invalid("truncated entry name".into()))?;
    let name = String::from_utf8_lossy(name_bytes).into_owned();

    // ZIP64 extra field (0x0001) carries the real values, in a fixed order,
    // for each field that was saturated in the fixed-size header.
    let extra_start = name_start + name_len;
    let extra = bytes
        .get(extra_start..extra_start + extra_len)
        .ok_or_else(|| ApkError::Invalid("truncated extra field".into()))?;
    let mut cursor = 0;
    while cursor + 4 <= extra.len() {
        let tag = u16::from_le_bytes([extra[cursor], extra[cursor + 1]]);
        let len = u16::from_le_bytes([extra[cursor + 2], extra[cursor + 3]]) as usize;
        let body = extra
            .get(cursor + 4..cursor + 4 + len)
            .ok_or_else(|| ApkError::Invalid("truncated extra field body".into()))?;
        if tag == 0x0001 {
            let mut p = 0;
            let mut take = |needed: bool| -> Result<Option<u64>> {
                if !needed {
                    return Ok(None);
                }
                let value = read_u64(body, p)?;
                p += 8;
                Ok(Some(value))
            };
            if let Some(v) = take(uncompressed == 0xffff_ffff)? {
                uncompressed = v;
            }
            if let Some(v) = take(compressed == 0xffff_ffff)? {
                compressed = v;
            }
            if let Some(v) = take(local_offset == 0xffff_ffff)? {
                local_offset = v;
            }
        }
        cursor += 4 + len;
    }

    Ok((
        ApkEntry {
            name,
            compression_method: method,
            compressed_size: compressed,
            uncompressed_size: uncompressed,
            crc32,
            local_header_offset: local_offset,
            external_attributes,
        },
        46 + name_len + extra_len + comment_len,
    ))
}

fn local_entry_data<'a>(bytes: &'a [u8], entry: &ApkEntry) -> Result<&'a [u8]> {
    let pos = entry.local_header_offset as usize;
    if bytes.get(pos..pos + 4) != Some(b"PK\x03\x04") {
        return invalid(format!("bad local header for {}", entry.name));
    }
    let name_len = read_u16(bytes, pos + 26)? as usize;
    let extra_len = read_u16(bytes, pos + 28)? as usize;
    let data_start = pos + 30 + name_len + extra_len;
    let data_end = data_start
        .checked_add(entry.compressed_size as usize)
        .ok_or_else(|| ApkError::Invalid("entry size overflow".into()))?;
    bytes
        .get(data_start..data_end)
        .ok_or_else(|| ApkError::Invalid(format!("truncated data for {}", entry.name)))
}

/// CRC-32 (IEEE) as used by ZIP.
#[must_use]
pub fn crc32(data: &[u8]) -> u32 {
    let mut table = [0u32; 256];
    for (i, slot) in table.iter_mut().enumerate() {
        let mut c = i as u32;
        for _ in 0..8 {
            c = if c & 1 != 0 {
                0xedb8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
        }
        *slot = c;
    }
    let mut crc = 0xffff_ffffu32;
    for &byte in data {
        crc = table[((crc ^ u32::from(byte)) & 0xff) as usize] ^ (crc >> 8);
    }
    crc ^ 0xffff_ffff
}

// ---------------------------------------------------------------------------
// Binary AndroidManifest.xml (AXML)
// ---------------------------------------------------------------------------

struct StringPool {
    strings: Vec<String>,
}

impl StringPool {
    fn get(&self, index: u32) -> Option<&str> {
        if index == 0xffff_ffff {
            return None;
        }
        self.strings.get(index as usize).map(String::as_str)
    }
}

fn parse_string_pool(bytes: &[u8], chunk_start: usize, header_size: usize) -> Result<StringPool> {
    let count = read_u32(bytes, chunk_start + 8)? as usize;
    let flags = read_u32(bytes, chunk_start + 16)?;
    let strings_start = read_u32(bytes, chunk_start + 20)? as usize;
    let utf8 = flags & 0x100 != 0;
    if count > 1_000_000 {
        return invalid("string pool count implausible");
    }
    let mut strings = Vec::with_capacity(count);
    for i in 0..count {
        let offset = read_u32(bytes, chunk_start + header_size + i * 4)? as usize;
        let at = chunk_start + strings_start + offset;
        strings.push(if utf8 {
            read_axml_utf8_at(bytes, at)?
        } else {
            read_axml_utf16(bytes, at)?
        });
    }
    Ok(StringPool { strings })
}

fn read_axml_utf8_at(bytes: &[u8], start: usize) -> Result<String> {
    let mut at = start;
    let mut lengths = [0usize; 2];
    for slot in &mut lengths {
        let first = *bytes
            .get(at)
            .ok_or_else(|| ApkError::Invalid("truncated UTF-8 string".into()))?;
        if first & 0x80 != 0 {
            let second = *bytes
                .get(at + 1)
                .ok_or_else(|| ApkError::Invalid("truncated UTF-8 length".into()))?;
            *slot = ((usize::from(first) & 0x7f) << 8) | usize::from(second);
            at += 2;
        } else {
            *slot = usize::from(first);
            at += 1;
        }
    }
    let byte_len = lengths[1];
    let raw = bytes
        .get(at..at + byte_len)
        .ok_or_else(|| ApkError::Invalid("truncated UTF-8 bytes".into()))?;
    Ok(String::from_utf8_lossy(raw).into_owned())
}

fn read_axml_utf16(bytes: &[u8], start: usize) -> Result<String> {
    let mut at = start;
    let first = read_u16(bytes, at)?;
    at += 2;
    let len = if first & 0x8000 != 0 {
        let second = read_u16(bytes, at)?;
        at += 2;
        ((usize::from(first) & 0x7fff) << 16) | usize::from(second)
    } else {
        usize::from(first)
    };
    let mut units = Vec::with_capacity(len);
    for i in 0..len {
        units.push(read_u16(bytes, at + i * 2)?);
    }
    Ok(String::from_utf16_lossy(&units))
}

/// Decode the package-level facts from a binary `AndroidManifest.xml`.
pub fn parse_binary_manifest(bytes: &[u8]) -> Result<ManifestInfo> {
    if bytes.len() < 8 || read_u16(bytes, 0)? != 0x0003 {
        return invalid("not a binary XML file");
    }
    let mut pool: Option<StringPool> = None;
    let mut info = ManifestInfo::default();
    let mut pos = read_u16(bytes, 2)? as usize; // file header size (usually 8)
    while pos + 8 <= bytes.len() {
        let chunk_type = read_u16(bytes, pos)?;
        let header_size = read_u16(bytes, pos + 2)? as usize;
        let chunk_size = read_u32(bytes, pos + 4)? as usize;
        if chunk_size < 8 || pos + chunk_size > bytes.len() {
            return invalid(format!("bad AXML chunk at {pos}"));
        }
        match chunk_type {
            0x0001 => {
                pool = Some(parse_string_pool(bytes, pos, header_size)?);
            }
            0x0102 => {
                // Start element.
                if let Some(pool) = &pool {
                    parse_start_element(bytes, pos, pool, &mut info)?;
                }
            }
            _ => {}
        }
        pos += chunk_size;
    }
    Ok(info)
}

fn parse_start_element(
    bytes: &[u8],
    pos: usize,
    pool: &StringPool,
    info: &mut ManifestInfo,
) -> Result<()> {
    // ResXMLTree_node (16) + attrExt (20).
    let name_index = read_u32(bytes, pos + 20)?;
    let element = pool.get(name_index).unwrap_or("").to_owned();
    let attribute_start = read_u16(bytes, pos + 24)? as usize;
    let attribute_size = read_u16(bytes, pos + 26)? as usize;
    let attribute_count = read_u16(bytes, pos + 28)? as usize;

    let mut attrs: BTreeMap<String, String> = BTreeMap::new();
    for i in 0..attribute_count {
        let at = pos + 16 + attribute_start + i * attribute_size;
        let attr_name = pool.get(read_u32(bytes, at + 4)?).unwrap_or("").to_owned();
        let raw_value = read_u32(bytes, at + 8)?;
        let data_type = *bytes
            .get(at + 15)
            .ok_or_else(|| ApkError::Invalid("truncated attribute".into()))?;
        let data = read_u32(bytes, at + 16)?;
        let value = if let Some(raw) = pool.get(raw_value) {
            raw.to_owned()
        } else {
            match data_type {
                0x03 => pool.get(data).unwrap_or("").to_owned(), // TYPE_STRING
                0x10 => format!("{}", data as i32),              // TYPE_INT_DEC
                0x11 => format!("0x{data:x}"),                   // TYPE_INT_HEX
                0x12 => (data != 0).to_string(),                 // TYPE_INT_BOOLEAN
                0x01 => format!("@{data:08x}"),                  // TYPE_REFERENCE
                _ => format!("type{data_type:#x}:{data}"),
            }
        };
        attrs.insert(attr_name, value);
    }

    let name_attr = attrs.get("name").cloned();
    match element.as_str() {
        "manifest" => {
            info.package = attrs.get("package").cloned();
            info.version_code = attrs.get("versionCode").cloned();
            info.version_name = attrs.get("versionName").cloned();
            info.compile_sdk = attrs.get("compileSdkVersion").cloned();
            info.split = attrs.get("split").cloned();
        }
        "uses-sdk" => {
            info.min_sdk = attrs.get("minSdkVersion").cloned();
            info.target_sdk = attrs.get("targetSdkVersion").cloned();
        }
        "uses-permission" | "uses-permission-sdk-23" => {
            if let Some(v) = name_attr {
                info.permissions.push(v);
            }
        }
        "activity" | "activity-alias" => {
            if let Some(v) = name_attr {
                info.activities.push(v);
            }
        }
        "service" => {
            if let Some(v) = name_attr {
                info.services.push(v);
            }
        }
        "receiver" => {
            if let Some(v) = name_attr {
                info.receivers.push(v);
            }
        }
        "provider" => {
            if let Some(v) = name_attr {
                info.providers.push(v);
            }
        }
        "uses-feature" => {
            if let Some(v) = name_attr {
                info.uses_features.push(v);
            }
        }
        "uses-library" => {
            if let Some(v) = name_attr {
                info.uses_libraries.push(v);
            }
        }
        "meta-data" => {
            if let Some(v) = name_attr {
                info.meta_data_names.push(v);
            }
        }
        "application" => {
            info.application_class = name_attr;
            info.debuggable = attrs.get("debuggable").cloned();
            info.extract_native_libs = attrs.get("extractNativeLibs").cloned();
        }
        _ => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// DEX header
// ---------------------------------------------------------------------------

pub fn parse_dex_header(entry: &str, bytes: &[u8]) -> Result<DexInfo> {
    if bytes.len() < 112 || &bytes[0..4] != b"dex\n" {
        return invalid("not a DEX file");
    }
    let version = String::from_utf8_lossy(&bytes[4..7]).into_owned();
    Ok(DexInfo {
        entry: entry.to_owned(),
        version,
        file_size: read_u32(bytes, 32)?,
        header_size: read_u32(bytes, 36)?,
        endian_tag: read_u32(bytes, 40)?,
        string_ids: read_u32(bytes, 56)?,
        type_ids: read_u32(bytes, 64)?,
        proto_ids: read_u32(bytes, 72)?,
        field_ids: read_u32(bytes, 80)?,
        method_ids: read_u32(bytes, 88)?,
        class_defs: read_u32(bytes, 96)?,
        data_size: read_u32(bytes, 104)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stored_zip(entries: &[(&str, &[u8])]) -> Vec<u8> {
        let mut out = Vec::new();
        let mut central = Vec::new();
        for (name, data) in entries {
            let offset = out.len() as u32;
            let crc = crc32(data);
            out.extend_from_slice(b"PK\x03\x04");
            out.extend_from_slice(&20u16.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes()); // flags
            out.extend_from_slice(&0u16.to_le_bytes()); // stored
            out.extend_from_slice(&0u16.to_le_bytes()); // time
            out.extend_from_slice(&0u16.to_le_bytes()); // date
            out.extend_from_slice(&crc.to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&(name.len() as u16).to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(name.as_bytes());
            out.extend_from_slice(data);

            central.extend_from_slice(b"PK\x01\x02");
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&crc.to_le_bytes());
            central.extend_from_slice(&(data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(data.len() as u32).to_le_bytes());
            central.extend_from_slice(&(name.len() as u16).to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes()); // extra
            central.extend_from_slice(&0u16.to_le_bytes()); // comment
            central.extend_from_slice(&0u16.to_le_bytes()); // disk
            central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
            central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
            central.extend_from_slice(&offset.to_le_bytes());
            central.extend_from_slice(name.as_bytes());
        }
        let cd_offset = out.len() as u32;
        let cd_size = central.len() as u32;
        out.extend_from_slice(&central);
        out.extend_from_slice(b"PK\x05\x06");
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        out.extend_from_slice(&cd_size.to_le_bytes());
        out.extend_from_slice(&cd_offset.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out
    }

    /// Minimal binary AndroidManifest.xml with a UTF-8 string pool and one
    /// `<manifest>` element carrying the given string attributes.
    fn binary_manifest(attrs: &[(&str, &str)]) -> Vec<u8> {
        let mut strings: Vec<String> = vec!["manifest".to_owned()];
        let index_of = |value: &str, strings: &mut Vec<String>| -> u32 {
            if let Some(pos) = strings.iter().position(|s| s == value) {
                pos as u32
            } else {
                strings.push(value.to_owned());
                (strings.len() - 1) as u32
            }
        };
        let mut attr_indices = Vec::new();
        for (name, value) in attrs {
            let name_idx = index_of(name, &mut strings);
            let value_idx = index_of(value, &mut strings);
            attr_indices.push((name_idx, value_idx));
        }

        // String pool chunk.
        let mut pool_data = Vec::new();
        let mut offsets = Vec::new();
        for string in &strings {
            offsets.push(pool_data.len() as u32);
            pool_data.push(string.len() as u8); // UTF-16 length
            pool_data.push(string.len() as u8); // UTF-8 length
            pool_data.extend_from_slice(string.as_bytes());
            pool_data.push(0);
        }
        while pool_data.len() % 4 != 0 {
            pool_data.push(0);
        }
        let pool_header = 28usize;
        let pool_size = pool_header + offsets.len() * 4 + pool_data.len();
        let mut pool = Vec::new();
        pool.extend_from_slice(&0x0001u16.to_le_bytes());
        pool.extend_from_slice(&(pool_header as u16).to_le_bytes());
        pool.extend_from_slice(&(pool_size as u32).to_le_bytes());
        pool.extend_from_slice(&(strings.len() as u32).to_le_bytes());
        pool.extend_from_slice(&0u32.to_le_bytes()); // style count
        pool.extend_from_slice(&0x100u32.to_le_bytes()); // UTF-8 flag
        pool.extend_from_slice(&((pool_header + offsets.len() * 4) as u32).to_le_bytes());
        pool.extend_from_slice(&0u32.to_le_bytes()); // styles start
        for offset in &offsets {
            pool.extend_from_slice(&offset.to_le_bytes());
        }
        pool.extend_from_slice(&pool_data);

        // Start element chunk.
        let element_size = 36 + attr_indices.len() * 20;
        let mut element = Vec::new();
        element.extend_from_slice(&0x0102u16.to_le_bytes());
        element.extend_from_slice(&16u16.to_le_bytes());
        element.extend_from_slice(&(element_size as u32).to_le_bytes());
        element.extend_from_slice(&1u32.to_le_bytes()); // line
        element.extend_from_slice(&0xffff_ffffu32.to_le_bytes()); // comment
        element.extend_from_slice(&0xffff_ffffu32.to_le_bytes()); // ns
        element.extend_from_slice(&0u32.to_le_bytes()); // name = "manifest"
        element.extend_from_slice(&20u16.to_le_bytes()); // attributeStart
        element.extend_from_slice(&20u16.to_le_bytes()); // attributeSize
        element.extend_from_slice(&(attr_indices.len() as u16).to_le_bytes());
        element.extend_from_slice(&0u16.to_le_bytes()); // id index
        element.extend_from_slice(&0u16.to_le_bytes()); // class index
        element.extend_from_slice(&0u16.to_le_bytes()); // style index
        for (name_idx, value_idx) in attr_indices {
            element.extend_from_slice(&0xffff_ffffu32.to_le_bytes()); // ns
            element.extend_from_slice(&name_idx.to_le_bytes());
            element.extend_from_slice(&value_idx.to_le_bytes()); // raw value
            element.extend_from_slice(&8u16.to_le_bytes()); // typed size
            element.push(0); // res0
            element.push(0x03); // TYPE_STRING
            element.extend_from_slice(&value_idx.to_le_bytes());
        }

        let total = 8 + pool.len() + element.len();
        let mut out = Vec::new();
        out.extend_from_slice(&0x0003u16.to_le_bytes());
        out.extend_from_slice(&8u16.to_le_bytes());
        out.extend_from_slice(&(total as u32).to_le_bytes());
        out.extend_from_slice(&pool);
        out.extend_from_slice(&element);
        out
    }

    fn dex_bytes(class_defs: u32) -> Vec<u8> {
        let mut d = vec![0u8; 112];
        d[0..4].copy_from_slice(b"dex\n");
        d[4..7].copy_from_slice(b"039");
        d[32..36].copy_from_slice(&112u32.to_le_bytes());
        d[36..40].copy_from_slice(&112u32.to_le_bytes());
        d[96..100].copy_from_slice(&class_defs.to_le_bytes());
        d
    }

    #[test]
    fn parses_and_classifies_apk() {
        let dex = {
            let mut d = vec![0u8; 112];
            d[0..4].copy_from_slice(b"dex\n");
            d[4..7].copy_from_slice(b"039");
            d[32..36].copy_from_slice(&112u32.to_le_bytes());
            d[36..40].copy_from_slice(&112u32.to_le_bytes());
            d[96..100].copy_from_slice(&7u32.to_le_bytes());
            d
        };
        let zip = stored_zip(&[
            ("classes.dex", &dex),
            ("lib/arm64-v8a/libunity.so", b"\x7fELF-fake"),
            ("lib/arm64-v8a/libil2cpp.so", b"\x7fELF-fake2"),
            ("assets/bin/Data/global-metadata.dat", b"meta"),
            ("../evil", b"x"),
        ]);
        let apk = ApkArchive::from_bytes(zip).expect("zip parses");
        let report = apk.report();
        assert_eq!(report.entry_count, 5);
        assert_eq!(report.abis(), vec![Abi::Arm64V8a]);
        assert_eq!(report.native_libraries[&Abi::Arm64V8a].len(), 2);
        assert_eq!(report.dex.len(), 1);
        assert_eq!(report.dex[0].class_defs, 7);
        assert_eq!(report.unsafe_paths, vec!["../evil".to_owned()]);
        assert_eq!(
            apk.extract("lib/arm64-v8a/libunity.so").expect("extract"),
            b"\x7fELF-fake"
        );
    }

    #[test]
    fn crc32_known_vector() {
        assert_eq!(crc32(b"123456789"), 0xcbf4_3926);
    }

    #[test]
    fn abi_native_matching() {
        assert!(Abi::X86_64.runs_natively_on("x86_64"));
        assert!(!Abi::Arm64V8a.runs_natively_on("x86_64"));
        assert!(Abi::Arm64V8a.runs_natively_on("aarch64"));
    }
    #[test]
    fn apk_set_combines_base_and_splits() {
        let base_manifest = binary_manifest(&[
            ("package", "com.example.game"),
            ("versionCode", "42"),
            ("versionName", "1.2.3"),
        ]);
        let split_manifest = binary_manifest(&[
            ("package", "com.example.game"),
            ("versionCode", "42"),
            ("versionName", "1.2.3"),
            ("split", "config.arm64_v8a"),
        ]);
        let stale_manifest = binary_manifest(&[
            ("package", "com.example.game"),
            ("versionCode", "41"),
            ("versionName", "1.2.2"),
            ("split", "config.xxhdpi"),
        ]);
        let dex = dex_bytes(10);
        let base = ApkArchive::from_bytes(stored_zip(&[
            ("AndroidManifest.xml", &base_manifest),
            ("classes.dex", &dex),
            ("lib/arm64-v8a/libunity.so", b"\x7fELF-a"),
        ]))
        .expect("base parses");
        let split = ApkArchive::from_bytes(stored_zip(&[
            ("AndroidManifest.xml", &split_manifest),
            ("classes2.dex", &dex),
            ("lib/arm64-v8a/libunity.so", b"\x7fELF-b"),
            ("lib/arm64-v8a/libil2cpp.so", b"\x7fELF-c"),
        ]))
        .expect("split parses");
        let stale = ApkArchive::from_bytes(stored_zip(&[
            ("AndroidManifest.xml", &stale_manifest),
            ("lib/armeabi-v7a/libunity.so", b"\x7fELF-d"),
        ]))
        .expect("stale split parses");

        let report = ApkSet::new(vec![base, split, stale]).report();
        assert_eq!(report.base_index, Some(0));
        assert_eq!(report.package.as_deref(), Some("com.example.game"));
        assert_eq!(report.version_code.as_deref(), Some("42"));
        assert_eq!(report.splits.len(), 3);
        assert!(report.splits[0].is_base);
        assert_eq!(
            report.splits[1].split_name.as_deref(),
            Some("config.arm64_v8a")
        );
        assert_eq!(report.abis(), vec![Abi::Arm64V8a, Abi::ArmeabiV7a]);
        assert_eq!(
            report.native_libraries[&Abi::Arm64V8a],
            vec!["libil2cpp.so".to_owned(), "libunity.so".to_owned()]
        );
        assert_eq!(report.total_dex_files, 2);
        assert_eq!(report.total_class_defs, 20);
        // libunity.so for arm64 ships in both base and split.
        assert_eq!(report.duplicate_native_libraries.len(), 1);
        assert_eq!(report.duplicate_native_libraries[0].library, "libunity.so");
        assert_eq!(
            report.duplicate_native_libraries[0].archive_indices,
            vec![0, 1]
        );
        // The stale split disagrees on version.
        assert!(report
            .warnings
            .iter()
            .any(|w| w.contains("versionCode") && w.contains("archive 2")));
    }
}
