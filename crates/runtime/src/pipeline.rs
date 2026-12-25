//! APK boot pipeline: splits in, honest report out.
//!
//! [`run_apk`] takes a base APK plus its splits, extracts the
//! `arm64-v8a` native libraries, loads them into a [`GuestProcess`]
//! with the Bionic host bridge, the recording graphics surface and
//! the JNI bridge attached, runs `DT_INIT_ARRAY` initializers (via
//! `load_libraries`) and calls `JNI_OnLoad` on every library that
//! exports it. It reports exactly how far that got.
//!
//! This is a bring-up pipeline, not a game launcher: success means
//! the main library's `JNI_OnLoad` returned a valid JNI version.
//! Nothing here claims the game is running; the Java/Activity layer,
//! real rendering and audio do not exist yet, and any unresolved
//! symbol or missing library aborts the load with the names listed.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::time::{Duration, Instant};

use ff_apk_parser::{crc32, Abi, ApkArchive, ApkSet};
use ff_elf_loader::parse_elf;

use crate::graphics::GraphicsBridge;
use crate::guest::{GuestError, GuestProcess};
use crate::host::HostBridge;
use crate::jni_bridge::JniBridge;

/// Default guest instruction budget for each `JNI_OnLoad` call.
pub const DEFAULT_MAX_INSTRUCTIONS: u64 = 200_000_000;

/// Options for [`run_apk`].
#[derive(Debug, Clone)]
pub struct RunOptions {
    /// Host directory backing the guest file sandbox. `None` creates
    /// a fresh directory under the system temp dir.
    pub data_dir: Option<PathBuf>,
    /// Instruction budget per `JNI_OnLoad` call.
    pub max_instructions: u64,
    /// Execute `JNI_OnLoad` through the AArch64->x86_64 JIT adapter
    /// instead of the interpreter. Default off: the interpreter is
    /// the validated engine and the JIT adapter has documented limits
    /// (see `GuestProcess::call_guest_jit`). `DT_INIT_ARRAY`
    /// initializers run in the interpreter during loading either way.
    /// If the JIT cannot run, the call falls back to the interpreter
    /// and the report says so.
    pub use_jit: bool,
}

impl Default for RunOptions {
    fn default() -> Self {
        Self {
            data_dir: None,
            max_instructions: DEFAULT_MAX_INSTRUCTIONS,
            use_jit: false,
        }
    }
}

/// Outcome of one library's `JNI_OnLoad`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JniOnLoadResult {
    pub library: String,
    /// Version the guest returned, if the call returned at all.
    pub version: Option<i32>,
    pub error: Option<String>,
}

/// Everything the pipeline learned, success or failure.
#[derive(Debug, Clone, Default)]
pub struct PipelineReport {
    pub package: Option<String>,
    pub version_name: Option<String>,
    pub version_code: Option<String>,
    /// ABIs present across the split set.
    pub abis: Vec<String>,
    /// `arm64-v8a` libraries found in the splits.
    pub native_libraries: Vec<String>,
    /// Library chosen as the entry point (see module docs).
    pub main_library: Option<String>,
    /// Loaded guest libraries with their load bases, in load order.
    pub loaded_libraries: Vec<(String, u64)>,
    /// Android system libraries satisfied by the host bridge.
    pub system_libraries: Vec<String>,
    pub jni_onload: Vec<JniOnLoadResult>,
    /// `class.name+signature` for every native captured by
    /// `RegisterNatives`.
    pub registered_natives: Vec<String>,
    /// Frames swapped through the recording graphics surface.
    pub frames: u64,
    /// Draw calls recorded by the graphics surface.
    pub draw_calls: usize,
    /// Guest `__android_log_*` lines, rendered.
    pub guest_log: Vec<String>,
    /// Guest stdout/stderr captured by the bridge.
    pub guest_stdout: String,
    pub guest_stderr: String,
    /// Assets made available to `AAssetManager`.
    pub asset_count: usize,
    /// Host directory used as the guest file sandbox root.
    pub data_dir: Option<PathBuf>,
    pub warnings: Vec<String>,
    /// Strong imported symbols nobody provided (load aborted).
    pub unresolved_symbols: Vec<String>,
    /// `DT_NEEDED` libraries not present in the splits.
    pub missing_libraries: Vec<String>,
    /// Fatal error that stopped the pipeline, with its stage.
    pub error: Option<String>,
    /// Engine that executed `JNI_OnLoad`: `"interpreter"`, `"jit"`,
    /// or `"interpreter (JIT fallback: ...)"` when `--jit` was
    /// requested but the adapter could not run.
    pub engine: String,
    /// True only when the main library's `JNI_OnLoad` returned a
    /// valid JNI version. This does **not** mean the game is running.
    pub success: bool,
}

impl PipelineReport {
    /// Process exit code: 0 only on [`Self::success`].
    #[must_use]
    pub const fn exit_code(&self) -> u8 {
        if self.success {
            0
        } else {
            1
        }
    }

    /// Human-readable summary. Never claims the game is running.
    #[must_use]
    pub fn render(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "Package: {}\n",
            self.package.as_deref().unwrap_or("unknown")
        ));
        out.push_str(&format!(
            "Version: {} ({})\n",
            self.version_name.as_deref().unwrap_or("unknown"),
            self.version_code.as_deref().unwrap_or("unknown")
        ));
        out.push_str(&format!("ABIs in splits: {}\n", self.abis.join(", ")));
        out.push_str(&format!(
            "arm64-v8a libraries: {}\n",
            if self.native_libraries.is_empty() {
                "none".to_owned()
            } else {
                self.native_libraries.join(", ")
            }
        ));
        if let Some(main) = &self.main_library {
            out.push_str(&format!("Main library: {main}\n"));
        }
        if !self.loaded_libraries.is_empty() {
            out.push_str("Loaded libraries:\n");
            for (name, base) in &self.loaded_libraries {
                out.push_str(&format!("  {name} @ {base:#x}\n"));
            }
        }
        if !self.system_libraries.is_empty() {
            out.push_str(&format!(
                "System libraries (host bridge): {}\n",
                self.system_libraries.join(", ")
            ));
        }
        out.push_str(&format!("Assets available: {}\n", self.asset_count));
        if !self.engine.is_empty() {
            out.push_str(&format!(
                "Execution engine (JNI_OnLoad): {}; initializers ran in the \
                 interpreter during load\n",
                self.engine
            ));
        }
        if let Some(dir) = &self.data_dir {
            out.push_str(&format!("Guest data dir: {}\n", dir.display()));
        }
        for result in &self.jni_onload {
            match (result.version, &result.error) {
                (Some(version), _) => out.push_str(&format!(
                    "JNI_OnLoad({}) -> {version:#010x}\n",
                    result.library
                )),
                (None, Some(error)) => {
                    out.push_str(&format!("JNI_OnLoad({}) failed: {error}\n", result.library));
                }
                (None, None) => {}
            }
        }
        if !self.registered_natives.is_empty() {
            out.push_str("Registered natives:\n");
            for native in &self.registered_natives {
                out.push_str(&format!("  {native}\n"));
            }
        }
        out.push_str(&format!(
            "Graphics (recording surface): {} frame(s), {} draw call(s)\n",
            self.frames, self.draw_calls
        ));
        if !self.guest_log.is_empty() {
            out.push_str("Guest log:\n");
            for line in &self.guest_log {
                out.push_str(&format!("  {line}\n"));
            }
        }
        if !self.guest_stdout.is_empty() {
            out.push_str(&format!("Guest stdout:\n{}", self.guest_stdout));
        }
        if !self.guest_stderr.is_empty() {
            out.push_str(&format!("Guest stderr:\n{}", self.guest_stderr));
        }
        for warning in &self.warnings {
            out.push_str(&format!("Warning: {warning}\n"));
        }
        if !self.unresolved_symbols.is_empty() {
            out.push_str(&format!(
                "Unresolved symbols ({}): {}\n",
                self.unresolved_symbols.len(),
                self.unresolved_symbols.join(", ")
            ));
        }
        if !self.missing_libraries.is_empty() {
            out.push_str(&format!(
                "Missing DT_NEEDED libraries: {}\n",
                self.missing_libraries.join(", ")
            ));
        }
        if let Some(error) = &self.error {
            out.push_str(&format!("Error: {error}\n"));
        }
        if self.success {
            out.push_str(
                "Result: main library JNI_OnLoad returned a valid JNI version. \
                 The game itself is not running: there is no Java/Activity \
                 layer, real rendering or audio yet.\n",
            );
        } else {
            out.push_str("Result: boot pipeline did not reach a valid JNI_OnLoad.\n");
        }
        out
    }
}

/// Whether `version` is a JNI version a real `JNI_OnLoad` may return
/// (`JNI_VERSION_1_1`..=`1_8`, or the `9`..=`21` major-only forms).
#[must_use]
pub fn is_valid_jni_version(version: i32) -> bool {
    let major = version >> 16;
    let minor = version & 0xffff;
    (major == 1 && (1..=8).contains(&minor)) || ((9..=21).contains(&major) && minor == 0)
}

/// Run the boot pipeline over a base APK plus splits (raw bytes, in
/// the order given). Never panics on bad input; every failure lands
/// in the report with its stage.
#[must_use]
pub fn run_apk(apk_bytes: Vec<Vec<u8>>, options: &RunOptions) -> PipelineReport {
    let mut report = PipelineReport {
        engine: "interpreter".to_owned(),
        ..PipelineReport::default()
    };
    if apk_bytes.is_empty() {
        report.error = Some("no APK files given".into());
        return report;
    }

    // Parse the split set.
    let mut archives = Vec::with_capacity(apk_bytes.len());
    for (index, bytes) in apk_bytes.into_iter().enumerate() {
        match ApkArchive::from_bytes(bytes) {
            Ok(archive) => archives.push(archive),
            Err(error) => {
                report.error = Some(format!("parsing APK #{index}: {error}"));
                return report;
            }
        }
    }
    let set = ApkSet::new(archives);
    let set_report = set.report();
    report.package.clone_from(&set_report.package);
    report.version_name.clone_from(&set_report.version_name);
    report.version_code.clone_from(&set_report.version_code);
    report.abis = set_report
        .abis()
        .iter()
        .map(|abi| abi.as_str().to_owned())
        .collect();
    report.warnings.extend(set_report.warnings.iter().cloned());

    // Extract arm64-v8a libraries (first provider wins) and assets.
    let mut libraries: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    let mut assets: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for archive in set.archives() {
        for entry in archive.entries() {
            if entry.is_directory() || entry.has_unsafe_path() {
                continue;
            }
            if let Some((Abi::Arm64V8a, file)) = entry.native_library() {
                if libraries.contains_key(file) {
                    report.warnings.push(format!(
                        "duplicate arm64-v8a library {file}; keeping the first copy"
                    ));
                    continue;
                }
                match archive.extract_entry(entry) {
                    Ok(bytes) => {
                        libraries.insert(file.to_owned(), bytes);
                    }
                    Err(error) => {
                        report.error = Some(format!("extracting {}: {error}", entry.name));
                        return report;
                    }
                }
            } else if let Some(name) = entry.name.strip_prefix("assets/") {
                if !name.is_empty() {
                    match archive.extract_entry(entry) {
                        Ok(bytes) => {
                            assets.insert(name.to_owned(), bytes);
                        }
                        Err(error) => {
                            report.warnings.push(format!(
                                "asset {} could not be extracted: {error}",
                                entry.name
                            ));
                        }
                    }
                }
            }
        }
    }
    report.native_libraries = libraries.keys().cloned().collect();
    if libraries.is_empty() {
        report.error = Some(format!(
            "no arm64-v8a native libraries in the split set (ABIs present: {}); \
             the native-code split is missing or for another architecture",
            if report.abis.is_empty() {
                "none".to_owned()
            } else {
                report.abis.join(", ")
            }
        ));
        return report;
    }

    // Pick the main library: libmain.so first (the Android entry
    // point), then a JNI_OnLoad exporter, then the largest library.
    let has_onload = |bytes: &[u8]| {
        parse_elf(bytes).is_ok_and(|elf| {
            elf.symbols
                .iter()
                .any(|s| s.name == "JNI_OnLoad" && !s.is_undefined())
        })
    };
    let main = if libraries.contains_key("libmain.so") {
        "libmain.so".to_owned()
    } else if let Some((name, _)) = libraries.iter().find(|(_, bytes)| has_onload(bytes)) {
        name.clone()
    } else {
        libraries
            .iter()
            .max_by_key(|(_, bytes)| bytes.len())
            .map(|(name, _)| name.clone())
            .unwrap_or_default()
    };
    report.main_library = Some(main.clone());

    // Host bridge: Bionic defaults + recording graphics + assets +
    // file sandbox root. Graphics must register before loading so
    // egl*/gl* imports resolve.
    let mut bridge = HostBridge::with_bionic_defaults();
    let graphics = GraphicsBridge::new();
    if let Err(error) = graphics.register_into(&mut bridge) {
        report.error = Some(format!("registering graphics surface: {error}"));
        return report;
    }
    if !assets.is_empty() {
        let merged = stored_zip(
            &assets
                .iter()
                .map(|(name, data)| (format!("assets/{name}"), data.as_slice()))
                .collect::<Vec<_>>(),
        );
        match bridge.set_assets_apk(merged) {
            Ok(count) => report.asset_count = count,
            Err(error) => {
                report.error = Some(format!("installing assets: {}", error.message));
                return report;
            }
        }
    }
    let data_dir = match &options.data_dir {
        Some(dir) => dir.clone(),
        None => std::env::temp_dir().join(format!("ff-runtime-data-{}", std::process::id())),
    };
    if let Err(error) = std::fs::create_dir_all(&data_dir) {
        report.error = Some(format!(
            "creating guest data dir {}: {error}",
            data_dir.display()
        ));
        return report;
    }
    if let Err(error) = bridge.set_files_root(data_dir.clone()) {
        report.error = Some(format!("setting guest data dir: {}", error.message));
        return report;
    }
    report.data_dir = Some(data_dir);

    // Load every arm64 library (main first); DT_NEEDED dependencies
    // come from the same split set via the provider. init_array runs
    // inside load_libraries, dependencies first.
    let mut entry: Vec<(String, Vec<u8>)> = Vec::with_capacity(libraries.len());
    if let Some(bytes) = libraries.get(&main) {
        entry.push((main.clone(), bytes.clone()));
    }
    for (name, bytes) in &libraries {
        if *name != main {
            entry.push((name.clone(), bytes.clone()));
        }
    }
    let provider_libs = libraries.clone();
    let mut provider = |name: &str| provider_libs.get(name).cloned();
    let mut process = match GuestProcess::load_libraries(entry, &mut provider, Some(bridge)) {
        Ok(process) => process,
        Err(error) => {
            match &error {
                GuestError::UnresolvedSymbols(names) => {
                    report.unresolved_symbols.clone_from(names);
                }
                GuestError::MissingLibraries(names) => {
                    report.missing_libraries.clone_from(names);
                }
                _ => {}
            }
            report.error = Some(format!("loading native libraries: {error}"));
            return report;
        }
    };
    report.loaded_libraries = process
        .libraries()
        .iter()
        .map(|lib| (lib.name().to_owned(), lib.base()))
        .collect();
    report.system_libraries = process.system_libraries().to_vec();

    if let Err(error) = graphics.map_into(&mut process) {
        report.error = Some(format!("mapping graphics surface: {error}"));
        collect_guest_output(&process, &graphics, &mut report);
        return report;
    }
    let jni = match JniBridge::attach(&mut process) {
        Ok(jni) => jni,
        Err(error) => {
            report.error = Some(format!("attaching JNI bridge: {error}"));
            collect_guest_output(&process, &graphics, &mut report);
            return report;
        }
    };

    if options.use_jit {
        process.set_prefer_jit(true);
    }

    // JNI_OnLoad for every loaded library that exports it.
    let onload_libs: Vec<String> = process
        .libraries()
        .iter()
        .filter(|lib| lib.symbol_address("JNI_OnLoad").is_some())
        .map(|lib| lib.name().to_owned())
        .collect();
    if onload_libs.is_empty() {
        report.error = Some("no loaded library exports JNI_OnLoad; nothing to initialise".into());
    }
    for name in &onload_libs {
        match jni.call_jni_onload(&mut process, Some(name), options.max_instructions) {
            Ok(version) => report.jni_onload.push(JniOnLoadResult {
                library: name.clone(),
                version: Some(version),
                error: None,
            }),
            Err(error) => report.jni_onload.push(JniOnLoadResult {
                library: name.clone(),
                version: None,
                error: Some(error.to_string()),
            }),
        }
    }
    if options.use_jit {
        report.engine = match process.jit_fallback_reason() {
            Some(reason) => format!("interpreter (JIT fallback: {reason})"),
            None => "jit".to_owned(),
        };
        if let Some(stats) = process.jit_stats() {
            report.warnings.push(format!(
                "JIT stats: {} block(s) compiled, {} executed, {} interpreter \
                 fallback(s), {} host stub exit(s)",
                stats.blocks_compiled, stats.blocks_executed, stats.fallbacks, stats.stub_exits
            ));
        }
    }
    report.registered_natives = jni
        .registered_natives()
        .iter()
        .map(|n| format!("{}.{}{}", n.class_name, n.name, n.signature))
        .collect();
    for call in jni.unimplemented_calls() {
        report
            .warnings
            .push(format!("guest called unimplemented JNI function {call}"));
    }
    for line in jni.log() {
        report.warnings.push(format!("JNI: {line}"));
    }
    if jni.exception_pending() {
        report
            .warnings
            .push("a JNI exception is pending after JNI_OnLoad".into());
    }
    collect_guest_output(&process, &graphics, &mut report);

    report.success = report
        .jni_onload
        .iter()
        .any(|r| r.library == main && r.version.is_some_and(is_valid_jni_version));
    if !report.success && report.error.is_none() {
        report.error = Some(format!(
            "main library {main} did not return a valid JNI version from JNI_OnLoad"
        ));
    }
    report
}

fn collect_guest_output(
    process: &GuestProcess,
    graphics: &GraphicsBridge,
    report: &mut PipelineReport,
) {
    report.frames = graphics.frames();
    report.draw_calls = graphics.draw_calls().len();
    if let Some(bridge) = process.bridge() {
        report.guest_log = bridge
            .log()
            .entries()
            .iter()
            .map(ff_android_compat::bionic::LogEntry::render)
            .collect();
        report.guest_stdout = String::from_utf8_lossy(bridge.stdout()).into_owned();
        report.guest_stderr = String::from_utf8_lossy(bridge.stderr()).into_owned();
    }
}

/// Minimal stored (uncompressed) ZIP writer, used to hand the merged
/// split assets to `HostBridge::set_assets_apk` as one archive.
fn stored_zip(entries: &[(String, &[u8])]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut central = Vec::new();
    for (name, data) in entries {
        let offset = u32::try_from(out.len()).unwrap_or(u32::MAX);
        let crc = crc32(data);
        let size = u32::try_from(data.len()).unwrap_or(u32::MAX);
        out.extend_from_slice(b"PK\x03\x04");
        out.extend_from_slice(&20u16.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // flags
        out.extend_from_slice(&0u16.to_le_bytes()); // stored
        out.extend_from_slice(&0u16.to_le_bytes()); // time
        out.extend_from_slice(&0u16.to_le_bytes()); // date
        out.extend_from_slice(&crc.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&size.to_le_bytes());
        out.extend_from_slice(&(name.len() as u16).to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // extra
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(data);

        central.extend_from_slice(b"PK\x01\x02");
        central.extend_from_slice(&20u16.to_le_bytes()); // version made by
        central.extend_from_slice(&20u16.to_le_bytes()); // version needed
        central.extend_from_slice(&0u16.to_le_bytes()); // flags
        central.extend_from_slice(&0u16.to_le_bytes()); // stored
        central.extend_from_slice(&0u16.to_le_bytes()); // time
        central.extend_from_slice(&0u16.to_le_bytes()); // date
        central.extend_from_slice(&crc.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&size.to_le_bytes());
        central.extend_from_slice(&(name.len() as u16).to_le_bytes());
        central.extend_from_slice(&0u16.to_le_bytes()); // extra
        central.extend_from_slice(&0u16.to_le_bytes()); // comment
        central.extend_from_slice(&0u16.to_le_bytes()); // disk
        central.extend_from_slice(&0u16.to_le_bytes()); // internal attrs
        central.extend_from_slice(&0u32.to_le_bytes()); // external attrs
        central.extend_from_slice(&offset.to_le_bytes());
        central.extend_from_slice(name.as_bytes());
    }
    let cd_offset = u32::try_from(out.len()).unwrap_or(u32::MAX);
    let cd_size = u32::try_from(central.len()).unwrap_or(u32::MAX);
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

/// Result of [`bench_cpu`] / [`bench_cpu_jit`].
#[derive(Debug, Clone)]
pub struct BenchReport {
    /// Engine measured: `"interpreter"` or `"jit"`.
    pub engine: &'static str,
    /// Guest instructions actually executed in the timed run.
    pub instructions: u64,
    pub elapsed: Duration,
    /// Million guest instructions per second on this host.
    pub mips: f64,
    /// Final accumulator value (equals the iteration count).
    pub result: u64,
}

impl BenchReport {
    #[must_use]
    pub fn render(&self) -> String {
        let note = if self.engine == "jit" {
            "This is the block JIT on a hot integer loop in flat RAM; \
             host-call synchronization and interpreter fallbacks in \
             real guest code are not included.\n"
        } else {
            "This is the tree-walking interpreter on this host; a JIT is \
             required before any frame-rate target is meaningful.\n"
        };
        format!(
            "{} benchmark: {} guest instructions in {:.3} s = {:.1} MIPS \
             (accumulator {})\n{note}",
            if self.engine == "jit" {
                "JIT"
            } else {
                "Interpreter"
            },
            self.instructions,
            self.elapsed.as_secs_f64(),
            self.mips,
            self.result
        )
    }
}

/// Synthetic counting-loop program shared by both benchmarks:
/// `x0 = 0; x1 = iterations; loop: x0 += 1; x1 -= 1; b.ne loop; ret`.
/// Returns the instruction words and the exact guest instruction
/// count of a full run.
fn bench_program(iterations: u64) -> (Vec<u32>, u64) {
    let mut code = vec![0xd280_0000u32]; // movz x0, #0
    for chunk in 0..4 {
        let imm = ((iterations >> (chunk * 16)) & 0xffff) as u32;
        if chunk == 0 {
            code.push(0xd280_0001 | (imm << 5)); // movz x1, #imm
        } else if imm != 0 {
            code.push(0xf280_0001 | ((chunk as u32) << 21) | (imm << 5)); // movk
        }
    }
    code.push(0x9100_0400); // loop: add x0, x0, #1
    code.push(0xf100_0421); // subs x1, x1, #1
    code.push(0x54ff_ffc1); // b.ne loop
    code.push(0xd65f_03c0); // ret
    let instructions = code.len() as u64 + iterations * 3 - 3;
    (code, instructions)
}

/// Benchmark the AArch64 interpreter with a synthetic counting loop
/// (`add`/`subs`/`b.ne`), targeting roughly `target_instructions`
/// guest instructions. Reports measured MIPS on this host so the JIT
/// work can be sized honestly.
#[must_use]
pub fn bench_cpu(target_instructions: u64) -> BenchReport {
    use ff_aarch64::{Cpu, Interpreter, Memory, Permissions, HALT_ADDRESS};

    let iterations = (target_instructions / 3).max(1);
    let build = |iterations: u64| {
        let (words, _) = bench_program(iterations);
        let mut code = Vec::with_capacity(words.len() * 4);
        for word in words {
            code.extend_from_slice(&word.to_le_bytes());
        }
        let mut memory = Memory::new();
        // A fresh Memory always accepts this single small mapping; if
        // it ever did not, the run below faults and reports 0 MIPS
        // rather than panicking.
        let _ = memory.map_bytes(0x1_0000, code, Permissions::RX);
        let mut cpu = Cpu::new(0x1_0000, 0x8_0000);
        cpu.x[30] = HALT_ADDRESS;
        Interpreter::new(cpu, memory)
    };

    // Warm up caches/branch predictors with a short run.
    let mut warm = build(iterations.min(100_000));
    let _ = warm.run(u64::MAX);

    let mut interpreter = build(iterations);
    let start = Instant::now();
    let outcome = interpreter.run(u64::MAX);
    let elapsed = start.elapsed();
    let instructions = outcome.instructions;
    let mips = if elapsed.as_secs_f64() > 0.0 {
        instructions as f64 / elapsed.as_secs_f64() / 1_000_000.0
    } else {
        0.0
    };
    BenchReport {
        engine: "interpreter",
        instructions,
        elapsed,
        mips,
        result: interpreter.cpu.x[0],
    }
}

/// Benchmark the block JIT with the same counting loop as
/// [`bench_cpu`], in flat RAM with a warm block cache (compilation is
/// excluded by a warm-up run). On platforms without a JIT this
/// reports 0 MIPS and a zero accumulator rather than pretending.
#[must_use]
pub fn bench_cpu_jit(target_instructions: u64) -> BenchReport {
    use ff_aarch64::{Cpu, HALT_ADDRESS};

    let iterations = (target_instructions / 3).max(1);
    let (words, instructions) = bench_program(iterations);
    let mut cpu = Cpu::new(0x1_0000, 0x8_0000);
    cpu.x[30] = HALT_ADDRESS;
    let mut jit = ff_jit::Jit::with_program(cpu, 0x1_0000, &words, 0x1_0000);
    // Warm up: compile the loop block with a short run first. The
    // program is position-dependent only through its iteration
    // count, so re-running the same RAM from the start is exact.
    let warm = jit.run(300_003);
    if warm.outcome == ff_jit::JitOutcome::UnsupportedPlatform {
        return BenchReport {
            engine: "jit",
            instructions: 0,
            elapsed: Duration::ZERO,
            mips: 0.0,
            result: 0,
        };
    }
    jit.cpu_mut().pc = 0x1_0000;
    jit.cpu_mut().x[30] = HALT_ADDRESS;
    jit.cpu_mut().halted = false;
    let start = Instant::now();
    let _run = jit.run(u64::MAX);
    let elapsed = start.elapsed();
    let mips = if elapsed.as_secs_f64() > 0.0 {
        instructions as f64 / elapsed.as_secs_f64() / 1_000_000.0
    } else {
        0.0
    };
    BenchReport {
        engine: "jit",
        instructions,
        elapsed,
        mips,
        result: jit.cpu().x[0],
    }
}

/// Fully synthetic split set used by the `run-apk-synthetic` CI
/// self-test: a hand-built binary manifest (base + arm64 split) and
/// a hand-built arm64 `libtest.so` whose `JNI_OnLoad` performs the
/// GetEnv/FindClass/RegisterNatives handshake against the bridges.
/// No real APK, library or asset is involved; this proves the
/// loader/bridge/JNI plumbing end to end and nothing about any
/// actual game.
#[must_use]
pub fn synthetic_split_set() -> Vec<Vec<u8>> {
    builder::split_set(false)
}

mod builder {
    use super::stored_zip;

    fn put_u16(buf: &mut [u8], at: usize, value: u16) {
        buf[at..at + 2].copy_from_slice(&value.to_le_bytes());
    }
    fn put_u32(buf: &mut [u8], at: usize, value: u32) {
        buf[at..at + 4].copy_from_slice(&value.to_le_bytes());
    }
    fn put_u64(buf: &mut [u8], at: usize, value: u64) {
        buf[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }
    fn put_i64(buf: &mut [u8], at: usize, value: i64) {
        buf[at..at + 8].copy_from_slice(&value.to_le_bytes());
    }

    /// Minimal binary AndroidManifest.xml (UTF-8 string pool, one
    /// `<manifest>` element with string attributes), same pattern as
    /// the apk-parser tests.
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
        let mut pool_data = Vec::new();
        let mut offsets = Vec::new();
        for string in &strings {
            offsets.push(pool_data.len() as u32);
            pool_data.push(string.len() as u8);
            pool_data.push(string.len() as u8);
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
        pool.extend_from_slice(&0u32.to_le_bytes());
        pool.extend_from_slice(&0x100u32.to_le_bytes());
        pool.extend_from_slice(&((pool_header + offsets.len() * 4) as u32).to_le_bytes());
        pool.extend_from_slice(&0u32.to_le_bytes());
        for offset in &offsets {
            pool.extend_from_slice(&offset.to_le_bytes());
        }
        pool.extend_from_slice(&pool_data);

        let element_size = 36 + attr_indices.len() * 20;
        let mut element = Vec::new();
        element.extend_from_slice(&0x0102u16.to_le_bytes());
        element.extend_from_slice(&16u16.to_le_bytes());
        element.extend_from_slice(&(element_size as u32).to_le_bytes());
        element.extend_from_slice(&1u32.to_le_bytes());
        element.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
        element.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
        element.extend_from_slice(&0u32.to_le_bytes());
        element.extend_from_slice(&20u16.to_le_bytes());
        element.extend_from_slice(&20u16.to_le_bytes());
        element.extend_from_slice(&(attr_indices.len() as u16).to_le_bytes());
        element.extend_from_slice(&0u16.to_le_bytes());
        element.extend_from_slice(&0u16.to_le_bytes());
        element.extend_from_slice(&0u16.to_le_bytes());
        for (name_idx, value_idx) in attr_indices {
            element.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
            element.extend_from_slice(&name_idx.to_le_bytes());
            element.extend_from_slice(&value_idx.to_le_bytes());
            element.extend_from_slice(&8u16.to_le_bytes());
            element.push(0);
            element.push(0x03);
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

    fn apk(entries: &[(&str, &[u8])]) -> Vec<u8> {
        stored_zip(
            &entries
                .iter()
                .map(|(name, data)| ((*name).to_owned(), *data))
                .collect::<Vec<_>>(),
        )
    }

    /// Synthetic AArch64 ET_DYN whose `JNI_OnLoad` does GetEnv,
    /// FindClass("com/example/Foo"), RegisterNatives(1 method) and
    /// returns GetVersion. Same encodings as the jni_bridge tests.
    /// With `unresolved`, it also imports a symbol nobody provides.
    fn build_test_elf(unresolved: bool) -> Vec<u8> {
        const JNI_ON_LOAD: u64 = 0x100;
        const NATIVE_LEN: u64 = 0x180;
        let mut buf = vec![0u8; 0x2000];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2;
        buf[5] = 1;
        buf[6] = 1;
        put_u16(&mut buf, 16, 3); // ET_DYN
        put_u16(&mut buf, 18, 183); // AArch64
        put_u32(&mut buf, 20, 1);
        put_u64(&mut buf, 24, JNI_ON_LOAD);
        put_u64(&mut buf, 32, 64);
        put_u16(&mut buf, 52, 64);
        put_u16(&mut buf, 54, 56);
        put_u16(&mut buf, 56, 3);
        let phdr = |buf: &mut [u8], index: usize, kind: u32, flags: u32, off: u64, size: u64| {
            let at = 64 + index * 56;
            put_u32(buf, at, kind);
            put_u32(buf, at + 4, flags);
            put_u64(buf, at + 8, off);
            put_u64(buf, at + 16, off);
            put_u64(buf, at + 24, off);
            put_u64(buf, at + 32, size);
            put_u64(buf, at + 40, size);
            put_u64(buf, at + 48, 0x1000);
        };
        phdr(&mut buf, 0, 1, 5, 0, 0x1000);
        phdr(&mut buf, 1, 1, 6, 0x1000, 0x1000);
        phdr(&mut buf, 2, 2, 6, 0x1c00, 12 * 16);

        let code = |buf: &mut [u8], at: u64, insns: &[u32]| {
            for (i, insn) in insns.iter().enumerate() {
                put_u32(buf, at as usize + i * 4, *insn);
            }
        };
        // JNI_OnLoad registering one native (count 1 in x3).
        code(
            &mut buf,
            JNI_ON_LOAD,
            &[
                0xa9bd7bf3, 0xa90157f4, 0xaa0003f3, 0xf9400010, 0xf9401a10, 0x910083e1, 0xd28000c2,
                0xf2a00022, 0xd63f0200, 0xf94013f4, 0xaa1403e0, 0xb0000001, 0x91040021, 0xf9400290,
                0xf9401a10, 0xd63f0200, 0xaa0003f5, 0xaa1403e0, 0xaa1503e1, 0xb0000002, 0xd2800023,
                0xf9400290, 0xf9435e10, 0xd63f0200, 0xaa1403e0, 0xf9400290, 0xf9401210, 0xd63f0200,
                0xa94157f4, 0xa8c37bf3, 0xd65f03c0,
            ],
        );
        // native_len: returns 9.
        code(&mut buf, NATIVE_LEN, &[0xd2800120, 0xd65f03c0]);

        buf[0x1100..0x1110].copy_from_slice(b"com/example/Foo\0");
        buf[0x1120..0x1124].copy_from_slice(b"len\0");
        buf[0x1130..0x1134].copy_from_slice(b"()I\0");

        // dynstr: defined symbols, optional undefined import, libc.so.
        let mut dynstr = vec![0u8];
        let name_offset = |dynstr: &mut Vec<u8>, name: &str| {
            let offset = dynstr.len() as u32;
            dynstr.extend_from_slice(name.as_bytes());
            dynstr.push(0);
            offset
        };
        let onload_off = name_offset(&mut dynstr, "JNI_OnLoad");
        let native_off = name_offset(&mut dynstr, "native_len");
        let missing_off = name_offset(&mut dynstr, "definitely_missing_symbol_xyz");
        let libc_off = name_offset(&mut dynstr, "libc.so");
        let strtab = 0x1400usize;
        buf[strtab..strtab + dynstr.len()].copy_from_slice(&dynstr);

        let symtab = 0x1500usize;
        let symbol_count = if unresolved { 4 } else { 3 };
        let defined = [(onload_off, JNI_ON_LOAD), (native_off, NATIVE_LEN)];
        for (i, (name_off, value)) in defined.iter().enumerate() {
            let at = symtab + (i + 1) * 24;
            put_u32(&mut buf, at, *name_off);
            buf[at + 4] = 0x12; // GLOBAL FUNC
            put_u16(&mut buf, at + 6, 1);
            put_u64(&mut buf, at + 8, *value);
        }
        if unresolved {
            let at = symtab + 3 * 24;
            put_u32(&mut buf, at, missing_off);
            buf[at + 4] = 0x12;
            // shndx 0 = undefined import.
        }
        let hash = 0x1700usize;
        put_u32(&mut buf, hash, 1);
        put_u32(&mut buf, hash + 4, symbol_count);

        // JNINativeMethod[1] at 0x1000 fixed by RELATIVE relocs; the
        // optional JUMP_SLOT for the missing import sits at 0x1030.
        let rela = 0x1800usize;
        let mut fixups: Vec<(u64, u64, i64)> = vec![
            (0x1000, 0x403, 0x1120),
            (0x1008, 0x403, 0x1130),
            (0x1010, 0x403, NATIVE_LEN as i64),
        ];
        if unresolved {
            // R_AARCH64_JUMP_SLOT (1026) against symbol index 3.
            fixups.push((0x1030, (3u64 << 32) | 0x402, 0));
        }
        for (i, (offset, info, addend)) in fixups.iter().enumerate() {
            let at = rela + i * 24;
            put_u64(&mut buf, at, *offset);
            put_u64(&mut buf, at + 8, *info);
            put_i64(&mut buf, at + 16, *addend);
        }
        let dynamic: [(i64, u64); 12] = [
            (1, u64::from(libc_off)), // DT_NEEDED libc.so
            (4, hash as u64),
            (5, strtab as u64),
            (6, symtab as u64),
            (10, dynstr.len() as u64),
            (11, 24),
            (7, rela as u64),
            (8, (fixups.len() * 24) as u64),
            (9, 24),
            (0, 0),
            (0, 0),
            (0, 0),
        ];
        for (i, (tag, value)) in dynamic.iter().enumerate() {
            put_i64(&mut buf, 0x1c00 + i * 16, *tag);
            put_u64(&mut buf, 0x1c00 + i * 16 + 8, *value);
        }
        buf
    }

    fn synthetic_split_set(unresolved: bool) -> Vec<Vec<u8>> {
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
        let elf = build_test_elf(unresolved);
        vec![
            apk(&[
                ("AndroidManifest.xml", &base_manifest),
                ("assets/data.txt", b"hello assets"),
            ]),
            apk(&[
                ("AndroidManifest.xml", &split_manifest),
                ("lib/arm64-v8a/libtest.so", &elf),
            ]),
        ]
    }

    #[test]
    fn pipeline_boots_synthetic_apk_to_jni_onload() {
        let report = run_apk(synthetic_split_set(false), &RunOptions::default());
        assert!(report.success, "report:\n{}", report.render());
        assert_eq!(report.exit_code(), 0);
        assert_eq!(report.package.as_deref(), Some("com.example.game"));
        assert_eq!(report.version_name.as_deref(), Some("1.2.3"));
        assert_eq!(report.main_library.as_deref(), Some("libtest.so"));
        assert_eq!(report.loaded_libraries.len(), 1);
        assert_eq!(report.system_libraries, vec!["libc.so".to_owned()]);
        assert_eq!(report.asset_count, 1);
        assert_eq!(report.jni_onload.len(), 1);
        assert_eq!(report.jni_onload[0].version, Some(0x0001_0006));
        assert_eq!(
            report.registered_natives,
            vec!["com/example/Foo.len()I".to_owned()]
        );
        assert!(report.render().contains("not running"));
    }

    #[test]
    fn pipeline_without_arm64_is_a_clear_error() {
        let manifest = binary_manifest(&[("package", "com.example.game")]);
        let apk = apk(&[
            ("AndroidManifest.xml", &manifest),
            ("lib/armeabi-v7a/libtest.so", b"\x7fELF-fake"),
        ]);
        let report = run_apk(vec![apk], &RunOptions::default());
        assert!(!report.success);
        assert_eq!(report.exit_code(), 1);
        let error = report.error.expect("error recorded");
        assert!(error.contains("no arm64-v8a"), "{error}");
        assert!(error.contains("armeabi-v7a"), "{error}");
    }

    #[test]
    fn pipeline_lists_unresolved_symbols() {
        let report = run_apk(synthetic_split_set(true), &RunOptions::default());
        assert!(!report.success);
        assert_eq!(report.exit_code(), 1);
        assert_eq!(
            report.unresolved_symbols,
            vec!["definitely_missing_symbol_xyz".to_owned()]
        );
        assert!(report.render().contains("definitely_missing_symbol_xyz"));
    }

    #[test]
    fn bench_cpu_counts_iterations() {
        let bench = bench_cpu(30_000);
        assert_eq!(bench.engine, "interpreter");
        assert_eq!(bench.result, 10_000);
        assert!(bench.instructions >= 30_000);
        assert!(bench.mips > 0.0);
    }

    #[test]
    fn bench_cpu_jit_counts_iterations() {
        let bench = bench_cpu_jit(30_000);
        assert_eq!(bench.engine, "jit");
        if cfg!(all(target_arch = "x86_64", target_os = "linux")) {
            assert_eq!(bench.result, 10_000);
            assert!(bench.instructions >= 30_000);
            assert!(bench.mips > 0.0);
        } else {
            assert_eq!(bench.mips, 0.0);
        }
    }

    #[test]
    fn pipeline_with_jit_reports_engine() {
        let options = RunOptions {
            use_jit: true,
            ..RunOptions::default()
        };
        let report = run_apk(synthetic_split_set(false), &options);
        // The synthetic JNI_OnLoad calls through the JNI table with
        // BLR; until the ff-jit BLR scratch bug is fixed this may
        // legitimately fail under the JIT. What must hold either way:
        // the engine is reported honestly and success is never faked.
        assert!(
            report.engine == "jit" || report.engine.starts_with("interpreter (JIT fallback:"),
            "engine: {}",
            report.engine
        );
        assert!(report.render().contains("Execution engine (JNI_OnLoad):"));
        if report.success {
            assert_eq!(report.jni_onload[0].version, Some(0x0001_0006));
        }
    }

    #[test]
    fn jni_version_validation() {
        assert!(is_valid_jni_version(0x0001_0006));
        assert!(is_valid_jni_version(0x0001_0008));
        assert!(is_valid_jni_version(0x0009_0000));
        assert!(!is_valid_jni_version(0));
        assert!(!is_valid_jni_version(-1));
        assert!(!is_valid_jni_version(0x0001_0009));
    }
}
/// Minimal binary AndroidManifest.xml (UTF-8 string pool, one
/// `<manifest>` element with string attributes), same pattern as
/// the apk-parser tests.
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
    let mut pool_data = Vec::new();
    let mut offsets = Vec::new();
    for string in &strings {
        offsets.push(pool_data.len() as u32);
        pool_data.push(string.len() as u8);
        pool_data.push(string.len() as u8);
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
    pool.extend_from_slice(&0u32.to_le_bytes());
    pool.extend_from_slice(&0x100u32.to_le_bytes());
    pool.extend_from_slice(&((pool_header + offsets.len() * 4) as u32).to_le_bytes());
    pool.extend_from_slice(&0u32.to_le_bytes());
    for offset in &offsets {
        pool.extend_from_slice(&offset.to_le_bytes());
    }
    pool.extend_from_slice(&pool_data);

    let element_size = 36 + attr_indices.len() * 20;
    let mut element = Vec::new();
    element.extend_from_slice(&0x0102u16.to_le_bytes());
    element.extend_from_slice(&16u16.to_le_bytes());
    element.extend_from_slice(&(element_size as u32).to_le_bytes());
    element.extend_from_slice(&1u32.to_le_bytes());
    element.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
    element.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
    element.extend_from_slice(&0u32.to_le_bytes());
    element.extend_from_slice(&20u16.to_le_bytes());
    element.extend_from_slice(&20u16.to_le_bytes());
    element.extend_from_slice(&(attr_indices.len() as u16).to_le_bytes());
    element.extend_from_slice(&0u16.to_le_bytes());
    element.extend_from_slice(&0u16.to_le_bytes());
    element.extend_from_slice(&0u16.to_le_bytes());
    for (name_idx, value_idx) in attr_indices {
        element.extend_from_slice(&0xffff_ffffu32.to_le_bytes());
        element.extend_from_slice(&name_idx.to_le_bytes());
        element.extend_from_slice(&value_idx.to_le_bytes());
        element.extend_from_slice(&8u16.to_le_bytes());
        element.push(0);
        element.push(0x03);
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

fn apk(entries: &[(&str, &[u8])]) -> Vec<u8> {
    stored_zip(
        &entries
            .iter()
            .map(|(name, data)| ((*name).to_owned(), *data))
            .collect::<Vec<_>>(),
    )
}

/// Synthetic AArch64 ET_DYN whose `JNI_OnLoad` does GetEnv,
/// FindClass("com/example/Foo"), RegisterNatives(1 method) and
/// returns GetVersion. Same encodings as the jni_bridge tests.
/// With `unresolved`, it also imports a symbol nobody provides.
fn build_test_elf(unresolved: bool) -> Vec<u8> {
    const JNI_ON_LOAD: u64 = 0x100;
    const NATIVE_LEN: u64 = 0x180;
    let mut buf = vec![0u8; 0x2000];
    buf[0..4].copy_from_slice(b"\x7fELF");
    buf[4] = 2;
    buf[5] = 1;
    buf[6] = 1;
    put_u16(&mut buf, 16, 3); // ET_DYN
    put_u16(&mut buf, 18, 183); // AArch64
    put_u32(&mut buf, 20, 1);
    put_u64(&mut buf, 24, JNI_ON_LOAD);
    put_u64(&mut buf, 32, 64);
    put_u16(&mut buf, 52, 64);
    put_u16(&mut buf, 54, 56);
    put_u16(&mut buf, 56, 3);
    let phdr = |buf: &mut [u8], index: usize, kind: u32, flags: u32, off: u64, size: u64| {
        let at = 64 + index * 56;
        put_u32(buf, at, kind);
        put_u32(buf, at + 4, flags);
        put_u64(buf, at + 8, off);
        put_u64(buf, at + 16, off);
        put_u64(buf, at + 24, off);
        put_u64(buf, at + 32, size);
        put_u64(buf, at + 40, size);
        put_u64(buf, at + 48, 0x1000);
    };
    phdr(&mut buf, 0, 1, 5, 0, 0x1000);
    phdr(&mut buf, 1, 1, 6, 0x1000, 0x1000);
    phdr(&mut buf, 2, 2, 6, 0x1c00, 12 * 16);

    let code = |buf: &mut [u8], at: u64, insns: &[u32]| {
        for (i, insn) in insns.iter().enumerate() {
            put_u32(buf, at as usize + i * 4, *insn);
        }
    };
    // JNI_OnLoad registering one native (count 1 in x3).
    code(
        &mut buf,
        JNI_ON_LOAD,
        &[
            0xa9bd7bf3, 0xa90157f4, 0xaa0003f3, 0xf9400010, 0xf9401a10, 0x910083e1, 0xd28000c2,
            0xf2a00022, 0xd63f0200, 0xf94013f4, 0xaa1403e0, 0xb0000001, 0x91040021, 0xf9400290,
            0xf9401a10, 0xd63f0200, 0xaa0003f5, 0xaa1403e0, 0xaa1503e1, 0xb0000002, 0xd2800023,
            0xf9400290, 0xf9435e10, 0xd63f0200, 0xaa1403e0, 0xf9400290, 0xf9401210, 0xd63f0200,
            0xa94157f4, 0xa8c37bf3, 0xd65f03c0,
        ],
    );
    // native_len: returns 9.
    code(&mut buf, NATIVE_LEN, &[0xd2800120, 0xd65f03c0]);

    buf[0x1100..0x1110].copy_from_slice(b"com/example/Foo\0");
    buf[0x1120..0x1124].copy_from_slice(b"len\0");
    buf[0x1130..0x1134].copy_from_slice(b"()I\0");

    // dynstr: defined symbols, optional undefined import, libc.so.
    let mut dynstr = vec![0u8];
    let name_offset = |dynstr: &mut Vec<u8>, name: &str| {
        let offset = dynstr.len() as u32;
        dynstr.extend_from_slice(name.as_bytes());
        dynstr.push(0);
        offset
    };
    let onload_off = name_offset(&mut dynstr, "JNI_OnLoad");
    let native_off = name_offset(&mut dynstr, "native_len");
    let missing_off = name_offset(&mut dynstr, "definitely_missing_symbol_xyz");
    let libc_off = name_offset(&mut dynstr, "libc.so");
    let strtab = 0x1400usize;
    buf[strtab..strtab + dynstr.len()].copy_from_slice(&dynstr);

    let symtab = 0x1500usize;
    let symbol_count = if unresolved { 4 } else { 3 };
    let defined = [(onload_off, JNI_ON_LOAD), (native_off, NATIVE_LEN)];
    for (i, (name_off, value)) in defined.iter().enumerate() {
        let at = symtab + (i + 1) * 24;
        put_u32(&mut buf, at, *name_off);
        buf[at + 4] = 0x12; // GLOBAL FUNC
        put_u16(&mut buf, at + 6, 1);
        put_u64(&mut buf, at + 8, *value);
    }
    if unresolved {
        let at = symtab + 3 * 24;
        put_u32(&mut buf, at, missing_off);
        buf[at + 4] = 0x12;
        // shndx 0 = undefined import.
    }
    let hash = 0x1700usize;
    put_u32(&mut buf, hash, 1);
    put_u32(&mut buf, hash + 4, symbol_count);

    // JNINativeMethod[1] at 0x1000 fixed by RELATIVE relocs; the
    // optional JUMP_SLOT for the missing import sits at 0x1030.
    let rela = 0x1800usize;
    let mut fixups: Vec<(u64, u64, i64)> = vec![
        (0x1000, 0x403, 0x1120),
        (0x1008, 0x403, 0x1130),
        (0x1010, 0x403, NATIVE_LEN as i64),
    ];
    if unresolved {
        // R_AARCH64_JUMP_SLOT (1026) against symbol index 3.
        fixups.push((0x1030, (3u64 << 32) | 0x402, 0));
    }
    for (i, (offset, info, addend)) in fixups.iter().enumerate() {
        let at = rela + i * 24;
        put_u64(&mut buf, at, *offset);
        put_u64(&mut buf, at + 8, *info);
        put_i64(&mut buf, at + 16, *addend);
    }
    let dynamic: [(i64, u64); 12] = [
        (1, u64::from(libc_off)), // DT_NEEDED libc.so
        (4, hash as u64),
        (5, strtab as u64),
        (6, symtab as u64),
        (10, dynstr.len() as u64),
        (11, 24),
        (7, rela as u64),
        (8, (fixups.len() * 24) as u64),
        (9, 24),
        (0, 0),
        (0, 0),
        (0, 0),
    ];
    for (i, (tag, value)) in dynamic.iter().enumerate() {
        put_i64(&mut buf, 0x1c00 + i * 16, *tag);
        put_u64(&mut buf, 0x1c00 + i * 16 + 8, *value);
    }
    buf
}

fn split_set(unresolved: bool) -> Vec<Vec<u8>> {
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
    let elf = build_test_elf(unresolved);
    vec![
        apk(&[
            ("AndroidManifest.xml", &base_manifest),
            ("assets/data.txt", b"hello assets"),
        ]),
        apk(&[
            ("AndroidManifest.xml", &split_manifest),
            ("lib/arm64-v8a/libtest.so", &elf),
        ]),
    ]
}


}


