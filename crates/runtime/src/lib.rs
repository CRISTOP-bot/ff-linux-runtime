//! Compatibility assessment core plus the AArch64 guest loader.
//!
//! Given an inspected APK and a host architecture, [`assess`] states what
//! would be required to run it and what currently blocks execution; it
//! never reports a capability that does not exist. The [`guest`] module
//! is the execution side: it maps an AArch64 `ET_DYN` ELF into the
//! interpreter, applies relocations and runs guest code.

use std::collections::BTreeSet;

pub mod graphics;
pub mod guest;
pub mod host;
pub mod jni_bridge;
pub mod pipeline;

pub use graphics::{
    AttribState, BufferInfo, DrawCall, FramebufferInfo, GraphicsBridge, GraphicsError,
    GraphicsResult, NativeWindow, ProgramInfo, ShaderInfo, TextureInfo, UniformUpload,
    UniformValue, GRAPHICS_BASE, GRAPHICS_FUNCTIONS, MODEL_MAX_TEXTURE_SIZE,
    WINDOW_FORMAT_RGBA_8888, WINDOW_FORMAT_RGBX_8888, WINDOW_FORMAT_RGB_565,
};
pub use guest::{
    CallOutcome, GuestConfig, GuestError, GuestProcess, GuestResult, LoadedLibrary, SvcDecision,
    SymbolResolver, DEFAULT_LOAD_BASE, DEFAULT_STACK_SIZE, DEFAULT_STACK_TOP, MAX_JIT_RAM_BYTES,
    TLSDESC_BASE, TLS_BASE,
};
pub use host::{
    GuestFiles, GuestHeap, HostBridge, HostContext, HostError, HostFn, HostResolver, HostResult,
    HostReturn, ERRNO_ADDRESS,
};
pub use jni_bridge::{
    JniBridge, JniError, JniResult, RegisteredNative, JNI_ENV_ADDRESS, JNI_INVOKE_TABLE_SLOTS,
    JNI_TABLE_SLOTS, JNI_VM_ADDRESS,
};
pub use pipeline::{
    bench_cpu, bench_cpu_jit, is_valid_jni_version, run_apk, synthetic_split_set, BenchReport,
    JniOnLoadResult, PipelineReport, RunOptions, DEFAULT_MAX_INSTRUCTIONS,
};

use ff_apk_parser::{Abi, ApkArchive, ApkReport};
use ff_elf_loader::{parse_elf, ElfInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FeatureStatus {
    Implemented,
    Partial,
    Experimental,
    Blocked,
    Pending,
}

impl FeatureStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Implemented => "implemented",
            Self::Partial => "partial",
            Self::Experimental => "experimental",
            Self::Blocked => "blocked",
            Self::Pending => "pending",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Requirement {
    pub component: &'static str,
    pub status: FeatureStatus,
    pub detail: String,
}

#[derive(Debug, Clone, Default)]
pub struct LibraryInspection {
    pub entry: String,
    pub abi: Abi,
    pub elf: Option<ElfInfo>,
    pub error: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CompatibilityAssessment {
    pub host_arch: String,
    pub report: ApkReport,
    pub libraries: Vec<LibraryInspection>,
    pub requirements: Vec<Requirement>,
    pub blockers: Vec<String>,
    /// True only when every known requirement is implemented. Currently
    /// always false for a real game APK; that is the honest state.
    pub can_execute: bool,
}

/// Inspect every native library in the archive and assess compatibility.
#[must_use]
pub fn assess(apk: &ApkArchive, host_arch: &str) -> CompatibilityAssessment {
    let report = apk.report();
    let mut libraries = Vec::new();
    for entry in apk.entries() {
        if let Some((abi, _file)) = entry.native_library() {
            let inspection = match apk.extract_entry(entry) {
                Ok(bytes) => match parse_elf(&bytes) {
                    Ok(elf) => LibraryInspection {
                        entry: entry.name.clone(),
                        abi,
                        elf: Some(elf),
                        error: None,
                    },
                    Err(e) => LibraryInspection {
                        entry: entry.name.clone(),
                        abi,
                        elf: None,
                        error: Some(e.to_string()),
                    },
                },
                Err(e) => LibraryInspection {
                    entry: entry.name.clone(),
                    abi,
                    elf: None,
                    error: Some(e.to_string()),
                },
            };
            libraries.push(inspection);
        }
    }

    let mut requirements = Vec::new();
    let mut blockers = Vec::new();

    requirements.push(Requirement {
        component: "APK parser",
        status: FeatureStatus::Implemented,
        detail: format!("{} entries inspected", report.entry_count),
    });

    let abis = report.abis();
    let native_abi = abis.iter().any(|abi| abi.runs_natively_on(host_arch));
    if abis.is_empty() {
        requirements.push(Requirement {
            component: "Native libraries",
            status: FeatureStatus::Blocked,
            detail: "no lib/<abi>/*.so entries found; this may be a split APK \
                     without its native-code split"
                .into(),
        });
        blockers.push("native library split missing or not provided".into());
    } else if native_abi {
        requirements.push(Requirement {
            component: "CPU instruction set",
            status: FeatureStatus::Partial,
            detail: format!(
                "a native ABI for {host_arch} is present ({})",
                abis.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        });
    } else {
        requirements.push(Requirement {
            component: "CPU instruction set",
            status: FeatureStatus::Blocked,
            detail: format!(
                "APK ships {} but host is {host_arch}; AArch64/ARM code cannot \
                 execute directly on x86_64",
                abis.iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
        });
        requirements.push(Requirement {
            component: "AArch64 translation/execution",
            status: FeatureStatus::Experimental,
            detail: "AArch64 interpreter is implemented and the experimental \
                     AArch64->x86_64 block JIT is integrated (`run-apk --jit`, \
                     `bench-cpu --jit`); neither is the validated default for \
                     a full game boot (initializers still run in the interpreter)"
                .into(),
        });
        blockers.push(
            "full game execution still requires the Bionic/JNI/graphics bridges \
             below plus real rendering, audio and a Java/Activity layer; \
             instruction translation exists but is not a finished boot path"
                .into(),
        );
    }

    // Android system libraries the compatibility layer must provide.
    let mut system_libs = BTreeSet::new();
    let mut bundled_libs = BTreeSet::new();
    for library in &libraries {
        if let Some(elf) = &library.elf {
            for name in elf.android_system_dependencies() {
                system_libs.insert(name.to_owned());
            }
            for name in elf.bundled_dependencies() {
                bundled_libs.insert(name.to_owned());
            }
        }
    }
    if !system_libs.is_empty() {
        requirements.push(Requirement {
            component: "Bionic / Android system libraries",
            status: FeatureStatus::Partial,
            detail: format!(
                "host bridge implements a subset of these system libraries \
                 (heap, files with sandbox, log, time, sockets, errno, stdio, \
                 libm/libz subset, properties); still missing for a full boot: \
                 must provide: {}",
                system_libs.iter().cloned().collect::<Vec<_>>().join(", ")
            ),
        });
        blockers.push(
            "Bionic/Android compatibility is partial: the exact surface the \
             real APK needs at boot has not been validated end-to-end"
                .into(),
        );
    }
    if system_libs.contains("libEGL.so")
        || system_libs.contains("libGLESv2.so")
        || system_libs.contains("libGLESv3.so")
        || system_libs.contains("libvulkan.so")
    {
        requirements.push(Requirement {
            component: "Graphics (EGL/GLES/Vulkan -> Mesa)",
            status: FeatureStatus::Partial,
            detail: "recording graphics surface records buffers, shaders, \
                     textures, uniforms and draw calls; no real Wayland/X11 \
                     window or Mesa rendering exists yet"
                .into(),
        });
    }
    if system_libs.contains("libOpenSLES.so") || system_libs.contains("libaaudio.so") {
        requirements.push(Requirement {
            component: "Audio (OpenSL ES / AAudio -> PipeWire)",
            status: FeatureStatus::Pending,
            detail: "Android audio APIs must be bridged to PipeWire/ALSA; \
                     no audio output exists yet"
                .into(),
        });
    }

    if !report.dex_entries.is_empty() {
        let classes: u32 = report.dex.iter().map(|d| d.class_defs).sum();
        requirements.push(Requirement {
            component: "DEX / ART / JNI",
            status: FeatureStatus::Blocked,
            detail: format!(
                "{} DEX file(s), {classes} class definitions; the JNI bridge \
                 supports JNI_OnLoad/RegisterNatives for native libraries, but \
                 the Java/Kotlin layer (Activity lifecycle, Android framework \
                 calls) has no implementation yet",
                report.dex_entries.len()
            ),
        });
        blockers.push(
            "ART/Java-layer compatibility is required and not implemented \
             (JNI_OnLoad via the bridge does not replace it)"
                .into(),
        );
    }

    if let Some(manifest) = &report.manifest {
        if !manifest.uses_libraries.is_empty() {
            requirements.push(Requirement {
                component: "Android shared libraries (uses-library)",
                status: FeatureStatus::Pending,
                detail: manifest.uses_libraries.join(", "),
            });
        }
        let google_services = manifest
            .meta_data_names
            .iter()
            .any(|n| n.contains("google") || n.contains("firebase"));
        if google_services {
            requirements.push(Requirement {
                component: "Google Play services / Firebase metadata",
                status: FeatureStatus::Blocked,
                detail: "manifest declares Google/Firebase components; these \
                         services cannot be reproduced locally and must not be \
                         faked for integrity or account purposes"
                    .into(),
            });
            blockers.push(
                "Google Play services / Firebase dependency cannot be satisfied \
                 by a local compatibility layer"
                    .into(),
            );
        }
    }

    requirements.push(Requirement {
        component: "Anti-cheat / integrity",
        status: FeatureStatus::Blocked,
        detail: "the runtime must not evade, spoof or bypass integrity checks; \
                 if the client refuses an unsupported environment, that refusal \
                 is final"
            .into(),
    });

    let can_execute = blockers.is_empty()
        && requirements
            .iter()
            .all(|r| r.status == FeatureStatus::Implemented);

    CompatibilityAssessment {
        host_arch: host_arch.to_owned(),
        report,
        libraries,
        requirements,
        blockers,
        can_execute,
    }
}

impl CompatibilityAssessment {
    #[must_use]
    pub fn render(&self) -> String {
        let mut out = String::new();
        let report = &self.report;
        out.push_str(&format!("Host architecture: {}\n", self.host_arch));
        out.push_str(&format!(
            "Entries: {} ({} MiB uncompressed)\n",
            report.entry_count,
            report.uncompressed_bytes / (1024 * 1024)
        ));
        out.push_str(&format!(
            "APK signing block: {}\n",
            if report.has_apk_signing_block {
                "present"
            } else {
                "not detected"
            }
        ));
        if let Some(manifest) = &report.manifest {
            out.push_str(&format!(
                "Package: {}\n",
                manifest.package.as_deref().unwrap_or("unknown")
            ));
            out.push_str(&format!(
                "Version: {} ({})\n",
                manifest.version_name.as_deref().unwrap_or("unknown"),
                manifest.version_code.as_deref().unwrap_or("unknown")
            ));
            out.push_str(&format!(
                "SDK: min={} target={}\n",
                manifest.min_sdk.as_deref().unwrap_or("unknown"),
                manifest.target_sdk.as_deref().unwrap_or("unknown")
            ));
            if let Some(split) = &manifest.split {
                out.push_str(&format!("Split: {split}\n"));
            }
            out.push_str(&format!(
                "Activities: {}, services: {}, receivers: {}, providers: {}\n",
                manifest.activities.len(),
                manifest.services.len(),
                manifest.receivers.len(),
                manifest.providers.len()
            ));
            out.push_str(&format!(
                "Permissions: {}\n",
                if manifest.permissions.is_empty() {
                    "none declared".to_owned()
                } else {
                    manifest.permissions.join(", ")
                }
            ));
        } else {
            out.push_str("Package: manifest not parsed (see warnings)\n");
        }
        for (abi, libs) in &report.native_libraries {
            out.push_str(&format!("Native libraries [{abi}]: {}\n", libs.join(", ")));
        }
        for library in &self.libraries {
            match (&library.elf, &library.error) {
                (Some(elf), _) => {
                    out.push_str(&format!(
                        "  {}: {} {}, needs [{}]\n",
                        library.entry,
                        elf.machine,
                        match elf.class {
                            ff_elf_loader::ElfClass::Elf32 => "ELF32",
                            ff_elf_loader::ElfClass::Elf64 => "ELF64",
                        },
                        elf.dynamic.needed.join(", ")
                    ));
                }
                (None, Some(error)) => {
                    out.push_str(&format!("  {}: ERROR {error}\n", library.entry));
                }
                (None, None) => {}
            }
        }
        for warning in &report.warnings {
            out.push_str(&format!("Warning: {warning}\n"));
        }
        out.push_str("\nRequirements:\n");
        for requirement in &self.requirements {
            out.push_str(&format!(
                "  [{}] {}: {}\n",
                requirement.status.as_str(),
                requirement.component,
                requirement.detail
            ));
        }
        out.push_str("\nBlockers:\n");
        if self.blockers.is_empty() {
            out.push_str("  none known\n");
        } else {
            for blocker in &self.blockers {
                out.push_str(&format!("  - {blocker}\n"));
            }
        }
        out.push_str(&format!(
            "\nCan execute today: {}\n",
            if self.can_execute { "yes" } else { "no" }
        ));
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn assessment_no_longer_claims_translation_unimplemented() {
        // Regression guard: the interpreter/JIT exist (run-apk/bench-cpu),
        // so assess() must not report them as "not implemented". It must
        // still refuse to claim a real game APK can execute today.
        let mut zip = Vec::new();
        zip.extend_from_slice(b"PK\x05\x06");
        zip.extend_from_slice(&[0u8; 18]);
        let apk = ApkArchive::from_bytes(zip).expect("empty zip parses");
        let rendered = assess(&apk, "x86_64").render();
        assert!(
            !rendered.contains("translation (ARM -> host) is required")
                && !rendered.contains("Bionic compatibility layer is not implemented yet"),
            "assess() still uses stale CPU/Bionic wording:\n{rendered}"
        );
        // The Java/ART layer really is absent (when DEX entries exist,
        // that blocker keeps saying so); an empty archive has no DEX, so
        // only the honest refusal to execute is asserted here.
        assert!(!assess(&apk, "x86_64").can_execute);
        assert!(rendered.contains("Can execute today: no"), "{rendered}");
    }

    #[test]
    fn empty_archive_cannot_execute() {
        // Minimal ZIP with zero entries.
        let mut zip = Vec::new();
        zip.extend_from_slice(b"PK\x05\x06");
        zip.extend_from_slice(&[0u8; 18]);
        let apk = ApkArchive::from_bytes(zip).expect("empty zip parses");
        let assessment = assess(&apk, "x86_64");
        assert!(!assessment.can_execute);
        assert_ne!(assessment.blockers, [] as [std::string::String; 0]);
    }
}
