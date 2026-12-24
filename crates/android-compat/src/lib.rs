//! Android/Bionic/JNI compatibility surface for the Free Fire Linux
//! runtime.
//!
//! What is real here:
//! - a registry of Android system libraries and symbols with honest
//!   per-symbol status (`Implemented` only where code exists in this crate);
//! - a pure in-memory Bionic subset: log buffer formatting, configurable
//!   device API level, system properties, `strerror` subset, clock-id
//!   mapping, `strlcpy`/`strlcat`, stored abort message;
//! - `arc4random` that refuses to fake randomness without an entropy source;
//! - a JNI function-table model with canonical indices and a
//!   `RegisterNatives` registry with duplicate detection;
//! - AArch64 syscall classification (forward / emulate / blocked).
//!
//! What is not here: ART, the Android framework, a guest-callable `JNIEnv`,
//! Binder, the ELF loader, or CPU translation. Those remain blocked
//! milestones and are labelled as such throughout.

pub mod bionic;
pub mod jni;
pub mod registry;
pub mod status;
pub mod syscalls;

pub use status::{Category, ImplStatus, LibraryInfo, SymbolInfo};
