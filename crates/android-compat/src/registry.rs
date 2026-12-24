//! Registry of Android system libraries and the symbols a game client is
//! expected to import. This is a map of the surface, not an implementation:
//! statuses say exactly what exists today.

use crate::status::{Category, ImplStatus, LibraryInfo, SymbolInfo};

const fn sym(name: &'static str, status: ImplStatus, note: &'static str) -> SymbolInfo {
    SymbolInfo { name, status, note }
}

use ImplStatus::{Blocked, Implemented, Planned};

static LIBC_SYMBOLS: &[SymbolInfo] = &[
    sym(
        "__system_property_get",
        Implemented,
        "in-memory property map in this crate; not the shared Android property area",
    ),
    sym(
        "__system_property_set",
        Implemented,
        "in-memory property map in this crate; not visible to other processes",
    ),
    sym(
        "android_get_device_api_level",
        Implemented,
        "configurable value in this crate",
    ),
    sym("strerror", Implemented, "common-errno subset in this crate"),
    sym("strlcpy", Implemented, "pure implementation in this crate"),
    sym("strlcat", Implemented, "pure implementation in this crate"),
    sym(
        "arc4random",
        Blocked,
        "no entropy source wired; API returns an error instead of faking randomness",
    ),
    sym(
        "arc4random_buf",
        Blocked,
        "no entropy source wired; API returns an error instead of faking randomness",
    ),
    sym(
        "malloc",
        Planned,
        "needs guest allocator over translated memory",
    ),
    sym(
        "free",
        Planned,
        "needs guest allocator over translated memory",
    ),
    sym(
        "calloc",
        Planned,
        "needs guest allocator over translated memory",
    ),
    sym(
        "realloc",
        Planned,
        "needs guest allocator over translated memory",
    ),
    sym(
        "memcpy",
        Planned,
        "provided by translated guest code or runtime intrinsics",
    ),
    sym(
        "memset",
        Planned,
        "provided by translated guest code or runtime intrinsics",
    ),
    sym(
        "pthread_create",
        Blocked,
        "needs guest thread model over host threads plus TLS",
    ),
    sym(
        "pthread_mutex_lock",
        Planned,
        "needs guest synchronisation primitives",
    ),
    sym(
        "pthread_cond_wait",
        Planned,
        "needs guest synchronisation primitives",
    ),
    sym(
        "open",
        Planned,
        "needs fd table and virtual /system + app data paths",
    ),
    sym("read", Planned, "needs fd translation to host"),
    sym("write", Planned, "needs fd translation to host"),
    sym("close", Planned, "needs fd translation to host"),
    sym(
        "mmap",
        Blocked,
        "guest address-space management is part of the translator milestone",
    ),
    sym(
        "munmap",
        Blocked,
        "guest address-space management is part of the translator milestone",
    ),
    sym(
        "clock_gettime",
        Planned,
        "clock ids are mapped in this crate; reading host clocks is not wired",
    ),
    sym("gettimeofday", Planned, "host clock bridge not wired"),
    sym("socket", Planned, "needs fd translation and network policy"),
    sym(
        "connect",
        Planned,
        "needs fd translation and network policy",
    ),
    sym(
        "getaddrinfo",
        Planned,
        "DNS behaviour differs between Bionic and glibc; needs design",
    ),
    sym("__errno", Planned, "per-guest-thread errno storage"),
    sym("abort", Planned, "guest abort handling and crash reporting"),
    sym("exit", Planned, "guest process teardown semantics"),
    sym(
        "dlopen",
        Blocked,
        "belongs to libdl; needs ELF loader plus translator",
    ),
];

static LIBM_SYMBOLS: &[SymbolInfo] = &[
    sym(
        "sin",
        Planned,
        "guest libm or host bridge with matching precision",
    ),
    sym(
        "cos",
        Planned,
        "guest libm or host bridge with matching precision",
    ),
    sym("sqrt", Planned, "guest libm or host bridge"),
    sym(
        "pow",
        Planned,
        "guest libm or host bridge with matching precision",
    ),
    sym(
        "atan2",
        Planned,
        "guest libm or host bridge with matching precision",
    ),
    sym("fmod", Planned, "guest libm or host bridge"),
];

static LIBDL_SYMBOLS: &[SymbolInfo] = &[
    sym(
        "dlopen",
        Blocked,
        "needs ELF loader, linker namespaces and CPU translation",
    ),
    sym(
        "dlsym",
        Blocked,
        "needs loaded guest objects to resolve against",
    ),
    sym("dlclose", Blocked, "needs ELF loader reference counting"),
    sym(
        "dlerror",
        Planned,
        "error string storage once dlopen exists",
    ),
    sym("android_dlopen_ext", Blocked, "needs linker namespaces"),
];

static LIBLOG_SYMBOLS: &[SymbolInfo] = &[
    sym(
        "__android_log_print",
        Implemented,
        "formats into an in-memory log buffer in this crate",
    ),
    sym(
        "__android_log_write",
        Implemented,
        "formats into an in-memory log buffer in this crate",
    ),
    sym(
        "__android_log_vprint",
        Planned,
        "varargs bridge from guest code not built",
    ),
    sym(
        "android_set_abort_message",
        Implemented,
        "stored in memory in this crate",
    ),
];

static LIBANDROID_SYMBOLS: &[SymbolInfo] = &[
    sym(
        "ANativeWindow_acquire",
        Planned,
        "needs Wayland/X11 surface bridge",
    ),
    sym(
        "ANativeWindow_release",
        Planned,
        "needs Wayland/X11 surface bridge",
    ),
    sym("ANativeWindow_getWidth", Planned, "needs window state"),
    sym("ANativeWindow_getHeight", Planned, "needs window state"),
    sym(
        "AAssetManager_open",
        Planned,
        "needs APK asset access through the parser",
    ),
    sym(
        "AAsset_read",
        Planned,
        "needs APK asset access through the parser",
    ),
    sym(
        "ALooper_pollOnce",
        Planned,
        "needs guest event loop integration",
    ),
    sym(
        "AInputQueue_getEvent",
        Planned,
        "needs input event delivery from the host",
    ),
    sym(
        "AConfiguration_new",
        Planned,
        "device configuration surface; values must not spoof a real device",
    ),
    sym(
        "ASensorManager_getInstance",
        Planned,
        "sensors are absent on desktop; must report absence honestly",
    ),
];

static EGL_SYMBOLS: &[SymbolInfo] = &[
    sym("eglGetDisplay", Planned, "EGL over Mesa/Wayland or X11"),
    sym("eglInitialize", Planned, "EGL over Mesa"),
    sym(
        "eglCreateContext",
        Planned,
        "GLES context creation over Mesa",
    ),
    sym(
        "eglCreateWindowSurface",
        Planned,
        "needs ANativeWindow bridge",
    ),
    sym(
        "eglMakeCurrent",
        Planned,
        "thread-current context over Mesa",
    ),
    sym("eglSwapBuffers", Planned, "presentation and frame pacing"),
    sym("eglGetProcAddress", Planned, "extension lookup over Mesa"),
];

static GLES_SYMBOLS: &[SymbolInfo] = &[
    sym(
        "glClear",
        Planned,
        "forwarded to Mesa GLES once a context exists",
    ),
    sym(
        "glDrawElements",
        Planned,
        "forwarded to Mesa GLES once a context exists",
    ),
    sym(
        "glTexImage2D",
        Planned,
        "forwarded to Mesa GLES once a context exists",
    ),
    sym(
        "glCompileShader",
        Planned,
        "shader translation/cache policy on Radeon R5",
    ),
    sym(
        "glGetString",
        Planned,
        "must report the real Mesa renderer, not a phone GPU",
    ),
];

static OPENSLES_SYMBOLS: &[SymbolInfo] = &[
    sym("slCreateEngine", Planned, "OpenSL ES over PipeWire"),
    sym("SL_IID_PLAY", Planned, "interface id constant surface"),
    sym(
        "SL_IID_BUFFERQUEUE",
        Planned,
        "buffer queue playback over PipeWire",
    ),
];

static AAUDIO_SYMBOLS: &[SymbolInfo] = &[
    sym(
        "AAudio_createStreamBuilder",
        Planned,
        "AAudio over PipeWire",
    ),
    sym("AAudioStream_requestStart", Planned, "AAudio over PipeWire"),
    sym("AAudioStream_write", Planned, "AAudio over PipeWire"),
];

static LIBZ_SYMBOLS: &[SymbolInfo] = &[
    sym(
        "compress",
        Planned,
        "zlib-compatible implementation or host bridge",
    ),
    sym(
        "uncompress",
        Planned,
        "zlib-compatible implementation or host bridge",
    ),
    sym("inflate", Planned, "streaming inflate surface"),
    sym("deflate", Planned, "streaming deflate surface"),
    sym(
        "crc32",
        Planned,
        "the APK parser has its own CRC; guest libz surface is separate",
    ),
];

static LIBSTDCPP_SYMBOLS: &[SymbolInfo] = &[
    sym(
        "__cxa_atexit",
        Planned,
        "guest static destructor registration",
    ),
    sym(
        "__cxa_finalize",
        Planned,
        "guest static destructor execution",
    ),
    sym("__cxa_pure_virtual", Planned, "abort path"),
    sym(
        "__cxa_throw",
        Blocked,
        "C++ exception unwinding across translated code",
    ),
    sym(
        "__cxa_begin_catch",
        Blocked,
        "C++ exception unwinding across translated code",
    ),
    sym("_Znwm", Planned, "operator new over guest allocator"),
    sym("_ZdlPv", Planned, "operator delete over guest allocator"),
];

static JNI_SYMBOLS: &[SymbolInfo] = &[
    sym(
        "JNI_CreateJavaVM",
        Blocked,
        "ART is not integrated; no Java layer exists",
    ),
    sym(
        "JNI_GetCreatedJavaVMs",
        Blocked,
        "ART is not integrated; no Java layer exists",
    ),
    sym(
        "JNI_OnLoad",
        Blocked,
        "guest entry point; callable only once translator and JNI env exist",
    ),
];

static LIBRARIES: &[LibraryInfo] = &[
    LibraryInfo {
        name: "libc.so",
        category: Category::BionicLibc,
        status: Planned,
        symbols: LIBC_SYMBOLS,
    },
    LibraryInfo {
        name: "libm.so",
        category: Category::Libm,
        status: Planned,
        symbols: LIBM_SYMBOLS,
    },
    LibraryInfo {
        name: "libdl.so",
        category: Category::Libdl,
        status: Blocked,
        symbols: LIBDL_SYMBOLS,
    },
    LibraryInfo {
        name: "liblog.so",
        category: Category::Liblog,
        status: Planned,
        symbols: LIBLOG_SYMBOLS,
    },
    LibraryInfo {
        name: "libandroid.so",
        category: Category::Libandroid,
        status: Planned,
        symbols: LIBANDROID_SYMBOLS,
    },
    LibraryInfo {
        name: "libEGL.so",
        category: Category::Graphics,
        status: Planned,
        symbols: EGL_SYMBOLS,
    },
    LibraryInfo {
        name: "libGLESv2.so",
        category: Category::Graphics,
        status: Planned,
        symbols: GLES_SYMBOLS,
    },
    LibraryInfo {
        name: "libOpenSLES.so",
        category: Category::Audio,
        status: Planned,
        symbols: OPENSLES_SYMBOLS,
    },
    LibraryInfo {
        name: "libaaudio.so",
        category: Category::Audio,
        status: Planned,
        symbols: AAUDIO_SYMBOLS,
    },
    LibraryInfo {
        name: "libz.so",
        category: Category::Libz,
        status: Planned,
        symbols: LIBZ_SYMBOLS,
    },
    LibraryInfo {
        name: "libstdc++.so",
        category: Category::Libstdcpp,
        status: Planned,
        symbols: LIBSTDCPP_SYMBOLS,
    },
    LibraryInfo {
        name: "libjnigraphics.so",
        category: Category::Jni,
        status: Blocked,
        symbols: JNI_SYMBOLS,
    },
];

#[must_use]
pub fn libraries() -> &'static [LibraryInfo] {
    LIBRARIES
}

#[must_use]
pub fn find_library(name: &str) -> Option<&'static LibraryInfo> {
    LIBRARIES.iter().find(|lib| lib.name == name)
}

#[must_use]
pub fn find_symbol(library: &str, symbol: &str) -> Option<&'static SymbolInfo> {
    find_library(library)?
        .symbols
        .iter()
        .find(|sym| sym.name == symbol)
}

/// Every symbol this crate claims to implement. Kept small on purpose.
#[must_use]
pub fn implemented_symbols() -> Vec<(&'static str, &'static SymbolInfo)> {
    LIBRARIES
        .iter()
        .flat_map(|lib| {
            lib.symbols
                .iter()
                .filter(|sym| sym.status == ImplStatus::Implemented)
                .map(move |sym| (lib.name, sym))
        })
        .collect()
}

#[must_use]
pub fn count_by_status(status: ImplStatus) -> usize {
    LIBRARIES
        .iter()
        .flat_map(|lib| lib.symbols.iter())
        .filter(|sym| sym.status == status)
        .count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_covers_required_libraries() {
        for name in [
            "libc.so",
            "libm.so",
            "libdl.so",
            "liblog.so",
            "libandroid.so",
            "libEGL.so",
            "libGLESv2.so",
            "libOpenSLES.so",
            "libaaudio.so",
            "libz.so",
            "libstdc++.so",
        ] {
            assert!(find_library(name).is_some(), "missing {name}");
        }
    }

    #[test]
    fn nothing_graphics_or_jni_claims_implemented() {
        for lib in libraries() {
            if matches!(
                lib.category,
                Category::Graphics | Category::Jni | Category::Audio
            ) {
                assert!(
                    lib.symbols
                        .iter()
                        .all(|s| s.status != ImplStatus::Implemented),
                    "{} must not claim implemented symbols",
                    lib.name
                );
            }
        }
    }

    #[test]
    fn implemented_set_is_small_and_named() {
        let implemented = implemented_symbols();
        assert_ne!(implemented.len(), 0);
        assert!(
            implemented.len() < 15,
            "implemented claims grew: {}",
            implemented.len()
        );
        assert!(find_symbol("liblog.so", "__android_log_print")
            .is_some_and(|s| s.status == ImplStatus::Implemented));
        assert!(
            find_symbol("libc.so", "arc4random").is_some_and(|s| s.status == ImplStatus::Blocked)
        );
        assert_eq!(count_by_status(ImplStatus::Implemented), implemented.len());
    }
}
