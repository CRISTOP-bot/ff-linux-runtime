//! Honest implementation status for every registered symbol.
//!
//! `Implemented` is only used when this crate contains a real, tested
//! implementation. Everything else is `Planned` (known surface, not built)
//! or `Blocked` (needs ART, the ELF loader, CPU translation, host bridging
//! or a decision that has not been made).

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImplStatus {
    Implemented,
    Planned,
    Blocked,
}

impl ImplStatus {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Implemented => "implemented",
            Self::Planned => "planned",
            Self::Blocked => "blocked",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Category {
    BionicLibc,
    Libm,
    Libdl,
    Liblog,
    Libandroid,
    Graphics,
    Audio,
    Libz,
    Libstdcpp,
    Jni,
}

impl Category {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::BionicLibc => "bionic-libc",
            Self::Libm => "libm",
            Self::Libdl => "libdl",
            Self::Liblog => "liblog",
            Self::Libandroid => "libandroid",
            Self::Graphics => "graphics",
            Self::Audio => "audio",
            Self::Libz => "libz",
            Self::Libstdcpp => "libstdc++",
            Self::Jni => "jni",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SymbolInfo {
    pub name: &'static str,
    pub status: ImplStatus,
    pub note: &'static str,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LibraryInfo {
    pub name: &'static str,
    pub category: Category,
    pub status: ImplStatus,
    pub symbols: &'static [SymbolInfo],
}
