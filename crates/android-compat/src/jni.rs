//! JNI surface model: function-table layout and a `RegisterNatives`
//! registry. No Java code executes here and no `JNIEnv` is callable from
//! guest code: ART and the Android framework remain blocked milestones.

use std::collections::HashMap;

use crate::status::ImplStatus;

pub const JNI_VERSION_1_6: u32 = 0x0001_0006;
pub const JNI_VERSION_1_8: u32 = 0x0001_0008;
pub const JNI_VERSION_10: u32 = 0x000a_0000;

/// Opaque guest object handle. Deliberately not a pointer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct JObject(pub u64);

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum JValue {
    Boolean(bool),
    Byte(i8),
    Char(u16),
    Short(i16),
    Int(i32),
    Long(i64),
    Float(f32),
    Double(f64),
    Object(Option<JObject>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct JniFunctionInfo {
    pub name: &'static str,
    /// Index in `JNINativeInterface` (the JNIEnv function table).
    pub index: usize,
    pub status: ImplStatus,
}

const fn jni(name: &'static str, index: usize) -> JniFunctionInfo {
    // Every guest-callable JNI entry is blocked until ART/framework and a
    // guest-callable env exist. The registry model below is Rust-side only.
    JniFunctionInfo {
        name,
        index,
        status: ImplStatus::Blocked,
    }
}

/// Subset of the canonical `JNINativeInterface` layout with exact indices.
pub static JNI_FUNCTIONS: &[JniFunctionInfo] = &[
    jni("GetVersion", 4),
    jni("DefineClass", 5),
    jni("FindClass", 6),
    jni("GetSuperclass", 10),
    jni("Throw", 13),
    jni("ThrowNew", 14),
    jni("ExceptionOccurred", 15),
    jni("ExceptionDescribe", 16),
    jni("ExceptionClear", 17),
    jni("FatalError", 18),
    jni("PushLocalFrame", 19),
    jni("PopLocalFrame", 20),
    jni("NewGlobalRef", 21),
    jni("DeleteGlobalRef", 22),
    jni("DeleteLocalRef", 23),
    jni("IsSameObject", 24),
    jni("NewLocalRef", 25),
    jni("AllocObject", 27),
    jni("NewObject", 28),
    jni("GetObjectClass", 31),
    jni("IsInstanceOf", 32),
    jni("GetMethodID", 33),
    jni("CallObjectMethod", 34),
    jni("CallVoidMethod", 61),
    jni("GetFieldID", 94),
    jni("GetObjectField", 95),
    jni("GetStaticMethodID", 113),
    jni("CallStaticObjectMethod", 114),
    jni("CallStaticVoidMethod", 141),
    jni("GetStaticFieldID", 144),
    jni("NewString", 163),
    jni("GetStringLength", 164),
    jni("GetStringChars", 165),
    jni("NewStringUTF", 167),
    jni("GetStringUTFChars", 169),
    jni("ReleaseStringUTFChars", 170),
    jni("GetArrayLength", 171),
    jni("NewObjectArray", 172),
    jni("GetObjectArrayElement", 173),
    jni("RegisterNatives", 215),
    jni("UnregisterNatives", 216),
    jni("MonitorEnter", 217),
    jni("MonitorExit", 218),
    jni("GetJavaVM", 219),
    jni("GetDirectBufferAddress", 230),
    jni("GetObjectRefType", 232),
];

pub const JNI_TABLE_SLOTS: usize = 233;

/// Guest function table as optional opaque slots. All slots start empty;
/// filling one requires a real guest-callable implementation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct JniEnvTable {
    slots: [Option<usize>; JNI_TABLE_SLOTS],
}

impl Default for JniEnvTable {
    fn default() -> Self {
        Self {
            slots: [None; JNI_TABLE_SLOTS],
        }
    }
}

impl JniEnvTable {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn set_slot(&mut self, index: usize, token: usize) -> bool {
        match self.slots.get_mut(index) {
            Some(slot) => {
                *slot = Some(token);
                true
            }
            None => false,
        }
    }

    #[must_use]
    pub fn slot(&self, index: usize) -> Option<usize> {
        self.slots.get(index).copied().flatten()
    }

    #[must_use]
    pub fn populated_slots(&self) -> usize {
        self.slots.iter().filter(|slot| slot.is_some()).count()
    }

    #[must_use]
    pub fn function_info(name: &str) -> Option<&'static JniFunctionInfo> {
        JNI_FUNCTIONS.iter().find(|f| f.name == name)
    }
}

/// One `RegisterNatives` entry. `fn_token` is an opaque identifier for the
/// guest function, never a callable host pointer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NativeMethod {
    pub class_name: String,
    pub name: String,
    pub signature: String,
    pub fn_token: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RegisterError {
    Duplicate {
        class_name: String,
        name: String,
        signature: String,
    },
    InvalidSignature(String),
    EmptyName,
}

impl std::fmt::Display for RegisterError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Duplicate {
                class_name,
                name,
                signature,
            } => {
                write!(f, "duplicate native method {class_name}.{name}{signature}")
            }
            Self::InvalidSignature(sig) => write!(f, "invalid JNI signature: {sig}"),
            Self::EmptyName => f.write_str("class and method names must not be empty"),
        }
    }
}

impl std::error::Error for RegisterError {}

/// Minimal JNI signature validation: `(args)return`.
#[must_use]
pub fn is_valid_signature(signature: &str) -> bool {
    fn valid_type(s: &str, allow_void: bool) -> bool {
        if s.is_empty() {
            return false;
        }
        let mut rest = s;
        while let Some(stripped) = rest.strip_prefix('[') {
            rest = stripped;
        }
        match rest {
            "Z" | "B" | "C" | "S" | "I" | "J" | "F" | "D" => true,
            "V" => allow_void,
            _ => rest.starts_with('L') && rest.ends_with(';') && rest.len() > 2,
        }
    }
    let Some(close) = signature.find(')') else {
        return false;
    };
    if !signature.starts_with('(') || close + 1 >= signature.len() {
        return false;
    }
    let args = &signature[1..close];
    let ret = &signature[close + 1..];
    // Validate return type and that args parse as a sequence of types.
    if !valid_type(ret, true) {
        return false;
    }
    let mut rest = args;
    while !rest.is_empty() {
        let mut end = 0;
        while rest[end..].starts_with('[') {
            end += 1;
        }
        if rest[end..].starts_with('L') {
            let Some(semi) = rest[end..].find(';') else {
                return false;
            };
            end += semi + 1;
        } else {
            end += 1;
        }
        if !valid_type(&rest[..end], false) {
            return false;
        }
        rest = &rest[end..];
    }
    true
}

/// In-memory `RegisterNatives` registry with duplicate detection.
#[derive(Debug, Default)]
pub struct NativeMethodRegistry {
    methods: HashMap<(String, String, String), NativeMethod>,
}

impl NativeMethodRegistry {
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    pub fn register(&mut self, method: NativeMethod) -> Result<(), RegisterError> {
        if method.class_name.is_empty() || method.name.is_empty() {
            return Err(RegisterError::EmptyName);
        }
        if !is_valid_signature(&method.signature) {
            return Err(RegisterError::InvalidSignature(method.signature.clone()));
        }
        let key = (
            method.class_name.clone(),
            method.name.clone(),
            method.signature.clone(),
        );
        if self.methods.contains_key(&key) {
            return Err(RegisterError::Duplicate {
                class_name: method.class_name,
                name: method.name,
                signature: method.signature,
            });
        }
        self.methods.insert(key, method);
        Ok(())
    }

    #[must_use]
    pub fn find(&self, class_name: &str, name: &str, signature: &str) -> Option<&NativeMethod> {
        self.methods
            .get(&(class_name.to_owned(), name.to_owned(), signature.to_owned()))
    }

    /// `UnregisterNatives` for one class. Returns how many were removed.
    pub fn unregister_class(&mut self, class_name: &str) -> usize {
        let before = self.methods.len();
        self.methods.retain(|(class, _, _), _| class != class_name);
        before - self.methods.len()
    }

    #[must_use]
    pub fn len(&self) -> usize {
        self.methods.len()
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.methods.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn method() -> NativeMethod {
        NativeMethod {
            class_name: "com/unity3d/player/UnityPlayer".into(),
            name: "nativeRender".into(),
            signature: "()Z".into(),
            fn_token: 0x1234,
        }
    }

    #[test]
    fn register_find_duplicate_unregister() {
        let mut registry = NativeMethodRegistry::new();
        registry.register(method()).expect("register");
        assert_eq!(registry.len(), 1);
        assert_eq!(
            registry
                .find("com/unity3d/player/UnityPlayer", "nativeRender", "()Z")
                .map(|m| m.fn_token),
            Some(0x1234)
        );
        assert!(matches!(
            registry.register(method()),
            Err(RegisterError::Duplicate { .. })
        ));
        assert_eq!(
            registry.unregister_class("com/unity3d/player/UnityPlayer"),
            1
        );
        assert!(registry.is_empty());
    }

    #[test]
    fn signature_validation() {
        assert!(is_valid_signature("()V"));
        assert!(is_valid_signature(
            "(ILjava/lang/String;[B)Ljava/lang/Object;"
        ));
        assert!(is_valid_signature("([[I)J"));
        assert!(!is_valid_signature("V"));
        assert!(!is_valid_signature("()"));
        assert!(!is_valid_signature("(Q)V"));
        assert!(!is_valid_signature("(Ljava/lang/String)V"));
        let mut registry = NativeMethodRegistry::new();
        let mut bad = method();
        bad.signature = "nope".into();
        assert!(matches!(
            registry.register(bad),
            Err(RegisterError::InvalidSignature(_))
        ));
    }

    #[test]
    fn table_layout_and_honest_status() {
        assert_eq!(
            JniEnvTable::function_info("GetVersion").map(|f| f.index),
            Some(4)
        );
        assert_eq!(
            JniEnvTable::function_info("RegisterNatives").map(|f| f.index),
            Some(215)
        );
        assert!(JNI_FUNCTIONS
            .iter()
            .all(|f| f.status == ImplStatus::Blocked));
        let mut table = JniEnvTable::new();
        assert_eq!(table.populated_slots(), 0);
        assert!(table.set_slot(4, 99));
        assert_eq!(table.slot(4), Some(99));
        assert!(!table.set_slot(JNI_TABLE_SLOTS, 1));
    }
}
