//! Guest-callable JNI bridge: a real `JNIEnv`/`JavaVM` pair backed by a
//! host-side object model. There is no ART and no Android framework here.
//!
//! How it works:
//! - [`JniBridge::attach`] registers one host-bridge stub per
//!   `JNINativeInterface` slot (plus the `JNIInvokeInterface` slots) using
//!   the existing `SVC` stub mechanism in [`crate::host`], then maps the
//!   two function tables into guest memory. `JNIEnv*` and `JavaVM*` are
//!   guest addresses whose first word points at the respective table,
//!   exactly as guest code compiled against `jni.h` expects.
//! - Classes, objects, strings, arrays and throwables live in a host-side
//!   model. Guest handles (`jobject`, `jclass`, ...) are opaque tagged
//!   ids, never host pointers. `FindClass` creates a documented
//!   placeholder class: there is no DEX, no class loader and no Java
//!   method body behind it.
//! - `RegisterNatives` captures guest function addresses. Calling a
//!   registered native through `Call<Type>Method` (or from the host via
//!   [`JniBridge::call_native`]) executes the guest code in the
//!   interpreter with `(env, this_or_class, args...)`. Calling a method
//!   with no registered native is an explicit, logged failure with a
//!   pending `NoSuchMethodError`-model exception; it never fakes a Java
//!   implementation.
//! - Slots that are not implemented (reflection entry points such as
//!   `DefineClass`/`FromReflectedMethod`) point at stubs that log the
//!   function name in [`JniBridge::unimplemented_calls`] and return the
//!   JNI error value for that signature (`NULL`/`JNI_ERR`/void), never a
//!   fake success.
//!
//! Table layout note: the canonical `JNINativeInterface` through
//! `GetObjectRefType` has 233 slots (`GetStringUTFChars` = 169,
//! `RegisterNatives` = 215, `GetJavaVM` = 219). The index list in
//! `ff-android-compat` is shifted by two from `NewString` onward, so this
//! module uses the canonical indices that guest code compiled against
//! `jni.h` actually dereferences.
//!
//! Single-threaded model: `AttachCurrentThread` hands back the one
//! `JNIEnv`; there is no per-thread env table yet. `GetEnv` accepts the
//! JNI 1.6 and 1.8 versions exposed by this model; unsupported versions
//! return `JNI_EVERSION` without writing the output pointer.

use std::cell::RefCell;
use std::collections::HashMap;
use std::rc::Rc;

use ff_aarch64::Permissions;
use ff_android_compat::jni::{is_valid_signature, JNI_VERSION_1_6, JNI_VERSION_1_8};

use crate::guest::{CallOutcome, GuestProcess};
use crate::host::{HostBridge, HostContext, HostError, HostReturn};

/// Guest address of the `JNIEnv` struct (first word = table pointer).
pub const JNI_ENV_ADDRESS: u64 = 0x7200_0000;
/// Guest address of the `JavaVM` struct (first word = table pointer).
pub const JNI_VM_ADDRESS: u64 = 0x7200_0100;
const JNI_ENV_TABLE_ADDRESS: u64 = 0x7200_1000;
const JNI_VM_TABLE_ADDRESS: u64 = 0x7200_2000;
const JNI_REGION_SIZE: usize = 0x3000;

/// Slots in the canonical `JNINativeInterface` through `GetObjectRefType`.
pub const JNI_TABLE_SLOTS: usize = 233;
/// Slots in `JNIInvokeInterface`.
pub const JNI_INVOKE_TABLE_SLOTS: usize = 8;

const JNI_OK: u64 = 0;
const JNI_ERR: u64 = (-1i64) as u64;
const JNI_EVERSION: u64 = (-3i64) as u64;

const REF_TAG: u64 = 0x4a4e_4900_0000_0000;
const METHOD_TAG: u64 = 0x4a4e_4d00_0000_0000;
const FIELD_TAG: u64 = 0x4a4e_4600_0000_0000;

/// Canonical `JNINativeInterface` names by slot index.
const ENV_FUNCTIONS: [&str; JNI_TABLE_SLOTS] = [
    "reserved0",
    "reserved1",
    "reserved2",
    "reserved3",
    "GetVersion",
    "DefineClass",
    "FindClass",
    "FromReflectedMethod",
    "FromReflectedField",
    "ToReflectedMethod",
    "GetSuperclass",
    "IsAssignableFrom",
    "ToReflectedField",
    "Throw",
    "ThrowNew",
    "ExceptionOccurred",
    "ExceptionDescribe",
    "ExceptionClear",
    "FatalError",
    "PushLocalFrame",
    "PopLocalFrame",
    "NewGlobalRef",
    "DeleteGlobalRef",
    "DeleteLocalRef",
    "IsSameObject",
    "NewLocalRef",
    "EnsureLocalCapacity",
    "AllocObject",
    "NewObject",
    "NewObjectV",
    "NewObjectA",
    "GetObjectClass",
    "IsInstanceOf",
    "GetMethodID",
    "CallObjectMethod",
    "CallObjectMethodV",
    "CallObjectMethodA",
    "CallBooleanMethod",
    "CallBooleanMethodV",
    "CallBooleanMethodA",
    "CallByteMethod",
    "CallByteMethodV",
    "CallByteMethodA",
    "CallCharMethod",
    "CallCharMethodV",
    "CallCharMethodA",
    "CallShortMethod",
    "CallShortMethodV",
    "CallShortMethodA",
    "CallIntMethod",
    "CallIntMethodV",
    "CallIntMethodA",
    "CallLongMethod",
    "CallLongMethodV",
    "CallLongMethodA",
    "CallFloatMethod",
    "CallFloatMethodV",
    "CallFloatMethodA",
    "CallDoubleMethod",
    "CallDoubleMethodV",
    "CallDoubleMethodA",
    "CallVoidMethod",
    "CallVoidMethodV",
    "CallVoidMethodA",
    "CallNonvirtualObjectMethod",
    "CallNonvirtualObjectMethodV",
    "CallNonvirtualObjectMethodA",
    "CallNonvirtualBooleanMethod",
    "CallNonvirtualBooleanMethodV",
    "CallNonvirtualBooleanMethodA",
    "CallNonvirtualByteMethod",
    "CallNonvirtualByteMethodV",
    "CallNonvirtualByteMethodA",
    "CallNonvirtualCharMethod",
    "CallNonvirtualCharMethodV",
    "CallNonvirtualCharMethodA",
    "CallNonvirtualShortMethod",
    "CallNonvirtualShortMethodV",
    "CallNonvirtualShortMethodA",
    "CallNonvirtualIntMethod",
    "CallNonvirtualIntMethodV",
    "CallNonvirtualIntMethodA",
    "CallNonvirtualLongMethod",
    "CallNonvirtualLongMethodV",
    "CallNonvirtualLongMethodA",
    "CallNonvirtualFloatMethod",
    "CallNonvirtualFloatMethodV",
    "CallNonvirtualFloatMethodA",
    "CallNonvirtualDoubleMethod",
    "CallNonvirtualDoubleMethodV",
    "CallNonvirtualDoubleMethodA",
    "CallNonvirtualVoidMethod",
    "CallNonvirtualVoidMethodV",
    "CallNonvirtualVoidMethodA",
    "GetFieldID",
    "GetObjectField",
    "GetBooleanField",
    "GetByteField",
    "GetCharField",
    "GetShortField",
    "GetIntField",
    "GetLongField",
    "GetFloatField",
    "GetDoubleField",
    "SetObjectField",
    "SetBooleanField",
    "SetByteField",
    "SetCharField",
    "SetShortField",
    "SetIntField",
    "SetLongField",
    "SetFloatField",
    "SetDoubleField",
    "GetStaticMethodID",
    "CallStaticObjectMethod",
    "CallStaticObjectMethodV",
    "CallStaticObjectMethodA",
    "CallStaticBooleanMethod",
    "CallStaticBooleanMethodV",
    "CallStaticBooleanMethodA",
    "CallStaticByteMethod",
    "CallStaticByteMethodV",
    "CallStaticByteMethodA",
    "CallStaticCharMethod",
    "CallStaticCharMethodV",
    "CallStaticCharMethodA",
    "CallStaticShortMethod",
    "CallStaticShortMethodV",
    "CallStaticShortMethodA",
    "CallStaticIntMethod",
    "CallStaticIntMethodV",
    "CallStaticIntMethodA",
    "CallStaticLongMethod",
    "CallStaticLongMethodV",
    "CallStaticLongMethodA",
    "CallStaticFloatMethod",
    "CallStaticFloatMethodV",
    "CallStaticFloatMethodA",
    "CallStaticDoubleMethod",
    "CallStaticDoubleMethodV",
    "CallStaticDoubleMethodA",
    "CallStaticVoidMethod",
    "CallStaticVoidMethodV",
    "CallStaticVoidMethodA",
    "GetStaticFieldID",
    "GetStaticObjectField",
    "GetStaticBooleanField",
    "GetStaticByteField",
    "GetStaticCharField",
    "GetStaticShortField",
    "GetStaticIntField",
    "GetStaticLongField",
    "GetStaticFloatField",
    "GetStaticDoubleField",
    "SetStaticObjectField",
    "SetStaticBooleanField",
    "SetStaticByteField",
    "SetStaticCharField",
    "SetStaticShortField",
    "SetStaticIntField",
    "SetStaticLongField",
    "SetStaticFloatField",
    "SetStaticDoubleField",
    "NewString",
    "GetStringLength",
    "GetStringChars",
    "ReleaseStringChars",
    "NewStringUTF",
    "GetStringUTFLength",
    "GetStringUTFChars",
    "ReleaseStringUTFChars",
    "GetArrayLength",
    "NewObjectArray",
    "GetObjectArrayElement",
    "SetObjectArrayElement",
    "NewBooleanArray",
    "NewByteArray",
    "NewCharArray",
    "NewShortArray",
    "NewIntArray",
    "NewLongArray",
    "NewFloatArray",
    "NewDoubleArray",
    "GetBooleanArrayElements",
    "GetByteArrayElements",
    "GetCharArrayElements",
    "GetShortArrayElements",
    "GetIntArrayElements",
    "GetLongArrayElements",
    "GetFloatArrayElements",
    "GetDoubleArrayElements",
    "ReleaseBooleanArrayElements",
    "ReleaseByteArrayElements",
    "ReleaseCharArrayElements",
    "ReleaseShortArrayElements",
    "ReleaseIntArrayElements",
    "ReleaseLongArrayElements",
    "ReleaseFloatArrayElements",
    "ReleaseDoubleArrayElements",
    "GetBooleanArrayRegion",
    "GetByteArrayRegion",
    "GetCharArrayRegion",
    "GetShortArrayRegion",
    "GetIntArrayRegion",
    "GetLongArrayRegion",
    "GetFloatArrayRegion",
    "GetDoubleArrayRegion",
    "SetBooleanArrayRegion",
    "SetByteArrayRegion",
    "SetCharArrayRegion",
    "SetShortArrayRegion",
    "SetIntArrayRegion",
    "SetLongArrayRegion",
    "SetFloatArrayRegion",
    "SetDoubleArrayRegion",
    "RegisterNatives",
    "UnregisterNatives",
    "MonitorEnter",
    "MonitorExit",
    "GetJavaVM",
    "GetStringRegion",
    "GetStringUTFRegion",
    "GetPrimitiveArrayCritical",
    "ReleasePrimitiveArrayCritical",
    "GetStringCritical",
    "ReleaseStringCritical",
    "NewWeakGlobalRef",
    "DeleteWeakGlobalRef",
    "ExceptionCheck",
    "NewDirectByteBuffer",
    "GetDirectBufferAddress",
    "GetDirectBufferCapacity",
    "GetObjectRefType",
];

const VM_FUNCTIONS: [&str; JNI_INVOKE_TABLE_SLOTS] = [
    "reserved0",
    "reserved1",
    "reserved2",
    "DestroyJavaVM",
    "AttachCurrentThread",
    "DetachCurrentThread",
    "GetEnv",
    "AttachCurrentThreadAsDaemon",
];

/// Errors from the host-side JNI API (attach, `JNI_OnLoad`, native calls).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum JniError {
    /// Attaching or mapping the tables failed.
    Attach(String),
    /// No `JNI_OnLoad` symbol in the requested library set.
    NoOnLoad(String),
    /// The guest call did not return normally.
    Execution(CallOutcome),
    /// No native registered under that class/name/signature.
    NoSuchNative {
        class_name: String,
        name: String,
        signature: String,
    },
}

impl std::fmt::Display for JniError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Attach(message) => write!(f, "JNI bridge attach failed: {message}"),
            Self::NoOnLoad(where_) => write!(f, "no JNI_OnLoad symbol in {where_}"),
            Self::Execution(outcome) => write!(f, "guest JNI call did not return: {outcome:?}"),
            Self::NoSuchNative {
                class_name,
                name,
                signature,
            } => write!(f, "no native registered for {class_name}.{name}{signature}"),
        }
    }
}

impl std::error::Error for JniError {}

pub type JniResult<T> = Result<T, JniError>;

/// One native method captured by `RegisterNatives`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegisteredNative {
    pub class_name: String,
    pub name: String,
    pub signature: String,
    /// Guest address of the native implementation.
    pub address: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RefKind {
    Local,
    Global,
    Weak,
}

#[derive(Debug, Clone)]
enum ObjectKind {
    Plain,
    Class { name: String },
    Str(String),
    ObjectArray { elements: Vec<u64> },
    PrimArray { element_size: usize, data: Vec<u8> },
    Throwable { message: String },
    DirectBuffer { address: u64, capacity: u64 },
}

#[derive(Debug, Clone)]
struct Object {
    class_name: String,
    kind: ObjectKind,
    fields: HashMap<u64, u64>,
}

#[derive(Debug, Clone)]
#[allow(dead_code)] // retained for diagnostics and future dispatch checks
struct MethodInfo {
    class_name: String,
    name: String,
    signature: String,
    is_static: bool,
}

#[derive(Debug, Clone)]
#[allow(dead_code)] // retained for diagnostics and future dispatch checks
struct FieldInfo {
    class_name: String,
    name: String,
    signature: String,
    is_static: bool,
}

#[derive(Debug)]
struct ReturnFrame {
    return_pc: u64,
    saved_sp: u64,
    result_override: Option<u64>,
}

#[derive(Debug, Default)]
struct Inner {
    classes: HashMap<String, u64>,
    objects: HashMap<u64, Object>,
    refs: HashMap<u64, (u64, RefKind, u64)>,
    next_object: u64,
    next_ref: u64,
    methods: HashMap<(String, String, String, bool), u64>,
    method_info: HashMap<u64, MethodInfo>,
    fields: HashMap<(String, String, String, bool), u64>,
    field_info: HashMap<u64, FieldInfo>,
    static_fields: HashMap<u64, u64>,
    natives: HashMap<(String, String, String), u64>,
    exception: Option<u64>,
    local_frames: Vec<u64>,
    monitors: HashMap<u64, i64>,
    /// Guest buffers handed out by Get*Elements/Get*Chars, mapped to the
    /// object they must copy back into on release.
    borrowed: HashMap<u64, u64>,
    return_stack: Vec<ReturnFrame>,
    return_stub: u64,
    unimplemented: Vec<String>,
    log: Vec<String>,
}

impl Inner {
    fn new_object(&mut self, class_name: &str, kind: ObjectKind) -> u64 {
        self.next_object += 1;
        let id = self.next_object;
        self.objects.insert(
            id,
            Object {
                class_name: class_name.to_owned(),
                kind,
                fields: HashMap::new(),
            },
        );
        id
    }

    fn ensure_class(&mut self, name: &str) -> u64 {
        if let Some(id) = self.classes.get(name) {
            return *id;
        }
        let id = self.new_object(
            "java/lang/Class",
            ObjectKind::Class {
                name: name.to_owned(),
            },
        );
        self.classes.insert(name.to_owned(), id);
        id
    }

    fn new_ref(&mut self, object: u64, kind: RefKind) -> u64 {
        if object == 0 {
            return 0;
        }
        self.next_ref += 1;
        let handle = REF_TAG | self.next_ref;
        self.refs.insert(handle, (object, kind, self.next_ref));
        handle
    }

    fn local_ref(&mut self, object: u64) -> u64 {
        self.new_ref(object, RefKind::Local)
    }

    fn resolve(&self, handle: u64) -> Option<u64> {
        if handle == 0 {
            return None;
        }
        self.refs.get(&handle).map(|(object, _, _)| *object)
    }

    fn class_name_of(&self, handle: u64) -> Option<String> {
        let object = self.resolve(handle)?;
        match &self.objects.get(&object)?.kind {
            ObjectKind::Class { name } => Some(name.clone()),
            _ => None,
        }
    }

    fn throw_model(&mut self, class_name: &str, message: &str) {
        let id = self.new_object(
            class_name,
            ObjectKind::Throwable {
                message: message.to_owned(),
            },
        );
        self.exception = Some(id);
    }

    fn method_id(&mut self, class_name: &str, name: &str, signature: &str, is_static: bool) -> u64 {
        let key = (
            class_name.to_owned(),
            name.to_owned(),
            signature.to_owned(),
            is_static,
        );
        if let Some(id) = self.methods.get(&key) {
            return *id;
        }
        let id = METHOD_TAG | (self.method_info.len() as u64 + 1);
        self.methods.insert(key, id);
        self.method_info.insert(
            id,
            MethodInfo {
                class_name: class_name.to_owned(),
                name: name.to_owned(),
                signature: signature.to_owned(),
                is_static,
            },
        );
        id
    }

    fn field_id(&mut self, class_name: &str, name: &str, signature: &str, is_static: bool) -> u64 {
        let key = (
            class_name.to_owned(),
            name.to_owned(),
            signature.to_owned(),
            is_static,
        );
        if let Some(id) = self.fields.get(&key) {
            return *id;
        }
        let id = FIELD_TAG | (self.field_info.len() as u64 + 1);
        self.fields.insert(key, id);
        self.field_info.insert(
            id,
            FieldInfo {
                class_name: class_name.to_owned(),
                name: name.to_owned(),
                signature: signature.to_owned(),
                is_static,
            },
        );
        id
    }
}

/// What a JNI stub dispatch decided: a plain return value, or a redirect
/// of guest execution into a registered native implementation.
enum Dispatch {
    Value(u64),
    Redirect { x0: u64 },
}

/// The JNI bridge attached to a [`GuestProcess`]. Cheap to clone; all
/// clones share the same object model.
#[derive(Clone)]
pub struct JniBridge {
    inner: Rc<RefCell<Inner>>,
}

impl std::fmt::Debug for JniBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.inner.borrow();
        f.debug_struct("JniBridge")
            .field("classes", &inner.classes.len())
            .field("objects", &inner.objects.len())
            .field("natives", &inner.natives.len())
            .finish_non_exhaustive()
    }
}

impl JniBridge {
    /// Attach to `process`: ensure a host bridge exists (Bionic defaults
    /// are attached if none), register one stub per JNI slot and map the
    /// `JNIEnv`/`JavaVM` tables into guest memory.
    pub fn attach(process: &mut GuestProcess) -> JniResult<Self> {
        if process.bridge().is_none() {
            process
                .attach_bridge(HostBridge::with_bionic_defaults())
                .map_err(|e| JniError::Attach(e.to_string()))?;
        }
        let inner = Rc::new(RefCell::new(Inner::default()));
        let bridge = process
            .bridge_mut()
            .ok_or_else(|| JniError::Attach("host bridge missing after attach".into()))?;

        let mut env_stubs = Vec::with_capacity(JNI_TABLE_SLOTS);
        for (index, name) in ENV_FUNCTIONS.iter().enumerate() {
            if index < 4 {
                env_stubs.push(0);
                continue;
            }
            let shared = Rc::clone(&inner);
            let stub = bridge
                .register(
                    &format!("__jni_env_{index}_{name}"),
                    Box::new(move |ctx| dispatch_env(&shared, index, ctx)),
                )
                .map_err(|e| JniError::Attach(e.message))?;
            env_stubs.push(stub);
        }
        let mut vm_stubs = Vec::with_capacity(JNI_INVOKE_TABLE_SLOTS);
        for (index, name) in VM_FUNCTIONS.iter().enumerate() {
            if index < 3 {
                vm_stubs.push(0);
                continue;
            }
            let shared = Rc::clone(&inner);
            let stub = bridge
                .register(
                    &format!("__jni_vm_{index}_{name}"),
                    Box::new(move |ctx| dispatch_vm(&shared, index, ctx)),
                )
                .map_err(|e| JniError::Attach(e.message))?;
            vm_stubs.push(stub);
        }
        let shared = Rc::clone(&inner);
        let return_stub = bridge
            .register(
                "__jni_native_return",
                Box::new(move |ctx| {
                    let mut inner = shared.borrow_mut();
                    match inner.return_stack.pop() {
                        Some(frame) => {
                            ctx.cpu.pc = frame.return_pc;
                            ctx.cpu.sp = frame.saved_sp;
                            Ok(frame.result_override.unwrap_or(ctx.cpu.x[0]).into())
                        }
                        None => Err(HostError::new(
                            "JNI native return stub reached with empty return stack",
                        )),
                    }
                }),
            )
            .map_err(|e| JniError::Attach(e.message))?;
        inner.borrow_mut().return_stub = return_stub;

        let mut region = vec![0u8; JNI_REGION_SIZE];
        let put = |region: &mut [u8], at: u64, value: u64| {
            let offset = (at - JNI_ENV_ADDRESS) as usize;
            region[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
        };
        put(&mut region, JNI_ENV_ADDRESS, JNI_ENV_TABLE_ADDRESS);
        put(&mut region, JNI_VM_ADDRESS, JNI_VM_TABLE_ADDRESS);
        for (index, stub) in env_stubs.iter().enumerate() {
            put(
                &mut region,
                JNI_ENV_TABLE_ADDRESS + (index as u64) * 8,
                *stub,
            );
        }
        for (index, stub) in vm_stubs.iter().enumerate() {
            put(
                &mut region,
                JNI_VM_TABLE_ADDRESS + (index as u64) * 8,
                *stub,
            );
        }
        process
            .map_bytes(JNI_ENV_ADDRESS, region, Permissions::RW)
            .map_err(|e| JniError::Attach(e.to_string()))?;
        Ok(Self { inner })
    }

    /// Guest `JNIEnv*` to pass to native methods.
    #[must_use]
    pub const fn env_address(&self) -> u64 {
        JNI_ENV_ADDRESS
    }

    /// Guest `JavaVM*` to pass to `JNI_OnLoad`.
    #[must_use]
    pub const fn vm_address(&self) -> u64 {
        JNI_VM_ADDRESS
    }

    /// All natives captured by `RegisterNatives`, sorted for display.
    #[must_use]
    pub fn registered_natives(&self) -> Vec<RegisteredNative> {
        let inner = self.inner.borrow();
        let mut natives: Vec<RegisteredNative> = inner
            .natives
            .iter()
            .map(
                |((class_name, name, signature), address)| RegisteredNative {
                    class_name: class_name.clone(),
                    name: name.clone(),
                    signature: signature.clone(),
                    address: *address,
                },
            )
            .collect();
        natives.sort_by(|a, b| {
            (&a.class_name, &a.name, &a.signature).cmp(&(&b.class_name, &b.name, &b.signature))
        });
        natives
    }

    /// Names of JNI functions guest code called that are not implemented.
    /// Each such call returned an explicit JNI error, never fake success.
    #[must_use]
    pub fn unimplemented_calls(&self) -> Vec<String> {
        self.inner.borrow().unimplemented.clone()
    }

    /// Diagnostic log: exception descriptions, refused Java-method calls
    /// and other explicit failures.
    #[must_use]
    pub fn log(&self) -> Vec<String> {
        self.inner.borrow().log.clone()
    }

    /// Whether an exception is currently pending in the model.
    #[must_use]
    pub fn exception_pending(&self) -> bool {
        self.inner.borrow().exception.is_some()
    }

    /// Host-side read of a model string handle (tests and diagnostics).
    #[must_use]
    pub fn string_value(&self, handle: u64) -> Option<String> {
        let inner = self.inner.borrow();
        let object = inner.resolve(handle)?;
        match &inner.objects.get(&object)?.kind {
            ObjectKind::Str(value) => Some(value.clone()),
            _ => None,
        }
    }

    /// Find and call `JNI_OnLoad(vm, NULL)`. With `library_name`, only
    /// that library is searched; otherwise every loaded library in load
    /// order. Returns the version the guest reported.
    pub fn call_jni_onload(
        &self,
        process: &mut GuestProcess,
        library_name: Option<&str>,
        max_instructions: u64,
    ) -> JniResult<i32> {
        let address = match library_name {
            Some(name) => process
                .library(name)
                .and_then(|lib| lib.symbol_address("JNI_OnLoad"))
                .ok_or_else(|| JniError::NoOnLoad(format!("library {name}")))?,
            None => process
                .symbol_address("JNI_OnLoad")
                .ok_or_else(|| JniError::NoOnLoad("any loaded library".into()))?,
        };
        let mut args = [0u64; 8];
        args[0] = JNI_VM_ADDRESS;
        match process.call(address, args, max_instructions) {
            CallOutcome::Returned(version) => Ok(version as u32 as i32),
            other => Err(JniError::Execution(other)),
        }
    }

    /// Invoke a registered native from the host with `(env, this, args)`.
    /// `this_handle` is a guest `jobject`/`jclass` handle (0 for none).
    /// Argument slots are raw `jvalue`-style words; `float`/`double`
    /// parameters are placed in FP registers per AAPCS64.
    #[allow(clippy::too_many_arguments)]
    pub fn call_native(
        &self,
        process: &mut GuestProcess,
        class_name: &str,
        name: &str,
        signature: &str,
        this_handle: u64,
        args: &[u64],
        max_instructions: u64,
    ) -> JniResult<u64> {
        let address = self
            .inner
            .borrow()
            .natives
            .get(&(class_name.to_owned(), name.to_owned(), signature.to_owned()))
            .copied()
            .ok_or_else(|| JniError::NoSuchNative {
                class_name: class_name.to_owned(),
                name: name.to_owned(),
                signature: signature.to_owned(),
            })?;
        let types = signature_arg_types(signature);
        let mut regs = [0u64; 8];
        regs[0] = JNI_ENV_ADDRESS;
        regs[1] = this_handle;
        let mut gp = 2usize;
        let mut fp = 0usize;
        let mut stack_args: Vec<u64> = Vec::new();
        for (index, value) in args.iter().enumerate() {
            match types.get(index) {
                Some('F' | 'D') => {
                    if fp < 8 {
                        process.cpu_mut().v[fp] = u128::from(*value);
                        fp += 1;
                    }
                }
                _ => {
                    if gp < 8 {
                        regs[gp] = *value;
                        gp += 1;
                    } else {
                        stack_args.push(*value);
                    }
                }
            }
        }
        if !stack_args.is_empty() {
            // GuestProcess::call resets sp to the stack top, so stack
            // arguments live at [stack_top] upward.
            let top = process.config().stack_top;
            for (index, value) in stack_args.iter().enumerate() {
                process
                    .interpreter_mut()
                    .memory
                    .write_int(top + (index as u64) * 8, 8, *value)
                    .map_err(|e| JniError::Attach(e.to_string()))?;
            }
        }
        match process.call(address, regs, max_instructions) {
            CallOutcome::Returned(value) => Ok(value),
            other => Err(JniError::Execution(other)),
        }
    }
}

/// Argument type codes of a JNI signature: `Z B C S I J F D`, with `L`
/// covering both `L...;` and arrays.
fn signature_arg_types(signature: &str) -> Vec<char> {
    let mut types = Vec::new();
    let mut chars = signature.chars();
    if chars.next() != Some('(') {
        return types;
    }
    let mut rest: Vec<char> = chars.collect();
    while let Some(first) = rest.first().copied() {
        if first == ')' {
            break;
        }
        match first {
            '[' => {
                while rest.first() == Some(&'[') {
                    rest.remove(0);
                }
                if rest.first() == Some(&'L') {
                    while let Some(c) = rest.first().copied() {
                        rest.remove(0);
                        if c == ';' {
                            break;
                        }
                    }
                } else if !rest.is_empty() {
                    rest.remove(0);
                }
                types.push('L');
            }
            'L' => {
                while let Some(c) = rest.first().copied() {
                    rest.remove(0);
                    if c == ';' {
                        break;
                    }
                }
                types.push('L');
            }
            other => {
                rest.remove(0);
                types.push(other);
            }
        }
    }
    types
}

fn read_cstring(ctx: &HostContext<'_>, address: u64) -> Option<String> {
    if address == 0 {
        return None;
    }
    ctx.read_cstring(address)
        .ok()
        .map(|bytes| String::from_utf8_lossy(&bytes).into_owned())
}

fn write_u64(ctx: &mut HostContext<'_>, address: u64, value: u64) {
    if address != 0 {
        let _ = ctx.memory.write_int(address, 8, value);
    }
}

fn read_u64(ctx: &HostContext<'_>, address: u64) -> u64 {
    ctx.memory.read_int(address, 8).unwrap_or(0)
}

/// Allocate a guest buffer through the bridge heap and fill it.
fn guest_buffer(ctx: &mut HostContext<'_>, bytes: &[u8]) -> u64 {
    let Some(address) = ctx.heap.alloc(bytes.len().max(1)) else {
        return 0;
    };
    if ctx.write_bytes(address, bytes).is_err() {
        ctx.heap.free(address);
        return 0;
    }
    address
}

fn unimplemented(inner: &mut Inner, name: &str) -> Dispatch {
    inner.unimplemented.push(name.to_owned());
    inner
        .log
        .push(format!("JNI {name} is not implemented; returning error"));
    // Pointer-returning entry points fail with NULL, jint ones with
    // JNI_ERR, void ones just return. Never a fake success value.
    let value = match name {
        "DefineClass"
        | "FromReflectedMethod"
        | "FromReflectedField"
        | "ToReflectedMethod"
        | "ToReflectedField" => 0,
        _ => JNI_ERR,
    };
    Dispatch::Value(value)
}

#[allow(clippy::unnecessary_wraps)] // uniform host-handler signature
fn dispatch_vm(
    shared: &Rc<RefCell<Inner>>,
    index: usize,
    ctx: &mut HostContext<'_>,
) -> Result<HostReturn, HostError> {
    let mut inner = shared.borrow_mut();
    let value = match index {
        // AttachCurrentThread / AttachCurrentThreadAsDaemon: single-env
        // model, the same JNIEnv is handed back (documented).
        4 | 7 => {
            write_u64(ctx, ctx.arg(1), JNI_ENV_ADDRESS);
            JNI_OK
        }
        // DetachCurrentThread: honest no-op in the single-thread model.
        5 => JNI_OK,
        // GetEnv(vm, out, version)
        6 => {
            let version = ctx.arg(2) as u32;
            if !matches!(version, JNI_VERSION_1_6 | JNI_VERSION_1_8) {
                JNI_EVERSION
            } else {
                write_u64(ctx, ctx.arg(1), JNI_ENV_ADDRESS);
                JNI_OK
            }
        }
        // DestroyJavaVM and anything else: explicit error, logged.
        _ => {
            let name = VM_FUNCTIONS.get(index).copied().unwrap_or("<vm>");
            inner.unimplemented.push(name.to_owned());
            inner.log.push(format!(
                "JavaVM {name} is not implemented; returning JNI_ERR"
            ));
            JNI_ERR
        }
    };
    Ok(value.into())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CallForm {
    Variadic,
    VaList,
    JValueArray,
}

/// Extract raw argument slots for a call. `first_reg` is the register
/// holding the first variadic argument, or the va_list/jvalue pointer.
fn extract_args(
    ctx: &HostContext<'_>,
    form: CallForm,
    first_reg: usize,
    types: &[char],
) -> Vec<u64> {
    match form {
        CallForm::Variadic => {
            let mut args = Vec::with_capacity(types.len());
            for index in 0..types.len() {
                let reg = first_reg + index;
                if reg < 8 {
                    args.push(ctx.cpu.x[reg]);
                } else {
                    let stack_index = (reg - 8) as u64;
                    args.push(read_u64(ctx, ctx.cpu.sp + stack_index * 8));
                }
            }
            args
        }
        CallForm::JValueArray => {
            let base = ctx.arg(first_reg);
            (0..types.len())
                .map(|index| read_u64(ctx, base + (index as u64) * 8))
                .collect()
        }
        CallForm::VaList => {
            // AArch64 va_list: { void *stack; void *gr_top; void *vr_top;
            // int gr_offs; int vr_offs; }
            let list = ctx.arg(first_reg);
            let stack = read_u64(ctx, list);
            let gr_top = read_u64(ctx, list + 8);
            let vr_top = read_u64(ctx, list + 16);
            let gr_offs = ctx.memory.read_int(list + 24, 4).unwrap_or(0) as u32 as i32;
            let vr_offs = ctx.memory.read_int(list + 28, 4).unwrap_or(0) as u32 as i32;
            let mut gr_cursor = gr_top.wrapping_add(i64::from(gr_offs) as u64);
            let mut vr_cursor = vr_top.wrapping_add(i64::from(vr_offs) as u64);
            let mut stack_cursor = stack;
            let mut args = Vec::with_capacity(types.len());
            for kind in types {
                if matches!(kind, 'F' | 'D') && vr_offs < 0 && vr_cursor < vr_top {
                    args.push(read_u64(ctx, vr_cursor));
                    vr_cursor += 16;
                } else if gr_offs < 0 && gr_cursor < gr_top {
                    args.push(read_u64(ctx, gr_cursor));
                    gr_cursor += 8;
                } else {
                    args.push(read_u64(ctx, stack_cursor));
                    stack_cursor += 8;
                }
            }
            args
        }
    }
}

/// Place `(env, this, args...)` for a native call and redirect guest
/// execution into it. The return stub restores the caller's `x30`/`sp`.
fn redirect_to_native(
    inner: &mut Inner,
    ctx: &mut HostContext<'_>,
    address: u64,
    this_handle: u64,
    types: &[char],
    args: &[u64],
    result_override: Option<u64>,
) -> Dispatch {
    inner.return_stack.push(ReturnFrame {
        return_pc: ctx.cpu.x[30],
        saved_sp: ctx.cpu.sp,
        result_override,
    });
    let mut gp = 2usize;
    let mut fp = 0usize;
    let mut stack_args: Vec<u64> = Vec::new();
    for (index, value) in args.iter().enumerate() {
        match types.get(index) {
            Some('F' | 'D') => {
                if fp < 8 {
                    ctx.cpu.v[fp] = u128::from(*value);
                    fp += 1;
                } else {
                    stack_args.push(*value);
                }
            }
            _ => {
                if gp < 8 {
                    ctx.cpu.x[gp] = *value;
                    gp += 1;
                } else {
                    stack_args.push(*value);
                }
            }
        }
    }
    if !stack_args.is_empty() {
        let bytes = ((stack_args.len() * 8) + 15) & !15;
        ctx.cpu.sp -= bytes as u64;
        for (index, value) in stack_args.iter().enumerate() {
            let _ = ctx
                .memory
                .write_int(ctx.cpu.sp + (index as u64) * 8, 8, *value);
        }
    }
    ctx.cpu.x[1] = this_handle;
    ctx.cpu.x[30] = inner.return_stub;
    ctx.cpu.pc = address;
    Dispatch::Redirect {
        x0: JNI_ENV_ADDRESS,
    }
}

/// Shared `Call<Type>Method` handling for instance, nonvirtual and
/// static forms. `this_handle`/`method_id`/`first_reg` are pre-decoded
/// by the caller from the argument registers.
fn call_method(
    inner: &mut Inner,
    ctx: &mut HostContext<'_>,
    this_handle: u64,
    method_id: u64,
    form: CallForm,
    first_reg: usize,
) -> Dispatch {
    let Some(info) = inner.method_info.get(&method_id).cloned() else {
        inner
            .log
            .push(format!("Call*Method with unknown method id {method_id:#x}"));
        inner.throw_model("java/lang/NoSuchMethodError", "unknown method id");
        return Dispatch::Value(0);
    };
    let key = (
        info.class_name.clone(),
        info.name.clone(),
        info.signature.clone(),
    );
    let Some(address) = inner.natives.get(&key).copied() else {
        inner.log.push(format!(
            "Call*Method to Java method {}.{}{} has no native implementation; refusing to fake it",
            info.class_name, info.name, info.signature
        ));
        inner.throw_model(
            "java/lang/NoSuchMethodError",
            &format!("{}.{}{}", info.class_name, info.name, info.signature),
        );
        ctx.cpu.v[0] = 0;
        return Dispatch::Value(0);
    };
    let types = signature_arg_types(&info.signature);
    let args = extract_args(ctx, form, first_reg, &types);
    redirect_to_native(inner, ctx, address, this_handle, &types, &args, None)
}

fn prim_element_size(index: usize) -> usize {
    // Boolean, Byte, Char, Short, Int, Long, Float, Double.
    [1, 1, 2, 2, 4, 8, 4, 8][index]
}

fn prim_class_name(index: usize) -> &'static str {
    ["[Z", "[B", "[C", "[S", "[I", "[J", "[F", "[D"][index]
}

#[allow(clippy::unnecessary_wraps)] // uniform host-handler signature
fn dispatch_env(
    shared: &Rc<RefCell<Inner>>,
    index: usize,
    ctx: &mut HostContext<'_>,
) -> Result<HostReturn, HostError> {
    let mut inner = shared.borrow_mut();
    let dispatch = dispatch_env_inner(&mut inner, index, ctx)?;
    let value = match dispatch {
        Dispatch::Value(value) => value,
        Dispatch::Redirect { x0 } => x0,
    };
    Ok(value.into())
}

#[allow(clippy::too_many_lines)]
fn dispatch_env_inner(
    inner: &mut Inner,
    index: usize,
    ctx: &mut HostContext<'_>,
) -> Result<Dispatch, HostError> {
    let value = |v: u64| Dispatch::Value(v);
    match index {
        // GetVersion
        4 => Ok(value(u64::from(JNI_VERSION_1_6))),
        // DefineClass / reflection entry points: explicit error.
        5 | 7 | 8 | 9 | 12 => Ok(unimplemented(inner, ENV_FUNCTIONS[index])),
        // FindClass(env, name): placeholder class in the model.
        6 => {
            let Some(name) = read_cstring(ctx, ctx.arg(1)) else {
                inner.throw_model("java/lang/NoClassDefFoundError", "null class name");
                return Ok(value(0));
            };
            let class = inner.ensure_class(&name);
            Ok(value(inner.local_ref(class)))
        }
        // GetSuperclass: model hierarchy is flat under java/lang/Object.
        10 => {
            let Some(name) = inner.class_name_of(ctx.arg(1)) else {
                return Ok(value(0));
            };
            if name == "java/lang/Object" {
                Ok(value(0))
            } else {
                let class = inner.ensure_class("java/lang/Object");
                Ok(value(inner.local_ref(class)))
            }
        }
        // IsAssignableFrom: identity or java/lang/Object target only.
        11 => {
            let from = inner.class_name_of(ctx.arg(1));
            let to = inner.class_name_of(ctx.arg(2));
            let ok = match (from, to) {
                (Some(from), Some(to)) => from == to || to == "java/lang/Object",
                _ => false,
            };
            Ok(value(u64::from(ok)))
        }
        // Throw(env, throwable)
        13 => match inner.resolve(ctx.arg(1)) {
            Some(object) => {
                inner.exception = Some(object);
                Ok(value(JNI_OK))
            }
            None => Ok(value(JNI_ERR)),
        },
        // ThrowNew(env, clazz, message)
        14 => {
            let class_name = inner
                .class_name_of(ctx.arg(1))
                .unwrap_or_else(|| "java/lang/Throwable".to_owned());
            let message = read_cstring(ctx, ctx.arg(2)).unwrap_or_default();
            inner.throw_model(&class_name, &message);
            Ok(value(JNI_OK))
        }
        // ExceptionOccurred
        15 => match inner.exception {
            Some(object) => Ok(value(inner.local_ref(object))),
            None => Ok(value(0)),
        },
        // ExceptionDescribe: log and clear, per JNI semantics.
        16 => {
            if let Some(object) = inner.exception.take() {
                if let Some(obj) = inner.objects.get(&object) {
                    let message = match &obj.kind {
                        ObjectKind::Throwable { message } => message.clone(),
                        _ => String::new(),
                    };
                    inner
                        .log
                        .push(format!("exception: {}: {message}", obj.class_name));
                }
            }
            Ok(value(0))
        }
        // ExceptionClear
        17 => {
            inner.exception = None;
            Ok(value(0))
        }
        // FatalError(env, message): stop execution explicitly.
        18 => {
            let message = read_cstring(ctx, ctx.arg(1)).unwrap_or_default();
            Err(HostError::new(format!("JNI FatalError: {message}")))
        }
        // PushLocalFrame(env, capacity)
        19 => {
            inner.local_frames.push(inner.next_ref);
            Ok(value(JNI_OK))
        }
        // PopLocalFrame(env, result)
        20 => {
            let result_object = inner.resolve(ctx.arg(1));
            if let Some(marker) = inner.local_frames.pop() {
                inner
                    .refs
                    .retain(|_, (_, kind, seq)| *kind != RefKind::Local || *seq <= marker);
            }
            match result_object {
                Some(object) => Ok(value(inner.local_ref(object))),
                None => Ok(value(0)),
            }
        }
        // NewGlobalRef / NewWeakGlobalRef / NewLocalRef
        21 | 226 | 25 => {
            let kind = match index {
                21 => RefKind::Global,
                226 => RefKind::Weak,
                _ => RefKind::Local,
            };
            match inner.resolve(ctx.arg(1)) {
                Some(object) => Ok(value(inner.new_ref(object, kind))),
                None => Ok(value(0)),
            }
        }
        // DeleteGlobalRef / DeleteLocalRef / DeleteWeakGlobalRef
        22 | 23 | 227 => {
            inner.refs.remove(&ctx.arg(1));
            Ok(value(0))
        }
        // IsSameObject
        24 => {
            let a = inner.resolve(ctx.arg(1));
            let b = inner.resolve(ctx.arg(2));
            Ok(value(u64::from(a == b)))
        }
        // EnsureLocalCapacity
        26 => Ok(value(JNI_OK)),
        // AllocObject(env, clazz)
        27 => {
            let Some(class_name) = inner.class_name_of(ctx.arg(1)) else {
                return Ok(value(0));
            };
            let object = inner.new_object(&class_name, ObjectKind::Plain);
            Ok(value(inner.local_ref(object)))
        }
        // NewObject / NewObjectV / NewObjectA (env, clazz, methodID, ...)
        28..=30 => {
            let Some(class_name) = inner.class_name_of(ctx.arg(1)) else {
                return Ok(value(0));
            };
            let object = inner.new_object(&class_name, ObjectKind::Plain);
            let handle = inner.local_ref(object);
            let info = inner.method_info.get(&ctx.arg(2)).cloned();
            if let Some(info) = info {
                let key = (
                    info.class_name.clone(),
                    info.name.clone(),
                    info.signature.clone(),
                );
                if let Some(address) = inner.natives.get(&key).copied() {
                    let form = match index {
                        28 => CallForm::Variadic,
                        29 => CallForm::VaList,
                        _ => CallForm::JValueArray,
                    };
                    let types = signature_arg_types(&info.signature);
                    let args = extract_args(ctx, form, 3, &types);
                    return Ok(redirect_to_native(
                        inner,
                        ctx,
                        address,
                        handle,
                        &types,
                        &args,
                        Some(handle),
                    ));
                }
            }
            // Model constructor: object exists, no Java body ran. This is
            // documented model behaviour, not a fake ART constructor.
            Ok(value(handle))
        }
        // GetObjectClass
        31 => {
            let Some(object) = inner.resolve(ctx.arg(1)) else {
                return Ok(value(0));
            };
            let Some(class_name) = inner.objects.get(&object).map(|o| o.class_name.clone()) else {
                return Ok(value(0));
            };
            let class = inner.ensure_class(&class_name);
            Ok(value(inner.local_ref(class)))
        }
        // IsInstanceOf: exact class or java/lang/Object in the model.
        32 => {
            let object_class = inner
                .resolve(ctx.arg(1))
                .and_then(|object| inner.objects.get(&object))
                .map(|o| o.class_name.clone());
            let target = inner.class_name_of(ctx.arg(2));
            let ok = match (object_class, target) {
                (Some(object_class), Some(target)) => {
                    object_class == target || target == "java/lang/Object"
                }
                (None, _) => ctx.arg(1) == 0,
                _ => false,
            };
            Ok(value(u64::from(ok)))
        }
        // GetMethodID / GetStaticMethodID (env, clazz, name, sig)
        33 | 113 => {
            let Some(class_name) = inner.class_name_of(ctx.arg(1)) else {
                return Ok(value(0));
            };
            let (Some(name), Some(signature)) =
                (read_cstring(ctx, ctx.arg(2)), read_cstring(ctx, ctx.arg(3)))
            else {
                return Ok(value(0));
            };
            if !is_valid_signature(&signature) {
                inner.throw_model("java/lang/NoSuchMethodError", &signature);
                return Ok(value(0));
            }
            Ok(value(inner.method_id(
                &class_name,
                &name,
                &signature,
                index == 113,
            )))
        }
        // Call<Type>Method[V|A] (env, obj, methodID, ...)
        34..=63 => {
            let form = match (index - 34) % 3 {
                0 => CallForm::Variadic,
                1 => CallForm::VaList,
                _ => CallForm::JValueArray,
            };
            Ok(call_method(inner, ctx, ctx.arg(1), ctx.arg(2), form, 3))
        }
        // CallNonvirtual<Type>Method[V|A] (env, obj, clazz, methodID, ...)
        64..=93 => {
            let form = match (index - 64) % 3 {
                0 => CallForm::Variadic,
                1 => CallForm::VaList,
                _ => CallForm::JValueArray,
            };
            Ok(call_method(inner, ctx, ctx.arg(1), ctx.arg(3), form, 4))
        }
        // GetFieldID / GetStaticFieldID (env, clazz, name, sig)
        94 | 144 => {
            let Some(class_name) = inner.class_name_of(ctx.arg(1)) else {
                return Ok(value(0));
            };
            let (Some(name), Some(signature)) =
                (read_cstring(ctx, ctx.arg(2)), read_cstring(ctx, ctx.arg(3)))
            else {
                return Ok(value(0));
            };
            Ok(value(inner.field_id(
                &class_name,
                &name,
                &signature,
                index == 144,
            )))
        }
        // Get<Type>Field (env, obj, fieldID); type order Object..Double.
        95..=103 => {
            let field = ctx.arg(2);
            let stored = inner
                .resolve(ctx.arg(1))
                .and_then(|object| inner.objects.get(&object))
                .and_then(|object| object.fields.get(&field).copied())
                .unwrap_or(0);
            if index == 102 || index == 103 {
                ctx.cpu.v[0] = u128::from(stored);
            }
            Ok(value(stored))
        }
        // Set<Type>Field (env, obj, fieldID, value); float/double in v0.
        104..=112 => {
            let field = ctx.arg(2);
            let stored = if index == 111 || index == 112 {
                ctx.cpu.v[0] as u64
            } else {
                ctx.arg(3)
            };
            if let Some(object) = inner.resolve(ctx.arg(1)) {
                if let Some(object) = inner.objects.get_mut(&object) {
                    object.fields.insert(field, stored);
                }
            }
            Ok(value(0))
        }
        // CallStatic<Type>Method[V|A] (env, clazz, methodID, ...)
        114..=143 => {
            let form = match (index - 114) % 3 {
                0 => CallForm::Variadic,
                1 => CallForm::VaList,
                _ => CallForm::JValueArray,
            };
            Ok(call_method(inner, ctx, ctx.arg(1), ctx.arg(2), form, 3))
        }
        // GetStatic<Type>Field (env, clazz, fieldID)
        145..=153 => {
            let stored = inner.static_fields.get(&ctx.arg(2)).copied().unwrap_or(0);
            if index == 152 || index == 153 {
                ctx.cpu.v[0] = u128::from(stored);
            }
            Ok(value(stored))
        }
        // SetStatic<Type>Field (env, clazz, fieldID, value)
        154..=162 => {
            let stored = if index == 161 || index == 162 {
                ctx.cpu.v[0] as u64
            } else {
                ctx.arg(3)
            };
            inner.static_fields.insert(ctx.arg(2), stored);
            Ok(value(0))
        }
        _ => dispatch_env_rest(inner, index, ctx),
    }
}

fn string_of(inner: &Inner, handle: u64) -> Option<String> {
    let object = inner.resolve(handle)?;
    match &inner.objects.get(&object)?.kind {
        ObjectKind::Str(value) => Some(value.clone()),
        _ => None,
    }
}

fn make_string(inner: &mut Inner, text: String) -> u64 {
    let object = inner.new_object("java/lang/String", ObjectKind::Str(text));
    inner.local_ref(object)
}

#[allow(clippy::too_many_lines, clippy::unnecessary_wraps)]
fn dispatch_env_rest(
    inner: &mut Inner,
    index: usize,
    ctx: &mut HostContext<'_>,
) -> Result<Dispatch, HostError> {
    let value = |v: u64| Dispatch::Value(v);
    match index {
        // NewString(env, utf16 chars, length)
        163 => {
            let length = ctx.arg(2) as usize;
            let mut units = Vec::with_capacity(length);
            for i in 0..length {
                let unit = ctx
                    .memory
                    .read_int(ctx.arg(1) + (i as u64) * 2, 2)
                    .unwrap_or(0) as u16;
                units.push(unit);
            }
            Ok(value(make_string(inner, String::from_utf16_lossy(&units))))
        }
        // GetStringLength (UTF-16 code units)
        164 => match string_of(inner, ctx.arg(1)) {
            Some(text) => Ok(value(text.encode_utf16().count() as u64)),
            None => Ok(value(0)),
        },
        // GetStringChars / GetStringCritical (env, string, isCopy)
        165 | 224 => {
            let Some(text) = string_of(inner, ctx.arg(1)) else {
                return Ok(value(0));
            };
            let mut bytes = Vec::new();
            for unit in text.encode_utf16().chain(std::iter::once(0)) {
                bytes.extend_from_slice(&unit.to_le_bytes());
            }
            let address = guest_buffer(ctx, &bytes);
            if address != 0 {
                if let Some(object) = inner.resolve(ctx.arg(1)) {
                    inner.borrowed.insert(address, object);
                }
                if ctx.arg(2) != 0 {
                    let _ = ctx.memory.write_int(ctx.arg(2), 1, 1);
                }
            }
            Ok(value(address))
        }
        // ReleaseStringChars / ReleaseStringCritical / ReleaseStringUTFChars
        166 | 225 | 170 => {
            let address = ctx.arg(2);
            inner.borrowed.remove(&address);
            ctx.heap.free(address);
            Ok(value(0))
        }
        // NewStringUTF(env, modified utf8)
        167 => {
            let Some(text) = read_cstring(ctx, ctx.arg(1)) else {
                return Ok(value(0));
            };
            Ok(value(make_string(inner, text)))
        }
        // GetStringUTFLength (modified UTF-8 bytes; NUL would be 2)
        168 => match string_of(inner, ctx.arg(1)) {
            Some(text) => Ok(value(
                text.bytes()
                    .map(|b| if b == 0 { 2 } else { 1 })
                    .sum::<usize>() as u64,
            )),
            None => Ok(value(0)),
        },
        // GetStringUTFChars(env, string, isCopy)
        169 => {
            let Some(text) = string_of(inner, ctx.arg(1)) else {
                return Ok(value(0));
            };
            let mut bytes = text.into_bytes();
            bytes.push(0);
            let address = guest_buffer(ctx, &bytes);
            if address != 0 {
                if let Some(object) = inner.resolve(ctx.arg(1)) {
                    inner.borrowed.insert(address, object);
                }
                if ctx.arg(2) != 0 {
                    let _ = ctx.memory.write_int(ctx.arg(2), 1, 1);
                }
            }
            Ok(value(address))
        }
        // GetArrayLength
        171 => {
            let length = inner
                .resolve(ctx.arg(1))
                .and_then(|object| inner.objects.get(&object))
                .map_or(0, |object| match &object.kind {
                    ObjectKind::ObjectArray { elements } => elements.len(),
                    ObjectKind::PrimArray { element_size, data } => {
                        data.len() / (*element_size).max(1)
                    }
                    _ => 0,
                });
            Ok(value(length as u64))
        }
        // NewObjectArray(env, length, elementClass, initialElement)
        172 => {
            let length = ctx.arg(1) as usize;
            let element_class = inner
                .class_name_of(ctx.arg(2))
                .unwrap_or_else(|| "java/lang/Object".to_owned());
            let initial = ctx.arg(3);
            let object = inner.new_object(
                &format!("[L{element_class};"),
                ObjectKind::ObjectArray {
                    elements: vec![initial; length],
                },
            );
            Ok(value(inner.local_ref(object)))
        }
        // GetObjectArrayElement(env, array, index)
        173 => {
            let element = inner
                .resolve(ctx.arg(1))
                .and_then(|object| inner.objects.get(&object))
                .and_then(|object| match &object.kind {
                    ObjectKind::ObjectArray { elements } => {
                        elements.get(ctx.arg(2) as usize).copied()
                    }
                    _ => None,
                });
            if let Some(handle) = element {
                Ok(value(handle))
            } else {
                inner.throw_model(
                    "java/lang/ArrayIndexOutOfBoundsException",
                    &format!("index {}", ctx.arg(2)),
                );
                Ok(value(0))
            }
        }
        // SetObjectArrayElement(env, array, index, value)
        174 => {
            let index_at = ctx.arg(2) as usize;
            let stored = ctx.arg(3);
            let mut ok = false;
            if let Some(object) = inner.resolve(ctx.arg(1)) {
                if let Some(object) = inner.objects.get_mut(&object) {
                    if let ObjectKind::ObjectArray { elements } = &mut object.kind {
                        if let Some(slot) = elements.get_mut(index_at) {
                            *slot = stored;
                            ok = true;
                        }
                    }
                }
            }
            if !ok {
                inner.throw_model(
                    "java/lang/ArrayIndexOutOfBoundsException",
                    &format!("index {index_at}"),
                );
            }
            Ok(value(0))
        }
        // New<Primitive>Array(env, length)
        175..=182 => {
            let kind_index = index - 175;
            let element_size = prim_element_size(kind_index);
            let length = ctx.arg(1) as usize;
            let object = inner.new_object(
                prim_class_name(kind_index),
                ObjectKind::PrimArray {
                    element_size,
                    data: vec![0u8; length * element_size],
                },
            );
            Ok(value(inner.local_ref(object)))
        }
        // Get<Primitive>ArrayElements / GetPrimitiveArrayCritical
        183..=190 | 222 => {
            let data = inner
                .resolve(ctx.arg(1))
                .and_then(|object| inner.objects.get(&object))
                .and_then(|object| match &object.kind {
                    ObjectKind::PrimArray { data, .. } => Some(data.clone()),
                    _ => None,
                });
            let Some(data) = data else {
                return Ok(value(0));
            };
            let address = guest_buffer(ctx, &data);
            if address != 0 {
                if let Some(object) = inner.resolve(ctx.arg(1)) {
                    inner.borrowed.insert(address, object);
                }
                if index != 222 && ctx.arg(2) != 0 {
                    let _ = ctx.memory.write_int(ctx.arg(2), 1, 1);
                }
            }
            Ok(value(address))
        }
        // Release<Primitive>ArrayElements(env, array, elems, mode) and
        // ReleasePrimitiveArrayCritical(env, array, elems, mode).
        191..=198 | 223 => {
            let address = ctx.arg(2);
            let mode = ctx.arg(3) as i32;
            if mode != 2 {
                // Not JNI_ABORT: copy back into the model array.
                if let Some(object_id) = inner.borrowed.get(&address).copied() {
                    let length = inner
                        .objects
                        .get(&object_id)
                        .and_then(|object| match &object.kind {
                            ObjectKind::PrimArray { data, .. } => Some(data.len()),
                            _ => None,
                        })
                        .unwrap_or(0);
                    if let Ok(bytes) = ctx.read_bytes(address, length) {
                        if let Some(object) = inner.objects.get_mut(&object_id) {
                            if let ObjectKind::PrimArray { data, .. } = &mut object.kind {
                                data.copy_from_slice(&bytes);
                            }
                        }
                    }
                }
            }
            if mode != 1 {
                // Not JNI_COMMIT: release the buffer.
                inner.borrowed.remove(&address);
                ctx.heap.free(address);
            }
            Ok(value(0))
        }
        // Get<Primitive>ArrayRegion(env, array, start, length, buffer)
        199..=206 => {
            let element_size = prim_element_size(index - 199);
            let start = ctx.arg(2) as usize;
            let length = ctx.arg(3) as usize;
            let slice = inner
                .resolve(ctx.arg(1))
                .and_then(|object| inner.objects.get(&object))
                .and_then(|object| match &object.kind {
                    ObjectKind::PrimArray { data, .. } => data
                        .get(start * element_size..(start + length) * element_size)
                        .map(<[u8]>::to_vec),
                    _ => None,
                });
            match slice {
                Some(bytes) => {
                    let _ = ctx.write_bytes(ctx.arg(4), &bytes);
                }
                None => inner.throw_model(
                    "java/lang/ArrayIndexOutOfBoundsException",
                    &format!("start {start} length {length}"),
                ),
            }
            Ok(value(0))
        }
        // Set<Primitive>ArrayRegion(env, array, start, length, buffer)
        207..=214 => {
            let element_size = prim_element_size(index - 207);
            let start = ctx.arg(2) as usize;
            let length = ctx.arg(3) as usize;
            let bytes = ctx
                .read_bytes(ctx.arg(4), length * element_size)
                .unwrap_or_default();
            let mut ok = false;
            if let Some(object) = inner.resolve(ctx.arg(1)) {
                if let Some(object) = inner.objects.get_mut(&object) {
                    if let ObjectKind::PrimArray { data, .. } = &mut object.kind {
                        if let Some(slot) =
                            data.get_mut(start * element_size..(start + length) * element_size)
                        {
                            slot.copy_from_slice(&bytes);
                            ok = true;
                        }
                    }
                }
            }
            if !ok {
                inner.throw_model(
                    "java/lang/ArrayIndexOutOfBoundsException",
                    &format!("start {start} length {length}"),
                );
            }
            Ok(value(0))
        }
        // RegisterNatives(env, clazz, methods, count)
        215 => {
            let Some(class_name) = inner.class_name_of(ctx.arg(1)) else {
                return Ok(value(JNI_ERR));
            };
            let methods = ctx.arg(2);
            let count = ctx.arg(3) as usize;
            for i in 0..count {
                let entry = methods + (i as u64) * 24;
                let name_ptr = read_u64(ctx, entry);
                let signature_ptr = read_u64(ctx, entry + 8);
                let fn_ptr = read_u64(ctx, entry + 16);
                let (Some(name), Some(signature)) = (
                    read_cstring(ctx, name_ptr),
                    read_cstring(ctx, signature_ptr),
                ) else {
                    return Ok(value(JNI_ERR));
                };
                if !is_valid_signature(&signature) || fn_ptr == 0 {
                    inner.log.push(format!(
                        "RegisterNatives refused {class_name}.{name}{signature} (bad signature or null fn)"
                    ));
                    return Ok(value(JNI_ERR));
                }
                inner
                    .natives
                    .insert((class_name.clone(), name, signature), fn_ptr);
            }
            Ok(value(JNI_OK))
        }
        // UnregisterNatives(env, clazz)
        216 => {
            let Some(class_name) = inner.class_name_of(ctx.arg(1)) else {
                return Ok(value(JNI_ERR));
            };
            inner
                .natives
                .retain(|(class, _, _), _| *class != class_name);
            Ok(value(JNI_OK))
        }
        // MonitorEnter / MonitorExit: counted model monitors.
        217 | 218 => {
            let Some(object) = inner.resolve(ctx.arg(1)) else {
                return Ok(value(JNI_ERR));
            };
            let count = inner.monitors.entry(object).or_insert(0);
            if index == 217 {
                *count += 1;
                Ok(value(JNI_OK))
            } else if *count > 0 {
                *count -= 1;
                Ok(value(JNI_OK))
            } else {
                inner
                    .log
                    .push("MonitorExit without matching MonitorEnter".to_owned());
                Ok(value(JNI_ERR))
            }
        }
        // GetJavaVM(env, out)
        219 => {
            write_u64(ctx, ctx.arg(1), JNI_VM_ADDRESS);
            Ok(value(JNI_OK))
        }
        // GetStringRegion(env, string, start, length, utf16 buffer)
        220 => {
            let Some(text) = string_of(inner, ctx.arg(1)) else {
                return Ok(value(0));
            };
            let units: Vec<u16> = text.encode_utf16().collect();
            let start = ctx.arg(2) as usize;
            let length = ctx.arg(3) as usize;
            match units.get(start..start + length) {
                Some(slice) => {
                    let mut bytes = Vec::new();
                    for unit in slice {
                        bytes.extend_from_slice(&unit.to_le_bytes());
                    }
                    let _ = ctx.write_bytes(ctx.arg(4), &bytes);
                }
                None => inner.throw_model(
                    "java/lang/StringIndexOutOfBoundsException",
                    &format!("start {start} length {length}"),
                ),
            }
            Ok(value(0))
        }
        // GetStringUTFRegion(env, string, start, length, utf8 buffer)
        221 => {
            let Some(text) = string_of(inner, ctx.arg(1)) else {
                return Ok(value(0));
            };
            let units: Vec<u16> = text.encode_utf16().collect();
            let start = ctx.arg(2) as usize;
            let length = ctx.arg(3) as usize;
            match units.get(start..start + length) {
                Some(slice) => {
                    let bytes = String::from_utf16_lossy(slice).into_bytes();
                    let _ = ctx.write_bytes(ctx.arg(4), &bytes);
                }
                None => inner.throw_model(
                    "java/lang/StringIndexOutOfBoundsException",
                    &format!("start {start} length {length}"),
                ),
            }
            Ok(value(0))
        }
        // ExceptionCheck
        228 => Ok(value(u64::from(inner.exception.is_some()))),
        // NewDirectByteBuffer(env, address, capacity)
        229 => {
            let object = inner.new_object(
                "java/nio/ByteBuffer",
                ObjectKind::DirectBuffer {
                    address: ctx.arg(1),
                    capacity: ctx.arg(2),
                },
            );
            Ok(value(inner.local_ref(object)))
        }
        // GetDirectBufferAddress / GetDirectBufferCapacity
        230 | 231 => {
            let found = inner
                .resolve(ctx.arg(1))
                .and_then(|object| inner.objects.get(&object))
                .and_then(|object| match &object.kind {
                    ObjectKind::DirectBuffer { address, capacity } => {
                        Some(if index == 230 { *address } else { *capacity })
                    }
                    _ => None,
                });
            Ok(value(found.unwrap_or(0)))
        }
        // GetObjectRefType: 1 local, 2 global, 3 weak, 0 invalid.
        232 => {
            let kind = inner.refs.get(&ctx.arg(1)).map(|(_, kind, _)| match kind {
                RefKind::Local => 1,
                RefKind::Global => 2,
                RefKind::Weak => 3,
            });
            Ok(value(kind.unwrap_or(0)))
        }
        _ => Ok(unimplemented(
            inner,
            ENV_FUNCTIONS.get(index).copied().unwrap_or("<env>"),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::GuestProcess;
    use crate::host::HostBridge;

    // Synthetic AArch64 ET_DYN ELF (file offset == vaddr):
    //   RX 0x0000..0x1000 code, RW 0x1000..0x2000 (JNINativeMethod table
    //   at 0x1000, strings at 0x1100, dynstr/dynsym/hash/rela/dynamic
    //   from 0x1400). Encodings assembled with clang --target=aarch64.
    //   0x100 JNI_OnLoad: GetEnv, FindClass, RegisterNatives(2), GetVersion
    //   0x180 native_len: NewStringUTF("hello jni"), GetStringUTFLength
    //   0x1c0 native_chars: NewStringUTF + GetStringUTFChars, packs "hell"
    //   0x240 call_define: DefineClass (unimplemented) -> returns NULL
    //   0x280 call_native_via_jni: FindClass/GetMethodID/AllocObject/
    //         CallIntMethod into the registered native
    const JNI_ON_LOAD: u64 = 0x100;
    const NATIVE_LEN: u64 = 0x180;
    const NATIVE_CHARS: u64 = 0x1c0;
    const CALL_DEFINE: u64 = 0x240;
    const CALL_VIA_JNI: u64 = 0x280;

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

    fn build_elf() -> Vec<u8> {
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
        phdr(&mut buf, 2, 2, 6, 0x1c00, 10 * 16);

        let code = |buf: &mut [u8], at: u64, insns: &[u32]| {
            for (i, insn) in insns.iter().enumerate() {
                put_u32(buf, at as usize + i * 4, *insn);
            }
        };
        // JNI_OnLoad (see header comment; table offsets are slot*8:
        // GetEnv=48, FindClass=48, RegisterNatives=1720, GetVersion=32).
        code(
            &mut buf,
            JNI_ON_LOAD,
            &[
                0xa9bd7bf3, 0xa90157f4, 0xaa0003f3, 0xf9400010, 0xf9401a10, 0x910083e1, 0xd28000c2,
                0xf2a00022, 0xd63f0200, 0xf94013f4, 0xaa1403e0, 0xb0000001, 0x91040021, 0xf9400290,
                0xf9401a10, 0xd63f0200, 0xaa0003f5, 0xaa1403e0, 0xaa1503e1, 0xb0000002, 0xd2800043,
                0xf9400290, 0xf9435e10, 0xd63f0200, 0xaa1403e0, 0xf9400290, 0xf9401210, 0xd63f0200,
                0xa94157f4, 0xa8c37bf3, 0xd65f03c0,
            ],
        );
        // native_len: NewStringUTF=1336, GetStringUTFLength=1344.
        code(
            &mut buf,
            NATIVE_LEN,
            &[
                0xa9bf7bf3, 0xaa0003f3, 0xb0000001, 0x91058021, 0xf9400270, 0xf9429e10, 0xaa1303e0,
                0xd63f0200, 0xaa0003e1, 0xaa1303e0, 0xf9400270, 0xf942a210, 0xd63f0200, 0xa8c17bf3,
                0xd65f03c0,
            ],
        );
        // native_chars: NewStringUTF=1336, GetStringUTFChars=1352.
        code(
            &mut buf,
            NATIVE_CHARS,
            &[
                0xa9be7bf3, 0xa90157f4, 0xaa0003f4, 0xb0000001, 0x91058021, 0xf9400290, 0xf9429e10,
                0xaa1403e0, 0xd63f0200, 0xaa0003e1, 0xd2800002, 0xaa1403e0, 0xf9400290, 0xf942a610,
                0xd63f0200, 0xaa0003f3, 0x39400260, 0x39400661, 0x2a012000, 0x39400a61, 0x2a014000,
                0x39400e61, 0x2a016000, 0xa94157f4, 0xa8c27bf3, 0xd65f03c0,
            ],
        );
        // call_define: DefineClass slot 5, offset 40.
        code(
            &mut buf,
            CALL_DEFINE,
            &[
                0xa9bf7bf3, 0xaa0003f3, 0xb0000001, 0x91060021, 0xd2800002, 0xd2800003, 0xd2800004,
                0xf9400270, 0xf9401610, 0xaa1303e0, 0xd63f0200, 0xa8c17bf3, 0xd65f03c0,
            ],
        );
        // call_native_via_jni: FindClass=48, GetMethodID=264,
        // AllocObject=216, CallIntMethod=392.
        code(
            &mut buf,
            CALL_VIA_JNI,
            &[
                0xa9bd7bf3, 0xa90157f4, 0xf90013f6, 0xaa0003f3, 0xb0000001, 0x91040021, 0xf9400270,
                0xf9401a10, 0xaa1303e0, 0xd63f0200, 0xaa0003f4, 0xaa1403e1, 0xb0000002, 0x91048042,
                0xb0000003, 0x9104c063, 0xf9400270, 0xf9408610, 0xaa1303e0, 0xd63f0200, 0xaa0003f5,
                0xaa1403e1, 0xf9400270, 0xf9406e10, 0xaa1303e0, 0xd63f0200, 0xaa0003f6, 0xaa1603e1,
                0xaa1503e2, 0xf9400270, 0xf940c610, 0xaa1303e0, 0xd63f0200, 0xf94013f6, 0xa94157f4,
                0xa8c37bf3, 0xd65f03c0,
            ],
        );

        // Strings in RW.
        buf[0x1100..0x1110].copy_from_slice(b"com/example/Foo\0");
        buf[0x1120..0x1124].copy_from_slice(b"len\0");
        buf[0x1130..0x1134].copy_from_slice(b"()I\0");
        buf[0x1140..0x1146].copy_from_slice(b"chars\0");
        buf[0x1160..0x116a].copy_from_slice(b"hello jni\0");
        buf[0x1180..0x1184].copy_from_slice(b"Foo\0");

        // dynstr/dynsym with defined symbols, hash, RELATIVE relocs for
        // the JNINativeMethod table pointers, dynamic.
        let symbols: [(&str, u64); 3] = [
            ("JNI_OnLoad", JNI_ON_LOAD),
            ("native_len", NATIVE_LEN),
            ("native_chars", NATIVE_CHARS),
        ];
        let mut dynstr = vec![0u8];
        let mut name_offsets = Vec::new();
        for (name, _) in &symbols {
            name_offsets.push(dynstr.len() as u32);
            dynstr.extend_from_slice(name.as_bytes());
            dynstr.push(0);
        }
        let strtab = 0x1400usize;
        buf[strtab..strtab + dynstr.len()].copy_from_slice(&dynstr);
        let symtab = 0x1500usize;
        for (i, ((_, value), name_offset)) in symbols.iter().zip(&name_offsets).enumerate() {
            let at = symtab + (i + 1) * 24;
            put_u32(&mut buf, at, *name_offset);
            buf[at + 4] = 0x12; // GLOBAL FUNC
            put_u16(&mut buf, at + 6, 1); // shndx
            put_u64(&mut buf, at + 8, *value);
        }
        let hash = 0x1700usize;
        put_u32(&mut buf, hash, 1);
        put_u32(&mut buf, hash + 4, (symbols.len() + 1) as u32);
        // JNINativeMethod[2] at 0x1000: {name, signature, fnPtr} each,
        // all fixed up by R_AARCH64_RELATIVE (1027).
        let rela = 0x1800usize;
        let fixups: [(u64, i64); 6] = [
            (0x1000, 0x1120),
            (0x1008, 0x1130),
            (0x1010, NATIVE_LEN as i64),
            (0x1018, 0x1140),
            (0x1020, 0x1130),
            (0x1028, NATIVE_CHARS as i64),
        ];
        for (i, (offset, addend)) in fixups.iter().enumerate() {
            let at = rela + i * 24;
            put_u64(&mut buf, at, *offset);
            put_u64(&mut buf, at + 8, 0x403); // RELATIVE, symbol 0
            put_i64(&mut buf, at + 16, *addend);
        }
        let dynamic: [(i64, u64); 10] = [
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
        ];
        for (i, (tag, value)) in dynamic.iter().enumerate() {
            put_i64(&mut buf, 0x1c00 + i * 16, *tag);
            put_u64(&mut buf, 0x1c00 + i * 16 + 8, *value);
        }
        buf
    }

    fn load_and_attach() -> (GuestProcess, JniBridge) {
        let elf = build_elf();
        let mut process = GuestProcess::load_with_bridge(
            &elf,
            HostBridge::with_bionic_defaults_and_heap(1024 * 1024),
        )
        .expect("guest ELF loads");
        let jni = JniBridge::attach(&mut process).expect("JNI bridge attaches");
        (process, jni)
    }

    #[test]
    fn jni_onload_registers_natives_and_reports_version() {
        let (mut process, jni) = load_and_attach();
        let version = jni
            .call_jni_onload(&mut process, None, 100_000)
            .expect("JNI_OnLoad runs");
        assert_eq!(version, 0x0001_0006);
        let natives = jni.registered_natives();
        assert_eq!(natives.len(), 2);
        assert_eq!(natives[0].class_name, "com/example/Foo");
        assert_eq!(natives[0].name, "chars");
        assert_eq!(natives[1].name, "len");
        assert_eq!(natives[1].signature, "()I");
        assert!(natives.iter().all(|n| n.address != 0));
    }

    #[test]
    fn get_env_accepts_supported_versions_and_rejects_others_without_output() {
        let (mut process, _jni) = load_and_attach();
        let out = process.config().load_base + 0x1200;
        process
            .interpreter_mut()
            .memory
            .write_int(out, 8, 0xfeed_face)
            .expect("seed output");
        let stub = process
            .bridge()
            .unwrap()
            .stub_address("__jni_vm_6_GetEnv")
            .expect("GetEnv stub registered");
        for version in [u64::from(JNI_VERSION_1_6), u64::from(JNI_VERSION_1_8)] {
            assert_eq!(
                process.call(stub, [JNI_VM_ADDRESS, out, version, 0, 0, 0, 0, 0], 10_000),
                CallOutcome::Returned(JNI_OK)
            );
            assert_eq!(process.read_u64(out).unwrap(), JNI_ENV_ADDRESS);
            process
                .interpreter_mut()
                .memory
                .write_int(out, 8, 0xfeed_face)
                .unwrap();
        }
        assert_eq!(
            process.call(
                stub,
                [JNI_VM_ADDRESS, out, 0x0001_0007, 0, 0, 0, 0, 0],
                10_000
            ),
            CallOutcome::Returned(JNI_EVERSION)
        );
        assert_eq!(process.read_u64(out).unwrap(), 0xfeed_face);
    }

    #[test]
    fn host_calls_registered_native_using_strings() {
        let (mut process, jni) = load_and_attach();
        jni.call_jni_onload(&mut process, None, 100_000)
            .expect("JNI_OnLoad runs");
        let length = jni
            .call_native(
                &mut process,
                "com/example/Foo",
                "len",
                "()I",
                0,
                &[],
                100_000,
            )
            .expect("native len runs");
        assert_eq!(
            length,
            9,
            "log={:?} unimpl={:?} exc={}",
            jni.log(),
            jni.unimplemented_calls(),
            jni.exception_pending()
        );
        let packed = jni
            .call_native(
                &mut process,
                "com/example/Foo",
                "chars",
                "()I",
                0,
                &[],
                100_000,
            )
            .expect("native chars runs");
        // GetStringUTFChars bytes "hell" packed little-endian.
        assert_eq!(packed, u64::from(u32::from_le_bytes(*b"hell")));
    }

    #[test]
    fn guest_call_int_method_reaches_registered_native() {
        let (mut process, jni) = load_and_attach();
        jni.call_jni_onload(&mut process, None, 100_000)
            .expect("JNI_OnLoad runs");
        let base = process.config().load_base;
        let mut args = [0u64; 8];
        args[0] = jni.env_address();
        let outcome = process.call(base + CALL_VIA_JNI, args, 100_000);
        assert_eq!(outcome, CallOutcome::Returned(9));
    }

    #[test]
    fn unimplemented_jni_function_fails_explicitly() {
        let (mut process, jni) = load_and_attach();
        let base = process.config().load_base;
        let mut args = [0u64; 8];
        args[0] = jni.env_address();
        let outcome = process.call(base + CALL_DEFINE, args, 100_000);
        // DefineClass returns NULL, not a fake class.
        assert_eq!(outcome, CallOutcome::Returned(0));
        assert_eq!(jni.unimplemented_calls(), vec!["DefineClass".to_owned()]);
    }

    #[test]
    fn signature_arg_types_parse() {
        assert_eq!(signature_arg_types("()I"), Vec::<char>::new());
        assert_eq!(
            signature_arg_types("(ILjava/lang/String;[BDF)V"),
            vec!['I', 'L', 'L', 'D', 'F']
        );
        assert_eq!(signature_arg_types("([[I)J"), vec!['L']);
    }
}
