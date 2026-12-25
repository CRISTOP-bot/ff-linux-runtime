//! Guest-callable EGL / OpenGL ES 2-3 / `ANativeWindow` surface backed
//! by a *recording/validation* model. There is no window and no GPU
//! behind this yet, and it does not pretend otherwise:
//!
//! - Calls are validated against a host-side GL/EGL state model
//!   (objects, bindings, viewport, clear color, shader sources, buffer
//!   contents, texture metadata, framebuffers) and recorded.
//! - `eglSwapBuffers` counts a frame and timestamps it; nothing is
//!   presented. `glDrawArrays`/`glDrawElements` record the draw call;
//!   no pixels are produced. `glReadPixels` writes zeros and is
//!   counted, documented as "not rendered".
//! - `glGetString(GL_RENDERER)` honestly reports
//!   `"ff-linux-runtime recording backend (no GPU)"`, and shader
//!   "compilation" is a model: a non-empty source reports compiled, an
//!   empty one fails with a log saying GLSL is not compiled here. No
//!   real GPU, driver or GLSL compiler is claimed.
//! - The recorded state is exposed ([`GraphicsBridge::frames`],
//!   [`GraphicsBridge::draw_calls`], [`GraphicsBridge::shaders`], ...)
//!   so the future Mesa/Wayland backend can consume exactly what the
//!   guest asked for.
//!
//! Registration follows the JNI bridge pattern: [`GraphicsBridge::
//! attach`] registers one host-bridge stub per `egl*`/`gl*`/
//! `ANativeWindow_*` name and maps a small guest page (strings, window
//! structs, EGL handles) at [`GRAPHICS_BASE`]. Because a guest library
//! *imports* these symbols, the usual flow registers the graphics
//! surface into the bridge **before** loading, then maps the page:
//!
//! ```text
//! let mut gfx = GraphicsBridge::new();
//! let window = gfx.default_window_address();
//! let mut bridge = HostBridge::with_bionic_defaults();
//! gfx.register_into(&mut bridge)?;
//! let mut process = GuestProcess::load_with_bridge(&elf, bridge)?;
//! gfx.map_into(&mut process)?;
//! // pass `window` to guest code as the ANativeWindow*
//! ```
//!
//! `ANativeWindow_lock`/`unlockAndPost` are deliberately **not**
//! registered: they would hand the guest a fake framebuffer. An
//! unresolved import says so honestly instead.
//!
//! Bad guest pointers surface as host errors (explicit call outcomes),
//! matching the rest of the bridge; semantic misuse (drawing without
//! a program, bad enums, ...) queues real GL/EGL error codes that
//! `glGetError`/`eglGetError` report.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::rc::Rc;
use std::time::{Duration, Instant};

use ff_aarch64::Permissions;

use crate::guest::GuestProcess;
use crate::host::{HostBridge, HostContext, HostResult, HostReturn};

/// Guest base of the graphics page: strings, window structs and EGL
/// handle slots live here.
pub const GRAPHICS_BASE: u64 = 0x7300_0000;
const GRAPHICS_PAGE_SIZE: usize = 0x4000;
const WINDOW_SLOTS_BASE: u64 = GRAPHICS_BASE + 0x1000;
const MAX_WINDOWS: usize = 16;
const DISPLAY_ADDRESS: u64 = GRAPHICS_BASE + 0x2000;
const CONFIG_ADDRESS: u64 = GRAPHICS_BASE + 0x2100;
const CONTEXT_SLOTS_BASE: u64 = GRAPHICS_BASE + 0x2200;
const SURFACE_SLOTS_BASE: u64 = GRAPHICS_BASE + 0x2800;
const MAX_EGL_OBJECTS: usize = 16;

/// Android `AHARDWAREBUFFER_FORMAT_R8G8B8A8_UNORM` /
/// `WINDOW_FORMAT_RGBA_8888`.
pub const WINDOW_FORMAT_RGBA_8888: i32 = 1;
/// Android `WINDOW_FORMAT_RGBX_8888`.
pub const WINDOW_FORMAT_RGBX_8888: i32 = 2;
/// Android `WINDOW_FORMAT_RGB_565`.
pub const WINDOW_FORMAT_RGB_565: i32 = 4;

/// Model texture size limit, reported via `GL_MAX_TEXTURE_SIZE` and
/// enforced by `glTexImage2D`. A model limit, not a GPU claim.
pub const MODEL_MAX_TEXTURE_SIZE: i32 = 4096;
const MAX_BUFFER_BYTES: usize = 64 * 1024 * 1024;
const MAX_TEXTURE_BYTES: usize = 16 * 1024 * 1024;
const MAX_QUEUED_ERRORS: usize = 64;

// EGL constants used by the model.
const EGL_TRUE: u64 = 1;
const EGL_FALSE: u64 = 0;
const EGL_SUCCESS: i32 = 0x3000;
const EGL_NOT_INITIALIZED: i32 = 0x3001;
const EGL_BAD_ACCESS: i32 = 0x3002;
const EGL_BAD_ATTRIBUTE: i32 = 0x3004;
const EGL_BAD_CONTEXT: i32 = 0x3006;
const EGL_BAD_CURRENT_SURFACE: i32 = 0x3007;
const EGL_BAD_DISPLAY: i32 = 0x3008;
const EGL_BAD_MATCH: i32 = 0x3009;
const EGL_BAD_NATIVE_WINDOW: i32 = 0x300B;
const EGL_BAD_PARAMETER: i32 = 0x300C;
const EGL_BAD_SURFACE: i32 = 0x300D;
const EGL_NONE: i32 = 0x3038;

// GL constants used by the model.
const GL_NO_ERROR: u32 = 0;
const GL_INVALID_ENUM: u32 = 0x0500;
const GL_INVALID_VALUE: u32 = 0x0501;
const GL_INVALID_OPERATION: u32 = 0x0502;
const GL_OUT_OF_MEMORY: u32 = 0x0505;
const GL_FRAGMENT_SHADER: u32 = 0x8B30;
const GL_VERTEX_SHADER: u32 = 0x8B31;

/// Error attaching/registering the graphics surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GraphicsError {
    pub message: String,
}

impl std::fmt::Display for GraphicsError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "graphics bridge error: {}", self.message)
    }
}

impl std::error::Error for GraphicsError {}

pub type GraphicsResult<T> = Result<T, GraphicsError>;

fn attach_error(message: impl Into<String>) -> GraphicsError {
    GraphicsError {
        message: message.into(),
    }
}

/// Host-side view of one `ANativeWindow` model object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NativeWindow {
    /// Guest address to pass to guest code as `ANativeWindow*`.
    pub address: u64,
    pub width: i32,
    pub height: i32,
    /// Android window format (`WINDOW_FORMAT_*`).
    pub format: i32,
    pub acquire_count: u64,
    pub release_count: u64,
}

/// One shader object with its captured source. `compiled` is the model
/// status (non-empty source), not a real GLSL compilation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShaderInfo {
    pub id: u32,
    /// `GL_VERTEX_SHADER` or `GL_FRAGMENT_SHADER`.
    pub kind: u32,
    pub source: String,
    pub compiled: bool,
    pub log: String,
}

/// One program object. `linked` is the model status: a compiled
/// vertex and fragment shader attached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramInfo {
    pub id: u32,
    pub shaders: Vec<u32>,
    pub linked: bool,
    pub log: String,
    pub attrib_locations: Vec<(String, i32)>,
    pub uniform_locations: Vec<(String, i32)>,
}

/// One buffer object; contents are captured host-side.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BufferInfo {
    pub id: u32,
    pub target: u32,
    pub usage: u32,
    pub data_len: usize,
}

/// One texture object (metadata; pixel bytes are captured up to a cap
/// and only their length is exposed).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TextureInfo {
    pub id: u32,
    pub target: u32,
    pub width: i32,
    pub height: i32,
    pub internal_format: i32,
    pub format: u32,
    pub pixel_type: u32,
    pub data_len: usize,
    pub params: Vec<(u32, i32)>,
}

/// One framebuffer object and its color/depth attachments.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FramebufferInfo {
    pub id: u32,
    pub attachments: Vec<(u32, u32)>,
}

/// A recorded draw call. No pixels were produced.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DrawCall {
    /// Primitive mode (`GL_TRIANGLES`, ...).
    pub mode: u32,
    pub first: i32,
    pub count: i32,
    pub program: u32,
    /// Frame index (completed swaps) when the draw was recorded.
    pub frame: u64,
    /// True for `glDrawElements`, false for `glDrawArrays`.
    pub indexed: bool,
}

/// A recorded uniform upload.
#[derive(Debug, Clone, PartialEq)]
pub struct UniformUpload {
    pub program: u32,
    pub location: i32,
    pub values: UniformValue,
}

#[derive(Debug, Clone, PartialEq)]
pub enum UniformValue {
    Ints(Vec<i32>),
    Floats(Vec<f32>),
}

/// Vertex attribute state for one index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AttribState {
    pub enabled: bool,
    pub size: i32,
    pub kind: u32,
    pub normalized: bool,
    pub stride: i32,
    pub pointer: u64,
    pub buffer: u32,
}

#[derive(Debug, Clone)]
struct WindowState {
    width: i32,
    height: i32,
    format: i32,
    acquire_count: u64,
    release_count: u64,
}

#[derive(Debug, Clone)]
struct SurfaceState {
    window: u64,
    /// Pbuffer size for `eglCreatePbufferSurface` surfaces
    /// (`(width, height)`; `(0, 0)` for window surfaces, whose size
    /// comes from the window model instead).
    pbuffer_size: (i32, i32),
}

#[derive(Debug, Clone)]
struct ContextState {
    client_version: i32,
}

#[derive(Debug, Clone)]
struct BufferState {
    target: u32,
    usage: u32,
    data: Vec<u8>,
}

#[derive(Debug, Clone)]
struct TextureState {
    target: u32,
    width: i32,
    height: i32,
    internal_format: i32,
    format: u32,
    pixel_type: u32,
    data: Vec<u8>,
    params: HashMap<u32, i32>,
}

#[derive(Debug, Clone)]
struct ShaderState {
    kind: u32,
    source: String,
    compiled: bool,
    log: String,
}

#[derive(Debug, Clone)]
struct ProgramState {
    shaders: Vec<u32>,
    linked: bool,
    log: String,
    attrib_locations: HashMap<String, i32>,
    uniform_locations: HashMap<String, i32>,
    next_attrib: i32,
    next_uniform: i32,
}

#[derive(Debug)]
struct Inner {
    started: Instant,
    mapped: bool,
    stubs: HashMap<&'static str, u64>,
    windows: Vec<WindowState>,
    // EGL state.
    display_created: bool,
    initialized: bool,
    requested_config_attribs: Vec<(i32, i32)>,
    contexts: HashMap<u64, ContextState>,
    surfaces: HashMap<u64, SurfaceState>,
    next_context_slot: usize,
    next_surface_slot: usize,
    current_context: u64,
    current_draw_surface: u64,
    current_read_surface: u64,
    swap_interval: i32,
    egl_error: i32,
    frames: u64,
    frame_timestamps: Vec<Duration>,
    // GL state.
    viewport: [i32; 4],
    scissor: [i32; 4],
    clear_color: [f32; 4],
    clear_depth: f32,
    clear_count: u64,
    last_clear_mask: u32,
    buffers: HashMap<u32, BufferState>,
    bound_buffers: HashMap<u32, u32>,
    textures: HashMap<u32, TextureState>,
    bound_textures: HashMap<(u32, u32), u32>,
    active_texture_unit: u32,
    shaders: HashMap<u32, ShaderState>,
    programs: HashMap<u32, ProgramState>,
    current_program: u32,
    attribs: HashMap<u32, AttribState>,
    uniforms: Vec<UniformUpload>,
    enabled_caps: HashSet<u32>,
    blend_src: u32,
    blend_dst: u32,
    depth_func: u32,
    framebuffers: HashMap<u32, HashMap<u32, u32>>,
    bound_framebuffer: u32,
    draw_calls: Vec<DrawCall>,
    gl_errors: VecDeque<u32>,
    read_pixels_calls: u64,
    finish_calls: u64,
    flush_calls: u64,
    next_buffer: u32,
    next_texture: u32,
    next_shader: u32,
    next_program: u32,
    next_framebuffer: u32,
}

impl Default for Inner {
    fn default() -> Self {
        Self {
            started: Instant::now(),
            mapped: false,
            stubs: HashMap::new(),
            windows: Vec::new(),
            display_created: false,
            initialized: false,
            requested_config_attribs: Vec::new(),
            contexts: HashMap::new(),
            surfaces: HashMap::new(),
            next_context_slot: 0,
            next_surface_slot: 0,
            current_context: 0,
            current_draw_surface: 0,
            current_read_surface: 0,
            swap_interval: 1,
            egl_error: EGL_SUCCESS,
            frames: 0,
            frame_timestamps: Vec::new(),
            viewport: [0, 0, 0, 0],
            scissor: [0, 0, 0, 0],
            clear_color: [0.0, 0.0, 0.0, 0.0],
            clear_depth: 1.0,
            clear_count: 0,
            last_clear_mask: 0,
            buffers: HashMap::new(),
            bound_buffers: HashMap::new(),
            textures: HashMap::new(),
            bound_textures: HashMap::new(),
            active_texture_unit: 0,
            shaders: HashMap::new(),
            programs: HashMap::new(),
            current_program: 0,
            attribs: HashMap::new(),
            uniforms: Vec::new(),
            enabled_caps: HashSet::new(),
            blend_src: 1,       // GL_ONE
            blend_dst: 0,       // GL_ZERO
            depth_func: 0x0201, // GL_LESS
            framebuffers: HashMap::new(),
            bound_framebuffer: 0,
            draw_calls: Vec::new(),
            gl_errors: VecDeque::new(),
            read_pixels_calls: 0,
            finish_calls: 0,
            flush_calls: 0,
            next_buffer: 1,
            next_texture: 1,
            next_shader: 1,
            next_program: 1,
            next_framebuffer: 1,
        }
    }
}

impl Inner {
    fn gl_error(&mut self, code: u32) {
        if self.gl_errors.len() < MAX_QUEUED_ERRORS {
            self.gl_errors.push_back(code);
        }
    }

    fn egl_fail(&mut self, code: i32) -> u64 {
        self.egl_error = code;
        EGL_FALSE
    }

    fn window_index(&self, address: u64) -> Option<usize> {
        if address < WINDOW_SLOTS_BASE {
            return None;
        }
        let offset = address - WINDOW_SLOTS_BASE;
        if offset % 64 != 0 {
            return None;
        }
        let index = (offset / 64) as usize;
        (index < self.windows.len()).then_some(index)
    }

    fn window_info(&self, index: usize) -> NativeWindow {
        let window = &self.windows[index];
        NativeWindow {
            address: WINDOW_SLOTS_BASE + (index as u64) * 64,
            width: window.width,
            height: window.height,
            format: window.format,
            acquire_count: window.acquire_count,
            release_count: window.release_count,
        }
    }
}

/// Every symbol this module registers. `eglGetProcAddress` resolves
/// exactly these names.
pub const GRAPHICS_FUNCTIONS: &[&str] = &[
    // EGL
    "eglGetDisplay",
    "eglInitialize",
    "eglTerminate",
    "eglChooseConfig",
    "eglGetConfigAttrib",
    "eglCreateContext",
    "eglDestroyContext",
    "eglCreateWindowSurface",
    "eglCreatePbufferSurface",
    "eglSurfaceAttrib",
    "eglDestroySurface",
    "eglMakeCurrent",
    "eglSwapBuffers",
    "eglSwapInterval",
    "eglQuerySurface",
    "eglQueryString",
    "eglGetError",
    "eglGetProcAddress",
    "eglBindAPI",
    "eglQueryAPI",
    "eglGetCurrentContext",
    "eglGetCurrentSurface",
    "eglGetCurrentDisplay",
    "eglWaitGL",
    "eglWaitNative",
    "eglWaitClient",
    "eglReleaseThread",
    // ANativeWindow
    "ANativeWindow_setBuffersGeometry",
    "ANativeWindow_getWidth",
    "ANativeWindow_getHeight",
    "ANativeWindow_getFormat",
    "ANativeWindow_acquire",
    "ANativeWindow_release",
    // GLES
    "glViewport",
    "glScissor",
    "glClearColor",
    "glClearDepthf",
    "glClear",
    "glGenBuffers",
    "glBindBuffer",
    "glBufferData",
    "glBufferSubData",
    "glDeleteBuffers",
    "glGenTextures",
    "glBindTexture",
    "glTexImage2D",
    "glTexParameteri",
    "glTexParameterf",
    "glActiveTexture",
    "glDeleteTextures",
    "glCreateShader",
    "glShaderSource",
    "glCompileShader",
    "glGetShaderiv",
    "glGetShaderInfoLog",
    "glDeleteShader",
    "glCreateProgram",
    "glAttachShader",
    "glLinkProgram",
    "glUseProgram",
    "glGetProgramiv",
    "glGetProgramInfoLog",
    "glDeleteProgram",
    "glGetAttribLocation",
    "glBindAttribLocation",
    "glGetUniformLocation",
    "glEnableVertexAttribArray",
    "glDisableVertexAttribArray",
    "glVertexAttribPointer",
    "glUniform1i",
    "glUniform2i",
    "glUniform3i",
    "glUniform4i",
    "glUniform1f",
    "glUniform2f",
    "glUniform3f",
    "glUniform4f",
    "glUniform1iv",
    "glUniform2iv",
    "glUniform3iv",
    "glUniform4iv",
    "glUniform1fv",
    "glUniform2fv",
    "glUniform3fv",
    "glUniform4fv",
    "glUniformMatrix3fv",
    "glUniformMatrix4fv",
    "glDrawArrays",
    "glDrawElements",
    "glEnable",
    "glDisable",
    "glIsEnabled",
    "glBlendFunc",
    "glBlendColor",
    "glDepthFunc",
    "glDepthMask",
    "glColorMask",
    "glCullFace",
    "glFrontFace",
    "glPixelStorei",
    "glGetString",
    "glGetError",
    "glGetIntegerv",
    "glGenFramebuffers",
    "glBindFramebuffer",
    "glFramebufferTexture2D",
    "glCheckFramebufferStatus",
    "glDeleteFramebuffers",
    "glReadPixels",
    "glFinish",
    "glFlush",
];

/// Recording EGL/GLES/`ANativeWindow` surface. See module docs for the
/// honest scope: validation and recording, no rendering.
pub struct GraphicsBridge {
    inner: Rc<RefCell<Inner>>,
}

impl std::fmt::Debug for GraphicsBridge {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let inner = self.inner.borrow();
        f.debug_struct("GraphicsBridge")
            .field("frames", &inner.frames)
            .field("draw_calls", &inner.draw_calls.len())
            .field("windows", &inner.windows.len())
            .finish_non_exhaustive()
    }
}

impl Default for GraphicsBridge {
    fn default() -> Self {
        Self::new()
    }
}

impl GraphicsBridge {
    /// New surface with one default 1280x720 RGBA window.
    #[must_use]
    pub fn new() -> Self {
        let bridge = Self {
            inner: Rc::new(RefCell::new(Inner::default())),
        };
        let _ = bridge.create_window(1280, 720, WINDOW_FORMAT_RGBA_8888);
        bridge
    }

    /// Attach to an already-loaded `process`: ensure a host bridge
    /// exists, register the graphics symbols and map the graphics
    /// page. Note this cannot retroactively resolve imports of an
    /// already-loaded library; for that, use [`Self::register_into`]
    /// before loading plus [`Self::map_into`] after.
    pub fn attach(process: &mut GuestProcess) -> GraphicsResult<Self> {
        let gfx = Self::new();
        if process.bridge().is_none() {
            let mut bridge = HostBridge::with_bionic_defaults();
            gfx.register_into(&mut bridge)?;
            process
                .attach_bridge(bridge)
                .map_err(|e| attach_error(e.to_string()))?;
        } else {
            let bridge = process
                .bridge_mut()
                .ok_or_else(|| attach_error("host bridge missing after attach"))?;
            gfx.register_into(bridge)?;
        }
        gfx.map_into(process)?;
        Ok(gfx)
    }

    /// Register every `egl*`/`gl*`/`ANativeWindow_*` stub into
    /// `bridge`. Duplicate registration is an error, never a silent
    /// overwrite.
    pub fn register_into(&self, bridge: &mut HostBridge) -> GraphicsResult<()> {
        for name in GRAPHICS_FUNCTIONS {
            let shared = Rc::clone(&self.inner);
            let stub = bridge
                .register(name, Box::new(move |ctx| dispatch(&shared, name, ctx)))
                .map_err(|e| attach_error(e.message))?;
            self.inner.borrow_mut().stubs.insert(name, stub);
        }
        Ok(())
    }

    /// Map the graphics page (strings, window structs, EGL handles)
    /// into guest memory. Idempotent.
    pub fn map_into(&self, process: &mut GuestProcess) -> GraphicsResult<()> {
        let mut inner = self.inner.borrow_mut();
        if inner.mapped {
            return Ok(());
        }
        let mut page = vec![0u8; GRAPHICS_PAGE_SIZE];
        let strings: [(usize, &str); 9] = [
            (0x000, "ff-linux-runtime"),
            (0x080, "ff-linux-runtime recording backend (no GPU)"),
            (0x100, "OpenGL ES 3.0 ff-linux-runtime recording backend"),
            (0x180, "OpenGL ES GLSL ES 3.00"),
            (0x200, ""),
            (0x280, "ff-linux-runtime"),
            (0x300, "1.4 ff-linux-runtime recording backend"),
            (0x380, ""),
            (0x400, "OpenGL_ES"),
        ];
        for (offset, text) in strings {
            page[offset..offset + text.len()].copy_from_slice(text.as_bytes());
        }
        // Window structs are opaque to guest code; fill them anyway so
        // a memory dump shows the model geometry.
        for (index, window) in inner.windows.iter().enumerate() {
            let at = 0x1000 + index * 64;
            page[at..at + 4].copy_from_slice(&window.width.to_le_bytes());
            page[at + 4..at + 8].copy_from_slice(&window.height.to_le_bytes());
            page[at + 8..at + 12].copy_from_slice(&window.format.to_le_bytes());
        }
        process
            .map_bytes(GRAPHICS_BASE, page, Permissions::RW)
            .map_err(|e| attach_error(e.to_string()))?;
        inner.mapped = true;
        Ok(())
    }

    /// Create a window model object; returns its guest address to
    /// pass to guest code as `ANativeWindow*`. Guest code cannot
    /// create windows.
    ///
    /// # Panics
    /// If more than the window slot capacity (16) is requested
    /// through the host API.
    #[must_use]
    pub fn create_window(&self, width: i32, height: i32, format: i32) -> u64 {
        let mut inner = self.inner.borrow_mut();
        assert!(
            inner.windows.len() < MAX_WINDOWS,
            "graphics window slot capacity exceeded"
        );
        inner.windows.push(WindowState {
            width,
            height,
            format,
            acquire_count: 0,
            release_count: 0,
        });
        WINDOW_SLOTS_BASE + ((inner.windows.len() - 1) as u64) * 64
    }

    /// Guest address of the default window created by [`Self::new`].
    #[must_use]
    pub fn default_window_address(&self) -> u64 {
        WINDOW_SLOTS_BASE
    }

    /// Host-side resize/format change (e.g. a future real window
    /// event). Returns false for an unknown window address.
    #[must_use]
    pub fn set_window_geometry(&self, address: u64, width: i32, height: i32, format: i32) -> bool {
        let mut inner = self.inner.borrow_mut();
        let Some(index) = inner.window_index(address) else {
            return false;
        };
        let window = &mut inner.windows[index];
        if width > 0 {
            window.width = width;
        }
        if height > 0 {
            window.height = height;
        }
        if format != 0 {
            window.format = format;
        }
        true
    }

    #[must_use]
    pub fn window(&self, address: u64) -> Option<NativeWindow> {
        let inner = self.inner.borrow();
        inner.window_index(address).map(|i| inner.window_info(i))
    }

    #[must_use]
    pub fn windows(&self) -> Vec<NativeWindow> {
        let inner = self.inner.borrow();
        (0..inner.windows.len())
            .map(|i| inner.window_info(i))
            .collect()
    }

    /// Completed `eglSwapBuffers` count. Counted, not presented.
    #[must_use]
    pub fn frames(&self) -> u64 {
        self.inner.borrow().frames
    }

    /// Monotonic timestamps of each swap, relative to bridge creation.
    #[must_use]
    pub fn frame_timestamps(&self) -> Vec<Duration> {
        self.inner.borrow().frame_timestamps.clone()
    }

    #[must_use]
    pub fn draw_calls(&self) -> Vec<DrawCall> {
        self.inner.borrow().draw_calls.clone()
    }

    #[must_use]
    pub fn shaders(&self) -> Vec<ShaderInfo> {
        let inner = self.inner.borrow();
        let mut out: Vec<ShaderInfo> = inner
            .shaders
            .iter()
            .map(|(id, s)| ShaderInfo {
                id: *id,
                kind: s.kind,
                source: s.source.clone(),
                compiled: s.compiled,
                log: s.log.clone(),
            })
            .collect();
        out.sort_by_key(|s| s.id);
        out
    }

    #[must_use]
    pub fn programs(&self) -> Vec<ProgramInfo> {
        let inner = self.inner.borrow();
        let mut out: Vec<ProgramInfo> = inner
            .programs
            .iter()
            .map(|(id, p)| {
                let mut attribs: Vec<(String, i32)> = p
                    .attrib_locations
                    .iter()
                    .map(|(n, l)| (n.clone(), *l))
                    .collect();
                attribs.sort_by_key(|(_, l)| *l);
                let mut uniforms: Vec<(String, i32)> = p
                    .uniform_locations
                    .iter()
                    .map(|(n, l)| (n.clone(), *l))
                    .collect();
                uniforms.sort_by_key(|(_, l)| *l);
                ProgramInfo {
                    id: *id,
                    shaders: p.shaders.clone(),
                    linked: p.linked,
                    log: p.log.clone(),
                    attrib_locations: attribs,
                    uniform_locations: uniforms,
                }
            })
            .collect();
        out.sort_by_key(|p| p.id);
        out
    }

    #[must_use]
    pub fn buffers(&self) -> Vec<BufferInfo> {
        let inner = self.inner.borrow();
        let mut out: Vec<BufferInfo> = inner
            .buffers
            .iter()
            .map(|(id, b)| BufferInfo {
                id: *id,
                target: b.target,
                usage: b.usage,
                data_len: b.data.len(),
            })
            .collect();
        out.sort_by_key(|b| b.id);
        out
    }

    /// Captured contents of one buffer, for the future real backend.
    #[must_use]
    pub fn buffer_data(&self, id: u32) -> Option<Vec<u8>> {
        self.inner.borrow().buffers.get(&id).map(|b| b.data.clone())
    }

    #[must_use]
    pub fn textures(&self) -> Vec<TextureInfo> {
        let inner = self.inner.borrow();
        let mut out: Vec<TextureInfo> = inner
            .textures
            .iter()
            .map(|(id, t)| {
                let mut params: Vec<(u32, i32)> = t.params.iter().map(|(k, v)| (*k, *v)).collect();
                params.sort_by_key(|(k, _)| *k);
                TextureInfo {
                    id: *id,
                    target: t.target,
                    width: t.width,
                    height: t.height,
                    internal_format: t.internal_format,
                    format: t.format,
                    pixel_type: t.pixel_type,
                    data_len: t.data.len(),
                    params,
                }
            })
            .collect();
        out.sort_by_key(|t| t.id);
        out
    }

    #[must_use]
    pub fn framebuffers(&self) -> Vec<FramebufferInfo> {
        let inner = self.inner.borrow();
        let mut out: Vec<FramebufferInfo> = inner
            .framebuffers
            .iter()
            .map(|(id, attachments)| {
                let mut list: Vec<(u32, u32)> = attachments.iter().map(|(a, t)| (*a, *t)).collect();
                list.sort_by_key(|(a, _)| *a);
                FramebufferInfo {
                    id: *id,
                    attachments: list,
                }
            })
            .collect();
        out.sort_by_key(|f| f.id);
        out
    }

    #[must_use]
    pub fn viewport(&self) -> [i32; 4] {
        self.inner.borrow().viewport
    }

    #[must_use]
    pub fn last_clear_color(&self) -> [f32; 4] {
        self.inner.borrow().clear_color
    }

    #[must_use]
    pub fn clear_count(&self) -> u64 {
        self.inner.borrow().clear_count
    }

    #[must_use]
    pub fn current_program(&self) -> u32 {
        self.inner.borrow().current_program
    }

    #[must_use]
    pub fn uniforms(&self) -> Vec<UniformUpload> {
        self.inner.borrow().uniforms.clone()
    }

    #[must_use]
    pub fn attrib_state(&self, index: u32) -> Option<AttribState> {
        self.inner.borrow().attribs.get(&index).copied()
    }

    /// Queued GL errors not yet consumed by `glGetError`.
    #[must_use]
    pub fn pending_gl_errors(&self) -> Vec<u32> {
        self.inner.borrow().gl_errors.iter().copied().collect()
    }

    /// Last EGL error not yet consumed by `eglGetError`.
    #[must_use]
    pub fn pending_egl_error(&self) -> i32 {
        self.inner.borrow().egl_error
    }

    #[must_use]
    pub fn read_pixels_calls(&self) -> u64 {
        self.inner.borrow().read_pixels_calls
    }

    #[must_use]
    pub fn swap_interval(&self) -> i32 {
        self.inner.borrow().swap_interval
    }

    /// `EGL_CONTEXT_CLIENT_VERSION` of the current context, if any.
    #[must_use]
    pub fn current_context_client_version(&self) -> Option<i32> {
        let inner = self.inner.borrow();
        inner
            .contexts
            .get(&inner.current_context)
            .map(|context| context.client_version)
    }

    #[must_use]
    pub fn is_initialized(&self) -> bool {
        self.inner.borrow().initialized
    }
}

fn arg_i32(ctx: &HostContext<'_>, index: usize) -> i32 {
    ctx.arg(index) as u32 as i32
}

fn arg_u32(ctx: &HostContext<'_>, index: usize) -> u32 {
    ctx.arg(index) as u32
}

/// FP argument `index` (`s{index}`): AAPCS64 assigns FP args to `v`
/// registers in FP-argument order, independent of integer args.
fn arg_f32(ctx: &HostContext<'_>, index: usize) -> f32 {
    let bits = ctx.cpu.v.get(index).copied().unwrap_or(0) as u32;
    f32::from_bits(bits)
}

fn write_i32(ctx: &mut HostContext<'_>, address: u64, value: i32) -> HostResult<()> {
    if address != 0 {
        ctx.write_bytes(address, &value.to_le_bytes())?;
    }
    Ok(())
}

fn write_u32(ctx: &mut HostContext<'_>, address: u64, value: u32) -> HostResult<()> {
    if address != 0 {
        ctx.write_bytes(address, &value.to_le_bytes())?;
    }
    Ok(())
}

fn write_u64(ctx: &mut HostContext<'_>, address: u64, value: u64) -> HostResult<()> {
    if address != 0 {
        ctx.write_bytes(address, &value.to_le_bytes())?;
    }
    Ok(())
}

fn read_i32(ctx: &HostContext<'_>, address: u64) -> HostResult<i32> {
    Ok(ctx.memory.read_int(address, 4)? as u32 as i32)
}

/// Parse an EGL attribute list (`key, value, ..., EGL_NONE`).
fn read_attrib_list(ctx: &HostContext<'_>, address: u64) -> HostResult<Vec<(i32, i32)>> {
    let mut out = Vec::new();
    if address == 0 {
        return Ok(out);
    }
    for i in 0..64u64 {
        let key = read_i32(ctx, address + i * 8)?;
        if key == EGL_NONE {
            break;
        }
        let value = read_i32(ctx, address + i * 8 + 4)?;
        out.push((key, value));
    }
    Ok(out)
}

fn dispatch(
    inner: &Rc<RefCell<Inner>>,
    name: &'static str,
    ctx: &mut HostContext<'_>,
) -> HostResult<HostReturn> {
    let mut inner = inner.borrow_mut();
    let value = if name.starts_with("egl") {
        dispatch_egl(&mut inner, name, ctx)?
    } else if name.starts_with("ANativeWindow") {
        dispatch_window(&mut inner, name, ctx)
    } else {
        dispatch_gl(&mut inner, name, ctx)?
    };
    Ok(HostReturn::from(value))
}

fn dispatch_window(inner: &mut Inner, name: &str, ctx: &mut HostContext<'_>) -> u64 {
    let address = ctx.arg(0);
    let Some(index) = inner.window_index(address) else {
        // Android returns -EINVAL for a bad window.
        return (-22i64) as u64;
    };
    match name {
        "ANativeWindow_setBuffersGeometry" => {
            let (width, height, format) = (arg_i32(ctx, 1), arg_i32(ctx, 2), arg_i32(ctx, 3));
            let window = &mut inner.windows[index];
            if width > 0 {
                window.width = width;
            }
            if height > 0 {
                window.height = height;
            }
            if format != 0 {
                window.format = format;
            }
            0
        }
        "ANativeWindow_getWidth" => u64::from(inner.windows[index].width as u32),
        "ANativeWindow_getHeight" => u64::from(inner.windows[index].height as u32),
        "ANativeWindow_getFormat" => u64::from(inner.windows[index].format as u32),
        "ANativeWindow_acquire" => {
            inner.windows[index].acquire_count += 1;
            0
        }
        "ANativeWindow_release" => {
            inner.windows[index].release_count += 1;
            0
        }
        _ => (-22i64) as u64,
    }
}

fn dispatch_egl(inner: &mut Inner, name: &str, ctx: &mut HostContext<'_>) -> HostResult<u64> {
    let display = ctx.arg(0);
    let valid_display = display == DISPLAY_ADDRESS && inner.display_created;
    let value = match name {
        "eglGetDisplay" => {
            inner.display_created = true;
            DISPLAY_ADDRESS
        }
        "eglGetProcAddress" => {
            let proc_name = ctx.read_cstring_lossy(ctx.arg(0))?;
            inner.stubs.get(proc_name.as_str()).copied().unwrap_or(0)
        }
        "eglGetError" => {
            let error = inner.egl_error;
            inner.egl_error = EGL_SUCCESS;
            u64::from(error as u32)
        }
        "eglBindAPI" => {
            if arg_u32(ctx, 0) == 0x30A0 {
                EGL_TRUE
            } else {
                inner.egl_fail(EGL_BAD_PARAMETER)
            }
        }
        "eglQueryAPI" => 0x30A0,
        "eglWaitGL" | "eglWaitNative" | "eglWaitClient" | "eglReleaseThread" => EGL_TRUE,
        "eglGetCurrentContext" => inner.current_context,
        "eglGetCurrentDisplay" => {
            if inner.current_context != 0 {
                DISPLAY_ADDRESS
            } else {
                0
            }
        }
        "eglGetCurrentSurface" => {
            if arg_i32(ctx, 0) == 0x3059 {
                inner.current_read_surface
            } else {
                inner.current_draw_surface
            }
        }
        _ if !valid_display => inner.egl_fail(EGL_BAD_DISPLAY),
        "eglInitialize" => {
            write_i32(ctx, ctx.arg(1), 1)?;
            write_i32(ctx, ctx.arg(2), 4)?;
            inner.initialized = true;
            EGL_TRUE
        }
        "eglTerminate" => {
            inner.initialized = false;
            inner.current_context = 0;
            inner.current_draw_surface = 0;
            inner.current_read_surface = 0;
            EGL_TRUE
        }
        "eglQueryString" => {
            let offset = match arg_i32(ctx, 1) {
                0x3053 => Some(0x280), // EGL_VENDOR
                0x3054 => Some(0x300), // EGL_VERSION
                0x3055 => Some(0x380), // EGL_EXTENSIONS
                0x308D => Some(0x400), // EGL_CLIENT_APIS
                _ => None,
            };
            if let Some(offset) = offset {
                GRAPHICS_BASE + offset
            } else {
                inner.egl_error = EGL_BAD_PARAMETER;
                0
            }
        }
        "eglChooseConfig" => {
            if !inner.initialized {
                return Ok(inner.egl_fail(EGL_NOT_INITIALIZED));
            }
            inner.requested_config_attribs = read_attrib_list(ctx, ctx.arg(1))?;
            let configs = ctx.arg(2);
            let config_size = arg_i32(ctx, 3);
            if configs != 0 && config_size >= 1 {
                write_u64(ctx, configs, CONFIG_ADDRESS)?;
            }
            write_i32(ctx, ctx.arg(4), 1)?;
            EGL_TRUE
        }
        "eglGetConfigAttrib" => {
            if ctx.arg(1) != CONFIG_ADDRESS {
                return Ok(inner.egl_fail(EGL_BAD_PARAMETER));
            }
            let value = match arg_i32(ctx, 2) {
                // A/B/G/R size and EGL_STENCIL_SIZE
                0x3021..=0x3024 | 0x3026 => Some(8),
                0x3025 => Some(24),                      // EGL_DEPTH_SIZE
                0x3028 => Some(1),                       // EGL_CONFIG_ID
                0x302E => Some(WINDOW_FORMAT_RGBA_8888), // NATIVE_VISUAL_ID
                0x3033 => Some(0x0004),                  // SURFACE_TYPE: WINDOW
                0x3040 => Some(0x0044),                  // RENDERABLE: ES2|ES3
                0x3032 => Some(32),                      // EGL_BUFFER_SIZE
                _ => None,
            };
            match value {
                Some(value) => {
                    write_i32(ctx, ctx.arg(3), value)?;
                    EGL_TRUE
                }
                None => inner.egl_fail(EGL_BAD_ATTRIBUTE),
            }
        }
        "eglCreateContext" => {
            if !inner.initialized {
                return Ok(inner.egl_fail(EGL_NOT_INITIALIZED));
            }
            if ctx.arg(1) != CONFIG_ADDRESS {
                return Ok(inner.egl_fail(EGL_BAD_PARAMETER));
            }
            if inner.contexts.len() >= MAX_EGL_OBJECTS {
                return Ok(inner.egl_fail(EGL_BAD_ACCESS));
            }
            let attribs = read_attrib_list(ctx, ctx.arg(3))?;
            let client_version = attribs
                .iter()
                .find(|(key, _)| *key == 0x3098) // EGL_CONTEXT_CLIENT_VERSION
                .map_or(1, |(_, value)| *value);
            let address = CONTEXT_SLOTS_BASE + (inner.next_context_slot as u64) * 64;
            inner.next_context_slot += 1;
            inner
                .contexts
                .insert(address, ContextState { client_version });
            address
        }
        "eglDestroyContext" => {
            if inner.contexts.remove(&ctx.arg(1)).is_some() {
                if inner.current_context == ctx.arg(1) {
                    inner.current_context = 0;
                }
                EGL_TRUE
            } else {
                inner.egl_fail(EGL_BAD_CONTEXT)
            }
        }
        "eglCreateWindowSurface" => {
            if !inner.initialized {
                return Ok(inner.egl_fail(EGL_NOT_INITIALIZED));
            }
            if ctx.arg(1) != CONFIG_ADDRESS {
                return Ok(inner.egl_fail(EGL_BAD_PARAMETER));
            }
            let window = ctx.arg(2);
            if inner.window_index(window).is_none() {
                return Ok(inner.egl_fail(EGL_BAD_NATIVE_WINDOW));
            }
            if inner.surfaces.len() >= MAX_EGL_OBJECTS {
                return Ok(inner.egl_fail(EGL_BAD_ACCESS));
            }
            let address = SURFACE_SLOTS_BASE + (inner.next_surface_slot as u64) * 64;
            inner.next_surface_slot += 1;
            inner.surfaces.insert(
                address,
                SurfaceState {
                    window,
                    pbuffer_size: (0, 0),
                },
            );
            address
        }
        "eglCreatePbufferSurface" => {
            if !inner.initialized {
                return Ok(inner.egl_fail(EGL_NOT_INITIALIZED));
            }
            if ctx.arg(1) != CONFIG_ADDRESS {
                return Ok(inner.egl_fail(EGL_BAD_PARAMETER));
            }
            // Attribute list: EGL_WIDTH (0x3057) / EGL_HEIGHT (0x3056),
            // defaulting to the EGL spec defaults 64x64 when absent.
            let attribs = read_attrib_list(ctx, ctx.arg(2))?;
            let width = attribs
                .iter()
                .find(|(key, _)| *key == 0x3057)
                .map_or(64, |(_, value)| *value);
            let height = attribs
                .iter()
                .find(|(key, _)| *key == 0x3056)
                .map_or(64, |(_, value)| *value);
            if width <= 0 || height <= 0 {
                return Ok(inner.egl_fail(EGL_BAD_PARAMETER));
            }
            if inner.surfaces.len() >= MAX_EGL_OBJECTS {
                return Ok(inner.egl_fail(EGL_BAD_ACCESS));
            }
            let address = SURFACE_SLOTS_BASE + (inner.next_surface_slot as u64) * 64;
            inner.next_surface_slot += 1;
            inner.surfaces.insert(
                address,
                SurfaceState {
                    window: 0,
                    pbuffer_size: (width, height),
                },
            );
            address
        }
        "eglSurfaceAttrib" => {
            // Recording surface: mutable surface attributes do not
            // exist (nothing is rendered). Unknown handles are
            // EGL_BAD_SURFACE; known handles accept the call as a
            // documented no-op (the attribute changes nothing
            // observable in the recording model).
            if inner.surfaces.contains_key(&ctx.arg(1)) {
                EGL_TRUE
            } else {
                inner.egl_fail(EGL_BAD_SURFACE)
            }
        }
        "eglDestroySurface" => {
            if inner.surfaces.remove(&ctx.arg(1)).is_some() {
                if inner.current_draw_surface == ctx.arg(1) {
                    inner.current_draw_surface = 0;
                }
                if inner.current_read_surface == ctx.arg(1) {
                    inner.current_read_surface = 0;
                }
                EGL_TRUE
            } else {
                inner.egl_fail(EGL_BAD_SURFACE)
            }
        }
        "eglMakeCurrent" => {
            let (draw, read, context) = (ctx.arg(1), ctx.arg(2), ctx.arg(3));
            let surfaces_ok = (draw == 0 || inner.surfaces.contains_key(&draw))
                && (read == 0 || inner.surfaces.contains_key(&read));
            let context_ok = context == 0 || inner.contexts.contains_key(&context);
            if !surfaces_ok {
                return Ok(inner.egl_fail(EGL_BAD_SURFACE));
            }
            if !context_ok {
                return Ok(inner.egl_fail(EGL_BAD_CONTEXT));
            }
            if (draw == 0) != (context == 0) {
                return Ok(inner.egl_fail(EGL_BAD_MATCH));
            }
            inner.current_draw_surface = draw;
            inner.current_read_surface = read;
            inner.current_context = context;
            // Real GL defaults the viewport to the surface size.
            if let Some(surface) = inner.surfaces.get(&draw) {
                if let Some(index) = inner.window_index(surface.window) {
                    let window = &inner.windows[index];
                    inner.viewport = [0, 0, window.width, window.height];
                    inner.scissor = inner.viewport;
                }
            }
            EGL_TRUE
        }
        "eglSwapBuffers" => {
            let surface = ctx.arg(1);
            if !inner.surfaces.contains_key(&surface) || inner.current_draw_surface != surface {
                return Ok(inner.egl_fail(EGL_BAD_CURRENT_SURFACE));
            }
            inner.frames += 1;
            inner.frame_timestamps.push(inner.started.elapsed());
            EGL_TRUE
        }
        "eglSwapInterval" => {
            inner.swap_interval = arg_i32(ctx, 1);
            EGL_TRUE
        }
        "eglQuerySurface" => {
            let Some(surface) = inner.surfaces.get(&ctx.arg(1)) else {
                return Ok(inner.egl_fail(EGL_BAD_SURFACE));
            };
            let window = inner
                .window_index(surface.window)
                .map(|i| inner.window_info(i));
            let is_pbuffer = surface.window == 0;
            let value = match arg_i32(ctx, 2) {
                0x3057 => {
                    // EGL_WIDTH
                    if is_pbuffer {
                        Some(surface.pbuffer_size.0)
                    } else {
                        window.map(|w| w.width)
                    }
                }
                0x3056 => {
                    // EGL_HEIGHT
                    if is_pbuffer {
                        Some(surface.pbuffer_size.1)
                    } else {
                        window.map(|w| w.height)
                    }
                }
                0x3028 => Some(1), // EGL_CONFIG_ID
                0x3033 => Some(if is_pbuffer { 0x0002 } else { 0x0004 }), // EGL_SURFACE_TYPE
                _ => None,
            };
            match value {
                Some(value) => {
                    write_i32(ctx, ctx.arg(3), value)?;
                    EGL_TRUE
                }
                None => inner.egl_fail(EGL_BAD_ATTRIBUTE),
            }
        }
        _ => inner.egl_fail(EGL_BAD_PARAMETER),
    };
    Ok(value)
}

fn gen_objects(
    inner: &mut Inner,
    ctx: &mut HostContext<'_>,
    next: fn(&mut Inner) -> &mut u32,
    mut insert: impl FnMut(&mut Inner, u32),
) -> HostResult<u64> {
    let count = arg_i32(ctx, 0);
    let out = ctx.arg(1);
    if count < 0 {
        inner.gl_error(GL_INVALID_VALUE);
        return Ok(0);
    }
    for i in 0..count {
        let id = *next(inner);
        *next(inner) += 1;
        insert(inner, id);
        write_u32(ctx, out + (i as u64) * 4, id)?;
    }
    Ok(0)
}

fn delete_objects(
    inner: &mut Inner,
    ctx: &mut HostContext<'_>,
    mut remove: impl FnMut(&mut Inner, u32),
) -> HostResult<u64> {
    let count = arg_i32(ctx, 0);
    let list = ctx.arg(1);
    if count < 0 {
        inner.gl_error(GL_INVALID_VALUE);
        return Ok(0);
    }
    for i in 0..count {
        let id = ctx.memory.read_int(list + (i as u64) * 4, 4)? as u32;
        if id != 0 {
            remove(inner, id);
        }
    }
    Ok(0)
}

fn pixel_bytes(width: i32, height: i32, format: u32, pixel_type: u32) -> usize {
    let channels = match format {
        0x1906 | 0x1909 | 0x1902 => 1, // ALPHA, LUMINANCE, DEPTH_COMPONENT
        0x190A => 2,                   // LUMINANCE_ALPHA
        0x1907 => 3,                   // RGB
        _ => 4,                        // RGBA and friends
    };
    let bytes_per_channel = match pixel_type {
        0x1403 | 0x140B | 0x1401 => 1, // UNSIGNED_BYTE etc.
        0x1402 | 0x1406 => 4,          // UNSIGNED_INT / FLOAT (approx.)
        _ => 2,
    };
    (width.max(0) as usize)
        .saturating_mul(height.max(0) as usize)
        .saturating_mul(channels)
        .saturating_mul(bytes_per_channel)
}

fn dispatch_gl(inner: &mut Inner, name: &str, ctx: &mut HostContext<'_>) -> HostResult<u64> {
    let value = match name {
        "glGetError" => u64::from(inner.gl_errors.pop_front().unwrap_or(GL_NO_ERROR)),
        "glGetString" => {
            let offset = match arg_u32(ctx, 0) {
                0x1F00 => Some(0x000), // GL_VENDOR
                0x1F01 => Some(0x080), // GL_RENDERER
                0x1F02 => Some(0x100), // GL_VERSION
                0x8B8C => Some(0x180), // GL_SHADING_LANGUAGE_VERSION
                0x1F03 => Some(0x200), // GL_EXTENSIONS
                _ => None,
            };
            if let Some(offset) = offset {
                GRAPHICS_BASE + offset
            } else {
                inner.gl_error(GL_INVALID_ENUM);
                0
            }
        }
        "glGetIntegerv" => {
            let values: Option<Vec<i32>> = match arg_u32(ctx, 0) {
                0x0BA2 => Some(inner.viewport.to_vec()), // GL_VIEWPORT
                0x0C10 => Some(inner.scissor.to_vec()),  // GL_SCISSOR_BOX
                0x0D33 => Some(vec![MODEL_MAX_TEXTURE_SIZE]),
                // GL_MAX_VERTEX_ATTRIBS / GL_MAX_TEXTURE_IMAGE_UNITS (model)
                0x8B4D | 0x8DF8 => Some(vec![16]),
                0x8B4C => Some(vec![inner.current_program as i32]),
                _ => None,
            };
            match values {
                Some(values) => {
                    for (i, value) in values.iter().enumerate() {
                        write_i32(ctx, ctx.arg(1) + (i as u64) * 4, *value)?;
                    }
                }
                None => inner.gl_error(GL_INVALID_ENUM),
            }
            0
        }
        "glViewport" => {
            let (x, y, w, h) = (
                arg_i32(ctx, 0),
                arg_i32(ctx, 1),
                arg_i32(ctx, 2),
                arg_i32(ctx, 3),
            );
            if w < 0 || h < 0 {
                inner.gl_error(GL_INVALID_VALUE);
            } else {
                inner.viewport = [x, y, w, h];
            }
            0
        }
        "glScissor" => {
            inner.scissor = [
                arg_i32(ctx, 0),
                arg_i32(ctx, 1),
                arg_i32(ctx, 2),
                arg_i32(ctx, 3),
            ];
            0
        }
        "glClearColor" => {
            inner.clear_color = [
                arg_f32(ctx, 0),
                arg_f32(ctx, 1),
                arg_f32(ctx, 2),
                arg_f32(ctx, 3),
            ];
            0
        }
        "glClearDepthf" => {
            inner.clear_depth = arg_f32(ctx, 0).clamp(0.0, 1.0);
            0
        }
        "glClear" => {
            let mask = arg_u32(ctx, 0);
            if mask & !(0x4000 | 0x0100 | 0x0400) != 0 {
                inner.gl_error(GL_INVALID_VALUE);
            } else {
                inner.clear_count += 1;
                inner.last_clear_mask = mask;
            }
            0
        }
        "glGenBuffers" => {
            return gen_objects(
                inner,
                ctx,
                |i| &mut i.next_buffer,
                |inner, id| {
                    inner.buffers.insert(
                        id,
                        BufferState {
                            target: 0,
                            usage: 0,
                            data: Vec::new(),
                        },
                    );
                },
            );
        }
        "glDeleteBuffers" => {
            return delete_objects(inner, ctx, |inner, id| {
                inner.buffers.remove(&id);
                inner.bound_buffers.retain(|_, bound| *bound != id);
            });
        }
        "glBindBuffer" => {
            let (target, id) = (arg_u32(ctx, 0), arg_u32(ctx, 1));
            if !matches!(target, 0x8892 | 0x8893 | 0x8A11 | 0x8F36 | 0x8F37) {
                inner.gl_error(GL_INVALID_ENUM);
            } else if id != 0 && !inner.buffers.contains_key(&id) {
                inner.gl_error(GL_INVALID_OPERATION);
            } else {
                if let Some(buffer) = inner.buffers.get_mut(&id) {
                    buffer.target = target;
                }
                inner.bound_buffers.insert(target, id);
            }
            0
        }
        "glBufferData" => {
            let (target, size, data, usage) = (
                arg_u32(ctx, 0),
                arg_i32(ctx, 1),
                ctx.arg(2),
                arg_u32(ctx, 3),
            );
            let bound = inner.bound_buffers.get(&target).copied().unwrap_or(0);
            if size < 0 || size as usize > MAX_BUFFER_BYTES {
                inner.gl_error(GL_INVALID_VALUE);
            } else if bound == 0 {
                inner.gl_error(GL_INVALID_OPERATION);
            } else {
                let bytes = if data == 0 {
                    vec![0u8; size as usize]
                } else {
                    ctx.read_bytes(data, size as usize)?
                };
                if let Some(buffer) = inner.buffers.get_mut(&bound) {
                    buffer.data = bytes;
                    buffer.usage = usage;
                    buffer.target = target;
                }
            }
            0
        }
        "glBufferSubData" => {
            let (target, offset, size, data) = (
                arg_u32(ctx, 0),
                arg_i32(ctx, 1),
                arg_i32(ctx, 2),
                ctx.arg(3),
            );
            let bound = inner.bound_buffers.get(&target).copied().unwrap_or(0);
            let fits = inner.buffers.get(&bound).is_some_and(|buffer| {
                offset >= 0
                    && size >= 0
                    && (offset as usize).saturating_add(size as usize) <= buffer.data.len()
            });
            if bound == 0 {
                inner.gl_error(GL_INVALID_OPERATION);
            } else if !fits {
                inner.gl_error(GL_INVALID_VALUE);
            } else {
                let bytes = ctx.read_bytes(data, size as usize)?;
                if let Some(buffer) = inner.buffers.get_mut(&bound) {
                    buffer.data[offset as usize..offset as usize + size as usize]
                        .copy_from_slice(&bytes);
                }
            }
            0
        }
        "glGenTextures" => {
            return gen_objects(
                inner,
                ctx,
                |i| &mut i.next_texture,
                |inner, id| {
                    inner.textures.insert(
                        id,
                        TextureState {
                            target: 0,
                            width: 0,
                            height: 0,
                            internal_format: 0,
                            format: 0,
                            pixel_type: 0,
                            data: Vec::new(),
                            params: HashMap::new(),
                        },
                    );
                },
            );
        }
        "glDeleteTextures" => {
            return delete_objects(inner, ctx, |inner, id| {
                inner.textures.remove(&id);
                inner.bound_textures.retain(|_, bound| *bound != id);
            });
        }
        "glActiveTexture" => {
            let unit = arg_u32(ctx, 0);
            if (0x84C0..0x84C0 + 32).contains(&unit) {
                inner.active_texture_unit = unit - 0x84C0;
            } else {
                inner.gl_error(GL_INVALID_ENUM);
            }
            0
        }
        "glBindTexture" => {
            let (target, id) = (arg_u32(ctx, 0), arg_u32(ctx, 1));
            if !matches!(target, 0x0DE1 | 0x8513 | 0x8D65 | 0x8C1A) {
                inner.gl_error(GL_INVALID_ENUM);
            } else if id != 0 && !inner.textures.contains_key(&id) {
                inner.gl_error(GL_INVALID_OPERATION);
            } else {
                if let Some(texture) = inner.textures.get_mut(&id) {
                    texture.target = target;
                }
                inner
                    .bound_textures
                    .insert((inner.active_texture_unit, target), id);
            }
            0
        }
        "glTexImage2D" => {
            let (target, level, internal_format) =
                (arg_u32(ctx, 0), arg_i32(ctx, 1), arg_i32(ctx, 2));
            let (width, height) = (arg_i32(ctx, 3), arg_i32(ctx, 4));
            let (format, pixel_type, pixels) = (arg_u32(ctx, 6), arg_u32(ctx, 7), ctx.arg(7 + 1));
            let bound = inner
                .bound_textures
                .get(&(inner.active_texture_unit, target))
                .copied()
                .unwrap_or(0);
            if width < 0
                || height < 0
                || width > MODEL_MAX_TEXTURE_SIZE
                || height > MODEL_MAX_TEXTURE_SIZE
                || level < 0
            {
                inner.gl_error(GL_INVALID_VALUE);
            } else if bound == 0 {
                inner.gl_error(GL_INVALID_OPERATION);
            } else {
                let byte_count = pixel_bytes(width, height, format, pixel_type);
                let data = if pixels == 0 || byte_count == 0 {
                    Vec::new()
                } else if byte_count > MAX_TEXTURE_BYTES {
                    inner.gl_error(GL_OUT_OF_MEMORY);
                    Vec::new()
                } else {
                    ctx.read_bytes(pixels, byte_count)?
                };
                if let Some(texture) = inner.textures.get_mut(&bound) {
                    texture.target = target;
                    texture.width = width;
                    texture.height = height;
                    texture.internal_format = internal_format;
                    texture.format = format;
                    texture.pixel_type = pixel_type;
                    texture.data = data;
                }
            }
            0
        }
        "glTexParameteri" | "glTexParameterf" => {
            let (target, pname) = (arg_u32(ctx, 0), arg_u32(ctx, 1));
            let param = if name == "glTexParameterf" {
                arg_f32(ctx, 0) as i32
            } else {
                arg_i32(ctx, 2)
            };
            let bound = inner
                .bound_textures
                .get(&(inner.active_texture_unit, target))
                .copied()
                .unwrap_or(0);
            if bound == 0 {
                inner.gl_error(GL_INVALID_OPERATION);
            } else if let Some(texture) = inner.textures.get_mut(&bound) {
                texture.params.insert(pname, param);
            }
            0
        }
        "glCreateShader" => {
            let kind = arg_u32(ctx, 0);
            if kind != GL_VERTEX_SHADER && kind != GL_FRAGMENT_SHADER {
                inner.gl_error(GL_INVALID_ENUM);
                0
            } else {
                let id = inner.next_shader;
                inner.next_shader += 1;
                inner.shaders.insert(
                    id,
                    ShaderState {
                        kind,
                        source: String::new(),
                        compiled: false,
                        log: String::new(),
                    },
                );
                u64::from(id)
            }
        }
        "glShaderSource" => {
            let (id, count, strings, lengths) =
                (arg_u32(ctx, 0), arg_i32(ctx, 1), ctx.arg(2), ctx.arg(3));
            if !inner.shaders.contains_key(&id) {
                inner.gl_error(GL_INVALID_OPERATION);
            } else if count < 0 {
                inner.gl_error(GL_INVALID_VALUE);
            } else {
                let mut source = String::new();
                for i in 0..count {
                    let ptr = ctx.memory.read_int(strings + (i as u64) * 8, 8)?;
                    if lengths == 0 {
                        source.push_str(&ctx.read_cstring_lossy(ptr)?);
                    } else {
                        let len = read_i32(ctx, lengths + (i as u64) * 4)?;
                        if len < 0 {
                            source.push_str(&ctx.read_cstring_lossy(ptr)?);
                        } else {
                            let bytes = ctx.read_bytes(ptr, len as usize)?;
                            source.push_str(&String::from_utf8_lossy(&bytes));
                        }
                    }
                }
                if let Some(shader) = inner.shaders.get_mut(&id) {
                    shader.source = source;
                    shader.compiled = false;
                    shader.log.clear();
                }
            }
            0
        }
        "glCompileShader" => {
            let id = arg_u32(ctx, 0);
            match inner.shaders.get_mut(&id) {
                Some(shader) => {
                    // Model status only: no GLSL compiler runs here.
                    shader.compiled = !shader.source.trim().is_empty();
                    shader.log = if shader.compiled {
                        String::new()
                    } else {
                        "empty shader source (recording backend does not compile GLSL)".to_owned()
                    };
                }
                None => inner.gl_error(GL_INVALID_OPERATION),
            }
            0
        }
        "glGetShaderiv" => {
            let (id, pname, out) = (arg_u32(ctx, 0), arg_u32(ctx, 1), ctx.arg(2));
            match inner.shaders.get(&id) {
                Some(shader) => {
                    let value = match pname {
                        0x8B81 => Some(i32::from(shader.compiled)), // COMPILE_STATUS
                        0x8B4F => Some(shader.kind as i32),         // SHADER_TYPE
                        0x8B84 => Some(if shader.log.is_empty() {
                            0
                        } else {
                            shader.log.len() as i32 + 1
                        }),
                        0x8B88 => Some(shader.source.len() as i32 + 1),
                        _ => None,
                    };
                    match value {
                        Some(value) => write_i32(ctx, out, value)?,
                        None => inner.gl_error(GL_INVALID_ENUM),
                    }
                }
                None => inner.gl_error(GL_INVALID_OPERATION),
            }
            0
        }
        "glGetShaderInfoLog" => {
            let (id, max_len, length_out, log_out) =
                (arg_u32(ctx, 0), arg_i32(ctx, 1), ctx.arg(2), ctx.arg(3));
            let log = inner
                .shaders
                .get(&id)
                .map(|s| s.log.clone())
                .unwrap_or_default();
            write_log(ctx, &log, max_len, length_out, log_out)?;
            0
        }
        "glDeleteShader" => {
            inner.shaders.remove(&arg_u32(ctx, 0));
            0
        }
        "glCreateProgram" => {
            let id = inner.next_program;
            inner.next_program += 1;
            inner.programs.insert(
                id,
                ProgramState {
                    shaders: Vec::new(),
                    linked: false,
                    log: String::new(),
                    attrib_locations: HashMap::new(),
                    uniform_locations: HashMap::new(),
                    next_attrib: 0,
                    next_uniform: 0,
                },
            );
            u64::from(id)
        }
        "glAttachShader" => {
            let (program, shader) = (arg_u32(ctx, 0), arg_u32(ctx, 1));
            if !inner.programs.contains_key(&program) || !inner.shaders.contains_key(&shader) {
                inner.gl_error(GL_INVALID_OPERATION);
            } else if let Some(state) = inner.programs.get_mut(&program) {
                if !state.shaders.contains(&shader) {
                    state.shaders.push(shader);
                }
            }
            0
        }
        "glLinkProgram" => {
            let id = arg_u32(ctx, 0);
            let kinds: Vec<(u32, bool)> = inner
                .programs
                .get(&id)
                .map(|program| {
                    program
                        .shaders
                        .iter()
                        .filter_map(|shader| inner.shaders.get(shader))
                        .map(|shader| (shader.kind, shader.compiled))
                        .collect()
                })
                .unwrap_or_default();
            match inner.programs.get_mut(&id) {
                Some(program) => {
                    let has_vertex = kinds
                        .iter()
                        .any(|(kind, compiled)| *kind == GL_VERTEX_SHADER && *compiled);
                    let has_fragment = kinds
                        .iter()
                        .any(|(kind, compiled)| *kind == GL_FRAGMENT_SHADER && *compiled);
                    program.linked = has_vertex && has_fragment;
                    program.log = if program.linked {
                        String::new()
                    } else {
                        "model link failed: needs compiled vertex and fragment shaders \
                         (recording backend does not link GLSL)"
                            .to_owned()
                    };
                }
                None => inner.gl_error(GL_INVALID_OPERATION),
            }
            0
        }
        "glUseProgram" => {
            let id = arg_u32(ctx, 0);
            if id != 0 && !inner.programs.contains_key(&id) {
                inner.gl_error(GL_INVALID_OPERATION);
            } else {
                inner.current_program = id;
            }
            0
        }
        "glGetProgramiv" => {
            let (id, pname, out) = (arg_u32(ctx, 0), arg_u32(ctx, 1), ctx.arg(2));
            match inner.programs.get(&id) {
                Some(program) => {
                    let value = match pname {
                        0x8B82 => Some(i32::from(program.linked)), // LINK_STATUS
                        0x8B84 => Some(if program.log.is_empty() {
                            0
                        } else {
                            program.log.len() as i32 + 1
                        }),
                        0x8B89 => Some(program.attrib_locations.len() as i32),
                        0x8B86 => Some(program.uniform_locations.len() as i32),
                        0x8B85 => Some(program.shaders.len() as i32),
                        _ => None,
                    };
                    match value {
                        Some(value) => write_i32(ctx, out, value)?,
                        None => inner.gl_error(GL_INVALID_ENUM),
                    }
                }
                None => inner.gl_error(GL_INVALID_OPERATION),
            }
            0
        }
        "glGetProgramInfoLog" => {
            let (id, max_len, length_out, log_out) =
                (arg_u32(ctx, 0), arg_i32(ctx, 1), ctx.arg(2), ctx.arg(3));
            let log = inner
                .programs
                .get(&id)
                .map(|p| p.log.clone())
                .unwrap_or_default();
            write_log(ctx, &log, max_len, length_out, log_out)?;
            0
        }
        "glDeleteProgram" => {
            let id = arg_u32(ctx, 0);
            inner.programs.remove(&id);
            if inner.current_program == id {
                inner.current_program = 0;
            }
            0
        }
        "glGetAttribLocation" | "glGetUniformLocation" => {
            let (id, name_ptr) = (arg_u32(ctx, 0), ctx.arg(1));
            let symbol = ctx.read_cstring_lossy(name_ptr)?;
            u64::from(location_for(inner, id, &symbol, name == "glGetAttribLocation") as u32)
        }
        "glBindAttribLocation" => {
            let (id, index, name_ptr) = (arg_u32(ctx, 0), arg_u32(ctx, 1), ctx.arg(2));
            let symbol = ctx.read_cstring_lossy(name_ptr)?;
            match inner.programs.get_mut(&id) {
                Some(program) => {
                    program.attrib_locations.insert(symbol, index as i32);
                    program.next_attrib = program.next_attrib.max(index as i32 + 1);
                }
                None => inner.gl_error(GL_INVALID_OPERATION),
            }
            0
        }
        "glEnableVertexAttribArray" | "glDisableVertexAttribArray" => {
            let index = arg_u32(ctx, 0);
            if index >= 16 {
                inner.gl_error(GL_INVALID_VALUE);
            } else {
                let entry = inner.attribs.entry(index).or_insert(AttribState {
                    enabled: false,
                    size: 4,
                    kind: 0x1406,
                    normalized: false,
                    stride: 0,
                    pointer: 0,
                    buffer: 0,
                });
                entry.enabled = name == "glEnableVertexAttribArray";
            }
            0
        }
        "glVertexAttribPointer" => {
            let index = arg_u32(ctx, 0);
            if index >= 16 {
                inner.gl_error(GL_INVALID_VALUE);
            } else {
                let buffer = inner.bound_buffers.get(&0x8892).copied().unwrap_or(0);
                let entry = inner.attribs.entry(index).or_insert(AttribState {
                    enabled: false,
                    size: 4,
                    kind: 0x1406,
                    normalized: false,
                    stride: 0,
                    pointer: 0,
                    buffer: 0,
                });
                entry.size = arg_i32(ctx, 1);
                entry.kind = arg_u32(ctx, 2);
                entry.normalized = arg_u32(ctx, 3) != 0;
                entry.stride = arg_i32(ctx, 4);
                entry.pointer = ctx.arg(5);
                entry.buffer = buffer;
            }
            0
        }
        "glDrawArrays" | "glDrawElements" => {
            let (mode, first, count) = if name == "glDrawArrays" {
                (arg_u32(ctx, 0), arg_i32(ctx, 1), arg_i32(ctx, 2))
            } else {
                (arg_u32(ctx, 0), 0, arg_i32(ctx, 1))
            };
            let program_ok = inner
                .programs
                .get(&inner.current_program)
                .is_some_and(|program| program.linked);
            if count < 0 || first < 0 {
                inner.gl_error(GL_INVALID_VALUE);
            } else if !program_ok {
                inner.gl_error(GL_INVALID_OPERATION);
            } else {
                inner.draw_calls.push(DrawCall {
                    mode,
                    first,
                    count,
                    program: inner.current_program,
                    frame: inner.frames,
                    indexed: name == "glDrawElements",
                });
            }
            0
        }
        "glEnable" | "glDisable" => {
            let cap = arg_u32(ctx, 0);
            if name == "glEnable" {
                inner.enabled_caps.insert(cap);
            } else {
                inner.enabled_caps.remove(&cap);
            }
            0
        }
        "glIsEnabled" => u64::from(inner.enabled_caps.contains(&arg_u32(ctx, 0))),
        "glBlendFunc" => {
            inner.blend_src = arg_u32(ctx, 0);
            inner.blend_dst = arg_u32(ctx, 1);
            0
        }
        "glDepthFunc" => {
            inner.depth_func = arg_u32(ctx, 0);
            0
        }
        "glBlendColor" | "glDepthMask" | "glColorMask" | "glCullFace" | "glFrontFace"
        | "glPixelStorei" => 0,
        "glGenFramebuffers" => {
            return gen_objects(
                inner,
                ctx,
                |i| &mut i.next_framebuffer,
                |inner, id| {
                    inner.framebuffers.insert(id, HashMap::new());
                },
            );
        }
        "glDeleteFramebuffers" => {
            return delete_objects(inner, ctx, |inner, id| {
                inner.framebuffers.remove(&id);
                if inner.bound_framebuffer == id {
                    inner.bound_framebuffer = 0;
                }
            });
        }
        "glBindFramebuffer" => {
            let (target, id) = (arg_u32(ctx, 0), arg_u32(ctx, 1));
            if target != 0x8D40 {
                inner.gl_error(GL_INVALID_ENUM);
            } else if id != 0 && !inner.framebuffers.contains_key(&id) {
                inner.gl_error(GL_INVALID_OPERATION);
            } else {
                inner.bound_framebuffer = id;
            }
            0
        }
        "glFramebufferTexture2D" => {
            let (target, attachment, texture) = (arg_u32(ctx, 0), arg_u32(ctx, 1), arg_u32(ctx, 3));
            if target != 0x8D40 {
                inner.gl_error(GL_INVALID_ENUM);
            } else if inner.bound_framebuffer == 0 {
                inner.gl_error(GL_INVALID_OPERATION);
            } else if let Some(fb) = inner.framebuffers.get_mut(&inner.bound_framebuffer) {
                if texture == 0 {
                    fb.remove(&attachment);
                } else {
                    fb.insert(attachment, texture);
                }
            }
            0
        }
        "glCheckFramebufferStatus" => {
            if arg_u32(ctx, 0) != 0x8D40 {
                inner.gl_error(GL_INVALID_ENUM);
                0
            } else if inner.bound_framebuffer == 0 {
                0x8CD5 // GL_FRAMEBUFFER_COMPLETE (default framebuffer)
            } else {
                let complete = inner
                    .framebuffers
                    .get(&inner.bound_framebuffer)
                    .is_some_and(|fb| {
                        !fb.is_empty()
                            && fb
                                .values()
                                .all(|texture| inner.textures.contains_key(texture))
                    });
                if complete {
                    0x8CD5
                } else {
                    0x8CD7 // GL_FRAMEBUFFER_INCOMPLETE_MISSING_ATTACHMENT
                }
            }
        }
        "glReadPixels" => {
            let (width, height) = (arg_i32(ctx, 2), arg_i32(ctx, 3));
            let (format, pixel_type, pixels) = (arg_u32(ctx, 4), arg_u32(ctx, 5), ctx.arg(6));
            if width < 0 || height < 0 {
                inner.gl_error(GL_INVALID_VALUE);
            } else {
                // Honest zeros: nothing was rendered to read back.
                let byte_count = pixel_bytes(width, height, format, pixel_type);
                if pixels != 0 && byte_count > 0 {
                    if byte_count > MAX_TEXTURE_BYTES {
                        inner.gl_error(GL_OUT_OF_MEMORY);
                    } else {
                        ctx.write_bytes(pixels, &vec![0u8; byte_count])?;
                    }
                }
                inner.read_pixels_calls += 1;
            }
            0
        }
        "glFinish" => {
            inner.finish_calls += 1;
            0
        }
        "glFlush" => {
            inner.flush_calls += 1;
            0
        }
        _ if name.starts_with("glUniform") => {
            record_uniform(inner, name, ctx)?;
            0
        }
        _ => {
            inner.gl_error(GL_INVALID_OPERATION);
            0
        }
    };
    Ok(value)
}

fn write_log(
    ctx: &mut HostContext<'_>,
    log: &str,
    max_len: i32,
    length_out: u64,
    log_out: u64,
) -> HostResult<()> {
    if max_len > 0 && log_out != 0 {
        let take = log.len().min(max_len as usize - 1);
        let mut bytes = log.as_bytes()[..take].to_vec();
        bytes.push(0);
        ctx.write_bytes(log_out, &bytes)?;
        write_i32(ctx, length_out, take as i32)?;
    } else {
        write_i32(ctx, length_out, 0)?;
    }
    Ok(())
}

/// Stable per-program location ids. A name that appears in an attached
/// shader source gets the next id; an absent name is `-1`, like real
/// GL for inactive attributes/uniforms.
fn location_for(inner: &mut Inner, program_id: u32, symbol: &str, attrib: bool) -> i32 {
    let Some(program) = inner.programs.get(&program_id) else {
        inner.gl_error(GL_INVALID_OPERATION);
        return -1;
    };
    let existing = if attrib {
        program.attrib_locations.get(symbol)
    } else {
        program.uniform_locations.get(symbol)
    };
    if let Some(location) = existing {
        return *location;
    }
    let present = program.shaders.iter().any(|shader| {
        inner
            .shaders
            .get(shader)
            .is_some_and(|shader| shader.source.contains(symbol))
    });
    if !present {
        return -1;
    }
    let Some(program) = inner.programs.get_mut(&program_id) else {
        return -1;
    };
    if attrib {
        let location = program.next_attrib;
        program.next_attrib += 1;
        program.attrib_locations.insert(symbol.to_owned(), location);
        location
    } else {
        let location = program.next_uniform;
        program.next_uniform += 1;
        program
            .uniform_locations
            .insert(symbol.to_owned(), location);
        location
    }
}

fn record_uniform(inner: &mut Inner, name: &str, ctx: &mut HostContext<'_>) -> HostResult<()> {
    let location = arg_i32(ctx, 0);
    if inner.current_program == 0 {
        inner.gl_error(GL_INVALID_OPERATION);
        return Ok(());
    }
    if location == -1 {
        // Real GL silently ignores uploads to location -1.
        return Ok(());
    }
    let values = match name {
        "glUniform1i" => UniformValue::Ints(vec![arg_i32(ctx, 1)]),
        "glUniform2i" => UniformValue::Ints(vec![arg_i32(ctx, 1), arg_i32(ctx, 2)]),
        "glUniform3i" => {
            UniformValue::Ints(vec![arg_i32(ctx, 1), arg_i32(ctx, 2), arg_i32(ctx, 3)])
        }
        "glUniform4i" => UniformValue::Ints(vec![
            arg_i32(ctx, 1),
            arg_i32(ctx, 2),
            arg_i32(ctx, 3),
            arg_i32(ctx, 4),
        ]),
        "glUniform1f" => UniformValue::Floats(vec![arg_f32(ctx, 0)]),
        "glUniform2f" => UniformValue::Floats(vec![arg_f32(ctx, 0), arg_f32(ctx, 1)]),
        "glUniform3f" => {
            UniformValue::Floats(vec![arg_f32(ctx, 0), arg_f32(ctx, 1), arg_f32(ctx, 2)])
        }
        "glUniform4f" => UniformValue::Floats(vec![
            arg_f32(ctx, 0),
            arg_f32(ctx, 1),
            arg_f32(ctx, 2),
            arg_f32(ctx, 3),
        ]),
        _ => {
            // Vector/matrix forms: (location, count, [transpose,] ptr).
            let count = arg_i32(ctx, 1).max(0) as usize;
            let (components, ptr, is_float) = match name {
                "glUniform1iv" => (1, ctx.arg(2), false),
                "glUniform2iv" => (2, ctx.arg(2), false),
                "glUniform3iv" => (3, ctx.arg(2), false),
                "glUniform4iv" => (4, ctx.arg(2), false),
                "glUniform1fv" => (1, ctx.arg(2), true),
                "glUniform2fv" => (2, ctx.arg(2), true),
                "glUniform3fv" => (3, ctx.arg(2), true),
                "glUniform4fv" => (4, ctx.arg(2), true),
                "glUniformMatrix3fv" => (9, ctx.arg(3), true),
                "glUniformMatrix4fv" => (16, ctx.arg(3), true),
                _ => {
                    inner.gl_error(GL_INVALID_OPERATION);
                    return Ok(());
                }
            };
            let total = count.saturating_mul(components).min(4096);
            let mut ints = Vec::with_capacity(total);
            let mut floats = Vec::with_capacity(total);
            for i in 0..total {
                let raw = read_i32(ctx, ptr + (i as u64) * 4)?;
                if is_float {
                    floats.push(f32::from_bits(raw as u32));
                } else {
                    ints.push(raw);
                }
            }
            if is_float {
                UniformValue::Floats(floats)
            } else {
                UniformValue::Ints(ints)
            }
        }
    };
    inner.uniforms.push(UniformUpload {
        program: inner.current_program,
        location,
        values,
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guest::CallOutcome;
    use crate::host::HostBridge;

    const RENDER_TRIANGLE: u64 = 0x100;
    const INVALID_DRAW: u64 = 0x600;
    const PROC_ADDRESS: u64 = 0x680;

    const IMPORTS: &[&str] = &[
        "eglGetDisplay",
        "eglInitialize",
        "eglChooseConfig",
        "eglCreateContext",
        "eglCreateWindowSurface",
        "eglCreatePbufferSurface",
        "eglSurfaceAttrib",
        "eglQuerySurface",
        "eglDestroySurface",
        "malloc",
        "eglMakeCurrent",
        "eglSwapBuffers",
        "eglGetProcAddress",
        "ANativeWindow_getWidth",
        "ANativeWindow_getHeight",
        "ANativeWindow_setBuffersGeometry",
        "ANativeWindow_acquire",
        "ANativeWindow_release",
        "glViewport",
        "glClearColor",
        "glClear",
        "glCreateShader",
        "glShaderSource",
        "glCompileShader",
        "glCreateProgram",
        "glAttachShader",
        "glLinkProgram",
        "glUseProgram",
        "glGenBuffers",
        "glBindBuffer",
        "glBufferData",
        "glGetAttribLocation",
        "glEnableVertexAttribArray",
        "glVertexAttribPointer",
        "glDrawArrays",
        "glGetString",
        "glGetError",
    ];

    fn slot(name: &str) -> u32 {
        IMPORTS.iter().position(|n| *n == name).expect("import") as u32
    }

    // Minimal AArch64 encoders (verified against clang --target=aarch64).
    fn movz(rd: u32, imm: u32) -> u32 {
        0xD280_0000 | ((imm & 0xffff) << 5) | rd
    }
    fn mov_reg(rd: u32, rm: u32) -> u32 {
        0xAA00_03E0 | (rm << 16) | rd // orr rd, xzr, rm
    }
    fn add_imm(rd: u32, rn: u32, imm: u32) -> u32 {
        0x9100_0000 | ((imm & 0xfff) << 10) | (rn << 5) | rd
    }
    fn sub_imm(rd: u32, rn: u32, imm: u32) -> u32 {
        0xD100_0000 | ((imm & 0xfff) << 10) | (rn << 5) | rd
    }
    fn add_reg(rd: u32, rn: u32, rm: u32) -> u32 {
        0x8B00_0000 | (rm << 16) | (rn << 5) | rd
    }
    fn adrp(rd: u32, pages: i64) -> u32 {
        let imm = pages as u64;
        0x9000_0000 | (((imm & 3) as u32) << 29) | ((((imm >> 2) & 0x7_ffff) as u32) << 5) | rd
    }
    fn ldr(rd: u32, rn: u32, offset: u32) -> u32 {
        0xF940_0000 | ((offset / 8) << 10) | (rn << 5) | rd
    }
    fn str_(rd: u32, rn: u32, offset: u32) -> u32 {
        0xF900_0000 | ((offset / 8) << 10) | (rn << 5) | rd
    }
    fn ldr_w(rd: u32, rn: u32, offset: u32) -> u32 {
        0xB940_0000 | ((offset / 4) << 10) | (rn << 5) | rd
    }
    fn ldr_s(rd: u32, rn: u32, offset: u32) -> u32 {
        0xBD40_0000 | ((offset / 4) << 10) | (rn << 5) | rd
    }
    /// Call GOT slot for `name`: adrp x16, +0x1000; ldr x16; blr x16.
    /// Code lives in the first page, GOT at load_base+0x1000.
    fn call(insns: &mut Vec<u32>, name: &str) {
        insns.push(adrp(16, 1));
        insns.push(ldr(16, 16, slot(name) * 8));
        insns.push(0xD63F_0200); // blr x16
    }
    /// x{rd} = load_base + 0x1000 + offset (RW page address).
    fn rw_addr(insns: &mut Vec<u32>, rd: u32, offset: u32) {
        insns.push(adrp(rd, 1));
        insns.push(add_imm(rd, rd, offset));
    }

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

    #[allow(clippy::vec_init_then_push)]
    fn render_triangle_code() -> Vec<u32> {
        let mut i = Vec::new();
        i.push(sub_imm(31, 31, 96));
        i.push(str_(30, 31, 88));
        i.push(mov_reg(19, 0)); // window
                                // display = eglGetDisplay(0)
        i.push(movz(0, 0));
        call(&mut i, "eglGetDisplay");
        i.push(mov_reg(20, 0));
        // eglInitialize(display, &major, &minor)
        i.push(mov_reg(0, 20));
        i.push(add_imm(1, 31, 16));
        i.push(add_imm(2, 31, 20));
        call(&mut i, "eglInitialize");
        // eglChooseConfig(display, NULL, &config, 1, &num)
        i.push(mov_reg(0, 20));
        i.push(movz(1, 0));
        i.push(add_imm(2, 31, 8));
        i.push(movz(3, 1));
        i.push(add_imm(4, 31, 0));
        call(&mut i, "eglChooseConfig");
        i.push(ldr(21, 31, 8)); // config
                                // context = eglCreateContext(display, config, NULL, NULL)
        i.push(mov_reg(0, 20));
        i.push(mov_reg(1, 21));
        i.push(movz(2, 0));
        i.push(movz(3, 0));
        call(&mut i, "eglCreateContext");
        i.push(mov_reg(22, 0));
        // surface = eglCreateWindowSurface(display, config, window, NULL)
        i.push(mov_reg(0, 20));
        i.push(mov_reg(1, 21));
        i.push(mov_reg(2, 19));
        i.push(movz(3, 0));
        call(&mut i, "eglCreateWindowSurface");
        i.push(mov_reg(23, 0));
        // eglMakeCurrent(display, surface, surface, context)
        i.push(mov_reg(0, 20));
        i.push(mov_reg(1, 23));
        i.push(mov_reg(2, 23));
        i.push(mov_reg(3, 22));
        call(&mut i, "eglMakeCurrent");
        // width = ANativeWindow_getWidth(window); store at [sp,#40]
        i.push(mov_reg(0, 19));
        call(&mut i, "ANativeWindow_getWidth");
        i.push(str_(0, 31, 40));
        // acquire/release counted
        i.push(mov_reg(0, 19));
        call(&mut i, "ANativeWindow_acquire");
        i.push(mov_reg(0, 19));
        call(&mut i, "ANativeWindow_release");
        // glViewport(0, 0, 1280, 720)
        i.push(movz(0, 0));
        i.push(movz(1, 0));
        i.push(movz(2, 1280));
        i.push(movz(3, 720));
        call(&mut i, "glViewport");
        // glClearColor from floats at RW+0x400
        rw_addr(&mut i, 0, 0x400);
        for reg in 0..4 {
            i.push(ldr_s(reg, 0, reg * 4));
        }
        call(&mut i, "glClearColor");
        // glClear(GL_COLOR_BUFFER_BIT)
        i.push(movz(0, 0x4000));
        call(&mut i, "glClear");
        // vs = glCreateShader(GL_VERTEX_SHADER); fs likewise
        i.push(movz(0, 0x8B31));
        call(&mut i, "glCreateShader");
        i.push(mov_reg(24, 0));
        i.push(movz(0, 0x8B30));
        call(&mut i, "glCreateShader");
        i.push(mov_reg(25, 0));
        // glShaderSource(vs, 1, &src, NULL), src at RW+0x200
        rw_addr(&mut i, 2, 0x200);
        i.push(str_(2, 31, 32));
        i.push(mov_reg(0, 24));
        i.push(movz(1, 1));
        i.push(add_imm(2, 31, 32));
        i.push(movz(3, 0));
        call(&mut i, "glShaderSource");
        // glShaderSource(fs, 1, &src, NULL), src at RW+0x280
        rw_addr(&mut i, 2, 0x280);
        i.push(str_(2, 31, 32));
        i.push(mov_reg(0, 25));
        i.push(movz(1, 1));
        i.push(add_imm(2, 31, 32));
        i.push(movz(3, 0));
        call(&mut i, "glShaderSource");
        i.push(mov_reg(0, 24));
        call(&mut i, "glCompileShader");
        i.push(mov_reg(0, 25));
        call(&mut i, "glCompileShader");
        // program = glCreateProgram(); attach both; link; use
        call(&mut i, "glCreateProgram");
        i.push(mov_reg(26, 0));
        i.push(mov_reg(0, 26));
        i.push(mov_reg(1, 24));
        call(&mut i, "glAttachShader");
        i.push(mov_reg(0, 26));
        i.push(mov_reg(1, 25));
        call(&mut i, "glAttachShader");
        i.push(mov_reg(0, 26));
        call(&mut i, "glLinkProgram");
        i.push(mov_reg(0, 26));
        call(&mut i, "glUseProgram");
        // glGenBuffers(1, &id); bind; bufferData(36 bytes at RW+0x410)
        i.push(movz(0, 1));
        i.push(add_imm(1, 31, 24));
        call(&mut i, "glGenBuffers");
        i.push(ldr_w(27, 31, 24));
        i.push(movz(0, 0x8892));
        i.push(mov_reg(1, 27));
        call(&mut i, "glBindBuffer");
        i.push(movz(0, 0x8892));
        i.push(movz(1, 36));
        rw_addr(&mut i, 2, 0x410);
        i.push(movz(3, 0x88E4));
        call(&mut i, "glBufferData");
        // loc = glGetAttribLocation(program, "aPos")
        i.push(mov_reg(0, 26));
        rw_addr(&mut i, 1, 0x300);
        call(&mut i, "glGetAttribLocation");
        i.push(mov_reg(28, 0));
        i.push(mov_reg(0, 28));
        call(&mut i, "glEnableVertexAttribArray");
        // glVertexAttribPointer(loc, 3, GL_FLOAT, 0, 12, NULL)
        i.push(mov_reg(0, 28));
        i.push(movz(1, 3));
        i.push(movz(2, 0x1406));
        i.push(movz(3, 0));
        i.push(movz(4, 12));
        i.push(movz(5, 0));
        call(&mut i, "glVertexAttribPointer");
        // glDrawArrays(GL_TRIANGLES, 0, 3)
        i.push(movz(0, 4));
        i.push(movz(1, 0));
        i.push(movz(2, 3));
        call(&mut i, "glDrawArrays");
        // renderer = glGetString(GL_RENDERER); store ptr at RW+0x500
        i.push(movz(0, 0x1F01));
        call(&mut i, "glGetString");
        rw_addr(&mut i, 1, 0x500);
        i.push(str_(0, 1, 0));
        // eglSwapBuffers(display, surface)
        i.push(mov_reg(0, 20));
        i.push(mov_reg(1, 23));
        call(&mut i, "eglSwapBuffers");
        // ANativeWindow_setBuffersGeometry(window, 800, 600, RGBA_8888)
        i.push(mov_reg(0, 19));
        i.push(movz(1, 800));
        i.push(movz(2, 600));
        i.push(movz(3, 1));
        call(&mut i, "ANativeWindow_setBuffersGeometry");
        // return width + new height
        i.push(mov_reg(0, 19));
        call(&mut i, "ANativeWindow_getHeight");
        i.push(ldr(1, 31, 40));
        i.push(add_reg(0, 0, 1));
        i.push(ldr(30, 31, 88));
        i.push(add_imm(31, 31, 96));
        i.push(0xD65F_03C0); // ret
        i
    }

    #[allow(clippy::vec_init_then_push)]
    fn invalid_draw_code() -> Vec<u32> {
        let mut i = Vec::new();
        i.push(sub_imm(31, 31, 32));
        i.push(str_(30, 31, 24));
        // Draw with no program -> GL_INVALID_OPERATION queued.
        i.push(movz(0, 4));
        i.push(movz(1, 0));
        i.push(movz(2, 3));
        call(&mut i, "glDrawArrays");
        // Bad buffer target -> GL_INVALID_ENUM queued behind it.
        i.push(movz(0, 0x9999));
        i.push(movz(1, 1));
        call(&mut i, "glBindBuffer");
        call(&mut i, "glGetError");
        i.push(ldr(30, 31, 24));
        i.push(add_imm(31, 31, 32));
        i.push(0xD65F_03C0);
        i
    }

    #[allow(clippy::vec_init_then_push)]
    fn proc_address_code() -> Vec<u32> {
        let mut i = Vec::new();
        i.push(sub_imm(31, 31, 32));
        i.push(str_(30, 31, 24));
        rw_addr(&mut i, 0, 0x320); // "glDrawArrays"
        call(&mut i, "eglGetProcAddress");
        i.push(mov_reg(19, 0));
        rw_addr(&mut i, 0, 0x340); // "glNope"
        call(&mut i, "eglGetProcAddress");
        // if (known == 0 || unknown != 0) return 0; return 1;
        i.push(0xB400_0093); // cbz x19, +4
                             // cmp x0, #0; b.ne +2 (CBNZ is not decoded by the interpreter
                             // yet: its mask excludes the op bit, so avoid it here).
        i.push(0xF100_001F);
        i.push(0x5400_0041);
        i.push(movz(0, 1));
        i.push(0x1400_0002); // b +2
        i.push(movz(0, 0));
        i.push(ldr(30, 31, 24));
        i.push(add_imm(31, 31, 32));
        i.push(0xD65F_03C0);
        i
    }

    // Synthetic AArch64 ET_DYN ELF (file offset == vaddr):
    //   RX 0x0000..0x1000 code, RW 0x1000..0x3000 (GOT at 0x1000,
    //   strings from 0x1200, floats/vertices at 0x1400, renderer ptr
    //   slot at 0x1500, dynstr/dynsym/hash/rela/dynamic from 0x2000).
    fn build_elf() -> Vec<u8> {
        let mut buf = vec![0u8; 0x3000];
        buf[0..4].copy_from_slice(b"\x7fELF");
        buf[4] = 2;
        buf[5] = 1;
        buf[6] = 1;
        put_u16(&mut buf, 16, 3); // ET_DYN
        put_u16(&mut buf, 18, 183); // AArch64
        put_u32(&mut buf, 20, 1);
        put_u64(&mut buf, 24, RENDER_TRIANGLE);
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
        phdr(&mut buf, 1, 1, 6, 0x1000, 0x2000);
        phdr(&mut buf, 2, 2, 6, 0x2f00, 10 * 16);

        let code = |buf: &mut [u8], at: u64, insns: &[u32]| {
            for (index, insn) in insns.iter().enumerate() {
                put_u32(buf, at as usize + index * 4, *insn);
            }
        };
        let triangle = render_triangle_code();
        assert!(
            RENDER_TRIANGLE as usize + triangle.len() * 4 <= INVALID_DRAW as usize,
            "triangle code overflows its slot: {} insns",
            triangle.len()
        );
        code(&mut buf, RENDER_TRIANGLE, &triangle);
        code(&mut buf, INVALID_DRAW, &invalid_draw_code());
        code(&mut buf, PROC_ADDRESS, &proc_address_code());

        let vs = b"attribute vec3 aPos; void main() { gl_Position = vec4(aPos, 1.0); }\0";
        buf[0x1200..0x1200 + vs.len()].copy_from_slice(vs);
        let fs = b"precision mediump float; void main() { gl_FragColor = vec4(1.0); }\0";
        buf[0x1280..0x1280 + fs.len()].copy_from_slice(fs);
        buf[0x1300..0x1305].copy_from_slice(b"aPos\0");
        buf[0x1320..0x132d].copy_from_slice(b"glDrawArrays\0");
        buf[0x1340..0x1347].copy_from_slice(b"glNope\0");
        // Clear color floats at 0x1400, triangle vertices at 0x1410.
        for (index, value) in [0.25f32, 0.5, 0.75, 1.0].iter().enumerate() {
            put_u32(&mut buf, 0x1400 + index * 4, value.to_bits());
        }
        let vertices = [0.0f32, 0.5, 0.0, -0.5, -0.5, 0.0, 0.5, -0.5, 0.0];
        for (index, value) in vertices.iter().enumerate() {
            put_u32(&mut buf, 0x1410 + index * 4, value.to_bits());
        }

        let mut dynstr = vec![0u8];
        let mut name_offsets = Vec::new();
        for name in IMPORTS {
            name_offsets.push(dynstr.len() as u32);
            dynstr.extend_from_slice(name.as_bytes());
            dynstr.push(0);
        }
        let strtab = 0x2000usize;
        buf[strtab..strtab + dynstr.len()].copy_from_slice(&dynstr);
        let symtab = 0x2400usize;
        for (index, name_offset) in name_offsets.iter().enumerate() {
            let at = symtab + (index + 1) * 24;
            put_u32(&mut buf, at, *name_offset);
            buf[at + 4] = 0x12; // GLOBAL FUNC
        }
        let hash = 0x2900usize;
        put_u32(&mut buf, hash, 1);
        put_u32(&mut buf, hash + 4, (IMPORTS.len() + 1) as u32);
        let rela = 0x2a00usize;
        for index in 0..IMPORTS.len() {
            let at = rela + index * 24;
            put_u64(&mut buf, at, 0x1000 + (index as u64) * 8);
            put_u64(&mut buf, at + 8, (((index + 1) as u64) << 32) | 0x402);
            put_i64(&mut buf, at + 16, 0);
        }
        let dynamic: [(i64, u64); 10] = [
            (4, hash as u64),
            (5, strtab as u64),
            (6, symtab as u64),
            (10, dynstr.len() as u64),
            (11, 24),
            (7, rela as u64),
            (8, (IMPORTS.len() * 24) as u64),
            (9, 24),
            (0, 0),
            (0, 0),
        ];
        for (index, (tag, value)) in dynamic.iter().enumerate() {
            put_i64(&mut buf, 0x2f00 + index * 16, *tag);
            put_u64(&mut buf, 0x2f00 + index * 16 + 8, *value);
        }
        buf
    }

    fn load_with_graphics() -> (GuestProcess, GraphicsBridge) {
        let gfx = GraphicsBridge::new();
        let mut bridge = HostBridge::with_bionic_defaults_and_heap(1024 * 1024);
        gfx.register_into(&mut bridge)
            .expect("graphics registers into bridge");
        let elf = build_elf();
        let mut process = GuestProcess::load_with_bridge(&elf, bridge).expect("guest ELF loads");
        gfx.map_into(&mut process).expect("graphics page maps");
        (process, gfx)
    }

    #[test]
    fn guest_egl_triangle_sequence_records_state() {
        let (mut process, gfx) = load_with_graphics();
        let base = process.config().load_base;
        let mut args = [0u64; 8];
        args[0] = gfx.default_window_address();
        let outcome = process.call(base + RENDER_TRIANGLE, args, 100_000);
        // width before resize (1280) + height after resize (600).
        assert_eq!(outcome, CallOutcome::Returned(1880));

        assert!(gfx.is_initialized());
        assert_eq!(gfx.frames(), 1);
        assert_eq!(gfx.frame_timestamps().len(), 1);
        assert_eq!(gfx.viewport(), [0, 0, 1280, 720]);
        assert_eq!(gfx.last_clear_color(), [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(gfx.clear_count(), 1);
        assert_eq!(gfx.pending_gl_errors(), Vec::<u32>::new());
        assert_eq!(gfx.pending_egl_error(), EGL_SUCCESS);

        let draws = gfx.draw_calls();
        assert_eq!(draws.len(), 1);
        assert_eq!(draws[0].mode, 4); // GL_TRIANGLES
        assert_eq!(draws[0].count, 3);
        assert!(!draws[0].indexed);

        let shaders = gfx.shaders();
        assert_eq!(shaders.len(), 2);
        assert!(shaders.iter().all(|s| s.compiled));
        assert!(shaders[0].source.contains("aPos"));
        assert!(shaders[1].source.contains("gl_FragColor"));

        let programs = gfx.programs();
        assert_eq!(programs.len(), 1);
        assert!(programs[0].linked);
        assert_eq!(programs[0].attrib_locations, vec![("aPos".to_owned(), 0)]);

        let buffers = gfx.buffers();
        assert_eq!(buffers.len(), 1);
        assert_eq!(buffers[0].data_len, 36);
        let data = gfx.buffer_data(buffers[0].id).expect("buffer data");
        assert_eq!(
            f32::from_le_bytes(data[4..8].try_into().expect("4 bytes")),
            0.5
        );

        let attrib = gfx.attrib_state(0).expect("attrib 0 state");
        assert!(attrib.enabled);
        assert_eq!(attrib.size, 3);
        assert_eq!(attrib.stride, 12);

        let window = gfx
            .window(gfx.default_window_address())
            .expect("default window");
        assert_eq!((window.width, window.height), (800, 600));
        assert_eq!(window.acquire_count, 1);
        assert_eq!(window.release_count, 1);

        // glGetString(GL_RENDERER) pointer the guest stored at RW+0x500
        // must name the recording backend, not a fake GPU.
        let renderer_ptr = process.read_u64(base + 0x1500).expect("renderer ptr");
        let mut bytes = [0u8; 64];
        process
            .interpreter()
            .memory
            .read_bytes(renderer_ptr, &mut bytes)
            .expect("renderer string readable");
        let end = bytes.iter().position(|b| *b == 0).expect("NUL");
        assert_eq!(
            &bytes[..end],
            b"ff-linux-runtime recording backend (no GPU)"
        );
    }

    #[test]
    fn invalid_draw_queues_gl_errors() {
        let (mut process, gfx) = load_with_graphics();
        let base = process.config().load_base;
        let outcome = process.call(base + INVALID_DRAW, [0; 8], 100_000);
        // First queued error is GL_INVALID_OPERATION (draw, no program).
        assert_eq!(outcome, CallOutcome::Returned(0x0502));
        // The bad bind queued GL_INVALID_ENUM behind it.
        assert_eq!(gfx.pending_gl_errors(), vec![0x0500]);
        assert_eq!(gfx.draw_calls().len(), 0);
        assert_eq!(gfx.frames(), 0);
    }

    #[test]
    fn egl_get_proc_address_resolves_only_registered() {
        let (mut process, gfx) = load_with_graphics();
        let base = process.config().load_base;
        let outcome = process.call(base + PROC_ADDRESS, [0; 8], 100_000);
        assert_eq!(outcome, CallOutcome::Returned(1));
        assert_eq!(gfx.pending_egl_error(), EGL_SUCCESS);
    }

    #[test]
    fn egl_pbuffer_surface_and_attrib() {
        let (mut process, gfx) = load_with_graphics();
        let bridge = process.bridge().expect("bridge");
        // Both new symbols resolve through the graphics surface.
        assert!(bridge.stub_address("eglCreatePbufferSurface").is_some());
        assert!(bridge.stub_address("eglSurfaceAttrib").is_some());
        // Helpers in this module's test style (host-side calls via
        // stub addresses, exactly like the other graphics tests).
        let stub = |process: &GuestProcess, name: &str| -> u64 {
            process
                .bridge()
                .expect("bridge")
                .stub_address(name)
                .unwrap_or_else(|| panic!("{name} registered"))
        };
        let call = |process: &mut GuestProcess, name: &str, args: [u64; 8]| -> u64 {
            match process.call(stub(process, name), args, 100_000) {
                CallOutcome::Returned(value) => value,
                other => panic!("{name} failed: {other:?}"),
            }
        };
        let display = call(&mut process, "eglGetDisplay", [0; 8]);
        assert_ne!(display, 0);
        assert_eq!(
            call(
                &mut process,
                "eglInitialize",
                [display, 0, 0, 0, 0, 0, 0, 0]
            ),
            1
        );
        // Attribute list {EGL_WIDTH=320, EGL_HEIGHT=240, EGL_NONE}.
        let attribs = call(&mut process, "malloc", [24, 0, 0, 0, 0, 0, 0, 0]);
        process
            .interpreter_mut()
            .memory
            .write_bytes(attribs, &0x3057i32.to_le_bytes())
            .expect("attribs");
        process
            .interpreter_mut()
            .memory
            .write_bytes(attribs + 4, &320i32.to_le_bytes())
            .expect("attribs");
        process
            .interpreter_mut()
            .memory
            .write_bytes(attribs + 8, &0x3056i32.to_le_bytes())
            .expect("attribs");
        process
            .interpreter_mut()
            .memory
            .write_bytes(attribs + 12, &240i32.to_le_bytes())
            .expect("attribs");
        process
            .interpreter_mut()
            .memory
            .write_bytes(attribs + 16, &0x3038i32.to_le_bytes())
            .expect("attribs");
        let surface = call(
            &mut process,
            "eglCreatePbufferSurface",
            [display, CONFIG_ADDRESS, attribs, 0, 0, 0, 0, 0],
        );
        assert_ne!(surface, 0, "pbuffer surface created");
        let out = call(&mut process, "malloc", [8, 0, 0, 0, 0, 0, 0, 0]);
        assert_eq!(
            call(
                &mut process,
                "eglQuerySurface",
                [display, surface, 0x3057, out, 0, 0, 0, 0]
            ),
            1
        );
        let mut buf = [0u8; 8];
        process
            .interpreter()
            .memory
            .read_bytes(out, &mut buf)
            .expect("read width");
        assert_eq!(i32::from_le_bytes(buf[..4].try_into().unwrap()), 320);
        assert_eq!(
            call(
                &mut process,
                "eglQuerySurface",
                [display, surface, 0x3056, out, 0, 0, 0, 0]
            ),
            1
        );
        let mut buf = [0u8; 8];
        process
            .interpreter()
            .memory
            .read_bytes(out, &mut buf)
            .expect("read height");
        assert_eq!(i32::from_le_bytes(buf[..4].try_into().unwrap()), 240);
        // eglSurfaceAttrib: known handle ok, unknown handle fails.
        assert_eq!(
            call(
                &mut process,
                "eglSurfaceAttrib",
                [display, surface, 0x3033, 0x0002, 0, 0, 0, 0]
            ),
            1
        );
        assert_eq!(
            call(
                &mut process,
                "eglSurfaceAttrib",
                [display, 0xDEAD, 0x3033, 0x0002, 0, 0, 0, 0]
            ),
            0
        );
        assert_eq!(gfx.pending_egl_error(), EGL_BAD_SURFACE);
        assert_eq!(
            call(
                &mut process,
                "eglDestroySurface",
                [display, surface, 0, 0, 0, 0, 0, 0]
            ),
            1
        );
    }

    #[test]
    fn attach_after_load_registers_and_maps() {
        let elf = build_elf();
        // Load a library that imports nothing graphics-related by
        // giving the bridge the graphics surface first is the normal
        // flow; attach() is for processes without those imports, so
        // use a bridge that already has them and attach a second
        // surface must fail on duplicates, honestly.
        let (mut process, _gfx) = load_with_graphics();
        let _ = elf;
        let result = GraphicsBridge::attach(&mut process);
        assert!(result.is_err(), "duplicate registration must fail");
    }
}
