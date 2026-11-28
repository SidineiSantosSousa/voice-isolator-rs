//! The ROCm/HIP backend for AMD GPUs.
//!
//! The HIP runtime (`amdhip64`), the run-time compiler (`hiprtc`) and
//! `hipblas` are loaded dynamically, so the binary builds and runs without
//! the HIP SDK and uses the GPU wherever it is installed (on Windows the AMD
//! HIP SDK sets `HIP_PATH`; on Linux ROCm lives in `/opt/rocm`). The kernels
//! in `kernels.hip` are compiled once per device for the GPU in use; matrix
//! products go to hipBLAS (rocBLAS underneath). Device memory is pooled by
//! size so the many short-lived activations of a forward pass do not each pay
//! for `hipMalloc`.
//!
//! HIP's current device is a per-thread setting, so every entry point makes
//! its own device current before it calls into HIP, under the device's lock:
//! a `Hip` can be shared between threads and several can coexist (`rocm:0`
//! and `rocm:1`). One `Hip` exists per device index (`Hip::shared`); its
//! pool, hipBLAS handle and kernel module are released when the last user
//! and the last buffer are gone.
//!
//! This is the only module that calls HIP; every `unsafe` block calls an
//! entry point with arguments that match its C signature.

use std::collections::HashMap;
use std::ffi::{c_char, c_int, c_uint, c_void, CStr, CString};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, MutexGuard, Weak};

use anyhow::{anyhow, bail, Context, Result};
use libloading::{Library, Symbol};

use super::{Gemm, MambaDims, Mask, Mat, QkvSplit, Tensor};

const KERNELS: &str = include_str!("kernels.hip");
/// The compiler flags of the kernels (part of the name of a kept code object).
const KERNEL_FLAGS: &str = "-O3";
const KERNEL_NAMES: &[&str] = &[
    "add_bias",
    "layernorm",
    "gelu",
    "add",
    "film",
    "transpose12",
    "flip_time",
    "split_qkv",
    "masked_softmax",
    "exclusive_proj",
    "conv_silu",
    "softplus_bias",
    "selective_scan",
    "selective_scan_wide",
    "compact",
    "copy_f32",
    "linear_small",
    "linear_split",
    "dtln_spectrum",
    "dtln_synth",
    "dtln_gates",
    "dtln_cell",
    "dtln_dense",
    "dtln_linear",
    "dtln_norm",
    "selective_scan_states",
    "banded_linear",
    "dfn_conv",
    "dfn_convt",
    "dfn_grouped",
    "dfn_affine",
    "dfn_gru_cell",
    "dfn_swap",
];
const BLOCK: u32 = 256;
/// States the scan kernel keeps in registers; more go through the
/// `selective_scan_wide` kernel, which keeps them in device memory.
/// Must equal `MAX_STATES` in `kernels.hip`.
pub const MAX_REGISTER_STATES: usize = 32;
/// Products of at most this many rows go to the `linear_small` kernel
/// (lever `small_linear`): hipBLAS spends about 21 us on a product however
/// small, and a block of a stream has a hundred of them.
pub const SMALL_LINEAR_ROWS: usize = 256;
/// Up to this many (row, channel) pairs the scan runs with a thread per
/// state (lever `scan_states`); above it every thread is busy anyway and the
/// register kernel does less bookkeeping.
pub const SCAN_STATES_PAIRS: usize = 16384;
/// The same limit with lever `scan_states_time`: it also takes in the time
/// scan of a stream (46 bands x 1024 channels, twice with two lanes).
pub const SCAN_STATES_PAIRS_TIME: usize = 131072;
const HIPBLAS_OP_N: c_int = 111;
const HIPBLAS_OP_T: c_int = 112;
const MEMCPY_H2D: c_int = 1;
const MEMCPY_D2H: c_int = 2;
const MEMCPY_D2D: c_int = 3;
const UNAVAILABLE: &str = "ROCm/HIP is not available (install the AMD HIP SDK or set VOICE_ISOLATOR_HIP_PATH, or use --device cpu)";

type HipError = c_int;

struct Api {
    _hip: Library,
    _rtc: Library,
    _blas: Library,
    init: unsafe extern "C" fn(c_uint) -> HipError,
    get_device_count: unsafe extern "C" fn(*mut c_int) -> HipError,
    set_device: unsafe extern "C" fn(c_int) -> HipError,
    device_get: unsafe extern "C" fn(*mut c_int, c_int) -> HipError,
    device_get_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> HipError,
    malloc: unsafe extern "C" fn(*mut *mut c_void, usize) -> HipError,
    free: unsafe extern "C" fn(*mut c_void) -> HipError,
    memcpy: unsafe extern "C" fn(*mut c_void, *const c_void, usize, c_int) -> HipError,
    memset: unsafe extern "C" fn(*mut c_void, c_int, usize) -> HipError,
    synchronize: unsafe extern "C" fn() -> HipError,
    error_string: unsafe extern "C" fn(HipError) -> *const c_char,
    module_load_data: unsafe extern "C" fn(*mut *mut c_void, *const c_void) -> HipError,
    module_unload: unsafe extern "C" fn(*mut c_void) -> HipError,
    module_get_function:
        unsafe extern "C" fn(*mut *mut c_void, *mut c_void, *const c_char) -> HipError,
    #[allow(clippy::type_complexity)]
    launch: unsafe extern "C" fn(
        *mut c_void,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> HipError,
    rtc_create: unsafe extern "C" fn(
        *mut *mut c_void,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> c_int,
    rtc_compile: unsafe extern "C" fn(*mut c_void, c_int, *const *const c_char) -> c_int,
    rtc_log_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    rtc_log: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    rtc_code_size: unsafe extern "C" fn(*mut c_void, *mut usize) -> c_int,
    rtc_code: unsafe extern "C" fn(*mut c_void, *mut c_char) -> c_int,
    rtc_destroy: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    blas_create: unsafe extern "C" fn(*mut *mut c_void) -> c_int,
    blas_destroy: unsafe extern "C" fn(*mut c_void) -> c_int,
    #[allow(clippy::type_complexity)]
    sgemm: unsafe extern "C" fn(
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const f32,
        *const f32,
        c_int,
        *const f32,
        c_int,
        *const f32,
        *mut f32,
        c_int,
    ) -> c_int,
    #[allow(clippy::type_complexity)]
    sgemm_batched: unsafe extern "C" fn(
        *mut c_void,
        c_int,
        c_int,
        c_int,
        c_int,
        c_int,
        *const f32,
        *const f32,
        c_int,
        i64,
        *const f32,
        c_int,
        i64,
        *const f32,
        *mut f32,
        c_int,
        i64,
        c_int,
    ) -> c_int,
}

fn sym<T: Copy>(lib: &Library, name: &str) -> Result<T> {
    // SAFETY: the caller names the C signature `T` of the exported symbol.
    let s: Symbol<T> =
        unsafe { lib.get(name.as_bytes()) }.with_context(|| format!("missing symbol {name}"))?;
    Ok(*s)
}

/// Directories of an installed SDK, most specific first.
fn sdk_dirs() -> Vec<PathBuf> {
    let mut dirs = vec![];
    let from_variable = |var: &str, dirs: &mut Vec<PathBuf>| {
        if let Some(p) = std::env::var_os(var).filter(|p| !p.is_empty()) {
            let p = PathBuf::from(p);
            dirs.push(p.join("bin"));
            dirs.push(p.join("lib"));
            dirs.push(p);
        }
    };
    // this program's own variable is an explicit choice and comes first;
    // then the libraries shipped with the program (an installer's `rocm`
    // folder beside it), which were tested with it; then an SDK installed on
    // the machine, by its variables or its usual place
    from_variable("VOICE_ISOLATOR_HIP_PATH", &mut dirs);
    if let Some(beside) = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(|d| d.join("rocm")))
    {
        dirs.push(beside);
    }
    from_variable("HIP_PATH", &mut dirs);
    from_variable("ROCM_PATH", &mut dirs);
    let roots: &[&str] = if cfg!(windows) {
        &["C:\\Program Files\\AMD\\ROCm"]
    } else {
        &["/opt"]
    };
    for root in roots {
        if let Ok(entries) = std::fs::read_dir(root) {
            let mut found: Vec<PathBuf> =
                entries.filter_map(|e| e.ok().map(|e| e.path())).collect();
            found.sort();
            found.reverse();
            for p in found {
                if cfg!(windows)
                    || p.file_name()
                        .is_some_and(|n| n.to_string_lossy().starts_with("rocm"))
                {
                    dirs.push(p.join(if cfg!(windows) { "bin" } else { "lib" }));
                }
            }
        }
    }
    dirs.retain(|d| d.is_dir());
    dirs
}

/// Where the libraries are looked for: the SDK, then the loader's own places
/// (a runtime reachable only through PATH, or a distribution's lib folders).
fn search_dirs() -> Vec<PathBuf> {
    let mut dirs = sdk_dirs();
    let var = if cfg!(windows) {
        "PATH"
    } else {
        "LD_LIBRARY_PATH"
    };
    if let Some(p) = std::env::var_os(var) {
        dirs.extend(std::env::split_paths(&p).filter(|d| !d.as_os_str().is_empty()));
    }
    if !cfg!(windows) {
        for d in [
            "/usr/lib64",
            "/usr/lib/x86_64-linux-gnu",
            "/usr/lib",
            "/usr/local/lib",
        ] {
            dirs.push(PathBuf::from(d));
        }
    }
    dirs
}

/// The libraries in `dir` whose file name starts with one of `prefixes`
/// (and none of `exclude`), newest name first.
fn candidates(dir: &std::path::Path, prefixes: &[&str], exclude: &[&str]) -> Vec<PathBuf> {
    let ext = if cfg!(windows) { ".dll" } else { ".so" };
    let Ok(entries) = std::fs::read_dir(dir) else {
        return vec![];
    };
    let mut names: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| {
            let n = p
                .file_name()
                .map(|n| n.to_string_lossy().to_lowercase())
                .unwrap_or_default();
            prefixes.iter().any(|pre| n.starts_with(pre))
                && !exclude.iter().any(|x| n.starts_with(x))
                && (n.ends_with(ext) || n.contains(".so."))
        })
        .collect();
    names.sort();
    names.reverse();
    names
}

/// The first library in `dirs` whose file name starts with one of
/// `prefixes` (and none of `exclude`), else the plain fallback names for
/// the system's own search.
fn find_library(
    dirs: &[PathBuf],
    prefixes: &[&str],
    exclude: &[&str],
    fallback: &[&str],
) -> Result<Library> {
    let mut errors = vec![];
    for dir in dirs {
        for path in candidates(dir, prefixes, exclude) {
            // SAFETY: loading a vendor library runs its initializers; these
            // are the AMD runtime libraries the user installed.
            match unsafe { Library::new(&path) } {
                Ok(lib) => return Ok(lib),
                Err(e) => errors.push(format!("{}: {e}", path.display())),
            }
        }
    }
    for name in fallback {
        // SAFETY: as above, a system-installed AMD runtime library.
        match unsafe { Library::new(name) } {
            Ok(lib) => return Ok(lib),
            Err(e) => errors.push(format!("{name}: {e}")),
        }
    }
    errors.truncate(4);
    bail!("could not load {}: {}", prefixes[0], errors.join("; "))
}

/// The HIP runtime that is already in the process (hipBLAS's own rocBLAS
/// brought it in), so that this program and rocBLAS share one runtime.
fn loaded_runtime(names: &[&str]) -> Option<Library> {
    for name in names {
        #[cfg(windows)]
        if let Ok(lib) = libloading::os::windows::Library::open_already_loaded(name) {
            return Some(lib.into());
        }
        #[cfg(target_os = "linux")]
        {
            const RTLD_NOLOAD: std::ffi::c_int = 4;
            // SAFETY: RTLD_NOLOAD only finds an object that is already loaded.
            if let Ok(lib) = unsafe {
                libloading::os::unix::Library::open(
                    Some(name),
                    libloading::os::unix::RTLD_NOW | RTLD_NOLOAD,
                )
            } {
                return Some(lib.into());
            }
        }
        #[cfg(not(any(windows, target_os = "linux")))]
        let _ = name;
    }
    None
}

const RUNTIME_PREFIXES: &[&str] = &["amdhip64", "libamdhip64"];
const RUNTIME_NAMES: &[&str] = &[
    "amdhip64_7.dll",
    "amdhip64_6.dll",
    "amdhip64.dll",
    "libamdhip64.so.7",
    "libamdhip64.so.6",
    "libamdhip64.so.5",
    "libamdhip64.so",
];
const RTC_PREFIXES: &[&str] = &["hiprtc", "libhiprtc"];
const RTC_EXCLUDE: &[&str] = &["hiprtc-builtins", "libhiprtc-builtins"];
const RTC_NAMES: &[&str] = &[
    "libhiprtc.so.7",
    "libhiprtc.so.6",
    "libhiprtc.so.5",
    "libhiprtc.so",
];
const BLAS_PREFIXES: &[&str] = &["hipblas", "libhipblas"];
const BLAS_EXCLUDE: &[&str] = &["hipblaslt", "libhipblaslt"];
const BLAS_NAMES: &[&str] = &[
    "hipblas.dll",
    "libhipblas.so.3",
    "libhipblas.so.2",
    "libhipblas.so",
];

impl Api {
    fn load() -> Result<Api> {
        // dependent DLLs (rocblas, its kernels, the compiler) are found
        // beside the SDK's own
        if cfg!(windows) {
            let mut path = sdk_dirs();
            if let Some(p) = std::env::var_os("PATH") {
                let existing: Vec<PathBuf> = std::env::split_paths(&p).collect();
                path.retain(|d| !existing.contains(d));
                path.extend(existing);
            }
            if let Ok(joined) = std::env::join_paths(path) {
                std::env::set_var("PATH", joined);
            }
        }
        // The three libraries must belong to one install. An SDK is the
        // folder that ships hipBLAS and hiprtc together; the graphics
        // driver's own folder (System32, first on PATH) only has the
        // runtime, and taking the runtime there with the other two from an
        // SDK of another version would run rocBLAS on a second runtime.
        let home: Vec<PathBuf> = search_dirs()
            .into_iter()
            .find(|d| {
                !candidates(d, BLAS_PREFIXES, BLAS_EXCLUDE).is_empty()
                    && !candidates(d, RTC_PREFIXES, RTC_EXCLUDE).is_empty()
            })
            .into_iter()
            .collect();
        let (hip, rtc, blas);
        if home
            .iter()
            .any(|d| !candidates(d, RUNTIME_PREFIXES, &[]).is_empty())
        {
            // the SDK's own runtime first: rocBLAS then binds to it by name
            hip = find_library(&home, RUNTIME_PREFIXES, &[], &[])?;
            rtc = find_library(&home, RTC_PREFIXES, RTC_EXCLUDE, &[])?;
            blas = find_library(&home, BLAS_PREFIXES, BLAS_EXCLUDE, &[])?;
        } else {
            // hipBLAS first; the runtime is the one its rocBLAS brought in
            blas = find_library(&home, BLAS_PREFIXES, BLAS_EXCLUDE, BLAS_NAMES)?;
            rtc = find_library(&home, RTC_PREFIXES, RTC_EXCLUDE, RTC_NAMES)?;
            hip = match loaded_runtime(RUNTIME_NAMES) {
                Some(lib) => lib,
                None => find_library(&[], RUNTIME_PREFIXES, &[], RUNTIME_NAMES)?,
            };
        }
        Ok(Api {
            init: sym(&hip, "hipInit")?,
            get_device_count: sym(&hip, "hipGetDeviceCount")?,
            set_device: sym(&hip, "hipSetDevice")?,
            device_get: sym(&hip, "hipDeviceGet")?,
            device_get_name: sym(&hip, "hipDeviceGetName")?,
            malloc: sym(&hip, "hipMalloc")?,
            free: sym(&hip, "hipFree")?,
            memcpy: sym(&hip, "hipMemcpy")?,
            memset: sym(&hip, "hipMemset")?,
            synchronize: sym(&hip, "hipDeviceSynchronize")?,
            error_string: sym(&hip, "hipGetErrorString")?,
            module_load_data: sym(&hip, "hipModuleLoadData")?,
            module_unload: sym(&hip, "hipModuleUnload")?,
            module_get_function: sym(&hip, "hipModuleGetFunction")?,
            launch: sym(&hip, "hipModuleLaunchKernel")?,
            rtc_create: sym(&rtc, "hiprtcCreateProgram")?,
            rtc_compile: sym(&rtc, "hiprtcCompileProgram")?,
            rtc_log_size: sym(&rtc, "hiprtcGetProgramLogSize")?,
            rtc_log: sym(&rtc, "hiprtcGetProgramLog")?,
            rtc_code_size: sym(&rtc, "hiprtcGetCodeSize")?,
            rtc_code: sym(&rtc, "hiprtcGetCode")?,
            rtc_destroy: sym(&rtc, "hiprtcDestroyProgram")?,
            blas_create: sym(&blas, "hipblasCreate")?,
            blas_destroy: sym(&blas, "hipblasDestroy")?,
            sgemm: sym(&blas, "hipblasSgemm")?,
            sgemm_batched: sym(&blas, "hipblasSgemmStridedBatched")?,
            _hip: hip,
            _rtc: rtc,
            _blas: blas,
        })
    }

    fn check(&self, code: HipError, what: &str) -> Result<()> {
        if code == 0 {
            return Ok(());
        }
        // SAFETY: hipGetErrorString returns a static NUL-terminated string.
        let msg = unsafe { CStr::from_ptr((self.error_string)(code)) }.to_string_lossy();
        bail!("{what} failed: {msg} ({code})")
    }

    /// Initializes the runtime and returns the number of devices.
    fn device_count(&self) -> Result<i32> {
        let mut count = 0;
        // SAFETY: plain HIP runtime calls with a valid out-pointer.
        unsafe {
            self.check((self.init)(0), "hipInit")?;
            self.check((self.get_device_count)(&mut count), "hipGetDeviceCount")?;
        }
        Ok(count)
    }

    fn device_name(&self, index: i32) -> Result<String> {
        let mut dev = 0;
        let mut name = vec![0 as c_char; 256];
        // SAFETY: the buffer holds 256 bytes as passed; HIP writes a
        // NUL-terminated string into it.
        unsafe {
            self.check((self.device_get)(&mut dev, index), "hipDeviceGet")?;
            self.check(
                (self.device_get_name)(name.as_mut_ptr(), 256, dev),
                "hipDeviceGetName",
            )?;
            Ok(CStr::from_ptr(name.as_ptr()).to_string_lossy().into_owned())
        }
    }
}

/// The free device allocations of one device, by size class. It owns the
/// memory: buffers return their pointer here when dropped, and the pool
/// frees every pointer when the device and all of its buffers are gone.
struct Pool {
    api: Arc<Api>,
    device: i32,
    free: Mutex<HashMap<usize, Vec<u64>>>,
}

impl Pool {
    /// Frees every pooled pointer. The device must be current on this thread.
    fn release(&self) {
        if let Ok(mut free) = self.free.lock() {
            for (_, ptrs) in free.drain() {
                for ptr in ptrs {
                    // SAFETY: pooled pointers came from hipMalloc on this
                    // device and no buffer refers to them any more.
                    unsafe { (self.api.free)(ptr as *mut c_void) };
                }
            }
        }
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        // SAFETY: makes the pool's device current before freeing its memory.
        unsafe { (self.api.set_device)(self.device) };
        self.release();
    }
}

/// A device allocation, returned to its pool when dropped.
pub struct DeviceBuffer {
    pub ptr: u64,
    bytes: usize,
    pool: Arc<Pool>,
}

impl Drop for DeviceBuffer {
    fn drop(&mut self) {
        if let Ok(mut free) = self.pool.free.lock() {
            free.entry(self.bytes).or_default().push(self.ptr);
        }
    }
}

/// Rounds an allocation up to a size class wasting at most an eighth.
fn size_class(bytes: usize) -> usize {
    let bytes = bytes.max(256);
    let top = usize::BITS - 1 - bytes.leading_zeros();
    let step = 1usize << top.saturating_sub(3);
    bytes.div_ceil(step) * step
}

enum Arg {
    P(u64),
    I(i32),
    L(i64),
    F(f32),
}

/// An argument of a kernel launched by name (`Hip::kernel`).
pub(crate) enum KernelArg<'a> {
    Tensor(&'a Tensor),
    /// A null pointer, for a kernel's optional input.
    Null,
    /// An offset in values into the tensor before it.
    Offset(usize),
    Int(usize),
    Float(f32),
}

pub enum Unary {
    Gelu,
}

pub struct Hip {
    api: Arc<Api>,
    pub index: i32,
    pub name: String,
    blas: *mut c_void,
    module: *mut c_void,
    functions: HashMap<&'static str, *mut c_void>,
    pool: Arc<Pool>,
    lock: Mutex<()>,
}

// SAFETY: the raw handles (hipBLAS handle, kernel module and functions) are
// only used through `enter`, which serializes every HIP call of this device
// behind `lock` and makes the device current on the calling thread first.
unsafe impl Send for Hip {}
unsafe impl Sync for Hip {}

/// The live `Hip` of each device index, so repeated loads share one compiled
/// module, hipBLAS handle and memory pool.
static DEVICES: Mutex<Vec<(i32, Weak<Hip>)>> = Mutex::new(Vec::new());

impl Hip {
    /// The device `index`, created on first use and shared afterwards.
    pub fn shared(index: i32) -> Result<Arc<Hip>> {
        let mut devices = DEVICES
            .lock()
            .map_err(|_| anyhow!("the HIP device table is poisoned"))?;
        devices.retain(|(_, w)| w.strong_count() > 0);
        if let Some(h) = devices
            .iter()
            .find(|(i, _)| *i == index)
            .and_then(|(_, w)| w.upgrade())
        {
            return Ok(h);
        }
        let h = Arc::new(Hip::new(index)?);
        devices.push((index, Arc::downgrade(&h)));
        Ok(h)
    }

    fn new(index: i32) -> Result<Hip> {
        let api = Arc::new(Api::load().context(UNAVAILABLE)?);
        let count = api.device_count()?;
        if index < 0 || index >= count {
            bail!("HIP device {index} does not exist ({count} found)");
        }
        // SAFETY: the index was checked against the device count.
        unsafe { api.check((api.set_device)(index), "hipSetDevice")? };
        let name = api.device_name(index)?;
        // built before the fallible steps so that Drop releases what exists
        let mut hip = Hip {
            pool: Arc::new(Pool {
                api: api.clone(),
                device: index,
                free: Mutex::new(HashMap::new()),
            }),
            api,
            index,
            name,
            blas: std::ptr::null_mut(),
            module: std::ptr::null_mut(),
            functions: HashMap::new(),
            lock: Mutex::new(()),
        };
        let started = std::time::Instant::now();
        hip.module = compile(&hip.api, &hip.name)?;
        if std::env::var_os("VOICE_ISOLATOR_TIMING").is_some() {
            eprintln!(
                "start-up: kernels ready in {:.0} ms",
                1000.0 * started.elapsed().as_secs_f64()
            );
        }
        for k in KERNEL_NAMES {
            let cname = CString::new(*k).unwrap();
            let mut f = std::ptr::null_mut();
            // SAFETY: `module` is a loaded code object and `cname` a NUL-terminated name.
            unsafe {
                hip.api.check(
                    (hip.api.module_get_function)(&mut f, hip.module, cname.as_ptr()),
                    "hipModuleGetFunction",
                )?
            };
            hip.functions.insert(*k, f);
        }
        // SAFETY: valid out-pointer for the handle.
        let status = unsafe { (hip.api.blas_create)(&mut hip.blas) };
        if status != 0 {
            hip.blas = std::ptr::null_mut();
            bail!("hipblasCreate failed ({status})");
        }
        Ok(hip)
    }

    /// When profiling, a guard that waits for the device and records the
    /// time since it was made under `name`. It is declared before the
    /// device lock, so it is dropped after the lock is released.
    fn probe(&self, name: impl FnOnce() -> String) -> Option<Probe<'_>> {
        super::profile::enabled().then(|| Probe {
            hip: self,
            name: name(),
            begun: std::time::Instant::now(),
            wait: super::profile::waits(),
        })
    }

    /// Serializes this device's HIP calls and makes it the calling thread's
    /// current device (HIP keeps the current device per thread).
    fn enter(&self) -> MutexGuard<'_, ()> {
        let guard = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        // SAFETY: `index` was validated when the device was created.
        let code = unsafe { (self.api.set_device)(self.index) };
        self.api.check(code, "hipSetDevice").unwrap();
        guard
    }

    pub fn alloc(&self, n: usize, zero: bool) -> DeviceBuffer {
        let _probe = self.probe(|| "alloc".to_string());
        let _guard = self.enter();
        let bytes = size_class(n * 4);
        let reused = self
            .pool
            .free
            .lock()
            .ok()
            .and_then(|mut p| p.get_mut(&bytes).and_then(|v| v.pop()));
        let ptr = match reused {
            Some(p) => p,
            None => {
                let mut p = std::ptr::null_mut();
                // SAFETY: valid out-pointer; the size is non-zero.
                let mut code = unsafe { (self.api.malloc)(&mut p, bytes) };
                if code != 0 {
                    // give back what the pool holds and retry once
                    self.pool.release();
                    // SAFETY: as above.
                    code = unsafe { (self.api.malloc)(&mut p, bytes) };
                }
                self.api
                    .check(code, "hipMalloc")
                    .expect("out of GPU memory");
                p as u64
            }
        };
        if zero && n > 0 {
            // SAFETY: `ptr` addresses at least `bytes` bytes of device memory.
            let code = unsafe { (self.api.memset)(ptr as *mut c_void, 0, n * 4) };
            self.api.check(code, "hipMemset").unwrap();
        }
        DeviceBuffer {
            ptr,
            bytes,
            pool: self.pool.clone(),
        }
    }

    pub fn upload(&self, b: &DeviceBuffer, data: &[f32]) {
        if data.is_empty() {
            return;
        }
        let _probe = self.probe(|| "upload".to_string());
        let _guard = self.enter();
        // SAFETY: the buffer holds at least `data.len()` floats.
        let code = unsafe {
            (self.api.memcpy)(
                b.ptr as *mut c_void,
                data.as_ptr() as *const c_void,
                data.len() * 4,
                MEMCPY_H2D,
            )
        };
        self.api.check(code, "hipMemcpy H2D").unwrap();
    }

    pub fn download(&self, b: &DeviceBuffer, out: &mut [f32]) {
        if out.is_empty() {
            return;
        }
        let _probe = self.probe(|| "download".to_string());
        let _guard = self.enter();
        // SAFETY: the buffer holds at least `out.len()` floats.
        let code = unsafe {
            (self.api.memcpy)(
                out.as_mut_ptr() as *mut c_void,
                b.ptr as *const c_void,
                out.len() * 4,
                MEMCPY_D2H,
            )
        };
        self.api.check(code, "hipMemcpy D2H").unwrap();
    }

    pub fn copy(&self, dst: u64, doff: usize, src: u64, soff: usize, n: usize) {
        if super::levers::get().copy_kernel {
            self.launch_1d(
                "copy_f32",
                n,
                &[
                    Arg::P(dst),
                    Arg::L(doff as i64),
                    Arg::P(src),
                    Arg::L(soff as i64),
                    Arg::L(n as i64),
                ],
            );
            return;
        }
        let _probe = self.probe(|| "copy".to_string());
        let _guard = self.enter();
        // SAFETY: `Device::copy` checked both ranges against the buffers' lengths.
        let code = unsafe {
            (self.api.memcpy)(
                (dst + 4 * doff as u64) as *mut c_void,
                (src + 4 * soff as u64) as *const c_void,
                n * 4,
                MEMCPY_D2D,
            )
        };
        self.api.check(code, "hipMemcpy D2D").unwrap();
    }

    pub fn synchronize(&self) {
        let _guard = self.enter();
        // SAFETY: no arguments.
        let code = unsafe { (self.api.synchronize)() };
        self.api.check(code, "hipDeviceSynchronize").unwrap();
    }

    fn launch(&self, name: &str, grid: (u32, u32, u32), block: u32, args: &[Arg]) {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return;
        }
        let mut storage: Vec<[u8; 8]> = args
            .iter()
            .map(|a| {
                let mut b = [0u8; 8];
                match a {
                    Arg::P(p) => b.copy_from_slice(&p.to_ne_bytes()),
                    Arg::L(v) => b.copy_from_slice(&v.to_ne_bytes()),
                    Arg::I(v) => b[..4].copy_from_slice(&v.to_ne_bytes()),
                    Arg::F(v) => b[..4].copy_from_slice(&v.to_ne_bytes()),
                }
                b
            })
            .collect();
        let mut params: Vec<*mut c_void> = storage
            .iter_mut()
            .map(|b| b.as_mut_ptr() as *mut c_void)
            .collect();
        let f = self.functions[name];
        let _probe = self.probe(|| name.to_string());
        let _guard = self.enter();
        // SAFETY: `params` points at one value per kernel parameter, each laid
        // out as the kernel's C type (pointers and i64 as 8 bytes, int and
        // float as the first 4 bytes of an 8-byte slot).
        let code = unsafe {
            (self.api.launch)(
                f,
                grid.0,
                grid.1,
                grid.2,
                block,
                1,
                1,
                0,
                std::ptr::null_mut(),
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.api.check(code, name).unwrap();
    }

    fn launch_1d(&self, name: &str, n: usize, args: &[Arg]) {
        let blocks = u32::try_from(n.div_ceil(BLOCK as usize)).expect("kernel grid too large");
        self.launch(name, (blocks, 1, 1), BLOCK, args);
    }

    /// Launches a kernel of `kernels.hip` by name with one thread per item.
    /// The arguments must be the kernel's own, in its order: a tensor is
    /// passed as its pointer, an offset as a 64-bit and an integer as a
    /// 32-bit value.
    pub(crate) fn kernel(&self, name: &str, items: usize, args: &[KernelArg]) {
        let args: Vec<Arg> = args
            .iter()
            .map(|a| match a {
                KernelArg::Tensor(t) => Arg::P(t.ptr()),
                KernelArg::Null => Arg::P(0),
                KernelArg::Offset(o) => Arg::L(*o as i64),
                KernelArg::Int(i) => Arg::I(*i as i32),
                KernelArg::Float(f) => Arg::F(*f),
            })
            .collect();
        self.launch_1d(name, items, &args);
    }

    /// Whether `linear_split` takes this product: a linear layer over the few
    /// rows of a stream's block.
    pub fn splits(g: &Gemm) -> bool {
        super::levers::get().split_linear
            && g.batch == 1
            && g.trans_b
            && g.m <= SMALL_LINEAR_ROWS
            && g.k >= 16
    }

    /// `linear_split`: y = alpha * x * w^T (+ beta * y); the kernel can also add a
    /// bias, which no caller uses yet.
    pub fn linear_split(&self, g: Gemm, a: Mat, b: Mat, c: &mut Tensor, coff: usize, ldc: usize) {
        // 64 segments of k per block of 64 threads: the best of 16, 32 and 64 measured
        let segs: usize = 64;
        let tiles = 64 / segs;
        let blocks = g.m.div_ceil(4) * g.n.div_ceil(4).div_ceil(tiles);
        self.launch(
            "linear_split",
            (u32::try_from(blocks).expect("kernel grid too large"), 1, 1),
            64,
            &[
                Arg::P(a.t.ptr()),
                Arg::L(a.off as i64),
                Arg::I(a.ld as i32),
                Arg::P(b.t.ptr()),
                Arg::L(b.off as i64),
                Arg::I(b.ld as i32),
                Arg::P(c.ptr()),
                Arg::L(coff as i64),
                Arg::I(ldc as i32),
                Arg::I(g.m as i32),
                Arg::I(g.n as i32),
                Arg::I(g.k as i32),
                Arg::I(segs as i32),
                Arg::F(g.alpha),
                Arg::F(g.beta),
                Arg::P(0),
            ],
        );
    }

    pub fn gemm(&self, g: Gemm, a: Mat, b: Mat, c: &mut Tensor, coff: usize, ldc: usize) {
        if Hip::splits(&g) {
            return self.linear_split(g, a, b, c, coff, ldc);
        }
        if super::levers::get().small_linear
            && g.batch == 1
            && g.trans_b
            && g.m <= SMALL_LINEAR_ROWS
        {
            let tiles = g.m.div_ceil(4);
            self.launch_1d(
                "linear_small",
                g.n * tiles,
                &[
                    Arg::P(a.t.ptr()),
                    Arg::L(a.off as i64),
                    Arg::I(a.ld as i32),
                    Arg::P(b.t.ptr()),
                    Arg::L(b.off as i64),
                    Arg::I(b.ld as i32),
                    Arg::P(c.ptr()),
                    Arg::L(coff as i64),
                    Arg::I(ldc as i32),
                    Arg::I(g.m as i32),
                    Arg::I(g.n as i32),
                    Arg::I(g.k as i32),
                    Arg::F(g.alpha),
                    Arg::F(g.beta),
                ],
            );
            return;
        }
        let pa = (a.t.ptr() + 4 * a.off as u64) as *const f32;
        let pb = (b.t.ptr() + 4 * b.off as u64) as *const f32;
        let pc = (c.ptr() + 4 * coff as u64) as *mut f32;
        let op_b = if g.trans_b {
            HIPBLAS_OP_T
        } else {
            HIPBLAS_OP_N
        };
        let (alpha, beta) = (g.alpha, g.beta);
        let _probe = self.probe(|| {
            if g.batch > 8 && g.m <= 8 {
                format!(
                    "gemm batch {} m {} (time attention, {} side)",
                    g.batch,
                    g.m,
                    if g.trans_b { "scores" } else { "values" }
                )
            } else {
                format!("gemm batch {} m {} n {} k {}", g.batch, g.m, g.n, g.k)
            }
        });
        let _guard = self.enter();
        // Row-major C = A op(B) is column-major C^T = op(B)^T A^T: hipBLAS
        // gets B first (transposed when trans_b) and A second.
        // SAFETY: the operands are device buffers of the shapes described by
        // `g`; alpha and beta are host scalars (the default pointer mode).
        let status = unsafe {
            if g.batch == 1 {
                (self.api.sgemm)(
                    self.blas,
                    op_b,
                    HIPBLAS_OP_N,
                    g.n as c_int,
                    g.m as c_int,
                    g.k as c_int,
                    &alpha,
                    pb,
                    b.ld as c_int,
                    pa,
                    a.ld as c_int,
                    &beta,
                    pc,
                    ldc as c_int,
                )
            } else {
                (self.api.sgemm_batched)(
                    self.blas,
                    op_b,
                    HIPBLAS_OP_N,
                    g.n as c_int,
                    g.m as c_int,
                    g.k as c_int,
                    &alpha,
                    pb,
                    b.ld as c_int,
                    g.stride_b as i64,
                    pa,
                    a.ld as c_int,
                    g.stride_a as i64,
                    &beta,
                    pc,
                    ldc as c_int,
                    g.stride_c as i64,
                    g.batch as c_int,
                )
            }
        };
        if status != 0 {
            panic!("hipBLAS sgemm failed ({status})");
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn add_bias(
        &self,
        x: u64,
        off: usize,
        rows: usize,
        cols: usize,
        ld: usize,
        group: usize,
        bias: u64,
    ) {
        self.launch_1d(
            "add_bias",
            rows * cols,
            &[
                Arg::P(x),
                Arg::L(off as i64),
                Arg::I(rows as i32),
                Arg::I(cols as i32),
                Arg::I(ld as i32),
                Arg::I(group as i32),
                Arg::P(bias),
            ],
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn layernorm(
        &self,
        x: u64,
        xoff: usize,
        out: u64,
        ooff: usize,
        rows: usize,
        cols: usize,
        group: usize,
        w: u64,
        b: u64,
        eps: f32,
    ) {
        let blocks = u32::try_from(rows).expect("kernel grid too large");
        self.launch(
            "layernorm",
            (blocks, 1, 1),
            BLOCK,
            &[
                Arg::P(x),
                Arg::L(xoff as i64),
                Arg::P(out),
                Arg::L(ooff as i64),
                Arg::I(rows as i32),
                Arg::I(cols as i32),
                Arg::I(group as i32),
                Arg::P(w),
                Arg::P(b),
                Arg::F(eps),
            ],
        );
    }

    pub fn unary(&self, op: Unary, x: u64, off: usize, n: usize) {
        match op {
            Unary::Gelu => self.launch_1d(
                "gelu",
                n,
                &[Arg::P(x), Arg::L(off as i64), Arg::L(n as i64)],
            ),
        }
    }

    pub fn add(&self, x: u64, xoff: usize, y: u64, yoff: usize, n: usize) {
        self.launch_1d(
            "add",
            n,
            &[
                Arg::P(x),
                Arg::L(xoff as i64),
                Arg::P(y),
                Arg::L(yoff as i64),
                Arg::L(n as i64),
            ],
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn film(
        &self,
        x: u64,
        rows: usize,
        cols: usize,
        scale: u64,
        soff: usize,
        shift: u64,
        toff: usize,
    ) {
        self.launch_1d(
            "film",
            rows * cols,
            &[
                Arg::P(x),
                Arg::L(rows as i64),
                Arg::I(cols as i32),
                Arg::P(scale),
                Arg::L(soff as i64),
                Arg::P(shift),
                Arg::L(toff as i64),
            ],
        );
    }

    pub fn transpose12(&self, src: u64, dst: u64, a: usize, b: usize, c: usize, w: usize) {
        self.launch_1d(
            "transpose12",
            a * b * c * w,
            &[
                Arg::P(src),
                Arg::P(dst),
                Arg::I(a as i32),
                Arg::I(b as i32),
                Arg::I(c as i32),
                Arg::I(w as i32),
            ],
        );
    }

    pub fn flip_time(&self, src: u64, dst: u64, rows: usize, t: usize, w: usize) {
        self.launch_1d(
            "flip_time",
            rows * t * w,
            &[
                Arg::P(src),
                Arg::P(dst),
                Arg::I(rows as i32),
                Arg::I(t as i32),
                Arg::I(w as i32),
            ],
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn split_qkv(
        &self,
        qkv: u64,
        qoff: usize,
        s: QkvSplit,
        q: u64,
        k: u64,
        v: u64,
        kvoff: usize,
        cos: u64,
        sin: u64,
    ) {
        self.launch_1d(
            "split_qkv",
            s.rows * s.frames * s.heads * (s.head_dim / 2),
            &[
                Arg::P(qkv),
                Arg::L(qoff as i64),
                Arg::I(s.rows as i32),
                Arg::I(s.frames as i32),
                Arg::I(s.heads as i32),
                Arg::I(s.head_dim as i32),
                Arg::I(s.capacity as i32),
                Arg::I(s.slot0 as i32),
                Arg::I(s.rope as i32),
                Arg::P(q),
                Arg::P(k),
                Arg::P(v),
                Arg::L(kvoff as i64),
                Arg::P(cos),
                Arg::P(sin),
            ],
        );
    }

    pub fn masked_softmax(&self, s: u64, batch: usize, tq: usize, tk: usize, mask: Mask) {
        // one block per row
        let rows = u32::try_from(batch * tq).expect("kernel grid too large");
        self.launch(
            "masked_softmax",
            (rows, 1, 1),
            BLOCK,
            &[
                Arg::P(s),
                Arg::I(tq as i32),
                Arg::I(tk as i32),
                Arg::I(mask.causal as i32),
                Arg::I(mask.q_offset as i32),
                Arg::I(mask.window as i32),
            ],
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exclusive(
        &self,
        o: u64,
        bh: usize,
        t: usize,
        d: usize,
        v: u64,
        voff: usize,
        capacity: usize,
        slot0: usize,
    ) {
        let tokens = u32::try_from(bh * t).expect("kernel grid too large");
        self.launch(
            "exclusive_proj",
            (tokens, 1, 1),
            64,
            &[
                Arg::P(o),
                Arg::I(t as i32),
                Arg::I(d as i32),
                Arg::P(v),
                Arg::L(voff as i64),
                Arg::I(capacity as i32),
                Arg::I(slot0 as i32),
            ],
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn conv_silu(
        &self,
        xz: u64,
        m: MambaDims,
        tail: Option<u64>,
        w: u64,
        b: u64,
        out: u64,
        new_tail: u64,
    ) {
        let span = m.frames.max(m.kernel - 1);
        self.launch_1d(
            "conv_silu",
            m.rows * span * m.inner,
            &[
                Arg::P(xz),
                Arg::I(m.rows as i32),
                Arg::I(m.frames as i32),
                Arg::I(m.inner as i32),
                Arg::I(m.kernel as i32),
                Arg::P(tail.unwrap_or(xz)),
                Arg::I(tail.is_some() as i32),
                Arg::P(w),
                Arg::P(b),
                Arg::P(out),
                Arg::P(new_tail),
            ],
        );
    }

    pub fn softplus_bias(&self, x: u64, rows: usize, cols: usize, bias: u64) {
        self.launch_1d(
            "softplus_bias",
            rows * cols,
            &[
                Arg::P(x),
                Arg::L(rows as i64),
                Arg::I(cols as i32),
                Arg::P(bias),
            ],
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn scan(
        &self,
        u: u64,
        delta: u64,
        a: u64,
        bc: u64,
        d: u64,
        xz: u64,
        state: Option<u64>,
        m: MambaDims,
        y: u64,
        last: u64,
    ) {
        // up to MAX_REGISTER_STATES the recurrence stays in registers; wider
        // state lives in the `last` buffer
        let kernel = if m.states <= MAX_REGISTER_STATES {
            "selective_scan"
        } else {
            "selective_scan_wide"
        };
        // few (row, channel) pairs, as in a stream's block: a thread per state
        let pairs = m.rows * m.inner;
        let levers = super::levers::get();
        let limit = if levers.scan_states_time {
            SCAN_STATES_PAIRS_TIME
        } else {
            SCAN_STATES_PAIRS
        };
        if levers.scan_states && m.states <= MAX_REGISTER_STATES && pairs <= limit {
            let block = if m.states <= 16 { 16 } else { 32 };
            let grid = u32::try_from(pairs).expect("kernel grid too large");
            self.launch(
                "selective_scan_states",
                (grid, 1, 1),
                block,
                &[
                    Arg::P(u),
                    Arg::P(delta),
                    Arg::P(a),
                    Arg::P(bc),
                    Arg::P(d),
                    Arg::P(xz),
                    Arg::P(state.unwrap_or(u)),
                    Arg::I(state.is_some() as i32),
                    Arg::I(m.rows as i32),
                    Arg::I(m.frames as i32),
                    Arg::I(m.inner as i32),
                    Arg::I(m.states as i32),
                    Arg::I(m.dt_rank as i32),
                    Arg::P(y),
                    Arg::P(last),
                ],
            );
            return;
        }
        self.launch_1d(
            kernel,
            m.rows * m.inner,
            &[
                Arg::P(u),
                Arg::P(delta),
                Arg::P(a),
                Arg::P(bc),
                Arg::P(d),
                Arg::P(xz),
                Arg::P(state.unwrap_or(u)),
                Arg::I(state.is_some() as i32),
                Arg::I(m.rows as i32),
                Arg::I(m.frames as i32),
                Arg::I(m.inner as i32),
                Arg::I(m.states as i32),
                Arg::I(m.dt_rank as i32),
                Arg::P(y),
                Arg::P(last),
            ],
        );
    }

    /// The packed band layers in one kernel (see `Device::banded_linear`).
    #[allow(clippy::too_many_arguments)]
    pub fn banded_linear(
        &self,
        x: u64,
        w: u64,
        y: u64,
        bias: Option<u64>,
        bands: usize,
        rows: usize,
        n: usize,
        k: usize,
    ) {
        self.launch_1d(
            "banded_linear",
            bands * rows.div_ceil(4) * n,
            &[
                Arg::P(x),
                Arg::P(w),
                Arg::P(y),
                Arg::P(bias.unwrap_or(x)),
                Arg::I(bias.is_some() as i32),
                Arg::I(bands as i32),
                Arg::I(rows as i32),
                Arg::I(n as i32),
                Arg::I(k as i32),
            ],
        );
    }

    #[allow(clippy::too_many_arguments)]
    pub fn compact(
        &self,
        src: u64,
        dst: u64,
        bh: usize,
        capacity: usize,
        d: usize,
        shift: usize,
        keep: usize,
        table: Option<(u64, u64)>,
    ) {
        let (c, s) = table.unwrap_or((src, src));
        self.launch_1d(
            "compact",
            bh * keep * (d / 2),
            &[
                Arg::P(src),
                Arg::P(dst),
                Arg::I(bh as i32),
                Arg::I(capacity as i32),
                Arg::I(d as i32),
                Arg::I(shift as i32),
                Arg::I(keep as i32),
                Arg::I(table.is_some() as i32),
                Arg::P(c),
                Arg::P(s),
            ],
        );
    }
}

/// See `Hip::probe`.
struct Probe<'a> {
    hip: &'a Hip,
    name: String,
    begun: std::time::Instant,
    wait: bool,
}

impl Drop for Probe<'_> {
    fn drop(&mut self) {
        if self.wait {
            // SAFETY: waits for the device this thread just used; no arguments.
            unsafe { (self.hip.api.synchronize)() };
        }
        super::profile::record(std::mem::take(&mut self.name), self.begun.elapsed());
    }
}

impl Drop for Hip {
    fn drop(&mut self) {
        // SAFETY: the handles were created on this device and nothing else
        // uses them: the last `Arc<Hip>` is being dropped. Queued work
        // finishes first. Device memory outlives this through the pool.
        unsafe {
            (self.api.set_device)(self.index);
            (self.api.synchronize)();
            if !self.blas.is_null() {
                (self.api.blas_destroy)(self.blas);
            }
            if !self.module.is_null() {
                (self.api.module_unload)(self.module);
            }
        }
    }
}

/// The compiled kernels for the current device, loaded: from the code object
/// kept on disk by an earlier run when there is one for this exact source,
/// compiler and GPU, otherwise compiled with hiprtc (and kept for the next
/// run). `VOICE_ISOLATOR_HIP_ARCH` (e.g. `gfx1100`) overrides the target; by
/// default hiprtc targets the current device.
fn compile(api: &Api, device: &str) -> Result<*mut c_void> {
    let arch = std::env::var("VOICE_ISOLATOR_HIP_ARCH").ok();
    let kept = if super::levers::get().kernel_cache {
        kernel_cache_path(device, arch.as_deref())
    } else {
        None
    };
    if let Some(code) = kept.as_deref().and_then(read_kept_code) {
        if let Ok(module) = load_module(api, &code) {
            return Ok(module);
        }
    }
    let code = build_code(api, arch.as_deref())?;
    let module = load_module(api, &code)
        .map_err(|e| anyhow!("{e} (set VOICE_ISOLATOR_HIP_ARCH to your GPU, e.g. gfx1100)"))?;
    if let Some(path) = kept {
        keep_code(&path, &code);
    }
    Ok(module)
}

fn load_module(api: &Api, code: &[u8]) -> Result<*mut c_void> {
    let mut module = std::ptr::null_mut();
    // SAFETY: `code` is a whole code object hiprtc produced (its digest was
    // checked when it came from disk).
    let rc = unsafe { (api.module_load_data)(&mut module, code.as_ptr() as *const c_void) };
    api.check(rc, "hipModuleLoadData")?;
    Ok(module)
}

/// Where the code object for this source, target and compiler is kept, or
/// `None` when the compiler's file cannot be identified (then nothing is
/// kept: a code object must never outlive the compiler that made it).
fn kernel_cache_path(device: &str, arch: Option<&str>) -> Option<PathBuf> {
    let key = kernel_cache_key(device, arch)?;
    Some(
        crate::registry::cache_dir()
            .join("kernels")
            .join(format!("{key}.hipfb")),
    )
}

/// The name of a code object: a hash of everything it depends on.
fn kernel_cache_key(device: &str, arch: Option<&str>) -> Option<String> {
    use sha2::{Digest, Sha256};
    let compiler = search_dirs()
        .iter()
        .find_map(|d| candidates(d, RTC_PREFIXES, RTC_EXCLUDE).into_iter().next())?;
    let meta = std::fs::metadata(&compiler).ok()?;
    let modified = meta
        .modified()
        .ok()?
        .duration_since(std::time::UNIX_EPOCH)
        .ok()?
        .as_nanos();
    let mut h = Sha256::new();
    for part in [
        KERNELS.as_bytes(),
        KERNEL_FLAGS.as_bytes(),
        device.as_bytes(),
        arch.unwrap_or("").as_bytes(),
        compiler.to_string_lossy().as_bytes(),
        meta.len().to_string().as_bytes(),
        modified.to_string().as_bytes(),
    ] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part);
    }
    Some(
        h.finalize()
            .iter()
            .take(16)
            .map(|b| format!("{b:02x}"))
            .collect(),
    )
}

/// A kept file is the SHA-256 of the code object followed by the code
/// object; anything else (a cut-off write, a damaged disk) is not used.
fn read_kept_code(path: &std::path::Path) -> Option<Vec<u8>> {
    use sha2::{Digest, Sha256};
    let bytes = std::fs::read(path).ok()?;
    if bytes.len() <= 32 {
        return None;
    }
    let (digest, code) = bytes.split_at(32);
    (Sha256::digest(code).as_slice() == digest).then(|| code.to_vec())
}

/// Keeps a code object for the next run; failing to is not an error.
fn keep_code(path: &std::path::Path, code: &[u8]) {
    use sha2::{Digest, Sha256};
    let Some(dir) = path.parent() else { return };
    if std::fs::create_dir_all(dir).is_err() {
        return;
    }
    let mut bytes = Sha256::digest(code).to_vec();
    bytes.extend_from_slice(code);
    // written whole under another name, then renamed: a reader never sees half
    let partial = path.with_extension(format!("{}.partial", std::process::id()));
    if std::fs::write(&partial, &bytes).is_ok() && std::fs::rename(&partial, path).is_err() {
        let _ = std::fs::remove_file(&partial);
    }
}

/// Compiles `kernels.hip` with hiprtc and returns the code object.
fn build_code(api: &Api, arch: Option<&str>) -> Result<Vec<u8>> {
    let src = CString::new(KERNELS).unwrap();
    let name = CString::new("voice_isolator_kernels.hip").unwrap();
    let mut prog = std::ptr::null_mut();
    // SAFETY: NUL-terminated source and name, no headers.
    let rc = unsafe {
        (api.rtc_create)(
            &mut prog,
            src.as_ptr(),
            name.as_ptr(),
            0,
            std::ptr::null(),
            std::ptr::null(),
        )
    };
    if rc != 0 {
        bail!("hiprtcCreateProgram failed ({rc})");
    }
    let mut options = vec![CString::new(KERNEL_FLAGS).unwrap()];
    if let Some(arch) = arch {
        options.push(CString::new(format!("--offload-arch={arch}"))?);
    }
    let option_ptrs: Vec<*const c_char> = options.iter().map(|o| o.as_ptr()).collect();
    // SAFETY: `prog` was created above; the options are NUL-terminated.
    let rc = unsafe { (api.rtc_compile)(prog, option_ptrs.len() as c_int, option_ptrs.as_ptr()) };
    let mut log_size = 0;
    // SAFETY: valid program and out-pointer.
    unsafe { (api.rtc_log_size)(prog, &mut log_size) };
    let mut log = vec![0 as c_char; log_size.max(1)];
    if log_size > 1 {
        // SAFETY: the buffer holds `log_size` bytes.
        unsafe { (api.rtc_log)(prog, log.as_mut_ptr()) };
    }
    if rc != 0 {
        // SAFETY: hiprtc writes a NUL-terminated log.
        let text = unsafe { CStr::from_ptr(log.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        // SAFETY: destroying the program created above.
        unsafe { (api.rtc_destroy)(&mut prog) };
        bail!("hiprtc could not compile the kernels ({rc}):\n{text}");
    }
    let mut size = 0;
    // SAFETY: valid program and out-pointer.
    unsafe { (api.rtc_code_size)(prog, &mut size) };
    let mut code = vec![0u8; size];
    // SAFETY: the buffer holds `size` bytes.
    unsafe { (api.rtc_code)(prog, code.as_mut_ptr() as *mut c_char) };
    // SAFETY: destroying the program created above.
    unsafe { (api.rtc_destroy)(&mut prog) };
    Ok(code)
}

/// The installed SDK folders, for error messages and `--list-devices`.
pub fn searched() -> Vec<String> {
    sdk_dirs().iter().map(|d| d.display().to_string()).collect()
}

/// The names of the GPUs HIP can use, in `rocm:N` order.
pub fn device_names() -> Result<Vec<String>> {
    let api = Api::load().context(UNAVAILABLE)?;
    (0..api.device_count()?)
        .map(|i| api.device_name(i))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn kept_code_is_used_only_when_whole() {
        let dir = std::env::temp_dir().join(format!("vi-kernels-{}", std::process::id()));
        let path = dir.join("nested").join("k.hipfb");
        let code: Vec<u8> = (0..5000u32).map(|i| (i * 7) as u8).collect();

        keep_code(&path, &code);
        assert_eq!(read_kept_code(&path).as_deref(), Some(&code[..]));
        // nothing but the kept file is left beside it
        assert_eq!(
            std::fs::read_dir(path.parent().unwrap()).unwrap().count(),
            1
        );

        // a cut-off file, a flipped byte and an empty file are all refused
        let whole = std::fs::read(&path).unwrap();
        std::fs::write(&path, &whole[..whole.len() - 1]).unwrap();
        assert!(read_kept_code(&path).is_none());
        let mut flipped = whole.clone();
        flipped[40] ^= 1;
        std::fs::write(&path, &flipped).unwrap();
        assert!(read_kept_code(&path).is_none());
        std::fs::write(&path, b"").unwrap();
        assert!(read_kept_code(&path).is_none());
        assert!(read_kept_code(&dir.join("absent.hipfb")).is_none());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_kept_code_is_named_for_its_source_target_and_compiler() {
        // without an SDK on this machine there is no compiler to name it for
        let Some(a) = kernel_cache_key("GPU A", None) else {
            return;
        };
        assert_eq!(kernel_cache_key("GPU A", None), Some(a.clone()));
        assert_ne!(kernel_cache_key("GPU B", None), Some(a.clone()));
        assert_ne!(kernel_cache_key("GPU A", Some("gfx1100")), Some(a));
    }
}
