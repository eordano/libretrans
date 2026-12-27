use std::collections::HashMap;
use std::f32::consts::PI;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

use libretrans_core::streaming_diar::powerset7_logits_to_spk3;

const ORT_API_VERSION_17: u32 = 17;
const ORT_LOGGING_LEVEL_ERROR: c_int = 3;
const ORT_SEQUENTIAL: c_int = 0;
const ORT_ENABLE_EXTENDED: c_int = 2;
const ORT_ARENA_ALLOCATOR: c_int = 0;
const ORT_MEM_DEFAULT: c_int = 0;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: c_int = 1;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64: c_int = 7;

#[cfg(unix)]
const RTLD_NOW: c_int = 2;
#[cfg(unix)]
const RTLD_GLOBAL: c_int = 0x100;

const IDX_GET_ERROR_MESSAGE: usize = 2;
#[cfg(unix)]
const IDX_CREATE_ENV: usize = 3;
const IDX_CREATE_SESSION: usize = 7;
const IDX_RUN: usize = 9;
const IDX_CREATE_SESSION_OPTIONS: usize = 10;
const IDX_SET_SESSION_EXECUTION_MODE: usize = 13;
const IDX_DISABLE_MEM_PATTERN: usize = 17;
const IDX_SET_SESSION_GRAPH_OPT_LEVEL: usize = 23;
const IDX_SET_INTRA_OP_NUM_THREADS: usize = 24;
const IDX_SET_INTER_OP_NUM_THREADS: usize = 25;
const IDX_CREATE_TENSOR_WITH_DATA: usize = 49;
const IDX_GET_TENSOR_MUTABLE_DATA: usize = 51;
const IDX_GET_TENSOR_ELEMENT_TYPE: usize = 60;
const IDX_GET_TENSOR_SHAPE_ELEMENT_COUNT: usize = 64;
const IDX_GET_TENSOR_TYPE_AND_SHAPE: usize = 65;
#[cfg(unix)]
const IDX_CREATE_CPU_MEMORY_INFO: usize = 69;
const IDX_RELEASE_STATUS: usize = 93;
const IDX_RELEASE_SESSION: usize = 95;
const IDX_RELEASE_VALUE: usize = 96;
const IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO: usize = 99;
const IDX_RELEASE_SESSION_OPTIONS: usize = 100;
const IDX_ADD_SESSION_CONFIG_ENTRY: usize = 130;

const SF_N_FFT: usize = 512;
const SF_N_BINS: usize = SF_N_FFT / 2 + 1;
const SF_WIN_LEN: usize = 400;
const SF_HOP_LEN: usize = 160;
const SF_N_MELS: usize = 128;
const SF_EMB_DIM: usize = 512;
const SF_FIFO_MAX: usize = 124;
const SF_SPKCACHE_MAX: usize = 188;
const SF_SUBSAMPLE: usize = 8;

#[cfg(unix)]
#[repr(C)]
struct OrtApiBase {
    get_api: unsafe extern "C" fn(version: u32) -> *const *const c_void,
    get_version_string: unsafe extern "C" fn() -> *const c_char,
}

#[cfg(unix)]
type FnGetApiBase = unsafe extern "C" fn() -> *const OrtApiBase;
type FnGetErrorMessage = unsafe extern "C" fn(status: *const c_void) -> *const c_char;
#[cfg(unix)]
type FnCreateEnv = unsafe extern "C" fn(
    log_level: c_int,
    logid: *const c_char,
    out: *mut *mut c_void,
) -> *mut c_void;
type FnCreateSession = unsafe extern "C" fn(
    env: *const c_void,
    model_path: *const c_char,
    options: *const c_void,
    out: *mut *mut c_void,
) -> *mut c_void;
type FnRun = unsafe extern "C" fn(
    session: *mut c_void,
    run_options: *const c_void,
    input_names: *const *const c_char,
    inputs: *const *const c_void,
    input_len: usize,
    output_names: *const *const c_char,
    output_names_len: usize,
    outputs: *mut *mut c_void,
) -> *mut c_void;
type FnCreateSessionOptions = unsafe extern "C" fn(out: *mut *mut c_void) -> *mut c_void;
type FnDisableMemPattern = unsafe extern "C" fn(options: *mut c_void) -> *mut c_void;
type FnSetExecutionMode = unsafe extern "C" fn(options: *mut c_void, mode: c_int) -> *mut c_void;
type FnSetOptLevel = unsafe extern "C" fn(options: *mut c_void, level: c_int) -> *mut c_void;
type FnSetThreads = unsafe extern "C" fn(options: *mut c_void, threads: c_int) -> *mut c_void;
type FnAddConfigEntry = unsafe extern "C" fn(
    options: *mut c_void,
    config_key: *const c_char,
    config_value: *const c_char,
) -> *mut c_void;
type FnCreateTensorWithData = unsafe extern "C" fn(
    info: *const c_void,
    p_data: *mut c_void,
    p_data_len: usize,
    shape: *const i64,
    shape_len: usize,
    data_type: c_int,
    out: *mut *mut c_void,
) -> *mut c_void;
type FnGetTensorMutableData =
    unsafe extern "C" fn(value: *mut c_void, out: *mut *mut c_void) -> *mut c_void;
type FnGetTensorElementType =
    unsafe extern "C" fn(info: *const c_void, out: *mut c_int) -> *mut c_void;
type FnGetTensorShapeElementCount =
    unsafe extern "C" fn(info: *const c_void, out: *mut usize) -> *mut c_void;
type FnGetTensorTypeAndShape =
    unsafe extern "C" fn(value: *const c_void, out: *mut *mut c_void) -> *mut c_void;
#[cfg(unix)]
type FnCreateCpuMemoryInfo = unsafe extern "C" fn(
    alloc_type: c_int,
    mem_type: c_int,
    out: *mut *mut c_void,
) -> *mut c_void;
type FnRelease = unsafe extern "C" fn(ptr: *mut c_void);

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

struct OrtVtable {
    table: *const *const c_void,
    env: *mut c_void,
    mem_info: *mut c_void,
}

unsafe impl Send for OrtVtable {}
unsafe impl Sync for OrtVtable {}

impl OrtVtable {
    unsafe fn entry<T>(&self, idx: usize) -> T {
        std::mem::transmute_copy(&*self.table.add(idx))
    }

    unsafe fn check_status(&self, status: *mut c_void) -> Result<(), String> {
        if status.is_null() {
            return Ok(());
        }
        let get_msg: FnGetErrorMessage = self.entry(IDX_GET_ERROR_MESSAGE);
        let msg_ptr = get_msg(status);
        let msg = if msg_ptr.is_null() {
            "ort_diar_error".to_string()
        } else {
            CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
        };
        let release_status: FnRelease = self.entry(IDX_RELEASE_STATUS);
        release_status(status);
        Err(msg)
    }
}

struct OrtSessionHandle {
    ort: &'static OrtVtable,
    ptr: *mut c_void,
}

unsafe impl Send for OrtSessionHandle {}
unsafe impl Sync for OrtSessionHandle {}

impl Drop for OrtSessionHandle {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let release_sess: FnRelease = self.ort.entry(IDX_RELEASE_SESSION);
                release_sess(self.ptr);
            }
        }
    }
}

struct OrtValueGuard {
    ort: &'static OrtVtable,
    ptr: *mut c_void,
}

impl OrtValueGuard {
    fn new(ort: &'static OrtVtable, ptr: *mut c_void) -> Self {
        Self { ort, ptr }
    }
}

impl Drop for OrtValueGuard {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let release_val: FnRelease = self.ort.entry(IDX_RELEASE_VALUE);
                release_val(self.ptr);
            }
            self.ptr = ptr::null_mut();
        }
    }
}

struct CachedDiarSession {
    handle: Arc<OrtSessionHandle>,
    last_used: Instant,
}

#[cfg(unix)]
static ORT_DIAR_GLOBAL: OnceLock<Mutex<Option<&'static OrtVtable>>> = OnceLock::new();
static DIAR_SESSIONS: OnceLock<Mutex<HashMap<(String, i32), CachedDiarSession>>> = OnceLock::new();

#[cfg(unix)]
fn load_ort_api() -> Result<&'static OrtVtable, String> {
    let cell = ORT_DIAR_GLOBAL.get_or_init(|| Mutex::new(None));
    let mut guard = cell
        .lock()
        .map_err(|_| "ort diar api lock poisoned".to_string())?;
    if let Some(v) = *guard {
        return Ok(v);
    }
    let loaded = unsafe {
        let mut candidates: Vec<String> = Vec::new();
        if let Ok(p) = std::env::var("LIBRETRANS_ORT_LIB") {
            if !p.trim().is_empty() {
                candidates.push(p);
            }
        }
        candidates.push("libonnxruntime.so".to_string());
        candidates.push("libonnxruntime.so.1".to_string());
        let sym = CString::new("OrtGetApiBase").unwrap();

        let mut get_base_ptr: *mut c_void = dlsym(ptr::null_mut(), sym.as_ptr());
        if get_base_ptr.is_null() {
            for lib in &candidates {
                if let Ok(c_lib) = CString::new(lib.as_str()) {
                    let h = dlopen(c_lib.as_ptr(), RTLD_NOW | RTLD_GLOBAL);
                    if !h.is_null() {
                        let p = dlsym(h, sym.as_ptr());
                        if !p.is_null() {
                            get_base_ptr = p;
                            break;
                        }
                    }
                }
            }
        }
        if get_base_ptr.is_null() {
            return Err("libonnxruntime.so OrtGetApiBase not found".to_string());
        }
        let get_base: FnGetApiBase = std::mem::transmute(get_base_ptr);
        let base = get_base();
        if base.is_null() {
            return Err("OrtGetApiBase returned null".to_string());
        }
        let table = ((*base).get_api)(ORT_API_VERSION_17);
        if table.is_null() {
            return Err("OrtApi v17 unavailable".to_string());
        }
        let tmp = OrtVtable {
            table,
            env: ptr::null_mut(),
            mem_info: ptr::null_mut(),
        };
        let create_env: FnCreateEnv = tmp.entry(IDX_CREATE_ENV);
        let logid = CString::new("libretrans_diar").unwrap();
        let mut env_ptr: *mut c_void = ptr::null_mut();
        tmp.check_status(create_env(
            ORT_LOGGING_LEVEL_ERROR,
            logid.as_ptr(),
            &mut env_ptr,
        ))?;

        let create_mem: FnCreateCpuMemoryInfo = tmp.entry(IDX_CREATE_CPU_MEMORY_INFO);
        let mut mem_ptr: *mut c_void = ptr::null_mut();
        tmp.check_status(create_mem(
            ORT_ARENA_ALLOCATOR,
            ORT_MEM_DEFAULT,
            &mut mem_ptr,
        ))?;

        OrtVtable {
            table,
            env: env_ptr,
            mem_info: mem_ptr,
        }
    };
    let leaked: &'static OrtVtable = Box::leak(Box::new(loaded));
    *guard = Some(leaked);
    Ok(leaked)
}

#[cfg(not(unix))]
fn load_ort_api() -> Result<&'static OrtVtable, String> {
    let _ = (
        ORT_API_VERSION_17,
        ORT_LOGGING_LEVEL_ERROR,
        ORT_ARENA_ALLOCATOR,
        ORT_MEM_DEFAULT,
    );
    Err("ort_diar requires unix dlopen".to_string())
}

fn create_ort_session(
    ort: &'static OrtVtable,
    model_path: &str,
    threads: i32,
) -> Result<Arc<OrtSessionHandle>, String> {
    let c_path = CString::new(model_path).map_err(|_| "invalid model path".to_string())?;
    let k_intra_spin = CString::new("session.intra_op.allow_spinning").unwrap();
    let k_inter_spin = CString::new("session.inter_op.allow_spinning").unwrap();
    let k_denormal = CString::new("session.set_denormal_as_zero").unwrap();
    let v_zero = CString::new("0").unwrap();
    let v_one = CString::new("1").unwrap();

    unsafe {
        let create_opts: FnCreateSessionOptions = ort.entry(IDX_CREATE_SESSION_OPTIONS);
        let set_exec_mode: FnSetExecutionMode = ort.entry(IDX_SET_SESSION_EXECUTION_MODE);
        let disable_mem_pattern: FnDisableMemPattern = ort.entry(IDX_DISABLE_MEM_PATTERN);
        let set_opt: FnSetOptLevel = ort.entry(IDX_SET_SESSION_GRAPH_OPT_LEVEL);
        let set_intra: FnSetThreads = ort.entry(IDX_SET_INTRA_OP_NUM_THREADS);
        let set_inter: FnSetThreads = ort.entry(IDX_SET_INTER_OP_NUM_THREADS);
        let add_cfg: FnAddConfigEntry = ort.entry(IDX_ADD_SESSION_CONFIG_ENTRY);
        let create_sess: FnCreateSession = ort.entry(IDX_CREATE_SESSION);
        let release_opts: FnRelease = ort.entry(IDX_RELEASE_SESSION_OPTIONS);

        let mut opts: *mut c_void = ptr::null_mut();
        ort.check_status(create_opts(&mut opts))?;
        let _ = ort.check_status(set_exec_mode(opts, ORT_SEQUENTIAL));
        let _ = ort.check_status(disable_mem_pattern(opts));
        let _ = ort.check_status(set_opt(opts, ORT_ENABLE_EXTENDED));
        let _ = ort.check_status(set_intra(opts, threads));
        let _ = ort.check_status(set_inter(opts, 1));
        let _ = ort.check_status(add_cfg(opts, k_intra_spin.as_ptr(), v_zero.as_ptr()));
        let _ = ort.check_status(add_cfg(opts, k_inter_spin.as_ptr(), v_zero.as_ptr()));
        let _ = ort.check_status(add_cfg(opts, k_denormal.as_ptr(), v_one.as_ptr()));

        let mut sess: *mut c_void = ptr::null_mut();
        let st = create_sess(ort.env, c_path.as_ptr(), opts, &mut sess);
        release_opts(opts);
        ort.check_status(st)?;
        if sess.is_null() {
            return Err("ort diar session null".to_string());
        }
        Ok(Arc::new(OrtSessionHandle { ort, ptr: sess }))
    }
}

fn get_or_load_session(
    ort: &'static OrtVtable,
    model_path: &str,
    num_threads: i32,
) -> Result<Arc<OrtSessionHandle>, String> {
    let map = DIAR_SESSIONS.get_or_init(|| Mutex::new(HashMap::new()));
    let threads = num_threads.clamp(1, 6);
    let key = (model_path.to_string(), threads);
    {
        let mut guard = map
            .lock()
            .map_err(|_| "diar session lock poisoned".to_string())?;
        if let Some(cached) = guard.get_mut(&key) {
            cached.last_used = Instant::now();
            return Ok(Arc::clone(&cached.handle));
        }
    }

    let handle = create_ort_session(ort, model_path, threads)?;
    let replaced = {
        let mut guard = map
            .lock()
            .map_err(|_| "diar session lock poisoned".to_string())?;
        if let Some(existing) = guard.get_mut(&key) {
            existing.last_used = Instant::now();
            return Ok(Arc::clone(&existing.handle));
        }
        guard.insert(
            key,
            CachedDiarSession {
                handle: Arc::clone(&handle),
                last_used: Instant::now(),
            },
        )
    };
    drop(replaced);
    Ok(handle)
}

pub fn evict_diar_sessions(max_idle_ms: u64) -> usize {
    let Some(map) = DIAR_SESSIONS.get() else {
        return 0;
    };
    let evicted: Vec<CachedDiarSession> = {
        let Ok(mut guard) = map.lock() else {
            return 0;
        };
        if max_idle_ms == 0 {
            guard.drain().map(|(_, v)| v).collect()
        } else {
            let now = Instant::now();
            let cutoff = max_idle_ms as u128;
            let keys: Vec<(String, i32)> = guard
                .iter()
                .filter(|(_, v)| {
                    Arc::strong_count(&v.handle) <= 1
                        && now.saturating_duration_since(v.last_used).as_millis() >= cutoff
                })
                .map(|(k, _)| k.clone())
                .collect();
            let mut removed = Vec::with_capacity(keys.len());
            for k in keys {
                if let Some(v) = guard.remove(&k) {
                    removed.push(v);
                }
            }
            removed
        }
    };
    let count = evicted.len();
    drop(evicted);
    count
}

fn validate_tensor_params<T>(data_ptr: *const c_void, total_elems: usize) -> Result<(), String> {
    if data_ptr.is_null() {
        return Err("ort output tensor data null".to_string());
    }
    if (data_ptr as usize) % std::mem::align_of::<T>() != 0 {
        return Err("ort output tensor data unaligned".to_string());
    }
    if !total_elems
        .checked_mul(std::mem::size_of::<T>())
        .is_some_and(|b| b <= isize::MAX as usize)
    {
        return Err("ort output tensor size overflow".to_string());
    }
    Ok(())
}

unsafe fn extract_f32_tensor_slice<'a>(
    ort: &OrtVtable,
    out_val: *mut c_void,
) -> Result<&'a [f32], String> {
    if out_val.is_null() {
        return Err("ort output value null".to_string());
    }
    let get_shape_info: FnGetTensorTypeAndShape = ort.entry(IDX_GET_TENSOR_TYPE_AND_SHAPE);
    let get_elem_type: FnGetTensorElementType = ort.entry(IDX_GET_TENSOR_ELEMENT_TYPE);
    let get_elem_count: FnGetTensorShapeElementCount = ort.entry(IDX_GET_TENSOR_SHAPE_ELEMENT_COUNT);
    let get_data: FnGetTensorMutableData = ort.entry(IDX_GET_TENSOR_MUTABLE_DATA);
    let release_info: FnRelease = ort.entry(IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO);

    let mut info: *mut c_void = ptr::null_mut();
    ort.check_status(get_shape_info(out_val, &mut info))?;
    if info.is_null() {
        return Err("ort tensor info null".to_string());
    }
    let mut elem_type: c_int = 0;
    let st_type = get_elem_type(info, &mut elem_type);
    let mut total_elems: usize = 0;
    let st_cnt = if st_type.is_null() {
        get_elem_count(info, &mut total_elems)
    } else {
        ptr::null_mut()
    };
    release_info(info);

    ort.check_status(st_type)?;
    if elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT {
        return Err(format!("unexpected ort output f32 dtype {}", elem_type));
    }
    ort.check_status(st_cnt)?;

    let mut data_ptr: *mut c_void = ptr::null_mut();
    ort.check_status(get_data(out_val, &mut data_ptr))?;
    validate_tensor_params::<f32>(data_ptr, total_elems)?;
    Ok(std::slice::from_raw_parts(
        data_ptr as *const f32,
        total_elems,
    ))
}

unsafe fn extract_i64_scalar(ort: &OrtVtable, out_val: *mut c_void) -> Result<i64, String> {
    if out_val.is_null() {
        return Err("ort i64 output value null".to_string());
    }
    let get_shape_info: FnGetTensorTypeAndShape = ort.entry(IDX_GET_TENSOR_TYPE_AND_SHAPE);
    let get_elem_type: FnGetTensorElementType = ort.entry(IDX_GET_TENSOR_ELEMENT_TYPE);
    let get_elem_count: FnGetTensorShapeElementCount = ort.entry(IDX_GET_TENSOR_SHAPE_ELEMENT_COUNT);
    let get_data: FnGetTensorMutableData = ort.entry(IDX_GET_TENSOR_MUTABLE_DATA);
    let release_info: FnRelease = ort.entry(IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO);

    let mut info: *mut c_void = ptr::null_mut();
    ort.check_status(get_shape_info(out_val, &mut info))?;
    if info.is_null() {
        return Err("ort i64 info null".to_string());
    }
    let mut elem_type: c_int = 0;
    let st_type = get_elem_type(info, &mut elem_type);
    let mut total_elems: usize = 0;
    let st_cnt = if st_type.is_null() {
        get_elem_count(info, &mut total_elems)
    } else {
        ptr::null_mut()
    };
    release_info(info);

    ort.check_status(st_type)?;
    if elem_type != ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64 {
        return Err(format!("unexpected ort output i64 dtype {}", elem_type));
    }
    ort.check_status(st_cnt)?;
    if total_elems == 0 {
        return Err("empty ort i64 tensor".to_string());
    }
    let mut data_ptr: *mut c_void = ptr::null_mut();
    ort.check_status(get_data(out_val, &mut data_ptr))?;
    validate_tensor_params::<i64>(data_ptr, total_elems)?;
    Ok(*(data_ptr as *const i64))
}

pub fn run_powerset_chunk_16k(
    model_path: &str,
    pcm16k: &[f32],
    num_threads: i32,
) -> Result<Vec<[f32; 3]>, String> {
    if pcm16k.len() < 1600 {
        return Err("audio chunk too short for powerset diarizer".to_string());
    }
    let mut clean: Vec<f32> = pcm16k
        .iter()
        .map(|&v| if v.is_finite() { v.clamp(-1.0, 1.0) } else { 0.0 })
        .collect();

    let ort = load_ort_api()?;
    let sess = get_or_load_session(ort, model_path, num_threads.clamp(1, 4))?;
    let in_name = CString::new("x").unwrap();
    let out_name = CString::new("y").unwrap();
    let shape: [i64; 3] = [1, 1, clean.len() as i64];

    unsafe {
        let create_tensor: FnCreateTensorWithData = ort.entry(IDX_CREATE_TENSOR_WITH_DATA);
        let run_fn: FnRun = ort.entry(IDX_RUN);
        let release_val: FnRelease = ort.entry(IDX_RELEASE_VALUE);

        let mut in_val: *mut c_void = ptr::null_mut();
        ort.check_status(create_tensor(
            ort.mem_info,
            clean.as_mut_ptr() as *mut c_void,
            clean.len() * std::mem::size_of::<f32>(),
            shape.as_ptr(),
            shape.len(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            &mut in_val,
        ))?;

        let in_names = [in_name.as_ptr()];
        let in_vals = [in_val as *const c_void];
        let out_names = [out_name.as_ptr()];
        let mut out_val: *mut c_void = ptr::null_mut();
        let st = run_fn(
            sess.ptr,
            ptr::null(),
            in_names.as_ptr(),
            in_vals.as_ptr(),
            1,
            out_names.as_ptr(),
            1,
            &mut out_val,
        );
        release_val(in_val);
        if let Err(e) = ort.check_status(st) {
            if !out_val.is_null() {
                release_val(out_val);
            }
            return Err(e);
        }

        let result = match extract_f32_tensor_slice(ort, out_val) {
            Ok(raw) => {
                let n_frames = raw.len() / 7;
                let mut frames = Vec::with_capacity(n_frames);
                for f in 0..n_frames {
                    let base = f * 7;
                    let logits7: [f32; 7] = [
                        raw[base],
                        raw[base + 1],
                        raw[base + 2],
                        raw[base + 3],
                        raw[base + 4],
                        raw[base + 5],
                        raw[base + 6],
                    ];
                    frames.push(powerset7_logits_to_spk3(&logits7));
                }
                Ok(frames)
            }
            Err(e) => Err(e),
        };
        if !out_val.is_null() {
            release_val(out_val);
        }
        result
    }
}

fn hz_to_mel_slaney(hz: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4_f64.ln() / 27.0;
    if hz >= min_log_hz {
        min_log_mel + (hz / min_log_hz).ln() / logstep
    } else {
        hz / f_sp
    }
}

fn mel_to_hz_slaney(mel: f64) -> f64 {
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = min_log_hz / f_sp;
    let logstep = 6.4_f64.ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_sp * mel
    }
}

fn fft_radix2_512(re: &mut [f32; SF_N_FFT], im: &mut [f32; SF_N_FFT]) {
    let n = SF_N_FFT;
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while (j & bit) != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let mut len = 2usize;
    while len <= n {
        let half = len >> 1;
        let angle = -2.0 * PI / (len as f32);
        let wlen_re = angle.cos();
        let wlen_im = angle.sin();
        let mut i = 0usize;
        while i < n {
            let mut w_re = 1.0_f32;
            let mut w_im = 0.0_f32;
            for k in 0..half {
                let u_re = re[i + k];
                let u_im = im[i + k];
                let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                re[i + k] = u_re + v_re;
                im[i + k] = u_im + v_im;
                re[i + k + half] = u_re - v_re;
                im[i + k + half] = u_im - v_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            i += len;
        }
        len <<= 1;
    }
}

pub struct SortformerMelFrontend {
    window: [f32; SF_N_FFT],
    mel_fb: Vec<[f32; SF_N_BINS]>,
}

impl Default for SortformerMelFrontend {
    fn default() -> Self {
        Self::new()
    }
}

impl SortformerMelFrontend {
    pub fn new() -> Self {
        let mut window = [0.0_f32; SF_N_FFT];
        let off = (SF_N_FFT - SF_WIN_LEN) / 2;
        for i in 0..SF_WIN_LEN {
            let w = 0.5 * (1.0 - (2.0 * PI * (i as f32) / (SF_WIN_LEN as f32)).cos());
            window[off + i] = w;
        }

        let mel_lo = hz_to_mel_slaney(0.0);
        let mel_hi = hz_to_mel_slaney(8000.0);
        let mut f_pts = [0.0_f64; SF_N_MELS + 2];
        for i in 0..(SF_N_MELS + 2) {
            let frac = (i as f64) / ((SF_N_MELS + 1) as f64);
            f_pts[i] = mel_to_hz_slaney(mel_lo + frac * (mel_hi - mel_lo));
        }

        let mut mel_fb = vec![[0.0_f32; SF_N_BINS]; SF_N_MELS];
        for m in 0..SF_N_MELS {
            let l = f_pts[m];
            let c = f_pts[m + 1];
            let r = f_pts[m + 2];
            let enorm = 2.0 / (r - l).max(1e-10);
            for b in 0..SF_N_BINS {
                let freq = (b as f64) * 8000.0 / ((SF_N_BINS - 1) as f64);
                let lower = (freq - l) / (c - l).max(1e-10);
                let upper = (r - freq) / (r - c).max(1e-10);
                let tri = lower.min(upper).max(0.0);
                mel_fb[m][b] = (tri * enorm) as f32;
            }
        }
        Self { window, mel_fb }
    }

    pub fn extract_window_frame(&self, frame_512: &[f32], out_row: &mut [f32]) {
        let eps = 2.0_f32.powi(-24);
        let mut re = [0.0_f32; SF_N_FFT];
        let mut im = [0.0_f32; SF_N_FFT];
        let mut power = [0.0_f32; SF_N_BINS];
        for i in 0..SF_N_FFT {
            re[i] = frame_512[i] * self.window[i];
            im[i] = 0.0;
        }
        fft_radix2_512(&mut re, &mut im);
        for b in 0..SF_N_BINS {
            power[b] = re[b] * re[b] + im[b] * im[b];
        }
        for m in 0..SF_N_MELS {
            let fb = &self.mel_fb[m];
            let mut acc = 0.0_f32;
            for b in 0..SF_N_BINS {
                acc += power[b] * fb[b];
            }
            out_row[m] = (acc + eps).ln();
        }
    }

    pub fn extract(&self, pcm16k: &[f32]) -> Vec<f32> {
        if pcm16k.is_empty() {
            return Vec::new();
        }
        let n = pcm16k.len();
        let mut pre = Vec::with_capacity(n);
        let first = if pcm16k[0].is_finite() { pcm16k[0] } else { 0.0 };
        pre.push(first);
        let mut prev = first;
        for &v in &pcm16k[1..] {
            let cur = if v.is_finite() { v } else { 0.0 };
            pre.push(cur - 0.97 * prev);
            prev = cur;
        }

        let pad = SF_N_FFT / 2;
        let padded_len = n + 2 * pad;
        let mut padded = vec![0.0_f32; padded_len];
        for i in 0..pad {
            let src = if n > 1 { (pad - i).min(n - 1) } else { 0 };
            padded[i] = pre[src];
        }
        padded[pad..pad + n].copy_from_slice(&pre);
        for i in 0..pad {
            let src = if n > 1 {
                n.saturating_sub(2 + i)
            } else {
                0
            };
            padded[pad + n + i] = pre[src];
        }

        let n_frames = if padded_len >= SF_N_FFT {
            1 + (padded_len - SF_N_FFT) / SF_HOP_LEN
        } else {
            0
        };
        let mut out = vec![0.0_f32; n_frames * SF_N_MELS];
        for fr in 0..n_frames {
            let base = fr * SF_HOP_LEN;
            self.extract_window_frame(
                &padded[base..base + SF_N_FFT],
                &mut out[fr * SF_N_MELS..(fr + 1) * SF_N_MELS],
            );
        }
        out
    }
}

pub struct SortformerStreamingEngine {
    model_path: String,
    num_threads: i32,
    hop_frames: usize,
    left_ctx_frames: usize,
    right_ctx_frames: usize,
    frontend: SortformerMelFrontend,
    pre_buf: Vec<f32>,
    prev_raw_sample: f32,
    stream_started: bool,
    left_padded: bool,
    mel_ring: Vec<f32>,
    mel_cursor: usize,
    spkcache: Vec<f32>,
    spkcache_len: usize,
    fifo: Vec<f32>,
    fifo_len: usize,
}

impl SortformerStreamingEngine {
    pub fn new(model_path: &str, num_threads: i32, hop_frames: usize) -> Self {
        Self {
            model_path: model_path.to_string(),
            num_threads: num_threads.clamp(1, 4),
            hop_frames: hop_frames.clamp(4, 24),
            left_ctx_frames: 1,
            right_ctx_frames: 1,
            frontend: SortformerMelFrontend::new(),
            pre_buf: Vec::new(),
            prev_raw_sample: 0.0,
            stream_started: false,
            left_padded: false,
            mel_ring: Vec::new(),
            mel_cursor: 0,
            spkcache: Vec::new(),
            spkcache_len: 0,
            fifo: Vec::new(),
            fifo_len: 0,
        }
    }

    pub fn reset(&mut self) {
        self.pre_buf.clear();
        self.prev_raw_sample = 0.0;
        self.stream_started = false;
        self.left_padded = false;
        self.mel_ring.clear();
        self.mel_cursor = 0;
        self.spkcache.clear();
        self.spkcache_len = 0;
        self.fifo.clear();
        self.fifo_len = 0;
    }

    fn ingest_pcm_to_mel(&mut self, pcm16k: &[f32], flush_tail: bool) {
        let pad = SF_N_FFT / 2;
        if !pcm16k.is_empty() {
            for &v in pcm16k {
                let cur = if v.is_finite() { v } else { 0.0 };
                let pre = if !self.stream_started {
                    self.stream_started = true;
                    cur
                } else {
                    cur - 0.97 * self.prev_raw_sample
                };
                self.prev_raw_sample = cur;
                self.pre_buf.push(pre);
            }
        }
        if !self.left_padded && !self.pre_buf.is_empty() {
            if self.pre_buf.len() > pad || flush_tail {
                let n = self.pre_buf.len();
                let mut padded = Vec::with_capacity(pad + n);
                for i in 0..pad {
                    let src = if n > 1 { (pad - i).min(n - 1) } else { 0 };
                    padded.push(self.pre_buf[src]);
                }
                padded.extend_from_slice(&self.pre_buf);
                self.pre_buf = padded;
                self.left_padded = true;
            }
        }
        if !self.left_padded {
            return;
        }
        if flush_tail && !self.pre_buf.is_empty() {
            let n = self.pre_buf.len();
            let mut right = Vec::with_capacity(pad);
            for i in 0..pad {
                let src = if n > 1 {
                    n.saturating_sub(2 + i)
                } else {
                    0
                };
                right.push(self.pre_buf[src]);
            }
            self.pre_buf.extend_from_slice(&right);
        }
        let mut consumed = 0usize;
        let mut row = [0.0_f32; SF_N_MELS];
        while consumed + SF_N_FFT <= self.pre_buf.len() {
            self.frontend
                .extract_window_frame(&self.pre_buf[consumed..consumed + SF_N_FFT], &mut row);
            self.mel_ring.extend_from_slice(&row);
            consumed += SF_HOP_LEN;
        }
        if consumed > 0 {
            self.pre_buf.drain(..consumed);
        }
        if flush_tail {
            self.pre_buf.clear();
            self.prev_raw_sample = 0.0;
            self.stream_started = false;
            self.left_padded = false;
        }
    }

    pub fn spkcache_frames(&self) -> usize {
        self.spkcache_len
    }

    pub fn fifo_frames(&self) -> usize {
        self.fifo_len
    }

    fn append_fifo_and_trim(&mut self, new_embs: &[f32], n_new_frames: usize) {
        if n_new_frames == 0 {
            return;
        }
        self.fifo
            .extend_from_slice(&new_embs[..n_new_frames * SF_EMB_DIM]);
        self.fifo_len += n_new_frames;

        if self.fifo_len > SF_FIFO_MAX {
            let overflow = self.fifo_len - SF_FIFO_MAX;
            let ov_elems = overflow * SF_EMB_DIM;
            self.spkcache.extend_from_slice(&self.fifo[..ov_elems]);
            self.spkcache_len += overflow;
            self.fifo.drain(..ov_elems);
            self.fifo_len -= overflow;

            if self.spkcache_len > SF_SPKCACHE_MAX {
                let drop_f = self.spkcache_len - SF_SPKCACHE_MAX;
                self.spkcache.drain(..drop_f * SF_EMB_DIM);
                self.spkcache_len -= drop_f;
            }
        }
    }

    fn run_chunk_step(
        &mut self,
        chunk_mel: &[f32],
        n_mel_frames: usize,
        lc_actual_f: usize,
        is_final: bool,
    ) -> Result<Vec<[f32; 4]>, String> {
        let ort = load_ort_api()?;
        let sess = get_or_load_session(ort, &self.model_path, self.num_threads)?;

        let mut chunk_buf = chunk_mel.to_vec();
        let mut chunk_len_arr = [n_mel_frames as i64];
        let mut spk_len_arr = [self.spkcache_len as i64];
        let mut fifo_len_arr = [self.fifo_len as i64];
        let mut dummy_cache = [0.0_f32; 1];

        let chunk_shape: [i64; 3] = [1, n_mel_frames as i64, SF_N_MELS as i64];
        let len_shape: [i64; 1] = [1];
        let spk_shape: [i64; 3] = [1, self.spkcache_len as i64, SF_EMB_DIM as i64];
        let fifo_shape: [i64; 3] = [1, self.fifo_len as i64, SF_EMB_DIM as i64];

        let in_n0 = CString::new("chunk").unwrap();
        let in_n1 = CString::new("chunk_lengths").unwrap();
        let in_n2 = CString::new("spkcache").unwrap();
        let in_n3 = CString::new("spkcache_lengths").unwrap();
        let in_n4 = CString::new("fifo").unwrap();
        let in_n5 = CString::new("fifo_lengths").unwrap();
        let out_n0 = CString::new("spkcache_fifo_chunk_preds").unwrap();
        let out_n1 = CString::new("chunk_pre_encode_embs").unwrap();
        let out_n2 = CString::new("chunk_pre_encode_lengths").unwrap();

        unsafe {
            let create_tensor: FnCreateTensorWithData = ort.entry(IDX_CREATE_TENSOR_WITH_DATA);
            let run_fn: FnRun = ort.entry(IDX_RUN);

            let mut vals: [*mut c_void; 6] = [ptr::null_mut(); 6];
            let spk_ptr = if self.spkcache_len > 0 {
                self.spkcache.as_mut_ptr() as *mut c_void
            } else {
                dummy_cache.as_mut_ptr() as *mut c_void
            };
            let fifo_ptr = if self.fifo_len > 0 {
                self.fifo.as_mut_ptr() as *mut c_void
            } else {
                dummy_cache.as_mut_ptr() as *mut c_void
            };

            let mut in_guards: Vec<OrtValueGuard> = Vec::with_capacity(6);
            let mut register_val = |slot: &mut *mut c_void, st: *mut c_void| -> Result<(), String> {
                ort.check_status(st)?;
                in_guards.push(OrtValueGuard::new(ort, *slot));
                Ok(())
            };
            let st0 = create_tensor(
                ort.mem_info,
                chunk_buf.as_mut_ptr() as *mut c_void,
                chunk_buf.len() * std::mem::size_of::<f32>(),
                chunk_shape.as_ptr(),
                chunk_shape.len(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &mut vals[0],
            );
            register_val(&mut vals[0], st0)?;
            let st1 = create_tensor(
                ort.mem_info,
                chunk_len_arr.as_mut_ptr() as *mut c_void,
                std::mem::size_of::<i64>(),
                len_shape.as_ptr(),
                len_shape.len(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                &mut vals[1],
            );
            register_val(&mut vals[1], st1)?;
            let st2 = create_tensor(
                ort.mem_info,
                spk_ptr,
                self.spkcache_len * SF_EMB_DIM * std::mem::size_of::<f32>(),
                spk_shape.as_ptr(),
                spk_shape.len(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &mut vals[2],
            );
            register_val(&mut vals[2], st2)?;
            let st3 = create_tensor(
                ort.mem_info,
                spk_len_arr.as_mut_ptr() as *mut c_void,
                std::mem::size_of::<i64>(),
                len_shape.as_ptr(),
                len_shape.len(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                &mut vals[3],
            );
            register_val(&mut vals[3], st3)?;
            let st4 = create_tensor(
                ort.mem_info,
                fifo_ptr,
                self.fifo_len * SF_EMB_DIM * std::mem::size_of::<f32>(),
                fifo_shape.as_ptr(),
                fifo_shape.len(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
                &mut vals[4],
            );
            register_val(&mut vals[4], st4)?;
            let st5 = create_tensor(
                ort.mem_info,
                fifo_len_arr.as_mut_ptr() as *mut c_void,
                std::mem::size_of::<i64>(),
                len_shape.as_ptr(),
                len_shape.len(),
                ONNX_TENSOR_ELEMENT_DATA_TYPE_INT64,
                &mut vals[5],
            );
            register_val(&mut vals[5], st5)?;

            let in_names = [
                in_n0.as_ptr(),
                in_n1.as_ptr(),
                in_n2.as_ptr(),
                in_n3.as_ptr(),
                in_n4.as_ptr(),
                in_n5.as_ptr(),
            ];
            let in_vals = [
                vals[0] as *const c_void,
                vals[1] as *const c_void,
                vals[2] as *const c_void,
                vals[3] as *const c_void,
                vals[4] as *const c_void,
                vals[5] as *const c_void,
            ];
            let out_names = [out_n0.as_ptr(), out_n1.as_ptr(), out_n2.as_ptr()];
            let mut out_vals: [*mut c_void; 3] = [ptr::null_mut(); 3];

            let st = run_fn(
                sess.ptr,
                ptr::null(),
                in_names.as_ptr(),
                in_vals.as_ptr(),
                in_names.len(),
                out_names.as_ptr(),
                out_names.len(),
                out_vals.as_mut_ptr(),
            );
            drop(in_guards);
            let _out_guards = [
                OrtValueGuard::new(ort, out_vals[0]),
                OrtValueGuard::new(ort, out_vals[1]),
                OrtValueGuard::new(ort, out_vals[2]),
            ];
            ort.check_status(st)?;

            let preds_flat = extract_f32_tensor_slice(ort, out_vals[0])?;
            let embs_flat = extract_f32_tensor_slice(ort, out_vals[1])?;
            let n_tot = extract_i64_scalar(ort, out_vals[2])?.max(0) as usize;

            let rem_f = n_tot.saturating_sub(lc_actual_f);
            let n_keep = if is_final {
                rem_f
            } else {
                rem_f.min(self.hop_frames)
            };
            let base_frame = self.spkcache_len + self.fifo_len + lc_actual_f;
            let total_pred_frames = preds_flat.len() / 4;
            let take_preds = n_keep.min(total_pred_frames.saturating_sub(base_frame));

            let sanitize_prob = |v: f32| if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 };
            let mut out_frames = Vec::with_capacity(take_preds);
            for f in 0..take_preds {
                let off = (base_frame + f) * 4;
                out_frames.push([
                    sanitize_prob(preds_flat[off]),
                    sanitize_prob(preds_flat[off + 1]),
                    sanitize_prob(preds_flat[off + 2]),
                    sanitize_prob(preds_flat[off + 3]),
                ]);
            }

            let max_emb_frames = embs_flat.len() / SF_EMB_DIM;
            let take_embs = take_preds.min(max_emb_frames.saturating_sub(lc_actual_f));
            let embs = if take_embs == 0 {
                Vec::new()
            } else {
                let emb_start = lc_actual_f * SF_EMB_DIM;
                let emb_end = (lc_actual_f + take_embs) * SF_EMB_DIM;
                embs_flat[emb_start..emb_end].to_vec()
            };
            drop(_out_guards);
            self.append_fifo_and_trim(&embs, take_embs);
            Ok(out_frames)
        }
    }

    pub fn push_pcm16k(&mut self, pcm16k: &[f32], flush_tail: bool) -> Result<Vec<[f32; 4]>, String> {
        self.ingest_pcm_to_mel(pcm16k, flush_tail);
        let total_mel_frames = self.mel_ring.len() / SF_N_MELS;
        let chunk_mel = self.hop_frames * SF_SUBSAMPLE;
        let lc_mel = self.left_ctx_frames * SF_SUBSAMPLE;
        let rc_mel = self.right_ctx_frames * SF_SUBSAMPLE;

        let mut emitted = Vec::new();
        while self.mel_cursor + chunk_mel + rc_mel <= total_mel_frames {
            let st = self.mel_cursor.saturating_sub(lc_mel);
            let lc_actual_f = (self.mel_cursor - st) / SF_SUBSAMPLE;
            let ed = self.mel_cursor + chunk_mel + rc_mel;
            let slice = self.mel_ring[st * SF_N_MELS..ed * SF_N_MELS].to_vec();
            let frames = self.run_chunk_step(&slice, ed - st, lc_actual_f, false)?;
            emitted.extend(frames);
            self.mel_cursor += chunk_mel;
        }

        if flush_tail && self.mel_cursor < total_mel_frames {
            let rem = total_mel_frames - self.mel_cursor;
            if rem >= SF_SUBSAMPLE {
                let st = self.mel_cursor.saturating_sub(lc_mel);
                let lc_actual_f = (self.mel_cursor - st) / SF_SUBSAMPLE;
                let slice = self.mel_ring[st * SF_N_MELS..total_mel_frames * SF_N_MELS].to_vec();
                let frames =
                    self.run_chunk_step(&slice, total_mel_frames - st, lc_actual_f, true)?;
                emitted.extend(frames);
                self.mel_cursor = total_mel_frames;
            }
        }

        let keep_from = self.mel_cursor.saturating_sub(lc_mel);
        if keep_from > 64 {
            self.mel_ring.drain(..keep_from * SF_N_MELS);
            self.mel_cursor -= keep_from;
        }
        Ok(emitted)
    }
}

pub fn run_streaming_diar_frame(
    model_path: &str,
    pcm16k: &[f32],
    num_threads: i32,
) -> Result<Vec<[f32; 4]>, String> {
    if pcm16k.len() < 1600 {
        return Err("audio too short for streaming diarizer".to_string());
    }
    let mut engine = SortformerStreamingEngine::new(model_path, num_threads, 6);
    engine.push_pcm16k(pcm16k, true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sortformer_mel_frontend_produces_expected_shape_and_finite_values() {
        let fe = SortformerMelFrontend::new();
        let pcm: Vec<f32> = (0..16_000)
            .map(|i| 0.25 * (2.0 * PI * 440.0 * i as f32 / 16_000.0).sin())
            .collect();
        let mels = fe.extract(&pcm);
        assert_eq!(mels.len() % SF_N_MELS, 0);
        let n_frames = mels.len() / SF_N_MELS;
        assert!((100..=102).contains(&n_frames), "n_frames={}", n_frames);
        assert!(mels.iter().all(|v| v.is_finite()));
        let mid_row = &mels[50 * SF_N_MELS..51 * SF_N_MELS];
        let max_val = mid_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let min_val = mid_row.iter().copied().fold(f32::INFINITY, f32::min);
        assert!(max_val - min_val > 6.0, "expected tonal peak in mel spectrum");
    }

    #[test]
    fn fft_512_recovers_single_bin_impulse() {
        let mut re = [0.0_f32; SF_N_FFT];
        let mut im = [0.0_f32; SF_N_FFT];
        let k_target = 16usize;
        for n in 0..SF_N_FFT {
            re[n] = (2.0 * PI * (k_target * n) as f32 / (SF_N_FFT as f32)).cos();
        }
        fft_radix2_512(&mut re, &mut im);
        let target_mag = (re[k_target] * re[k_target] + im[k_target] * im[k_target]).sqrt();
        assert!((target_mag - 256.0).abs() < 1e-3, "target_mag={}", target_mag);
        let dc_mag = (re[0] * re[0] + im[0] * im[0]).sqrt();
        assert!(dc_mag < 1e-3, "dc_mag={}", dc_mag);
    }

    #[test]
    fn sortformer_fifo_and_spkcache_trimming_preserves_bounds() {
        let mut engine = SortformerStreamingEngine::new("dummy.onnx", 2, 6);
        let chunk = vec![1.0_f32; 40 * SF_EMB_DIM];
        for _ in 0..10 {
            engine.append_fifo_and_trim(&chunk, 40);
        }
        assert_eq!(engine.fifo_frames(), SF_FIFO_MAX);
        assert_eq!(engine.spkcache_frames(), SF_SPKCACHE_MAX);
        engine.reset();
        assert_eq!(engine.fifo_frames(), 0);
        assert_eq!(engine.spkcache_frames(), 0);
    }

    #[test]
    fn validate_tensor_params_checks_null_alignment_and_overflow() {
        let buf = [1.0_f32, 2.0_f32];
        let aligned = buf.as_ptr() as *const c_void;
        let unaligned = unsafe { (buf.as_ptr() as *const u8).add(1) as *const c_void };
        assert!(validate_tensor_params::<f32>(aligned, 2).is_ok());
        assert!(validate_tensor_params::<f32>(ptr::null(), 2).is_err());
        assert!(validate_tensor_params::<f32>(unaligned, 2).is_err());
        assert!(validate_tensor_params::<f32>(aligned, usize::MAX).is_err());
    }

    #[test]
    fn evict_diar_sessions_safe_when_empty() {
        assert_eq!(evict_diar_sessions(0), 0);
        assert_eq!(evict_diar_sessions(60_000), 0);
    }

    #[test]
    fn run_powerset_and_streaming_reject_short_audio() {
        assert!(run_powerset_chunk_16k("nonexistent.onnx", &[0.0; 100], 2).is_err());
        assert!(run_streaming_diar_frame("nonexistent.onnx", &[0.0; 100], 2).is_err());
    }

    #[test]
    fn live_ort_sortformer_and_powerset_end_to_end_when_enabled() {
        if std::env::var("LIBRETRANS_ORT_LIVE_DIAR_TEST").as_deref() != Ok("1") {
            return;
        }
        let wav_path = std::env::var("LIBRETRANS_LIVE_WAV")
            .unwrap_or_else(|_| "../../bench/multi_speaker/synthetic/zero_gap_00.wav".to_string());
        let sf_model = std::env::var("LIBRETRANS_LIVE_SF_MODEL").unwrap_or_else(|_| {
            "../../models/diarization/sortformer-v2.1/diar_streaming_sortformer_4spk-v2.1.int8.onnx"
                .to_string()
        });
        let rev_model = std::env::var("LIBRETRANS_LIVE_REV_MODEL").unwrap_or_else(|_| {
            "../../models/sherpa/sherpa-onnx-reverb-diarization-v1/model.onnx".to_string()
        });

        let bytes = std::fs::read(&wav_path).expect("read wav");
        assert!(bytes.len() > 44);
        let mut pcm = Vec::with_capacity((bytes.len() - 44) / 2);
        for chunk in bytes[44..].chunks_exact(2) {
            let s = i16::from_le_bytes([chunk[0], chunk[1]]);
            pcm.push(s as f32 / 32768.0);
        }

        let sf_frames = run_streaming_diar_frame(&sf_model, &pcm, 4).expect("sortformer run");
        assert!(sf_frames.len() >= 70, "sf_frames={}", sf_frames.len());
        let mut diar = libretrans_core::streaming_diar::StreamingDiarizerState::from_preset(
            libretrans_core::streaming_diar::StreamingDiarPreset::SortformerV21Hop480,
        );
        let mut switches = Vec::new();
        for f in &sf_frames {
            if let Some(sw) = diar.push_frame(f).emitted_switch {
                switches.push(sw);
            }
        }
        assert!(
            !switches.is_empty(),
            "expected zero-gap switch on real Sortformer INT8 audio"
        );
        let sw0_s = switches[0].boundary_sample as f32 / 16_000.0;
        assert!(
            (sw0_s - 3.20).abs() <= 0.45,
            "expected switch near 3.20s, got {}s",
            sw0_s
        );

        let rev_frames = run_powerset_chunk_16k(&rev_model, &pcm, 4).expect("reverb run");
        assert!(rev_frames.len() >= 300, "rev_frames={}", rev_frames.len());
        evict_diar_sessions(0);
    }
}
