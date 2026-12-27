use std::collections::HashMap;
use std::f32::consts::PI;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

const ORT_API_VERSION_17: u32 = 17;
const ORT_LOGGING_LEVEL_ERROR: c_int = 3;
const ORT_SEQUENTIAL: c_int = 0;
const ORT_ENABLE_BASIC: c_int = 1;
const ORT_ENABLE_EXTENDED: c_int = 2;
const ORT_ARENA_ALLOCATOR: c_int = 0;
const ORT_MEM_DEFAULT: c_int = 0;
const ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT: c_int = 1;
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
const IDX_CREATE_RUN_OPTIONS: usize = 39;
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
const IDX_RELEASE_RUN_OPTIONS: usize = 97;
const IDX_RELEASE_TENSOR_TYPE_AND_SHAPE_INFO: usize = 99;
const IDX_RELEASE_SESSION_OPTIONS: usize = 100;
const IDX_ADD_SESSION_CONFIG_ENTRY: usize = 130;
const IDX_ADD_RUN_CONFIG_ENTRY: usize = 165;

const OLA_CHUNK_LEN: usize = 64_000;
const OLA_HOP_LEN: usize = 48_000;
const OLA_OVERLAP_LEN: usize = 16_000;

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
type FnCreateRunOptions = unsafe extern "C" fn(out: *mut *mut c_void) -> *mut c_void;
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
            "ort_error".to_string()
        } else {
            CStr::from_ptr(msg_ptr).to_string_lossy().into_owned()
        };
        let release_status: FnRelease = self.entry(IDX_RELEASE_STATUS);
        release_status(status);
        Err(msg)
    }

    unsafe fn create_shrink_run_options(&self) -> *mut c_void {
        let create_run_opts: FnCreateRunOptions = self.entry(IDX_CREATE_RUN_OPTIONS);
        let add_run_cfg: FnAddConfigEntry = self.entry(IDX_ADD_RUN_CONFIG_ENTRY);
        let release_run_opts: FnRelease = self.entry(IDX_RELEASE_RUN_OPTIONS);
        let mut run_opts: *mut c_void = ptr::null_mut();
        if self.check_status(create_run_opts(&mut run_opts)).is_err() || run_opts.is_null() {
            return ptr::null_mut();
        }
        let key = CString::new("memory.enable_memory_arena_shrinkage").unwrap();
        let val = CString::new("cpu:0").unwrap();
        if self
            .check_status(add_run_cfg(run_opts, key.as_ptr(), val.as_ptr()))
            .is_err()
        {
            release_run_opts(run_opts);
            return ptr::null_mut();
        }
        run_opts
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

struct CachedSession {
    handle: Arc<OrtSessionHandle>,
    last_used: Instant,
}

#[cfg(unix)]
static ORT_GLOBAL: OnceLock<Mutex<Option<&'static OrtVtable>>> = OnceLock::new();
static SESSIONS: OnceLock<Mutex<HashMap<(String, i32, c_int), CachedSession>>> = OnceLock::new();

#[cfg(unix)]
fn load_ort_api() -> Result<&'static OrtVtable, String> {
    let cell = ORT_GLOBAL.get_or_init(|| Mutex::new(None));
    let mut guard = cell
        .lock()
        .map_err(|_| "ort api lock poisoned".to_string())?;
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
        let logid = CString::new("libretrans_sep").unwrap();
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
    Err("ort_sep requires unix dlopen".to_string())
}

fn create_ort_session(
    ort: &'static OrtVtable,
    model_path: &str,
    threads: i32,
    opt_level: c_int,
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
        let _ = ort.check_status(set_opt(opts, opt_level));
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
            return Err("ort session null".to_string());
        }
        Ok(Arc::new(OrtSessionHandle { ort, ptr: sess }))
    }
}

fn get_or_load_session(
    ort: &'static OrtVtable,
    model_path: &str,
    num_threads: i32,
    opt_level: c_int,
) -> Result<Arc<OrtSessionHandle>, String> {
    let map = SESSIONS.get_or_init(|| Mutex::new(HashMap::new()));
    let threads = num_threads.clamp(1, 6);
    let key = (model_path.to_string(), threads, opt_level);
    {
        let mut guard = map.lock().map_err(|_| "session lock poisoned".to_string())?;
        if let Some(cached) = guard.get_mut(&key) {
            cached.last_used = Instant::now();
            return Ok(Arc::clone(&cached.handle));
        }
    }

    let handle = create_ort_session(ort, model_path, threads, opt_level)?;
    let replaced = {
        let mut guard = map.lock().map_err(|_| "session lock poisoned".to_string())?;
        if let Some(existing) = guard.get_mut(&key) {
            existing.last_used = Instant::now();
            return Ok(Arc::clone(&existing.handle));
        }
        guard.insert(
            key,
            CachedSession {
                handle: Arc::clone(&handle),
                last_used: Instant::now(),
            },
        )
    };
    drop(replaced);
    Ok(handle)
}

pub fn evict_sessions(max_idle_ms: u64) -> usize {
    let Some(map) = SESSIONS.get() else {
        return 0;
    };
    let evicted: Vec<CachedSession> = {
        let Ok(mut guard) = map.lock() else {
            return 0;
        };
        if max_idle_ms == 0 {
            guard.drain().map(|(_, v)| v).collect()
        } else {
            let now = Instant::now();
            let cutoff = max_idle_ms as u128;
            let keys: Vec<(String, i32, c_int)> = guard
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

fn validate_f32_slice_params(data_ptr: *const c_void, total_elems: usize) -> Result<(), String> {
    if data_ptr.is_null() {
        return Err("ort output tensor data null".to_string());
    }
    if (data_ptr as usize) % std::mem::align_of::<f32>() != 0 {
        return Err("ort output tensor data unaligned".to_string());
    }
    if !total_elems
        .checked_mul(std::mem::size_of::<f32>())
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
        return Err(format!("unexpected ort output dtype {}", elem_type));
    }
    ort.check_status(st_cnt)?;
    if total_elems == 0 {
        return Err("ort output tensor empty".to_string());
    }

    let mut data_ptr: *mut c_void = ptr::null_mut();
    ort.check_status(get_data(out_val, &mut data_ptr))?;
    validate_f32_slice_params(data_ptr, total_elems)?;
    Ok(std::slice::from_raw_parts(data_ptr as *const f32, total_elems))
}

fn slice_tiger_sources(raw: &[f32], n: usize) -> Result<(Vec<f32>, Vec<f32>), String> {
    let stride = raw.len() / 2;
    if stride == 0 {
        return Err("tiger output too small".to_string());
    }
    let take = stride.min(n);
    let s0 = raw[..take].to_vec();
    let s1 = raw[stride..stride + take].to_vec();
    Ok((s0, s1))
}

fn normalized_corr(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut ea = 0.0_f64;
    let mut eb = 0.0_f64;
    for i in 0..len {
        let x = a[i] as f64;
        let y = b[i] as f64;
        dot += x * y;
        ea += x * x;
        eb += y * y;
    }
    let denom = (ea * eb).sqrt();
    if denom <= 1e-12 || !denom.is_finite() {
        0.0
    } else {
        (dot / denom) as f32
    }
}

fn align_tiger_chunk<'a>(
    prev0: &[f32],
    prev1: &[f32],
    a: &'a [f32],
    b: &'a [f32],
) -> (&'a [f32], f32, &'a [f32], f32) {
    let ov = prev0.len().min(prev1.len()).min(a.len()).min(b.len());
    let c00 = normalized_corr(&prev0[..ov], &a[..ov]);
    let c11 = normalized_corr(&prev1[..ov], &b[..ov]);
    let c01 = normalized_corr(&prev0[..ov], &b[..ov]);
    let c10 = normalized_corr(&prev1[..ov], &a[..ov]);

    if c01.abs() + c10.abs() > c00.abs() + c11.abs() {
        let sign0 = if c01 < 0.0 { -1.0_f32 } else { 1.0_f32 };
        let sign1 = if c10 < 0.0 { -1.0_f32 } else { 1.0_f32 };
        (b, sign0, a, sign1)
    } else {
        let sign0 = if c00 < 0.0 { -1.0_f32 } else { 1.0_f32 };
        let sign1 = if c11 < 0.0 { -1.0_f32 } else { 1.0_f32 };
        (a, sign0, b, sign1)
    }
}

fn crossfade_chunk(acc: &mut [f32], start: usize, chunk: &[f32], sign: f32, overlap: usize) {
    let valid = chunk.len().min(acc.len().saturating_sub(start));
    if start == 0 || overlap == 0 {
        for k in 0..valid {
            acc[start + k] = chunk[k] * sign;
        }
        return;
    }
    let ov = overlap.min(valid);
    let ov_f = ov as f32;
    for k in 0..ov {
        let w_in = 0.5 * (1.0 - (PI * k as f32 / ov_f).cos());
        let w_out = 1.0 - w_in;
        acc[start + k] = acc[start + k] * w_out + (chunk[k] * sign) * w_in;
    }
    for k in ov..valid {
        acc[start + k] = chunk[k] * sign;
    }
}

fn run_tiger_ola<F>(
    mixture16k: &mut [f32],
    chunk_len: usize,
    hop: usize,
    overlap: usize,
    mut run_chunk: F,
) -> Result<(Vec<f32>, Vec<f32>), String>
where
    F: FnMut(&mut [f32], bool) -> Result<(Vec<f32>, Vec<f32>), String>,
{
    let n = mixture16k.len();
    if n <= chunk_len {
        return run_chunk(mixture16k, true);
    }
    let mut acc0 = vec![0.0_f32; n];
    let mut acc1 = vec![0.0_f32; n];
    let mut start = 0usize;
    loop {
        let end = (start + chunk_len).min(n);
        let is_final = end == n;
        let (c0, c1) = run_chunk(&mut mixture16k[start..end], is_final)?;
        if start == 0 {
            crossfade_chunk(&mut acc0, 0, &c0, 1.0, 0);
            crossfade_chunk(&mut acc1, 0, &c1, 1.0, 0);
        } else {
            let ov = overlap.min(c0.len()).min(c1.len()).min(n - start);
            let (t0, s0, t1, s1) = align_tiger_chunk(
                &acc0[start..start + ov],
                &acc1[start..start + ov],
                &c0,
                &c1,
            );
            crossfade_chunk(&mut acc0, start, t0, s0, ov);
            crossfade_chunk(&mut acc1, start, t1, s1, ov);
        }
        if is_final {
            break;
        }
        start += hop;
    }
    Ok((acc0, acc1))
}

fn run_wesep_ola<F>(
    mixture16k: &mut [f32],
    chunk_len: usize,
    hop: usize,
    overlap: usize,
    mut run_chunk: F,
) -> Result<Vec<f32>, String>
where
    F: FnMut(&mut [f32], bool) -> Result<Vec<f32>, String>,
{
    let n = mixture16k.len();
    if n <= chunk_len {
        return run_chunk(mixture16k, true);
    }
    let mut acc = vec![0.0_f32; n];
    let mut start = 0usize;
    loop {
        let end = (start + chunk_len).min(n);
        let is_final = end == n;
        let c = run_chunk(&mut mixture16k[start..end], is_final)?;
        if start == 0 {
            crossfade_chunk(&mut acc, 0, &c, 1.0, 0);
        } else {
            let ov = overlap.min(c.len()).min(n - start);
            let corr = normalized_corr(&acc[start..start + ov], &c[..ov]);
            let sign = if corr < 0.0 { -1.0_f32 } else { 1.0_f32 };
            crossfade_chunk(&mut acc, start, &c, sign, ov);
        }
        if is_final {
            break;
        }
        start += hop;
    }
    Ok(acc)
}

fn run_tiger_chunk_ort(
    ort: &OrtVtable,
    sess: *mut c_void,
    chunk: &mut [f32],
    in_name: &CString,
    out_name: &CString,
    shrink_arena: bool,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let n = chunk.len();
    let shape: [i64; 2] = [1, n as i64];
    unsafe {
        let create_tensor: FnCreateTensorWithData = ort.entry(IDX_CREATE_TENSOR_WITH_DATA);
        let run_fn: FnRun = ort.entry(IDX_RUN);
        let release_val: FnRelease = ort.entry(IDX_RELEASE_VALUE);
        let release_run_opts: FnRelease = ort.entry(IDX_RELEASE_RUN_OPTIONS);

        let mut in_val: *mut c_void = ptr::null_mut();
        ort.check_status(create_tensor(
            ort.mem_info,
            chunk.as_mut_ptr() as *mut c_void,
            chunk.len() * std::mem::size_of::<f32>(),
            shape.as_ptr(),
            shape.len(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            &mut in_val,
        ))?;

        let run_opts = if shrink_arena {
            ort.create_shrink_run_options()
        } else {
            ptr::null_mut()
        };

        let in_names = [in_name.as_ptr()];
        let in_vals = [in_val as *const c_void];
        let out_names = [out_name.as_ptr()];
        let mut out_val: *mut c_void = ptr::null_mut();
        let st = run_fn(
            sess,
            run_opts as *const c_void,
            in_names.as_ptr(),
            in_vals.as_ptr(),
            1,
            out_names.as_ptr(),
            1,
            &mut out_val,
        );
        if !run_opts.is_null() {
            release_run_opts(run_opts);
        }
        release_val(in_val);
        if let Err(e) = ort.check_status(st) {
            if !out_val.is_null() {
                release_val(out_val);
            }
            return Err(e);
        }

        let result = match extract_f32_tensor_slice(ort, out_val) {
            Ok(slice) => slice_tiger_sources(slice, n),
            Err(e) => Err(e),
        };
        if !out_val.is_null() {
            release_val(out_val);
        }
        result
    }
}

fn run_wesep_chunk_ort(
    ort: &OrtVtable,
    sess: *mut c_void,
    chunk: &mut [f32],
    reference: &mut [f32],
    mix_name: &CString,
    ref_name: &CString,
    out_name: &CString,
    shrink_arena: bool,
) -> Result<Vec<f32>, String> {
    let n_mix = chunk.len();
    let n_ref = reference.len();
    let mix_shape: [i64; 2] = [1, n_mix as i64];
    let ref_shape: [i64; 2] = [1, n_ref as i64];

    unsafe {
        let create_tensor: FnCreateTensorWithData = ort.entry(IDX_CREATE_TENSOR_WITH_DATA);
        let run_fn: FnRun = ort.entry(IDX_RUN);
        let release_val: FnRelease = ort.entry(IDX_RELEASE_VALUE);
        let release_run_opts: FnRelease = ort.entry(IDX_RELEASE_RUN_OPTIONS);

        let mut mix_val: *mut c_void = ptr::null_mut();
        ort.check_status(create_tensor(
            ort.mem_info,
            chunk.as_mut_ptr() as *mut c_void,
            chunk.len() * std::mem::size_of::<f32>(),
            mix_shape.as_ptr(),
            mix_shape.len(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            &mut mix_val,
        ))?;

        let mut ref_val: *mut c_void = ptr::null_mut();
        if let Err(e) = ort.check_status(create_tensor(
            ort.mem_info,
            reference.as_mut_ptr() as *mut c_void,
            reference.len() * std::mem::size_of::<f32>(),
            ref_shape.as_ptr(),
            ref_shape.len(),
            ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT,
            &mut ref_val,
        )) {
            release_val(mix_val);
            return Err(e);
        }

        let run_opts = if shrink_arena {
            ort.create_shrink_run_options()
        } else {
            ptr::null_mut()
        };

        let in_names = [mix_name.as_ptr(), ref_name.as_ptr()];
        let in_vals = [mix_val as *const c_void, ref_val as *const c_void];
        let out_names = [out_name.as_ptr()];
        let mut out_val: *mut c_void = ptr::null_mut();
        let st = run_fn(
            sess,
            run_opts as *const c_void,
            in_names.as_ptr(),
            in_vals.as_ptr(),
            2,
            out_names.as_ptr(),
            1,
            &mut out_val,
        );
        if !run_opts.is_null() {
            release_run_opts(run_opts);
        }
        release_val(mix_val);
        release_val(ref_val);
        if let Err(e) = ort.check_status(st) {
            if !out_val.is_null() {
                release_val(out_val);
            }
            return Err(e);
        }

        let result = match extract_f32_tensor_slice(ort, out_val) {
            Ok(slice) => {
                let take = slice.len().min(n_mix);
                Ok(slice[..take].to_vec())
            }
            Err(e) => Err(e),
        };
        if !out_val.is_null() {
            release_val(out_val);
        }
        result
    }
}

pub fn run_tiger_separate_16k(
    model_path: &str,
    mixture16k: &mut [f32],
    num_threads: i32,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if mixture16k.len() < 640 {
        return Err("mixture too short".to_string());
    }
    for v in mixture16k.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    let ort = load_ort_api()?;
    let sess = get_or_load_session(ort, model_path, num_threads, ORT_ENABLE_EXTENDED)?;
    let in_name = CString::new("mixture").unwrap();
    let out_name = CString::new("sources").unwrap();
    run_tiger_ola(
        mixture16k,
        OLA_CHUNK_LEN,
        OLA_HOP_LEN,
        OLA_OVERLAP_LEN,
        |chunk, is_final| {
            let shrink = is_final && Arc::strong_count(&sess) <= 2;
            run_tiger_chunk_ort(ort, sess.ptr, chunk, &in_name, &out_name, shrink)
        },
    )
}

pub fn run_wesep_tse_16k(
    model_path: &str,
    mixture16k: &mut [f32],
    reference16k: &mut [f32],
    num_threads: i32,
) -> Result<Vec<f32>, String> {
    if mixture16k.len() < 640 || reference16k.len() < 3200 {
        return Err("mixture or reference too short".to_string());
    }
    for v in mixture16k.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    for v in reference16k.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
    let ort = load_ort_api()?;
    let sess = get_or_load_session(ort, model_path, num_threads, ORT_ENABLE_BASIC)?;
    let mix_name = CString::new("mixture").unwrap();
    let ref_name = CString::new("reference").unwrap();
    let out_name = CString::new("target").unwrap();
    run_wesep_ola(
        mixture16k,
        OLA_CHUNK_LEN,
        OLA_HOP_LEN,
        OLA_OVERLAP_LEN,
        |chunk, is_final| {
            let shrink = is_final && Arc::strong_count(&sess) <= 2;
            run_wesep_chunk_ort(
                ort,
                sess.ptr,
                chunk,
                reference16k,
                &mix_name,
                &ref_name,
                &out_name,
                shrink,
            )
        },
    )
}

pub fn run_redimnet2_embedding_16k(
    model_path: &str,
    pcm16k: &[f32],
    num_threads: i32,
) -> Result<Vec<f32>, String> {
    if pcm16k.len() < 3200 {
        return Err("audio too short for speaker embedding".to_string());
    }
    let max_samples = 16_000usize * 12;
    let slice = if pcm16k.len() > max_samples {
        let off = (pcm16k.len() - max_samples) / 2;
        &pcm16k[off..off + max_samples]
    } else {
        pcm16k
    };
    let mut sum_sq = 0.0_f64;
    let mut norm_pcm = Vec::with_capacity(slice.len());
    for &v in slice {
        let s = if v.is_finite() { v } else { 0.0 };
        sum_sq += (s as f64) * (s as f64);
        norm_pcm.push(s);
    }
    let rms = (sum_sq / (norm_pcm.len() as f64)).sqrt() as f32;
    if rms > 1e-4 && rms.is_finite() {
        let gain = (0.08_f32 / rms).clamp(0.15, 18.0);
        for v in &mut norm_pcm {
            *v = (*v * gain).clamp(-1.0, 1.0);
        }
    }

    let ort = load_ort_api()?;
    let sess = get_or_load_session(ort, model_path, num_threads.clamp(1, 4), ORT_ENABLE_EXTENDED)?;
    let in_name = CString::new("waveform").unwrap();
    let out_name = CString::new("embedding").unwrap();
    let shape: [i64; 2] = [1, norm_pcm.len() as i64];

    unsafe {
        let create_tensor: FnCreateTensorWithData = ort.entry(IDX_CREATE_TENSOR_WITH_DATA);
        let run_fn: FnRun = ort.entry(IDX_RUN);
        let release_val: FnRelease = ort.entry(IDX_RELEASE_VALUE);

        let mut in_val: *mut c_void = ptr::null_mut();
        ort.check_status(create_tensor(
            ort.mem_info,
            norm_pcm.as_mut_ptr() as *mut c_void,
            norm_pcm.len() * std::mem::size_of::<f32>(),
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
                let mut e_sq = 0.0_f64;
                for &v in raw {
                    if v.is_finite() {
                        e_sq += (v as f64) * (v as f64);
                    }
                }
                let n = e_sq.sqrt() as f32;
                if n <= 1e-8 || !n.is_finite() {
                    Err("redimnet2 output norm zero".to_string())
                } else {
                    Ok(raw
                        .iter()
                        .map(|&v| if v.is_finite() { v / n } else { 0.0 })
                        .collect())
                }
            }
            Err(e) => Err(e),
        };
        if !out_val.is_null() {
            release_val(out_val);
        }
        result
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tiger_stride_slicing_handles_padded_output_without_corrupting_speaker_one() {
        let n = 100usize;
        let stride = 128usize;
        let mut raw = vec![0.0_f32; stride * 2];
        for i in 0..stride {
            raw[i] = 1.0 + i as f32 * 0.001;
            raw[stride + i] = -2.0 - i as f32 * 0.001;
        }
        let (s0, s1) = slice_tiger_sources(&raw, n).unwrap();
        assert_eq!(s0.len(), n);
        assert_eq!(s1.len(), n);
        assert!((s0[0] - 1.0).abs() < 1e-6);
        assert!((s0[n - 1] - (1.0 + (n - 1) as f32 * 0.001)).abs() < 1e-6);
        assert!((s1[0] - (-2.0)).abs() < 1e-6);
        assert!((s1[n - 1] - (-2.0 - (n - 1) as f32 * 0.001)).abs() < 1e-6);
    }

    #[test]
    fn ola_tiger_aligns_swapped_and_sign_inverted_chunks() {
        let n = 2000usize;
        let chunk_len = 800usize;
        let hop = 600usize;
        let overlap = 200usize;

        let true0: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 220.0 * i as f32 / 16_000.0).sin())
            .collect();
        let true1: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 523.0 * i as f32 / 16_000.0).cos())
            .collect();
        let mut mix: Vec<f32> = (0..n).map(|i| true0[i] + true1[i]).collect();

        let mut chunk_idx = 0usize;
        let mut cursor = 0usize;
        let (out0, out1) = run_tiger_ola(&mut mix, chunk_len, hop, overlap, |chunk, _| {
            let end = cursor + chunk.len();
            let a = true0[cursor..end].to_vec();
            let b = true1[cursor..end].to_vec();
            let res = match chunk_idx {
                0 => (a, b),
                1 => (b.iter().map(|v| -v).collect(), a),
                _ => (a.iter().map(|v| -v).collect(), b.iter().map(|v| -v).collect()),
            };
            chunk_idx += 1;
            cursor += hop;
            Ok(res)
        })
        .unwrap();

        assert_eq!(out0.len(), n);
        assert_eq!(out1.len(), n);
        let max_err0 = out0
            .iter()
            .zip(true0.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        let max_err1 = out1
            .iter()
            .zip(true1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err0 < 1e-4, "max_err0={}", max_err0);
        assert!(max_err1 < 1e-4, "max_err1={}", max_err1);
    }

    #[test]
    fn ola_wesep_resolves_chunk_polarity_flip_and_sets_final_flag() {
        let n = 1500usize;
        let chunk_len = 800usize;
        let hop = 600usize;
        let overlap = 200usize;
        let target: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 310.0 * i as f32 / 16_000.0).sin())
            .collect();
        let mut mix = target.clone();
        let mut finals = Vec::new();
        let mut cursor = 0usize;
        let out = run_wesep_ola(&mut mix, chunk_len, hop, overlap, |chunk, is_final| {
            finals.push(is_final);
            let end = cursor + chunk.len();
            let slice = if cursor > 0 {
                target[cursor..end].iter().map(|v| -v).collect()
            } else {
                target[cursor..end].to_vec()
            };
            cursor += hop;
            Ok(slice)
        })
        .unwrap();
        assert_eq!(finals, vec![false, false, true]);
        let max_err = out
            .iter()
            .zip(target.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(max_err < 1e-4, "max_err={}", max_err);
    }

    #[test]
    fn evict_sessions_is_safe_when_uninitialized() {
        assert_eq!(evict_sessions(0), 0);
        assert_eq!(evict_sessions(60_000), 0);
    }

    #[test]
    fn validate_f32_slice_params_rejects_unaligned_and_overflow() {
        let buf = [1.0_f32, 2.0_f32];
        let aligned = buf.as_ptr() as *const c_void;
        let unaligned = unsafe { (buf.as_ptr() as *const u8).add(1) as *const c_void };
        assert!(validate_f32_slice_params(aligned, 2).is_ok());
        assert!(validate_f32_slice_params(ptr::null(), 2).is_err());
        assert!(validate_f32_slice_params(unaligned, 2).is_err());
        assert!(validate_f32_slice_params(aligned, usize::MAX).is_err());
        assert!(validate_f32_slice_params(
            aligned,
            (isize::MAX as usize / std::mem::size_of::<f32>()) + 1
        )
        .is_err());
    }
}
