use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use crate::session::escape_json;

#[cfg(unix)]
const RTLD_NOW: c_int = 2;
#[cfg(unix)]
const RTLD_LOCAL: c_int = 0;

type FnVersion = unsafe extern "C" fn() -> *const c_char;
type FnWarmup = unsafe extern "C" fn(
    model_path: *const c_char,
    n_threads: c_int,
    err_buf: *mut c_char,
    err_cap: usize,
) -> c_int;
type FnTranslate = unsafe extern "C" fn(
    model_path: *const c_char,
    src_lang_code: *const c_char,
    src_lang_name: *const c_char,
    tgt_lang_code: *const c_char,
    tgt_lang_name: *const c_char,
    text: *const c_char,
    n_threads: c_int,
    max_tokens: c_int,
    out_buf: *mut c_char,
    out_cap: usize,
    err_buf: *mut c_char,
    err_cap: usize,
) -> c_int;
type FnClose = unsafe extern "C" fn();

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

struct GgufMtApi {
    _lib_handle: *mut c_void,
    version: FnVersion,
    warmup: FnWarmup,
    translate: FnTranslate,
    close: FnClose,
}

unsafe impl Send for GgufMtApi {}
unsafe impl Sync for GgufMtApi {}

static API_CACHE: OnceLock<Mutex<Option<&'static GgufMtApi>>> = OnceLock::new();

#[cfg(unix)]
unsafe fn load_sym<T>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    let ptr = dlsym(handle, name.as_ptr() as *const c_char);
    if ptr.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy(&ptr))
    }
}

#[cfg(unix)]
fn try_load_api(lib_dir: Option<&str>) -> Option<GgufMtApi> {
    let mut candidates = Vec::new();
    if let Some(dir) = lib_dir {
        if !dir.is_empty() {
            candidates.push(format!("{}/liblibretrans_gguf_mt.so", dir.trim_end_matches('/')));
        }
    }
    if let Ok(env_path) = std::env::var("LIBRETRANS_GGUF_MT_LIB_PATH") {
        if !env_path.is_empty() {
            candidates.push(env_path);
        }
    }
    candidates.push("liblibretrans_gguf_mt.so".to_string());
    candidates.push("./liblibretrans_gguf_mt.so".to_string());

    for cand in candidates {
        let Ok(c_path) = CString::new(cand) else {
            continue;
        };
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            continue;
        }
        unsafe {
            let (Some(version), Some(warmup), Some(translate), Some(close)) = (
                load_sym::<FnVersion>(handle, b"lt_gguf_mt_version\0"),
                load_sym::<FnWarmup>(handle, b"lt_gguf_mt_warmup\0"),
                load_sym::<FnTranslate>(handle, b"lt_gguf_mt_translate\0"),
                load_sym::<FnClose>(handle, b"lt_gguf_mt_close\0"),
            ) else {
                continue;
            };
            return Some(GgufMtApi {
                _lib_handle: handle,
                version,
                warmup,
                translate,
                close,
            });
        }
    }
    None
}

#[cfg(not(unix))]
fn try_load_api(_lib_dir: Option<&str>) -> Option<GgufMtApi> {
    None
}

fn api(lib_dir: Option<&str>) -> Option<&'static GgufMtApi> {
    let cell = API_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(loaded) = *guard {
        return Some(loaded);
    }
    let loaded = try_load_api(lib_dir)?;
    let leaked: &'static GgufMtApi = Box::leak(Box::new(loaded));
    *guard = Some(leaked);
    Some(leaked)
}

fn loaded_api_if_any() -> Option<&'static GgufMtApi> {
    API_CACHE
        .get()
        .and_then(|m| m.lock().ok().and_then(|g| *g))
}

fn c_buf_to_string(buf: &[u8]) -> String {
    let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..end]).into_owned()
}

pub fn is_runtime_available(lib_dir: Option<&str>) -> bool {
    api(lib_dir).is_some()
}

pub fn runtime_version(lib_dir: Option<&str>) -> Option<String> {
    let a = api(lib_dir)?;
    unsafe {
        let ptr = (a.version)();
        if ptr.is_null() {
            None
        } else {
            Some(CStr::from_ptr(ptr).to_string_lossy().into_owned())
        }
    }
}

pub fn warm_up_json(lib_dir: Option<&str>, model_path: &str, n_threads: i32) -> String {
    let Some(a) = api(lib_dir) else {
        return "{\"ok\":false,\"error\":\"liblibretrans_gguf_mt.so not loaded\"}".to_string();
    };
    let Ok(c_model) = CString::new(model_path) else {
        return "{\"ok\":false,\"error\":\"invalid model_path\"}".to_string();
    };
    let mut err_buf = vec![0u8; 1024];
    let t0 = Instant::now();
    let rc = unsafe {
        (a.warmup)(
            c_model.as_ptr(),
            n_threads,
            err_buf.as_mut_ptr() as *mut c_char,
            err_buf.len(),
        )
    };
    let elapsed_ms = t0.elapsed().as_millis();
    if rc != 0 {
        let err = c_buf_to_string(&err_buf);
        let msg = if err.is_empty() {
            format!("lt_gguf_mt_warmup failed ({rc})")
        } else {
            err
        };
        return format!(
            "{{\"ok\":false,\"status\":{rc},\"error\":\"{}\"}}",
            escape_json(&msg)
        );
    }
    let ver = runtime_version(lib_dir).unwrap_or_default();
    format!(
        "{{\"ok\":true,\"version\":\"{}\",\"elapsed_ms\":{elapsed_ms}}}",
        escape_json(&ver)
    )
}

#[allow(clippy::too_many_arguments)]
pub fn translate_json(
    lib_dir: Option<&str>,
    model_path: &str,
    src_code: &str,
    src_name: &str,
    tgt_code: &str,
    tgt_name: &str,
    text: &str,
    n_threads: i32,
    max_tokens: i32,
) -> String {
    let Some(a) = api(lib_dir) else {
        return "{\"ok\":false,\"error\":\"liblibretrans_gguf_mt.so not loaded\"}".to_string();
    };
    let Ok(c_model) = CString::new(model_path) else {
        return "{\"ok\":false,\"error\":\"invalid model_path\"}".to_string();
    };
    let Ok(c_src_code) = CString::new(src_code) else {
        return "{\"ok\":false,\"error\":\"invalid src_code\"}".to_string();
    };
    let Ok(c_src_name) = CString::new(src_name) else {
        return "{\"ok\":false,\"error\":\"invalid src_name\"}".to_string();
    };
    let Ok(c_tgt_code) = CString::new(tgt_code) else {
        return "{\"ok\":false,\"error\":\"invalid tgt_code\"}".to_string();
    };
    let Ok(c_tgt_name) = CString::new(tgt_name) else {
        return "{\"ok\":false,\"error\":\"invalid tgt_name\"}".to_string();
    };
    let Ok(c_text) = CString::new(text) else {
        return "{\"ok\":false,\"error\":\"invalid text\"}".to_string();
    };

    let mut out_buf = vec![0u8; 8192];
    let mut err_buf = vec![0u8; 1024];
    let t0 = Instant::now();
    let adpf_t0 = crate::sys_opt::adpf_begin_burst(12);
    let rc = unsafe {
        (a.translate)(
            c_model.as_ptr(),
            c_src_code.as_ptr(),
            c_src_name.as_ptr(),
            c_tgt_code.as_ptr(),
            c_tgt_name.as_ptr(),
            c_text.as_ptr(),
            n_threads,
            max_tokens,
            out_buf.as_mut_ptr() as *mut c_char,
            out_buf.len(),
            err_buf.as_mut_ptr() as *mut c_char,
            err_buf.len(),
        )
    };
    crate::sys_opt::adpf_end_burst(adpf_t0);
    let elapsed_ms = t0.elapsed().as_millis();
    if rc != 0 {
        let err = c_buf_to_string(&err_buf);
        let msg = if err.is_empty() {
            format!("lt_gguf_mt_translate failed ({rc})")
        } else {
            err
        };
        return format!(
            "{{\"ok\":false,\"status\":{rc},\"error\":\"{}\"}}",
            escape_json(&msg)
        );
    }
    let translated = c_buf_to_string(&out_buf);
    format!(
        "{{\"ok\":true,\"text\":\"{}\",\"elapsed_ms\":{elapsed_ms}}}",
        escape_json(&translated)
    )
}

pub fn close_runtime() {
    if let Some(a) = loaded_api_if_any() {
        unsafe { (a.close)() };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn c_buf_to_string_stops_at_nul() {
        let buf = b"hello\0world";
        assert_eq!(c_buf_to_string(buf), "hello");
    }
}
