use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{c_char, c_double, c_int, c_void, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

#[cfg(unix)]
const RTLD_NOW: c_int = 2;
#[cfg(unix)]
const RTLD_LOCAL: c_int = 0;

const NEUTTS_OK: c_int = 0;

#[repr(C)]
#[derive(Copy, Clone)]
pub struct NeuttsOptions {
    pub n_threads: c_int,
    pub data_dir: *const c_char,
    pub neural_engine: c_int,
    pub telemetry: c_int,
    pub reserved: [c_int; 4],
}

type NeuttsAudioCallback =
    unsafe extern "C" fn(samples: *const f32, n_samples: usize, user: *mut c_void) -> c_int;
type NeuttsWordCallback = unsafe extern "C" fn(
    index: c_int,
    text: *const c_char,
    start_s: c_double,
    end_s: c_double,
    user: *mut c_void,
);

type FnVersion = unsafe extern "C" fn() -> *const c_char;
type FnLastError = unsafe extern "C" fn() -> *const c_char;
type FnOptionsDefault = unsafe extern "C" fn() -> NeuttsOptions;
type FnModelOpen = unsafe extern "C" fn(
    backbone_path: *const c_char,
    decoder_path: *const c_char,
    options: *const NeuttsOptions,
    out_model: *mut *mut c_void,
) -> c_int;
type FnModelClose = unsafe extern "C" fn(model: *mut c_void);
type FnSupportsLanguage =
    unsafe extern "C" fn(model: *const c_void, language: *const c_char) -> c_int;
type FnVoiceOpen = unsafe extern "C" fn(
    model: *mut c_void,
    voice_path: *const c_char,
    transcript: *const c_char,
    language: *const c_char,
    out_voice: *mut *mut c_void,
) -> c_int;
type FnVoiceClose = unsafe extern "C" fn(voice: *mut c_void);
type FnVoiceCreateEx = unsafe extern "C" fn(
    model: *mut c_void,
    encoder_path: *const c_char,
    samples: *const f32,
    n_samples: usize,
    sample_rate: c_int,
    transcript: *const c_char,
    language: *const c_char,
    out_path: *const c_char,
    out_warnings: *mut u32,
) -> c_int;
type FnSynthesizeStreamWords = unsafe extern "C" fn(
    model: *mut c_void,
    voice: *const c_void,
    text: *const c_char,
    language: *const c_char,
    seed: u64,
    on_audio: Option<NeuttsAudioCallback>,
    on_word: Option<NeuttsWordCallback>,
    user: *mut c_void,
    out_audio: *mut *mut c_void,
) -> c_int;
type FnAudioCutShort = unsafe extern "C" fn(audio: *const c_void) -> c_int;
type FnAudioFree = unsafe extern "C" fn(audio: *mut c_void);

#[cfg(unix)]
extern "C" {
    fn dlopen(filename: *const c_char, flag: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

struct NeuttsApi {
    _lib_handle: *mut c_void,
    version: FnVersion,
    last_error: FnLastError,
    options_default: FnOptionsDefault,
    model_open: FnModelOpen,
    model_close: FnModelClose,
    supports_language: FnSupportsLanguage,
    voice_open: FnVoiceOpen,
    voice_close: FnVoiceClose,
    voice_create_ex: FnVoiceCreateEx,
    synthesize_stream_words: FnSynthesizeStreamWords,
    audio_cut_short: FnAudioCutShort,
    audio_free: FnAudioFree,
}

unsafe impl Send for NeuttsApi {}
unsafe impl Sync for NeuttsApi {}

static API_CACHE: OnceLock<Mutex<Option<&'static NeuttsApi>>> = OnceLock::new();

thread_local! {
    static IN_NEUTTS_CALLBACK: Cell<bool> = const { Cell::new(false) };
}

struct CallbackDepthGuard;

impl CallbackDepthGuard {
    fn enter() -> Self {
        IN_NEUTTS_CALLBACK.with(|c| c.set(true));
        Self
    }
}

impl Drop for CallbackDepthGuard {
    fn drop(&mut self) {
        IN_NEUTTS_CALLBACK.with(|c| c.set(false));
    }
}

fn in_neutts_callback() -> bool {
    IN_NEUTTS_CALLBACK.with(|c| c.get())
}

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
fn try_load_api(lib_dir: Option<&str>) -> Option<NeuttsApi> {
    let mut candidates = Vec::new();
    if let Some(dir) = lib_dir {
        if !dir.is_empty() {
            candidates.push(format!("{}/libneutts.so", dir.trim_end_matches('/')));
        }
    }
    if let Ok(env_path) = std::env::var("NEUTTS_LIB_PATH") {
        if !env_path.is_empty() {
            candidates.push(env_path);
        }
    }
    candidates.push("libneutts.so".to_string());
    candidates.push("./libneutts.so".to_string());

    for cand in candidates {
        let Ok(c_path) = CString::new(cand) else {
            continue;
        };
        let handle = unsafe { dlopen(c_path.as_ptr(), RTLD_NOW | RTLD_LOCAL) };
        if handle.is_null() {
            continue;
        }
        unsafe {
            let (
                Some(version),
                Some(last_error),
                Some(options_default),
                Some(model_open),
                Some(model_close),
                Some(supports_language),
                Some(voice_open),
                Some(voice_close),
                Some(voice_create_ex),
                Some(synthesize_stream_words),
                Some(audio_cut_short),
                Some(audio_free),
            ) = (
                load_sym::<FnVersion>(handle, b"neutts_version\0"),
                load_sym::<FnLastError>(handle, b"neutts_last_error\0"),
                load_sym::<FnOptionsDefault>(handle, b"neutts_options_default\0"),
                load_sym::<FnModelOpen>(handle, b"neutts_model_open\0"),
                load_sym::<FnModelClose>(handle, b"neutts_model_close\0"),
                load_sym::<FnSupportsLanguage>(handle, b"neutts_supports_language\0"),
                load_sym::<FnVoiceOpen>(handle, b"neutts_voice_open\0"),
                load_sym::<FnVoiceClose>(handle, b"neutts_voice_close\0"),
                load_sym::<FnVoiceCreateEx>(handle, b"neutts_voice_create_ex\0"),
                load_sym::<FnSynthesizeStreamWords>(handle, b"neutts_synthesize_stream_words\0"),
                load_sym::<FnAudioCutShort>(handle, b"neutts_audio_cut_short\0"),
                load_sym::<FnAudioFree>(handle, b"neutts_audio_free\0"),
            ) else {
                continue;
            };
            return Some(NeuttsApi {
                _lib_handle: handle,
                version,
                last_error,
                options_default,
                model_open,
                model_close,
                supports_language,
                voice_open,
                voice_close,
                voice_create_ex,
                synthesize_stream_words,
                audio_cut_short,
                audio_free,
            });
        }
    }
    None
}

#[cfg(not(unix))]
fn try_load_api(_lib_dir: Option<&str>) -> Option<NeuttsApi> {
    None
}

fn api(lib_dir: Option<&str>) -> Option<&'static NeuttsApi> {
    let cell = API_CACHE.get_or_init(|| Mutex::new(None));
    let mut guard = cell.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(loaded) = *guard {
        return Some(loaded);
    }
    let loaded = try_load_api(lib_dir)?;
    let leaked: &'static NeuttsApi = Box::leak(Box::new(loaded));
    *guard = Some(leaked);
    Some(leaked)
}

fn loaded_api_if_any() -> Option<&'static NeuttsApi> {
    API_CACHE
        .get()
        .and_then(|m| m.lock().ok().and_then(|g| *g))
}

fn api_last_error(api: &NeuttsApi) -> String {
    unsafe {
        let ptr = (api.last_error)();
        if ptr.is_null() {
            "unknown neutts error".to_string()
        } else {
            CStr::from_ptr(ptr).to_string_lossy().into_owned()
        }
    }
}

struct CachedModel {
    backbone_path: String,
    decoder_path: String,
    data_dir: String,
    n_threads: i32,
    model_ptr: *mut c_void,
    voices: HashMap<String, *mut c_void>,
}

unsafe impl Send for CachedModel {}

impl CachedModel {
    fn close_all_voices(&mut self, api: &NeuttsApi) {
        for (_, v) in self.voices.drain() {
            if !v.is_null() {
                unsafe { (api.voice_close)(v) };
            }
        }
    }

    fn close_everything(&mut self, api: &NeuttsApi) {
        self.close_all_voices(api);
        if !self.model_ptr.is_null() {
            unsafe { (api.model_close)(self.model_ptr) };
            self.model_ptr = ptr::null_mut();
        }
    }
}

static STATE: OnceLock<Mutex<Option<CachedModel>>> = OnceLock::new();

fn state_mutex() -> &'static Mutex<Option<CachedModel>> {
    STATE.get_or_init(|| Mutex::new(None))
}

fn ensure_open<'a>(
    guard: &'a mut Option<CachedModel>,
    api: &NeuttsApi,
    backbone_path: &str,
    decoder_path: &str,
    data_dir: &str,
    n_threads: i32,
) -> Result<&'a mut CachedModel, String> {
    let effective_threads = if n_threads <= 0 { 4 } else { n_threads };
    let matches = guard.as_ref().map_or(false, |m| {
        m.backbone_path == backbone_path
            && m.decoder_path == decoder_path
            && m.data_dir == data_dir
            && (n_threads <= 0 || m.n_threads == effective_threads)
    });
    if !matches {
        if let Some(mut old) = guard.take() {
            old.close_everything(api);
        }
        let c_backbone =
            CString::new(backbone_path).map_err(|_| "invalid backbone path".to_string())?;
        let c_decoder =
            CString::new(decoder_path).map_err(|_| "invalid decoder path".to_string())?;
        let c_data = CString::new(data_dir).map_err(|_| "invalid data_dir path".to_string())?;
        let mut opts = unsafe { (api.options_default)() };
        opts.n_threads = effective_threads;
        opts.data_dir = if data_dir.is_empty() {
            ptr::null()
        } else {
            c_data.as_ptr()
        };
        opts.neural_engine = 0;
        opts.telemetry = 0;
        let mut model_ptr: *mut c_void = ptr::null_mut();
        let st = unsafe {
            (api.model_open)(
                c_backbone.as_ptr(),
                c_decoder.as_ptr(),
                &opts,
                &mut model_ptr,
            )
        };
        if st != NEUTTS_OK || model_ptr.is_null() {
            return Err(format!("neutts_model_open failed ({st}): {}", api_last_error(api)));
        }
        *guard = Some(CachedModel {
            backbone_path: backbone_path.to_string(),
            decoder_path: decoder_path.to_string(),
            data_dir: data_dir.to_string(),
            n_threads: effective_threads,
            model_ptr,
            voices: HashMap::new(),
        });
    }
    Ok(guard.as_mut().unwrap())
}

fn ensure_voice(
    cached: &mut CachedModel,
    api: &NeuttsApi,
    voice_path: &str,
    voice_transcript: &str,
    voice_lang: &str,
) -> Result<*mut c_void, String> {
    let key = format!("{voice_path}|{voice_lang}|{voice_transcript}");
    if let Some(&v) = cached.voices.get(&key) {
        return Ok(v);
    }
    let c_path = CString::new(voice_path).map_err(|_| "invalid voice path".to_string())?;
    let c_txt = CString::new(voice_transcript).map_err(|_| "invalid voice transcript".to_string())?;
    let c_lang = CString::new(voice_lang).map_err(|_| "invalid voice language".to_string())?;
    let mut voice_ptr: *mut c_void = ptr::null_mut();
    let st = unsafe {
        (api.voice_open)(
            cached.model_ptr,
            c_path.as_ptr(),
            c_txt.as_ptr(),
            c_lang.as_ptr(),
            &mut voice_ptr,
        )
    };
    if st != NEUTTS_OK || voice_ptr.is_null() {
        return Err(format!("neutts_voice_open failed ({st}): {}", api_last_error(api)));
    }
    if cached.voices.len() >= 24 {
        if let Some(evict_key) = cached.voices.keys().next().cloned() {
            if let Some(evict_ptr) = cached.voices.remove(&evict_key) {
                unsafe { (api.voice_close)(evict_ptr) };
            }
        }
    }
    cached.voices.insert(key, voice_ptr);
    Ok(voice_ptr)
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out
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

pub fn warm_up_json(
    lib_dir: Option<&str>,
    backbone_path: &str,
    decoder_path: &str,
    data_dir: &str,
    n_threads: i32,
) -> String {
    if in_neutts_callback() {
        return "{\"ok\":false,\"error\":\"reentrant_neutts_callback\"}".to_string();
    }
    let Some(a) = api(lib_dir) else {
        return "{\"ok\":false,\"error\":\"libneutts.so not loaded\"}".to_string();
    };
    let t0 = Instant::now();
    let mut guard = state_mutex().lock().unwrap_or_else(|e| e.into_inner());
    match ensure_open(&mut guard, a, backbone_path, decoder_path, data_dir, n_threads) {
        Ok(m) => {
            let ver = runtime_version(lib_dir).unwrap_or_default();
            let c_en = CString::new("en").unwrap();
            let en_ok = unsafe { (a.supports_language)(m.model_ptr, c_en.as_ptr()) != 0 };
            format!(
                "{{\"ok\":true,\"version\":\"{}\",\"elapsed_ms\":{},\"supports_en\":{}}}",
                json_escape(&ver),
                t0.elapsed().as_millis(),
                en_ok
            )
        }
        Err(e) => format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e)),
    }
}

pub fn create_voice_json(
    lib_dir: Option<&str>,
    backbone_path: &str,
    decoder_path: &str,
    data_dir: &str,
    encoder_path: &str,
    samples: &[f32],
    sample_rate: i32,
    transcript: &str,
    language: &str,
    out_mtv_path: &str,
    n_threads: i32,
) -> String {
    if in_neutts_callback() {
        return "{\"ok\":false,\"error\":\"reentrant_neutts_callback\"}".to_string();
    }
    let Some(a) = api(lib_dir) else {
        return "{\"ok\":false,\"error\":\"libneutts.so not loaded\"}".to_string();
    };
    if samples.is_empty() || sample_rate < 8000 || sample_rate > 192_000 {
        return "{\"ok\":false,\"error\":\"invalid audio samples or sample_rate\"}".to_string();
    }
    let t0 = Instant::now();
    let mut guard = state_mutex().lock().unwrap_or_else(|e| e.into_inner());
    let cached = match ensure_open(&mut guard, a, backbone_path, decoder_path, data_dir, n_threads) {
        Ok(m) => m,
        Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e)),
    };
    let stale_keys: Vec<String> = cached
        .voices
        .keys()
        .filter(|k| k.starts_with(&format!("{out_mtv_path}|")))
        .cloned()
        .collect();
    for k in stale_keys {
        if let Some(v) = cached.voices.remove(&k) {
            unsafe { (a.voice_close)(v) };
        }
    }
    let Ok(c_enc) = CString::new(encoder_path) else {
        return "{\"ok\":false,\"error\":\"invalid encoder path\"}".to_string();
    };
    let Ok(c_txt) = CString::new(transcript) else {
        return "{\"ok\":false,\"error\":\"invalid transcript\"}".to_string();
    };
    let Ok(c_lang) = CString::new(language) else {
        return "{\"ok\":false,\"error\":\"invalid language\"}".to_string();
    };
    let Ok(c_out) = CString::new(out_mtv_path) else {
        return "{\"ok\":false,\"error\":\"invalid out_mtv_path\"}".to_string();
    };
    let mut warnings: u32 = 0;
    let st = unsafe {
        (a.voice_create_ex)(
            cached.model_ptr,
            c_enc.as_ptr(),
            samples.as_ptr(),
            samples.len(),
            sample_rate,
            c_txt.as_ptr(),
            c_lang.as_ptr(),
            c_out.as_ptr(),
            &mut warnings,
        )
    };
    if st != NEUTTS_OK {
        return format!(
            "{{\"ok\":false,\"status\":{st},\"error\":\"{}\"}}",
            json_escape(&api_last_error(a))
        );
    }
    format!(
        "{{\"ok\":true,\"warnings\":{warnings},\"elapsed_ms\":{}}}",
        t0.elapsed().as_millis()
    )
}

pub struct WordTimingRecord {
    pub index: i32,
    pub word: String,
    pub start_ms: i64,
    pub end_ms: i64,
}

struct StreamCtx<'a> {
    t0: Instant,
    first_chunk_ms: Option<u128>,
    total_samples: usize,
    words: Vec<WordTimingRecord>,
    on_audio: &'a mut dyn FnMut(&[f32], bool) -> bool,
    on_word: &'a mut dyn FnMut(i32, &str, i64, i64),
}

unsafe extern "C" fn c_on_audio(
    samples: *const f32,
    n_samples: usize,
    user: *mut c_void,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        if samples.is_null() || n_samples == 0 || user.is_null() {
            return 1;
        }
        if (samples as usize) % std::mem::align_of::<f32>() != 0 {
            return 0;
        }
        if !n_samples
            .checked_mul(std::mem::size_of::<f32>())
            .is_some_and(|b| b <= isize::MAX as usize)
        {
            return 0;
        }
        let _guard = CallbackDepthGuard::enter();
        let ctx = &mut *(user as *mut StreamCtx<'_>);
        let is_first = ctx.first_chunk_ms.is_none();
        if is_first {
            ctx.first_chunk_ms = Some(ctx.t0.elapsed().as_millis());
        }
        ctx.total_samples = ctx.total_samples.saturating_add(n_samples);
        let slice = std::slice::from_raw_parts(samples, n_samples);
        if (ctx.on_audio)(slice, is_first) {
            1
        } else {
            0
        }
    }))
    .unwrap_or(0)
}

unsafe extern "C" fn c_on_word(
    index: c_int,
    text: *const c_char,
    start_s: c_double,
    end_s: c_double,
    user: *mut c_void,
) {
    let _ = catch_unwind(AssertUnwindSafe(|| {
        if text.is_null() || user.is_null() {
            return;
        }
        let _guard = CallbackDepthGuard::enter();
        let ctx = &mut *(user as *mut StreamCtx<'_>);
        let word = CStr::from_ptr(text).to_string_lossy().into_owned();
        let start_ms = if start_s.is_finite() {
            (start_s * 1000.0).round().max(0.0) as i64
        } else {
            0
        };
        let end_ms = if end_s.is_finite() {
            (end_s * 1000.0).round().max(start_ms as f64) as i64
        } else {
            start_ms
        };
        (ctx.on_word)(index, &word, start_ms, end_ms);
        ctx.words.push(WordTimingRecord {
            index,
            word,
            start_ms,
            end_ms,
        });
    }));
}

#[allow(clippy::too_many_arguments)]
pub fn synthesize_stream_json<FA, FW>(
    lib_dir: Option<&str>,
    backbone_path: &str,
    decoder_path: &str,
    data_dir: &str,
    voice_path: &str,
    voice_transcript: &str,
    voice_lang: &str,
    text: &str,
    language: &str,
    seed: u64,
    n_threads: i32,
    mut on_audio: FA,
    mut on_word: FW,
) -> String
where
    FA: FnMut(&[f32], bool) -> bool,
    FW: FnMut(i32, &str, i64, i64),
{
    if in_neutts_callback() {
        return "{\"ok\":false,\"error\":\"reentrant_neutts_callback\"}".to_string();
    }
    let Some(a) = api(lib_dir) else {
        return "{\"ok\":false,\"error\":\"libneutts.so not loaded\"}".to_string();
    };
    let mut guard = state_mutex().lock().unwrap_or_else(|e| e.into_inner());
    let cached = match ensure_open(&mut guard, a, backbone_path, decoder_path, data_dir, n_threads) {
        Ok(m) => m,
        Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e)),
    };
    let voice_ptr = match ensure_voice(cached, a, voice_path, voice_transcript, voice_lang) {
        Ok(v) => v,
        Err(e) => return format!("{{\"ok\":false,\"error\":\"{}\"}}", json_escape(&e)),
    };
    let Ok(c_text) = CString::new(text) else {
        return "{\"ok\":false,\"error\":\"invalid text\"}".to_string();
    };
    let Ok(c_lang) = CString::new(language) else {
        return "{\"ok\":false,\"error\":\"invalid language\"}".to_string();
    };
    let mut ctx = StreamCtx {
        t0: Instant::now(),
        first_chunk_ms: None,
        total_samples: 0,
        words: Vec::new(),
        on_audio: &mut on_audio,
        on_word: &mut on_word,
    };
    let mut audio_ptr: *mut c_void = ptr::null_mut();
    let adpf_t0 = crate::sys_opt::adpf_begin_burst(12);
    let st = unsafe {
        (a.synthesize_stream_words)(
            cached.model_ptr,
            voice_ptr,
            c_text.as_ptr(),
            c_lang.as_ptr(),
            seed,
            Some(c_on_audio),
            Some(c_on_word),
            &mut ctx as *mut StreamCtx<'_> as *mut c_void,
            &mut audio_ptr,
        )
    };
    crate::sys_opt::adpf_end_burst(adpf_t0);
    let cut_short = if !audio_ptr.is_null() {
        let cs = unsafe { (a.audio_cut_short)(audio_ptr) != 0 };
        unsafe { (a.audio_free)(audio_ptr) };
        cs
    } else {
        false
    };
    if st != NEUTTS_OK {
        return format!(
            "{{\"ok\":false,\"status\":{st},\"error\":\"{}\"}}",
            json_escape(&api_last_error(a))
        );
    }
    let total_ms = ctx.t0.elapsed().as_millis();
    let first_ms = ctx.first_chunk_ms.unwrap_or(total_ms);
    let mut words_json = String::from("[");
    for (i, w) in ctx.words.iter().enumerate() {
        if i > 0 {
            words_json.push(',');
        }
        words_json.push_str(&format!(
            "{{\"index\":{},\"word\":\"{}\",\"start_ms\":{},\"end_ms\":{}}}",
            w.index,
            json_escape(&w.word),
            w.start_ms,
            w.end_ms
        ));
    }
    words_json.push(']');
    format!(
        "{{\"ok\":true,\"sample_rate\":24000,\"total_samples\":{},\"first_chunk_ms\":{},\"total_ms\":{},\"cut_short\":{},\"words\":{}}}",
        ctx.total_samples, first_ms, total_ms, cut_short, words_json
    )
}

pub fn close_runtime() {
    if in_neutts_callback() {
        return;
    }
    let mut guard = state_mutex().lock().unwrap_or_else(|e| e.into_inner());
    if let Some(mut cached) = guard.take() {
        if let Some(a) = loaded_api_if_any() {
            cached.close_everything(a);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn neutts_options_abi_layout_matches_c_header() {
        assert_eq!(std::mem::align_of::<NeuttsOptions>(), std::mem::align_of::<*const c_char>());
        assert!(std::mem::size_of::<NeuttsOptions>() >= 40);
    }
}
