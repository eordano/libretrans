use std::ffi::{c_char, c_void};

use crate::defaults::jni_slots;

pub type JniEnv = *const *const *const c_void;
pub type JClass = *mut c_void;
pub type JObject = *mut c_void;
pub type JMethodId = *mut c_void;
pub type JString = *mut c_void;
pub type JArray = *mut c_void;
pub type JFloatArray = *mut c_void;
pub type JSize = i32;
pub type JBoolean = u8;
pub type JInt = i32;
pub type JLong = i64;
pub type JFloat = f32;

pub const JNI_TRUE: JBoolean = 1;
pub const JNI_FALSE: JBoolean = 0;

#[repr(C)]
#[derive(Copy, Clone)]
pub union JValue {
    pub z: JBoolean,
    pub i: JInt,
    pub j: JLong,
    pub l: JObject,
}

type ExceptionClearFn = unsafe extern "system" fn(JniEnv);
type ExceptionCheckFn = unsafe extern "system" fn(JniEnv) -> JBoolean;
type DeleteLocalRefFn = unsafe extern "system" fn(JniEnv, JObject);
type GetObjectClassFn = unsafe extern "system" fn(JniEnv, JObject) -> JClass;
type GetMethodIdFn =
    unsafe extern "system" fn(JniEnv, JClass, *const c_char, *const c_char) -> JMethodId;
type CallBooleanMethodAFn =
    unsafe extern "system" fn(JniEnv, JObject, JMethodId, *const JValue) -> JBoolean;
type CallVoidMethodAFn =
    unsafe extern "system" fn(JniEnv, JObject, JMethodId, *const JValue);
type NewStringFn = unsafe extern "system" fn(JniEnv, *const u16, JSize) -> JString;
type GetStringLengthFn = unsafe extern "system" fn(JniEnv, JString) -> JSize;
type GetStringCharsFn = unsafe extern "system" fn(JniEnv, JString, *mut JBoolean) -> *const u16;
type ReleaseStringCharsFn = unsafe extern "system" fn(JniEnv, JString, *const u16);
type GetArrayLengthFn = unsafe extern "system" fn(JniEnv, JArray) -> JSize;
type NewFloatArrayFn = unsafe extern "system" fn(JniEnv, JSize) -> JFloatArray;
type GetFloatArrayRegionFn = unsafe extern "system" fn(JniEnv, JFloatArray, JSize, JSize, *mut JFloat);
type SetFloatArrayRegionFn = unsafe extern "system" fn(JniEnv, JFloatArray, JSize, JSize, *const JFloat);

unsafe fn slot_ptr(env: JniEnv, slot: usize) -> *const c_void {
    let vtable = *env;
    *vtable.add(slot)
}

pub unsafe fn exception_check(env: JniEnv) -> bool {
    if env.is_null() {
        return false;
    }
    let check_fn: ExceptionCheckFn =
        std::mem::transmute(slot_ptr(env, jni_slots::EXCEPTION_CHECK));
    check_fn(env) != JNI_FALSE
}

pub unsafe fn exception_clear(env: JniEnv) {
    if env.is_null() {
        return;
    }
    let clear_fn: ExceptionClearFn =
        std::mem::transmute(slot_ptr(env, jni_slots::EXCEPTION_CLEAR));
    clear_fn(env);
}

unsafe fn clear_pending_exception(env: JniEnv) -> bool {
    if exception_check(env) {
        exception_clear(env);
        true
    } else {
        false
    }
}

pub fn encode_utf16_units(text: &str) -> Vec<u16> {
    text.encode_utf16().collect()
}

pub unsafe fn jstring_to_string(env: JniEnv, s: JString) -> Option<String> {
    if env.is_null() || s.is_null() {
        return None;
    }
    if clear_pending_exception(env) {
        return None;
    }
    let len_fn: GetStringLengthFn = std::mem::transmute(slot_ptr(env, jni_slots::GET_STRING_LENGTH));
    let len = len_fn(env, s);
    if clear_pending_exception(env) || len < 0 {
        return None;
    }
    if len == 0 {
        return Some(String::new());
    }
    let get_fn: GetStringCharsFn = std::mem::transmute(slot_ptr(env, jni_slots::GET_STRING_CHARS));
    let rel_fn: ReleaseStringCharsFn =
        std::mem::transmute(slot_ptr(env, jni_slots::RELEASE_STRING_CHARS));
    let mut is_copy: JBoolean = 0;
    let raw = get_fn(env, s, &mut is_copy);
    if raw.is_null() {
        let _ = clear_pending_exception(env);
        return None;
    }
    let units = std::slice::from_raw_parts(raw, len as usize);
    let text = String::from_utf16_lossy(units);
    rel_fn(env, s, raw);
    let _ = clear_pending_exception(env);
    Some(text)
}

pub unsafe fn string_to_jstring(env: JniEnv, text: &str) -> JString {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    if clear_pending_exception(env) {
        return std::ptr::null_mut();
    }
    let utf16 = encode_utf16_units(text);
    let len = utf16.len().min(i32::MAX as usize) as JSize;
    let new_fn: NewStringFn = std::mem::transmute(slot_ptr(env, jni_slots::NEW_STRING));
    let res = new_fn(env, utf16.as_ptr(), len);
    if clear_pending_exception(env) {
        return std::ptr::null_mut();
    }
    res
}

pub unsafe fn jarray_len(env: JniEnv, arr: JArray) -> usize {
    if env.is_null() || arr.is_null() {
        return 0;
    }
    if clear_pending_exception(env) {
        return 0;
    }
    let len_fn: GetArrayLengthFn = std::mem::transmute(slot_ptr(env, jni_slots::GET_ARRAY_LENGTH));
    let len = len_fn(env, arr);
    if clear_pending_exception(env) {
        return 0;
    }
    len.max(0) as usize
}

pub unsafe fn jfloat_array_to_vec(env: JniEnv, arr: JFloatArray) -> Vec<f32> {
    if env.is_null() || arr.is_null() {
        return Vec::new();
    }
    if clear_pending_exception(env) {
        return Vec::new();
    }
    let len = jarray_len(env, arr).min(i32::MAX as usize) as JSize;
    if len <= 0 {
        return Vec::new();
    }
    let mut out = vec![0.0_f32; len as usize];
    let get_fn: GetFloatArrayRegionFn =
        std::mem::transmute(slot_ptr(env, jni_slots::GET_FLOAT_ARRAY_REGION));
    get_fn(env, arr, 0, len, out.as_mut_ptr());
    if clear_pending_exception(env) {
        return Vec::new();
    }
    out
}

pub unsafe fn slice_to_jfloat_array(env: JniEnv, data: &[f32]) -> JFloatArray {
    if env.is_null() {
        return std::ptr::null_mut();
    }
    if clear_pending_exception(env) {
        return std::ptr::null_mut();
    }
    let len = data.len().min(i32::MAX as usize) as JSize;
    let new_fn: NewFloatArrayFn = std::mem::transmute(slot_ptr(env, jni_slots::NEW_FLOAT_ARRAY));
    let arr = new_fn(env, len);
    if clear_pending_exception(env) || arr.is_null() {
        return std::ptr::null_mut();
    }
    if len == 0 {
        return arr;
    }
    let set_fn: SetFloatArrayRegionFn =
        std::mem::transmute(slot_ptr(env, jni_slots::SET_FLOAT_ARRAY_REGION));
    set_fn(env, arr, 0, len, data.as_ptr());
    if clear_pending_exception(env) {
        return std::ptr::null_mut();
    }
    arr
}

pub unsafe fn write_slice_to_jfloat_array(env: JniEnv, arr: JFloatArray, data: &[f32]) {
    if env.is_null() || arr.is_null() || data.is_empty() {
        return;
    }
    if clear_pending_exception(env) {
        return;
    }
    let arr_len = jarray_len(env, arr);
    let copy_len = arr_len.min(data.len()).min(i32::MAX as usize) as JSize;
    if copy_len <= 0 {
        return;
    }
    let set_fn: SetFloatArrayRegionFn =
        std::mem::transmute(slot_ptr(env, jni_slots::SET_FLOAT_ARRAY_REGION));
    set_fn(env, arr, 0, copy_len, data.as_ptr());
    let _ = clear_pending_exception(env);
}

pub unsafe fn delete_local_ref(env: JniEnv, obj: JObject) {
    if env.is_null() || obj.is_null() {
        return;
    }
    let del_fn: DeleteLocalRefFn =
        std::mem::transmute(slot_ptr(env, jni_slots::DELETE_LOCAL_REF));
    del_fn(env, obj);
}

pub unsafe fn get_object_class(env: JniEnv, obj: JObject) -> JClass {
    if env.is_null() || obj.is_null() || clear_pending_exception(env) {
        return std::ptr::null_mut();
    }
    let f: GetObjectClassFn = std::mem::transmute(slot_ptr(env, jni_slots::GET_OBJECT_CLASS));
    let cls = f(env, obj);
    if clear_pending_exception(env) {
        return std::ptr::null_mut();
    }
    cls
}

pub unsafe fn get_method_id(
    env: JniEnv,
    cls: JClass,
    name: &[u8],
    sig: &[u8],
) -> JMethodId {
    if env.is_null() || cls.is_null() || clear_pending_exception(env) {
        return std::ptr::null_mut();
    }
    let f: GetMethodIdFn = std::mem::transmute(slot_ptr(env, jni_slots::GET_METHOD_ID));
    let mid = f(env, cls, name.as_ptr() as *const c_char, sig.as_ptr() as *const c_char);
    if clear_pending_exception(env) {
        return std::ptr::null_mut();
    }
    mid
}

pub unsafe fn call_boolean_method_a(
    env: JniEnv,
    obj: JObject,
    mid: JMethodId,
    args: &[JValue],
) -> bool {
    if env.is_null() || obj.is_null() || mid.is_null() || clear_pending_exception(env) {
        return false;
    }
    let f: CallBooleanMethodAFn =
        std::mem::transmute(slot_ptr(env, jni_slots::CALL_BOOLEAN_METHOD_A));
    let res = f(env, obj, mid, args.as_ptr());
    if clear_pending_exception(env) {
        return false;
    }
    res != JNI_FALSE
}

pub unsafe fn call_void_method_a(
    env: JniEnv,
    obj: JObject,
    mid: JMethodId,
    args: &[JValue],
) {
    if env.is_null() || obj.is_null() || mid.is_null() || clear_pending_exception(env) {
        return;
    }
    let f: CallVoidMethodAFn =
        std::mem::transmute(slot_ptr(env, jni_slots::CALL_VOID_METHOD_A));
    f(env, obj, mid, args.as_ptr());
    let _ = clear_pending_exception(env);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    static FAKE_EXC: AtomicBool = AtomicBool::new(false);
    static FAKE_CLEARED: AtomicUsize = AtomicUsize::new(0);
    static LAST_UTF16_LEN: AtomicUsize = AtomicUsize::new(0);

    unsafe extern "system" fn fake_exception_check(_env: JniEnv) -> JBoolean {
        if FAKE_EXC.load(Ordering::SeqCst) {
            JNI_TRUE
        } else {
            JNI_FALSE
        }
    }

    unsafe extern "system" fn fake_exception_clear(_env: JniEnv) {
        FAKE_EXC.store(false, Ordering::SeqCst);
        FAKE_CLEARED.fetch_add(1, Ordering::SeqCst);
    }

    unsafe extern "system" fn fake_new_string(
        _env: JniEnv,
        chars: *const u16,
        len: JSize,
    ) -> JString {
        if chars.is_null() || len < 0 {
            return std::ptr::null_mut();
        }
        let slice = std::slice::from_raw_parts(chars, len as usize);
        LAST_UTF16_LEN.store(slice.len(), Ordering::SeqCst);
        let decoded = String::from_utf16(slice).unwrap();
        assert_eq!(decoded, "Hello 😀 世界");
        0x1234usize as JString
    }

    #[test]
    fn utf16_encoding_handles_four_byte_emoji_surrogate_pairs() {
        let s = "Hello 😀 世界";
        let units = encode_utf16_units(s);
        assert_eq!(units.len(), 11);
        assert_eq!(units[6], 0xD83D);
        assert_eq!(units[7], 0xDE00);
        assert_eq!(String::from_utf16(&units).unwrap(), s);
    }

    #[test]
    fn new_string_uses_utf16_slot_and_clears_pending_exception() {
        let mut table = [std::ptr::null::<c_void>(); 232];
        table[jni_slots::EXCEPTION_CLEAR] = fake_exception_clear as *const c_void;
        table[jni_slots::NEW_STRING] = fake_new_string as *const c_void;
        table[jni_slots::EXCEPTION_CHECK] = fake_exception_check as *const c_void;
        let vtable_ptr: *const *const c_void = table.as_ptr();
        let env: JniEnv = &vtable_ptr;

        FAKE_EXC.store(false, Ordering::SeqCst);
        LAST_UTF16_LEN.store(0, Ordering::SeqCst);
        let res = unsafe { string_to_jstring(env, "Hello 😀 世界") };
        assert_eq!(res as usize, 0x1234usize);
        assert_eq!(LAST_UTF16_LEN.load(Ordering::SeqCst), 11);

        let before = FAKE_CLEARED.load(Ordering::SeqCst);
        FAKE_EXC.store(true, Ordering::SeqCst);
        let blocked = unsafe { string_to_jstring(env, "Hello 😀 世界") };
        assert!(blocked.is_null());
        assert!(!FAKE_EXC.load(Ordering::SeqCst));
        assert!(FAKE_CLEARED.load(Ordering::SeqCst) > before);
    }
}
