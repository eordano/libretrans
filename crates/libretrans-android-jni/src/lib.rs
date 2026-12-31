pub mod defaults;
pub mod gguf_mt;
pub mod jni_abi;
pub mod neutts;
pub mod ort_diar;
pub mod ort_sep;
pub mod session;
pub mod sys_opt;

use std::collections::HashMap;
use std::ffi::c_void;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::jni_abi::{
    call_boolean_method_a, call_void_method_a, delete_local_ref, get_method_id, get_object_class,
    jarray_len, jfloat_array_to_vec, jstring_to_string, slice_to_jfloat_array, string_to_jstring,
    write_slice_to_jfloat_array, JBoolean, JClass, JFloat, JFloatArray, JInt, JLong, JObject,
    JString, JValue, JniEnv, JNI_FALSE, JNI_TRUE,
};
use crate::session::{
    align_words_to_audio_ms, detect_host_capabilities_json, escape_json, estimate_doa_48k_json,
    normalize_asr_casing, truncate_spans_at_ms_with_sr, word_spans_to_json, NativeSession,
};

static NEXT_SESSION_ID: AtomicI64 = AtomicI64::new(1);
static SESSION_REGISTRY: OnceLock<Mutex<HashMap<JLong, Arc<Mutex<NativeSession>>>>> =
    OnceLock::new();

static NEXT_DIARIZER_ID: AtomicI64 = AtomicI64::new(1);
static DIARIZER_REGISTRY: OnceLock<Mutex<HashMap<JLong, Arc<Mutex<StreamingDiarizerHandle>>>>> =
    OnceLock::new();

fn session_registry() -> &'static Mutex<HashMap<JLong, Arc<Mutex<NativeSession>>>> {
    SESSION_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn diarizer_registry() -> &'static Mutex<HashMap<JLong, Arc<Mutex<StreamingDiarizerHandle>>>> {
    DIARIZER_REGISTRY.get_or_init(|| Mutex::new(HashMap::new()))
}

fn register_session(sess: NativeSession) -> JLong {
    let mut id = NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed);
    if id <= 0 {
        id = NEXT_SESSION_ID.fetch_add(1, Ordering::Relaxed).max(1);
    }
    let mut map = session_registry().lock().unwrap_or_else(|e| e.into_inner());
    map.insert(id, Arc::new(Mutex::new(sess)));
    id
}

fn get_session(handle: JLong) -> Option<Arc<Mutex<NativeSession>>> {
    if handle <= 0 {
        return None;
    }
    let map = session_registry().lock().unwrap_or_else(|e| e.into_inner());
    map.get(&handle).cloned()
}

fn remove_session(handle: JLong) -> Option<Arc<Mutex<NativeSession>>> {
    if handle <= 0 {
        return None;
    }
    let mut map = session_registry().lock().unwrap_or_else(|e| e.into_inner());
    map.remove(&handle)
}

fn with_session<R>(handle: JLong, f: impl FnOnce(&mut NativeSession) -> R) -> Option<R> {
    let arc = get_session(handle)?;
    let mut guard = arc.lock().unwrap_or_else(|e| e.into_inner());
    Some(f(&mut guard))
}

fn register_diarizer(diar: StreamingDiarizerHandle) -> JLong {
    let mut id = NEXT_DIARIZER_ID.fetch_add(1, Ordering::Relaxed);
    if id <= 0 {
        id = NEXT_DIARIZER_ID.fetch_add(1, Ordering::Relaxed).max(1);
    }
    let mut map = diarizer_registry().lock().unwrap_or_else(|e| e.into_inner());
    map.insert(id, Arc::new(Mutex::new(diar)));
    id
}

fn get_diarizer(handle: JLong) -> Option<Arc<Mutex<StreamingDiarizerHandle>>> {
    if handle <= 0 {
        return None;
    }
    let map = diarizer_registry().lock().unwrap_or_else(|e| e.into_inner());
    map.get(&handle).cloned()
}

fn remove_diarizer(handle: JLong) -> Option<Arc<Mutex<StreamingDiarizerHandle>>> {
    if handle <= 0 {
        return None;
    }
    let mut map = diarizer_registry().lock().unwrap_or_else(|e| e.into_inner());
    map.remove(&handle)
}

fn jni_catch<T, F: FnOnce() -> T, G: FnOnce() -> T>(f: F, on_panic: G) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| on_panic())
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeCreateSession(
    env: JniEnv,
    _class: JClass,
    enable_sme2: JBoolean,
    isa_override: JString,
    pte_dir: JString,
    arena_bytes: JInt,
) -> JLong {
    jni_catch(
        || {
            let isa = jstring_to_string(env, isa_override);
            let dir = jstring_to_string(env, pte_dir);
            let sess = NativeSession::new(
                enable_sme2 != JNI_FALSE,
                isa.as_deref(),
                dir.as_deref(),
                arena_bytes.max(0) as usize,
            );
            register_session(sess)
        },
        || 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeDestroySession(
    _env: JniEnv,
    _class: JClass,
    handle: JLong,
) {
    jni_catch(
        || {
            drop(remove_session(handle));
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeConfigure(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    eagerness: JString,
    min_delay_ms: JInt,
    max_delay_ms: JInt,
    hard_cap_ms: JInt,
    clause_min_words: JInt,
    sentence_only: JBoolean,
    enable_agc: JBoolean,
    bt_profile: JString,
    allow_sco_fallback: JBoolean,
    enable_aec: JBoolean,
) -> JBoolean {
    jni_catch(
        || {
            let Some(sess_arc) = get_session(handle) else {
                return JNI_FALSE;
            };
            let eag = jstring_to_string(env, eagerness).unwrap_or_else(|| "medium".to_string());
            let bt = jstring_to_string(env, bt_profile).unwrap_or_else(|| "asymmetric".to_string());
            let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            sess.configure(
                &eag,
                min_delay_ms.max(0) as u32,
                max_delay_ms.max(0) as u32,
                hard_cap_ms.max(0) as u32,
                clause_min_words.max(1) as usize,
                sentence_only != JNI_FALSE,
                enable_agc != JNI_FALSE,
                &bt,
                allow_sco_fallback != JNI_FALSE,
                enable_aec != JNI_FALSE,
            );
            JNI_TRUE
        },
        || JNI_FALSE,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeProcessVadAndAgc(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    pcm16k: JFloatArray,
    speech_active: JBoolean,
) -> JFloatArray {
    jni_catch(
        || {
            let input = jfloat_array_to_vec(env, pcm16k);
            let out = with_session(handle, |sess| {
                sess.process_vad_agc(&input, speech_active != JNI_FALSE)
            })
            .unwrap_or(input);
            slice_to_jfloat_array(env, &out)
        },
        || slice_to_jfloat_array(env, &[]),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeNormalizeAsrCasing(
    env: JniEnv,
    _class: JClass,
    text: JString,
) -> JString {
    jni_catch(
        || {
            let raw = jstring_to_string(env, text).unwrap_or_default();
            string_to_jstring(env, &normalize_asr_casing(&raw))
        },
        || string_to_jstring(env, ""),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeStabilizePrefix(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    hypothesis: JString,
) -> JString {
    jni_catch(
        || {
            let hyp = jstring_to_string(env, hypothesis).unwrap_or_default();
            let committed = with_session(handle, |sess| sess.stabilizer.update(&hyp).join(" "))
                .unwrap_or_default();
            string_to_jstring(env, &committed)
        },
        || string_to_jstring(env, ""),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeFlushPrefix(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
) -> JString {
    jni_catch(
        || {
            let flushed = with_session(handle, |sess| {
                let f = sess.stabilizer.flush().join(" ");
                sess.stabilizer.reset();
                f
            })
            .unwrap_or_default();
            string_to_jstring(env, &flushed)
        },
        || string_to_jstring(env, ""),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeFeedClauseChunker(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    delta: JString,
) -> JString {
    jni_catch(
        || {
            let text = jstring_to_string(env, delta).unwrap_or_default();
            let clauses = with_session(handle, |sess| sess.chunker.feed(&text).join("\n"))
                .unwrap_or_default();
            string_to_jstring(env, &clauses)
        },
        || string_to_jstring(env, ""),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeFlushClauseChunker(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
) -> JString {
    jni_catch(
        || {
            let tail = with_session(handle, |sess| {
                sess.chunker.take_flush().unwrap_or_default()
            })
            .unwrap_or_default();
            string_to_jstring(env, &tail)
        },
        || string_to_jstring(env, ""),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeScoreEou(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    p_text: JFloat,
    p_audio: JFloat,
    transcript: JString,
    audio_ms: JInt,
) -> JString {
    jni_catch(
        || {
            let text = jstring_to_string(env, transcript).unwrap_or_default();
            let json = with_session(handle, |sess| {
                sess.score_eou_json(p_text, p_audio, &text, audio_ms.max(0) as u32)
            })
            .unwrap_or_else(|| {
                "{\"prob\":0.0,\"delay_ms\":500,\"suppress_backchannel\":true}".to_string()
            });
            string_to_jstring(env, &json)
        },
        || {
            string_to_jstring(
                env,
                "{\"prob\":0.0,\"delay_ms\":500,\"suppress_backchannel\":true}",
            )
        },
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeNegotiateBluetooth(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    peer_le_audio: JBoolean,
    has_nearby_peer: JBoolean,
) -> JString {
    jni_catch(
        || {
            let json = with_session(handle, |sess| {
                sess.negotiate_bt_json(peer_le_audio != JNI_FALSE, has_nearby_peer != JNI_FALSE)
            })
            .unwrap_or_else(|| {
                "{\"profile\":\"asymmetric_phone_mic_a2dp_out\",\"wideband\":true,\"sco_warning\":false,\"aec\":true}"
                    .to_string()
            });
            string_to_jstring(env, &json)
        },
        || {
            string_to_jstring(
                env,
                "{\"profile\":\"asymmetric_phone_mic_a2dp_out\",\"wideband\":true,\"sco_warning\":false,\"aec\":true}",
            )
        },
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeOnVadSpeechStarted(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    item_id: JString,
    audio_start_ms: JLong,
    current_played_ms: JLong,
) -> JString {
    jni_catch(
        || {
            let item = jstring_to_string(env, item_id).unwrap_or_else(|| "item_0".to_string());
            let json = with_session(handle, |sess| {
                sess.on_vad_speech_started_json(
                    &item,
                    audio_start_ms.max(0) as u64,
                    current_played_ms.max(0) as u64,
                )
            })
            .unwrap_or_else(|| {
                "{\"barge_in\":false,\"cancelled_response_id\":\"\",\"played_ms\":0,\"epoch\":0}"
                    .to_string()
            });
            string_to_jstring(env, &json)
        },
        || {
            string_to_jstring(
                env,
                "{\"barge_in\":false,\"cancelled_response_id\":\"\",\"played_ms\":0,\"epoch\":0}",
            )
        },
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeOnVadSpeechStopped(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    item_id: JString,
    audio_end_ms: JLong,
) -> JLong {
    jni_catch(
        || {
            let item = jstring_to_string(env, item_id).unwrap_or_else(|| "item_0".to_string());
            with_session(handle, |sess| {
                sess.on_vad_speech_stopped(&item, audio_end_ms.max(0) as u64) as JLong
            })
            .unwrap_or(0)
        },
        || 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeBeginResponseStreaming(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    resp_id: JString,
    item_id: JString,
) -> JLong {
    jni_catch(
        || {
            let resp = jstring_to_string(env, resp_id).unwrap_or_else(|| "resp_0".to_string());
            let item = jstring_to_string(env, item_id).unwrap_or_else(|| "item_0".to_string());
            with_session(handle, |sess| sess.begin_response_streaming(&resp, &item) as JLong)
                .unwrap_or(0)
        },
        || 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeRetireResponse(
    _env: JniEnv,
    _class: JClass,
    handle: JLong,
) -> JLong {
    jni_catch(
        || {
            with_session(handle, |sess| sess.retire_response() as JLong).unwrap_or(0)
        },
        || 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeAlignWordSpans(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    translated_text: JString,
    total_audio_ms: JLong,
    sample_rate: JInt,
) -> JString {
    jni_catch(
        || {
            let text = jstring_to_string(env, translated_text).unwrap_or_default();
            let sr = if sample_rate > 0 {
                sample_rate as u32
            } else {
                defaults::alignment::DEFAULT_SAMPLE_RATE
            };
            let spans = align_words_to_audio_ms(&text, total_audio_ms.max(0) as u64, sr);
            let _ = with_session(handle, |sess| {
                sess.last_word_spans = spans.clone();
                sess.last_word_spans_sr = sr;
            });
            string_to_jstring(env, &word_spans_to_json(&spans))
        },
        || string_to_jstring(env, "[]"),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeTruncateActiveSpans(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    played_ms: JLong,
) -> JString {
    jni_catch(
        || {
            let json = with_session(handle, |sess| {
                let cut = truncate_spans_at_ms_with_sr(
                    &sess.last_word_spans,
                    played_ms.max(0) as u64,
                    sess.last_word_spans_sr,
                );
                sess.last_word_spans = cut.clone();
                word_spans_to_json(&cut)
            })
            .unwrap_or_else(|| "[]".to_string());
            string_to_jstring(env, &json)
        },
        || string_to_jstring(env, "[]"),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeExecuteOfflineTurn(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    pcm16k: JFloatArray,
    src_lang: JString,
    tgt_lang: JString,
    transcript_hint: JString,
    thermal_level: JInt,
) -> JString {
    jni_catch(
        || {
            let pcm = jfloat_array_to_vec(env, pcm16k);
            let src = jstring_to_string(env, src_lang).unwrap_or_else(|| "fr".to_string());
            let tgt = jstring_to_string(env, tgt_lang).unwrap_or_else(|| "en".to_string());
            let hint = jstring_to_string(env, transcript_hint);
            let json = with_session(handle, |sess| {
                sess.execute_offline_turn_json(&pcm, &src, &tgt, hint.as_deref(), thermal_level)
            })
            .unwrap_or_else(|| "{\"ok\":false,\"error\":\"null_session\"}".to_string());
            string_to_jstring(env, &json)
        },
        || string_to_jstring(env, "{\"ok\":false,\"error\":\"native_panic\"}"),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeDetectHostCapabilities(
    env: JniEnv,
    _class: JClass,
) -> JString {
    jni_catch(
        || string_to_jstring(env, &detect_host_capabilities_json()),
        || string_to_jstring(env, "{}"),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeAssignSpeaker(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    embedding: JFloatArray,
    pcm16k_for_f0: JFloatArray,
    doa_hint_deg: JFloat,
    doa_conf: JFloat,
) -> JString {
    jni_catch(
        || {
            let emb = jfloat_array_to_vec(env, embedding);
            let pcm = jfloat_array_to_vec(env, pcm16k_for_f0);
            let json = with_session(handle, |sess| {
                sess.assign_speaker_json(&emb, &pcm, doa_hint_deg, doa_conf)
            })
            .unwrap_or_else(|| {
                "{\"speaker_id\":0,\"is_new\":true,\"azimuth_deg\":-35.0,\"seat_label\":\"L\",\"cosine_similarity\":0.0,\"f0_hz\":0.0,\"voice_slot\":0}"
                    .to_string()
            });
            string_to_jstring(env, &json)
        },
        || {
            string_to_jstring(
                env,
                "{\"speaker_id\":0,\"is_new\":true,\"azimuth_deg\":-35.0,\"seat_label\":\"L\",\"cosine_similarity\":0.0,\"f0_hz\":0.0,\"voice_slot\":0}",
            )
        },
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeAssignSpeakerWithQuality(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    embedding: JFloatArray,
    pcm16k_for_f0: JFloatArray,
    speech_ms: JInt,
    snr_db: JFloat,
    overlap_ratio: JFloat,
    doa_hint_deg: JFloat,
    doa_conf: JFloat,
) -> JString {
    jni_catch(
        || {
            let emb = jfloat_array_to_vec(env, embedding);
            let pcm = jfloat_array_to_vec(env, pcm16k_for_f0);
            let json = with_session(handle, |sess| {
                sess.assign_speaker_with_quality_json(
                    &emb,
                    &pcm,
                    speech_ms.max(0) as u32,
                    snr_db,
                    overlap_ratio,
                    doa_hint_deg,
                    doa_conf,
                )
            })
            .unwrap_or_else(|| {
                "{\"speaker_id\":0,\"is_new\":true,\"azimuth_deg\":-35.0,\"seat_label\":\"L\",\"cosine_similarity\":0.0,\"f0_hz\":0.0,\"voice_slot\":0}"
                    .to_string()
            });
            string_to_jstring(env, &json)
        },
        || {
            string_to_jstring(
                env,
                "{\"speaker_id\":0,\"is_new\":true,\"azimuth_deg\":-35.0,\"seat_label\":\"L\",\"cosine_similarity\":0.0,\"f0_hz\":0.0,\"voice_slot\":0}",
            )
        },
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeCreateExplicitSpeaker(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    embedding: JFloatArray,
    pcm16k_for_f0: JFloatArray,
    doa_hint_deg: JFloat,
    doa_conf: JFloat,
) -> JString {
    jni_catch(
        || {
            let emb = jfloat_array_to_vec(env, embedding);
            let pcm = jfloat_array_to_vec(env, pcm16k_for_f0);
            let json = with_session(handle, |sess| {
                sess.create_explicit_speaker_json(&emb, &pcm, doa_hint_deg, doa_conf)
            })
            .unwrap_or_else(|| {
                "{\"speaker_id\":0,\"is_new\":true,\"azimuth_deg\":-35.0,\"seat_label\":\"L\",\"cosine_similarity\":0.0,\"f0_hz\":0.0,\"voice_slot\":0}"
                    .to_string()
            });
            string_to_jstring(env, &json)
        },
        || {
            string_to_jstring(
                env,
                "{\"speaker_id\":0,\"is_new\":true,\"azimuth_deg\":-35.0,\"seat_label\":\"L\",\"cosine_similarity\":0.0,\"f0_hz\":0.0,\"voice_slot\":0}",
            )
        },
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeSetSpeakerEmbeddingProfile(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    profile: JString,
) {
    jni_catch(
        || {
            let name = jstring_to_string(env, profile).unwrap_or_default();
            let _ = with_session(handle, |sess| sess.set_speaker_embedding_profile(&name));
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeMarkSpeakersDifferent(
    _env: JniEnv,
    _class: JClass,
    handle: JLong,
    a_speaker_id: JInt,
    b_speaker_id: JInt,
) -> JBoolean {
    jni_catch(
        || {
            if a_speaker_id < 0 || b_speaker_id < 0 {
                return JNI_FALSE;
            }
            if with_session(handle, |sess| {
                sess.mark_speakers_different(a_speaker_id as u32, b_speaker_id as u32)
            })
            .unwrap_or(false)
            {
                JNI_TRUE
            } else {
                JNI_FALSE
            }
        },
        || JNI_FALSE,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeUndoLastSpeakerMerge(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
) -> JString {
    jni_catch(
        || {
            let json = with_session(handle, |sess| sess.undo_last_speaker_merge_json())
                .unwrap_or_else(|| {
                    "{\"ok\":false,\"restored_speaker_id\":-1,\"target_speaker_id\":-1}".to_string()
                });
            string_to_jstring(env, &json)
        },
        || {
            string_to_jstring(
                env,
                "{\"ok\":false,\"restored_speaker_id\":-1,\"target_speaker_id\":-1}",
            )
        },
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeExtractRedimnet2Embedding16k(
    env: JniEnv,
    _class: JClass,
    model_path: JString,
    pcm16k: JFloatArray,
    num_threads: JInt,
) -> JFloatArray {
    jni_catch(
        || {
            let Some(path) = jstring_to_string(env, model_path) else {
                return slice_to_jfloat_array(env, &[]);
            };
            let pcm = jfloat_array_to_vec(env, pcm16k);
            match ort_sep::run_redimnet2_embedding_16k(&path, &pcm, num_threads) {
                Ok(emb) => slice_to_jfloat_array(env, &emb),
                Err(_) => slice_to_jfloat_array(env, &[]),
            }
        },
        || slice_to_jfloat_array(env, &[]),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeEstimateDoa48k(
    env: JniEnv,
    _class: JClass,
    left48k: JFloatArray,
    right48k: JFloatArray,
    mic_spacing_m: JFloat,
) -> JString {
    jni_catch(
        || {
            let left = jfloat_array_to_vec(env, left48k);
            let right = jfloat_array_to_vec(env, right48k);
            let json = estimate_doa_48k_json(&left, &right, mic_spacing_m);
            string_to_jstring(env, &json)
        },
        || {
            string_to_jstring(
                env,
                "{\"azimuth_deg\":0.0,\"confidence\":0.0,\"uncertainty_deg\":45.0,\"alt_azimuth_deg\":null,\"tdoa_us\":0.0,\"channels_independent\":false}",
            )
        },
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeSetSpatialConfig(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    policy: JString,
    spatial_bypass: JBoolean,
    watermark_enabled: JBoolean,
) {
    jni_catch(
        || {
            let pol = jstring_to_string(env, policy)
                .unwrap_or_else(|| "smart_stagger".to_string());
            let _ = with_session(handle, |sess| {
                sess.set_spatial_config(
                    &pol,
                    spatial_bypass != JNI_FALSE,
                    watermark_enabled != JNI_FALSE,
                );
            });
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeSetFocusTrack(
    _env: JniEnv,
    _class: JClass,
    handle: JLong,
    track_id: JInt,
) {
    jni_catch(
        || {
            let _ = with_session(handle, |sess| sess.set_focus_track(track_id));
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativePushTrackPcm24k(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    track_id: JInt,
    epoch: JLong,
    pcm24k: JFloatArray,
    azimuth_deg: JFloat,
    cloned: JBoolean,
    offline: JBoolean,
    speaker_id: JInt,
) {
    jni_catch(
        || {
            if track_id < 0 || epoch < 0 {
                return;
            }
            let pcm = jfloat_array_to_vec(env, pcm24k);
            let _ = with_session(handle, |sess| {
                sess.push_track_pcm24k(
                    track_id as u32,
                    epoch as u64,
                    &pcm,
                    azimuth_deg,
                    cloned != JNI_FALSE,
                    offline != JNI_FALSE,
                    (speaker_id.max(0) & 0x0F) as u8,
                );
            });
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeRenderSpatialBlock48k(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    out_stereo_f32: JFloatArray,
) -> JString {
    jni_catch(
        || {
            let Some(sess_arc) = get_session(handle) else {
                return string_to_jstring(env, "{\"has_active\":false,\"tracks\":[]}");
            };
            let out_len = jarray_len(env, out_stereo_f32);
            if out_len < 2 {
                return string_to_jstring(env, "{\"has_active\":false,\"tracks\":[]}");
            }
            let mut sess = sess_arc.lock().unwrap_or_else(|e| e.into_inner());
            if !sess.spatial_mixer.has_active_audio() {
                drop(sess);
                return string_to_jstring(env, "{\"has_active\":false,\"tracks\":[]}");
            }
            let json = sess.render_spatial_block_48k(out_len);
            write_slice_to_jfloat_array(env, out_stereo_f32, &sess.render_scratch);
            drop(sess);
            string_to_jstring(env, &json)
        },
        || string_to_jstring(env, "{\"has_active\":false,\"tracks\":[]}"),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeBargeInTrack(
    _env: JniEnv,
    _class: JClass,
    handle: JLong,
    track_id: JInt,
) -> JLong {
    jni_catch(
        || {
            if track_id < 0 {
                return 0;
            }
            with_session(handle, |sess| sess.barge_in_track(track_id as u32) as JLong).unwrap_or(0)
        },
        || 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeStopSpatialMixer(
    _env: JniEnv,
    _class: JClass,
    handle: JLong,
) {
    jni_catch(
        || {
            let _ = with_session(handle, |sess| sess.stop_spatial_mixer());
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeFeedTrackClauseChunker(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    track_id: JInt,
    delta: JString,
) -> JString {
    jni_catch(
        || {
            if track_id < 0 {
                return string_to_jstring(env, "");
            }
            let text = jstring_to_string(env, delta).unwrap_or_default();
            let out = with_session(handle, |sess| {
                sess.feed_track_clause_chunker(track_id as u32, &text)
            })
            .unwrap_or_default();
            string_to_jstring(env, &out)
        },
        || string_to_jstring(env, ""),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeFlushTrackClauseChunker(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    track_id: JInt,
) -> JString {
    jni_catch(
        || {
            if track_id < 0 {
                return string_to_jstring(env, "");
            }
            let out = with_session(handle, |sess| sess.flush_track_clause_chunker(track_id as u32))
                .unwrap_or_default();
            string_to_jstring(env, &out)
        },
        || string_to_jstring(env, ""),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeResetSpeakers(
    _env: JniEnv,
    _class: JClass,
    handle: JLong,
) {
    jni_catch(
        || {
            let _ = with_session(handle, |sess| sess.reset_speakers());
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeMergeSpeakers(
    _env: JniEnv,
    _class: JClass,
    handle: JLong,
    from_speaker_id: JInt,
    into_speaker_id: JInt,
) -> JBoolean {
    jni_catch(
        || {
            if from_speaker_id < 0 || into_speaker_id < 0 {
                return JNI_FALSE;
            }
            if with_session(handle, |sess| {
                sess.merge_speakers(from_speaker_id as u32, into_speaker_id as u32)
            })
            .unwrap_or(false)
            {
                JNI_TRUE
            } else {
                JNI_FALSE
            }
        },
        || JNI_FALSE,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeForgetSpeaker(
    _env: JniEnv,
    _class: JClass,
    handle: JLong,
    speaker_id: JInt,
) -> JBoolean {
    jni_catch(
        || {
            if speaker_id < 0 {
                return JNI_FALSE;
            }
            if with_session(handle, |sess| sess.forget_speaker(speaker_id as u32)).unwrap_or(false) {
                JNI_TRUE
            } else {
                JNI_FALSE
            }
        },
        || JNI_FALSE,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeSeparateTiger16k(
    env: JniEnv,
    _class: JClass,
    model_path: JString,
    mixture16k: JFloatArray,
    num_threads: JInt,
) -> JFloatArray {
    jni_catch(
        || {
            let Some(path) = jstring_to_string(env, model_path) else {
                return slice_to_jfloat_array(env, &[]);
            };
            let mut mix = jfloat_array_to_vec(env, mixture16k);
            match ort_sep::run_tiger_separate_16k(&path, &mut mix, num_threads) {
                Ok((s0, s1)) => {
                    let mut packed = Vec::with_capacity(s0.len() + s1.len());
                    packed.extend_from_slice(&s0);
                    packed.extend_from_slice(&s1);
                    slice_to_jfloat_array(env, &packed)
                }
                Err(_) => slice_to_jfloat_array(env, &[]),
            }
        },
        || slice_to_jfloat_array(env, &[]),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeExtractTargetSpeaker16k(
    env: JniEnv,
    _class: JClass,
    model_path: JString,
    mixture16k: JFloatArray,
    reference16k: JFloatArray,
    num_threads: JInt,
) -> JFloatArray {
    jni_catch(
        || {
            let Some(path) = jstring_to_string(env, model_path) else {
                return slice_to_jfloat_array(env, &[]);
            };
            let mut mix = jfloat_array_to_vec(env, mixture16k);
            let mut reference = jfloat_array_to_vec(env, reference16k);
            match ort_sep::run_wesep_tse_16k(&path, &mut mix, &mut reference, num_threads) {
                Ok(out) => slice_to_jfloat_array(env, &out),
                Err(_) => slice_to_jfloat_array(env, &[]),
            }
        },
        || slice_to_jfloat_array(env, &[]),
    )
}

#[no_mangle]
pub unsafe extern "system" fn Java_com_libretrans_nativecore_LibreTransNative_nativeEvictSeparationSessions(
    _env: *mut c_void,
    _class: *mut c_void,
    max_idle_ms: i64,
) -> i32 {
    jni_catch(
        || ort_sep::evict_sessions(max_idle_ms.max(0) as u64) as i32,
        || 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeNeuttsIsRuntimeAvailable(
    env: JniEnv,
    _class: JClass,
    lib_dir: JString,
) -> JBoolean {
    jni_catch(
        || {
            let dir = jstring_to_string(env, lib_dir);
            if crate::neutts::is_runtime_available(dir.as_deref()) {
                JNI_TRUE
            } else {
                JNI_FALSE
            }
        },
        || JNI_FALSE,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeNeuttsWarmUp(
    env: JniEnv,
    _class: JClass,
    lib_dir: JString,
    backbone_path: JString,
    decoder_path: JString,
    data_dir: JString,
    n_threads: JInt,
) -> JString {
    jni_catch(
        || {
            let dir = jstring_to_string(env, lib_dir);
            let backbone = jstring_to_string(env, backbone_path).unwrap_or_default();
            let decoder = jstring_to_string(env, decoder_path).unwrap_or_default();
            let data = jstring_to_string(env, data_dir).unwrap_or_default();
            let json = crate::neutts::warm_up_json(
                dir.as_deref(),
                &backbone,
                &decoder,
                &data,
                n_threads,
            );
            string_to_jstring(env, &json)
        },
        || string_to_jstring(env, "{\"ok\":false,\"error\":\"panic\"}"),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeNeuttsCreateVoice(
    env: JniEnv,
    _class: JClass,
    lib_dir: JString,
    backbone_path: JString,
    decoder_path: JString,
    data_dir: JString,
    encoder_path: JString,
    samples: JFloatArray,
    sample_rate: JInt,
    transcript: JString,
    language: JString,
    out_mtv_path: JString,
    n_threads: JInt,
) -> JString {
    jni_catch(
        || {
            let dir = jstring_to_string(env, lib_dir);
            let backbone = jstring_to_string(env, backbone_path).unwrap_or_default();
            let decoder = jstring_to_string(env, decoder_path).unwrap_or_default();
            let data = jstring_to_string(env, data_dir).unwrap_or_default();
            let encoder = jstring_to_string(env, encoder_path).unwrap_or_default();
            let pcm = jfloat_array_to_vec(env, samples);
            let txt = jstring_to_string(env, transcript).unwrap_or_default();
            let lang = jstring_to_string(env, language).unwrap_or_default();
            let out_path = jstring_to_string(env, out_mtv_path).unwrap_or_default();
            let json = crate::neutts::create_voice_json(
                dir.as_deref(),
                &backbone,
                &decoder,
                &data,
                &encoder,
                &pcm,
                sample_rate,
                &txt,
                &lang,
                &out_path,
                n_threads,
            );
            string_to_jstring(env, &json)
        },
        || string_to_jstring(env, "{\"ok\":false,\"error\":\"panic\"}"),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeNeuttsSynthesizeStream(
    env: JniEnv,
    _class: JClass,
    lib_dir: JString,
    backbone_path: JString,
    decoder_path: JString,
    data_dir: JString,
    voice_path: JString,
    voice_transcript: JString,
    voice_language: JString,
    text: JString,
    language: JString,
    seed: JLong,
    n_threads: JInt,
    callback: JObject,
) -> JString {
    jni_catch(
        || {
            let dir = jstring_to_string(env, lib_dir);
            let backbone = jstring_to_string(env, backbone_path).unwrap_or_default();
            let decoder = jstring_to_string(env, decoder_path).unwrap_or_default();
            let data = jstring_to_string(env, data_dir).unwrap_or_default();
            let v_path = jstring_to_string(env, voice_path).unwrap_or_default();
            let v_txt = jstring_to_string(env, voice_transcript).unwrap_or_default();
            let v_lang = jstring_to_string(env, voice_language).unwrap_or_default();
            let txt = jstring_to_string(env, text).unwrap_or_default();
            let lang = jstring_to_string(env, language).unwrap_or_default();

            let (cb_cls, audio_mid, word_mid) = if !callback.is_null() {
                let cls = get_object_class(env, callback);
                let a_mid = get_method_id(env, cls, b"onAudioChunk\0", b"([FZ)Z\0");
                let w_mid = get_method_id(env, cls, b"onWordTiming\0", b"(ILjava/lang/String;JJ)V\0");
                (cls, a_mid, w_mid)
            } else {
                (std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut())
            };

            let json = crate::neutts::synthesize_stream_json(
                dir.as_deref(),
                &backbone,
                &decoder,
                &data,
                &v_path,
                &v_txt,
                &v_lang,
                &txt,
                &lang,
                seed as u64,
                n_threads,
                |chunk, is_first| {
                    if callback.is_null() || audio_mid.is_null() {
                        return true;
                    }
                    let arr = slice_to_jfloat_array(env, chunk);
                    if arr.is_null() {
                        return false;
                    }
                    let args = [
                        JValue { l: arr },
                        JValue {
                            z: if is_first { JNI_TRUE } else { JNI_FALSE },
                        },
                    ];
                    let keep = call_boolean_method_a(env, callback, audio_mid, &args);
                    delete_local_ref(env, arr);
                    keep
                },
                |index, word, start_ms, end_ms| {
                    if callback.is_null() || word_mid.is_null() {
                        return;
                    }
                    let jw = string_to_jstring(env, word);
                    if jw.is_null() {
                        return;
                    }
                    let args = [
                        JValue { i: index },
                        JValue { l: jw },
                        JValue { j: start_ms },
                        JValue { j: end_ms },
                    ];
                    call_void_method_a(env, callback, word_mid, &args);
                    delete_local_ref(env, jw);
                },
            );
            if !cb_cls.is_null() {
                delete_local_ref(env, cb_cls);
            }
            string_to_jstring(env, &json)
        },
        || string_to_jstring(env, "{\"ok\":false,\"error\":\"panic\"}"),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeNeuttsClose(
    _env: JniEnv,
    _class: JClass,
) {
    jni_catch(
        || {
            crate::neutts::close_runtime();
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativePinThreadRole(
    _env: JniEnv,
    _class: JClass,
    role: JInt,
) -> JBoolean {
    jni_catch(
        || {
            if crate::sys_opt::pin_current_thread_role(role) {
                JNI_TRUE
            } else {
                JNI_FALSE
            }
        },
        || JNI_FALSE,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativePrefaultFileParallel(
    env: JniEnv,
    _class: JClass,
    path: JString,
    num_threads: JInt,
) -> JLong {
    jni_catch(
        || {
            let Some(p) = jstring_to_string(env, path) else {
                return -1;
            };
            crate::sys_opt::prefault_file_parallel(&p, num_threads.max(1) as usize) as JLong
        },
        || -1,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeAdpfBeginBurst(
    _env: JniEnv,
    _class: JClass,
    target_ms: JInt,
) -> JLong {
    jni_catch(|| crate::sys_opt::adpf_begin_burst(target_ms) as JLong, || 0)
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeAdpfEndBurst(
    _env: JniEnv,
    _class: JClass,
    start_ns: JLong,
) {
    jni_catch(|| crate::sys_opt::adpf_end_burst(start_ns), || ())
}

struct StreamingDiarizerHandle {
    engine: crate::ort_diar::SortformerStreamingEngine,
    state: libretrans_core::streaming_diar::StreamingDiarizerState,
}

fn format_diar_segments_json(
    frames: &[[f32; 4]],
    frame_shift_samples: u64,
    theta_on: f32,
    theta_off: f32,
    overlap_threshold: f32,
    min_overlap_frames: usize,
) -> (String, bool, u64) {
    let n_frames = frames.len();
    let mut segs: Vec<(u64, u64, usize)> = Vec::new();
    for spk in 0..4usize {
        let mut active = false;
        let mut start_f = 0usize;
        for (f, probs) in frames.iter().enumerate() {
            let p = probs[spk];
            if !active && p >= theta_on {
                active = true;
                start_f = f;
            } else if active && p < theta_off {
                if f > start_f {
                    segs.push((
                        (start_f as u64).saturating_mul(frame_shift_samples),
                        (f as u64).saturating_mul(frame_shift_samples),
                        spk,
                    ));
                }
                active = false;
            }
        }
        if active && n_frames > start_f {
            segs.push((
                (start_f as u64).saturating_mul(frame_shift_samples),
                (n_frames as u64).saturating_mul(frame_shift_samples),
                spk,
            ));
        }
    }
    segs.sort_by_key(|&(s, e, spk)| (s, e, spk));

    let mut ov_frames = 0usize;
    let mut max_ov_streak = 0usize;
    let mut cur_ov_streak = 0usize;
    for probs in frames {
        let active_cnt = probs.iter().filter(|&&p| p >= overlap_threshold).count();
        if active_cnt >= 2 {
            ov_frames += 1;
            cur_ov_streak += 1;
            if cur_ov_streak > max_ov_streak {
                max_ov_streak = cur_ov_streak;
            }
        } else {
            cur_ov_streak = 0;
        }
    }
    let has_overlap = max_ov_streak >= min_overlap_frames.max(1);
    let overlap_ms = (ov_frames as u64)
        .saturating_mul(frame_shift_samples)
        .saturating_mul(1_000)
        / 16_000;

    let mut arr = String::from("[");
    for (i, &(s, e, spk)) in segs.iter().enumerate() {
        if i > 0 {
            arr.push(',');
        }
        arr.push_str(&format!("{{\"start\":{},\"end\":{},\"speaker\":{}}}", s, e, spk));
    }
    arr.push(']');
    (arr, has_overlap, overlap_ms)
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeCreateStreamingDiarizer(
    env: JniEnv,
    _class: JClass,
    model_path: JString,
    num_threads: JInt,
    hop_frames: JInt,
) -> JLong {
    jni_catch(
        || {
            let Some(path) = jstring_to_string(env, model_path) else {
                return 0;
            };
            let hop = hop_frames.clamp(4, 24) as usize;
            let preset = if hop >= 10 {
                libretrans_core::streaming_diar::StreamingDiarPreset::SortformerV21Hop960
            } else {
                libretrans_core::streaming_diar::StreamingDiarPreset::SortformerV21Hop480
            };
            register_diarizer(StreamingDiarizerHandle {
                engine: crate::ort_diar::SortformerStreamingEngine::new(&path, num_threads, hop),
                state: libretrans_core::streaming_diar::StreamingDiarizerState::from_preset(preset),
            })
        },
        || 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeDestroyStreamingDiarizer(
    _env: JniEnv,
    _class: JClass,
    handle: JLong,
) {
    jni_catch(
        || {
            drop(remove_diarizer(handle));
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeResetStreamingDiarizer(
    _env: JniEnv,
    _class: JClass,
    handle: JLong,
) {
    jni_catch(
        || {
            if let Some(arc) = get_diarizer(handle) {
                let mut guard = arc.lock().unwrap_or_else(|e| e.into_inner());
                guard.engine.reset();
                guard.state.reset();
            }
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeFeedStreamingDiar16k(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    pcm16k: JFloatArray,
    flush_tail: JBoolean,
) -> JString {
    jni_catch(
        || {
            let Some(arc) = get_diarizer(handle) else {
                return string_to_jstring(env, "{\"ok\":false,\"error\":\"null_handle\"}");
            };
            let pcm = jfloat_array_to_vec(env, pcm16k);
            let mut guard = arc.lock().unwrap_or_else(|e| e.into_inner());
            let frames = match guard.engine.push_pcm16k(&pcm, flush_tail != JNI_FALSE) {
                Ok(f) => f,
                Err(e) => {
                    return string_to_jstring(
                        env,
                        &format!("{{\"ok\":false,\"error\":\"{}\"}}", escape_json(&e)),
                    );
                }
            };
            let mut switches_json = String::from("[");
            let mut switch_cnt = 0usize;
            let mut overlaps_json = String::from("[");
            let mut ov_cnt = 0usize;
            let mut in_overlap = false;
            for probs in &frames {
                let upd = guard.state.push_frame(probs);
                if upd.in_overlap {
                    in_overlap = true;
                }
                if let Some(sw) = upd.emitted_switch {
                    if switch_cnt > 0 {
                        switches_json.push(',');
                    }
                    switches_json.push_str(&format!(
                        "{{\"boundary_sample\":{},\"emit_sample\":{},\"prev_speaker\":{},\"next_speaker\":{},\"prev_start\":{},\"prev_end\":{},\"core_start\":{},\"core_end\":{}}}",
                        sw.boundary_sample,
                        sw.emit_sample,
                        sw.prev_local_speaker,
                        sw.next_local_speaker,
                        sw.prev_turn_start_sample,
                        sw.prev_turn_end_sample,
                        sw.clean_core_start_sample,
                        sw.clean_core_end_sample
                    ));
                    switch_cnt += 1;
                }
                if let Some(ov) = upd.closed_overlap {
                    if ov_cnt > 0 {
                        overlaps_json.push(',');
                    }
                    overlaps_json.push_str(&format!(
                        "{{\"start\":{},\"end\":{},\"mask\":{},\"max_speakers\":{}}}",
                        ov.start_sample, ov.end_sample, ov.speaker_mask, ov.max_active_speakers
                    ));
                    ov_cnt += 1;
                }
            }
            if flush_tail != JNI_FALSE {
                if let Some(ov) = guard.state.flush() {
                    if ov_cnt > 0 {
                        overlaps_json.push(',');
                    }
                    overlaps_json.push_str(&format!(
                        "{{\"start\":{},\"end\":{},\"mask\":{},\"max_speakers\":{}}}",
                        ov.start_sample, ov.end_sample, ov.speaker_mask, ov.max_active_speakers
                    ));
                    ov_cnt += 1;
                }
            }
            switches_json.push(']');
            overlaps_json.push(']');
            let dom = guard
                .state
                .dominant_speaker()
                .map(|s| s as i32)
                .unwrap_or(-1);
            let total_frames = guard.state.frame_index();
            let active_ov = guard.state.active_overlap().is_some();
            drop(guard);
            let json = format!(
                "{{\"ok\":true,\"emitted_frames\":{},\"total_frames\":{},\"dominant_speaker\":{},\"in_overlap\":{},\"switches\":{},\"overlaps\":{}}}",
                frames.len(),
                total_frames,
                dom,
                in_overlap || active_ov || ov_cnt > 0,
                switches_json,
                overlaps_json
            );
            string_to_jstring(env, &json)
        },
        || string_to_jstring(env, "{\"ok\":false,\"error\":\"panic\"}"),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeDiarizeChunkSortformer16k(
    env: JniEnv,
    _class: JClass,
    model_path: JString,
    pcm16k: JFloatArray,
    num_threads: JInt,
) -> JString {
    jni_catch(
        || {
            let Some(path) = jstring_to_string(env, model_path) else {
                return string_to_jstring(env, "{\"ok\":false,\"error\":\"null_path\"}");
            };
            let pcm = jfloat_array_to_vec(env, pcm16k);
            let t0 = std::time::Instant::now();
            let frames = match crate::ort_diar::run_streaming_diar_frame(&path, &pcm, num_threads) {
                Ok(f) => f,
                Err(e) => {
                    return string_to_jstring(
                        env,
                        &format!("{{\"ok\":false,\"error\":\"{}\"}}", escape_json(&e)),
                    );
                }
            };
            let mut cfg = libretrans_core::streaming_diar::StreamingDiarConfig::from_preset(
                libretrans_core::streaming_diar::StreamingDiarPreset::SortformerV21Hop480,
            );
            cfg.min_overlap_ms = 480;
            let mut state = libretrans_core::streaming_diar::StreamingDiarizerState::new(cfg);
            let mut sw_json = String::from("[");
            let mut sw_cnt = 0usize;
            let mut state_saw_ov = false;
            for probs in &frames {
                let upd = state.push_frame(probs);
                if upd.in_overlap || upd.closed_overlap.is_some() {
                    state_saw_ov = true;
                }
                if let Some(sw) = upd.emitted_switch {
                    if sw_cnt > 0 {
                        sw_json.push(',');
                    }
                    sw_json.push_str(&format!(
                        "{{\"boundary_sample\":{},\"prev_speaker\":{},\"next_speaker\":{}}}",
                        sw.boundary_sample, sw.prev_local_speaker, sw.next_local_speaker
                    ));
                    sw_cnt += 1;
                }
            }
            if state.flush().is_some() {
                state_saw_ov = true;
            }
            sw_json.push(']');
            let (segs_json, frame_ov, overlap_ms) = format_diar_segments_json(
                &frames,
                cfg.frame_shift_samples,
                0.55,
                0.38,
                0.58,
                6,
            );
            let elapsed_ms = t0.elapsed().as_millis() as u64;
            let json = format!(
                "{{\"ok\":true,\"frames\":{},\"has_overlap\":{},\"overlap_ms\":{},\"elapsed_ms\":{},\"segments\":{},\"switches\":{}}}",
                frames.len(),
                (state_saw_ov || frame_ov) && overlap_ms >= 480,
                overlap_ms,
                elapsed_ms,
                segs_json,
                sw_json
            );
            string_to_jstring(env, &json)
        },
        || string_to_jstring(env, "{\"ok\":false,\"error\":\"panic\"}"),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeEvictDiarSessions(
    _env: JniEnv,
    _class: JClass,
    max_idle_ms: JLong,
) -> JInt {
    jni_catch(
        || crate::ort_diar::evict_diar_sessions(max_idle_ms.max(0) as u64) as JInt,
        || 0,
    )
}

static LID_CACHE: OnceLock<Mutex<HashMap<String, Arc<libretrans_core::FastTextLid>>>> =
    OnceLock::new();

fn get_or_load_lid(model_path: &str) -> Result<Arc<libretrans_core::FastTextLid>, String> {
    let cache = LID_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    {
        let guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = guard.get(model_path) {
            return Ok(Arc::clone(existing));
        }
    }
    let loaded = Arc::new(libretrans_core::FastTextLid::from_file(std::path::Path::new(
        model_path,
    ))?);
    let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
    guard.insert(model_path.to_string(), Arc::clone(&loaded));
    Ok(loaded)
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeDetectLanguage(
    env: JniEnv,
    _class: JClass,
    model_path: JString,
    text: JString,
    candidates_csv: JString,
) -> JString {
    jni_catch(
        || {
            let path_s = jstring_to_string(env, model_path).unwrap_or_default();
            let text_s = jstring_to_string(env, text).unwrap_or_default();
            let cands_s = jstring_to_string(env, candidates_csv).unwrap_or_default();
            if path_s.is_empty() || text_s.trim().is_empty() {
                return string_to_jstring(env, "{\"ok\":false,\"error\":\"empty input\"}");
            }
            let lid = match get_or_load_lid(&path_s) {
                Ok(v) => v,
                Err(e) => {
                    return string_to_jstring(
                        env,
                        &format!("{{\"ok\":false,\"error\":\"{}\"}}", escape_json(&e)),
                    );
                }
            };
            let candidates: Vec<String> = cands_s
                .split(',')
                .map(|s| s.trim().to_ascii_lowercase())
                .filter(|s| !s.is_empty() && s != "auto")
                .collect();
            match lid.predict_with_candidates(&text_s, &candidates) {
                Some(pred) => {
                    let json = format!(
                        "{{\"ok\":true,\"lang\":\"{}\",\"prob\":{:.4},\"top_lang\":\"{}\",\"top_prob\":{:.4}}}",
                        escape_json(&pred.lang),
                        pred.prob,
                        escape_json(&pred.top_lang),
                        pred.top_prob
                    );
                    string_to_jstring(env, &json)
                }
                None => string_to_jstring(env, "{\"ok\":false,\"error\":\"no prediction\"}"),
            }
        },
        || string_to_jstring(env, "{\"ok\":false,\"error\":\"panic\"}"),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeAecFeedFarEnd16k(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    pcm16k: JFloatArray,
) {
    jni_catch(
        || {
            let samples = jfloat_array_to_vec(env, pcm16k);
            if samples.is_empty() {
                return;
            }
            let _ = with_session(handle, |sess| sess.aec_feed_far_end_16k(&samples));
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeAecProcessNearEnd16k(
    env: JniEnv,
    _class: JClass,
    handle: JLong,
    mic_pcm16k: JFloatArray,
) -> JBoolean {
    jni_catch(
        || {
            let mut buf = jfloat_array_to_vec(env, mic_pcm16k);
            if buf.is_empty() {
                return JNI_FALSE;
            }
            let active = with_session(handle, |sess| {
                let m = sess.aec_process_near_end_16k(&mut buf);
                m.active
            })
            .unwrap_or(false);
            if active {
                let _ = write_slice_to_jfloat_array(env, mic_pcm16k, &buf);
                JNI_TRUE
            } else {
                JNI_FALSE
            }
        },
        || JNI_FALSE,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeAecReset(
    _env: JniEnv,
    _class: JClass,
    handle: JLong,
) {
    jni_catch(
        || {
            let _ = with_session(handle, |sess| sess.aec_reset());
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeGgufMtIsRuntimeAvailable(
    env: JniEnv,
    _class: JClass,
    lib_dir: JString,
) -> JBoolean {
    jni_catch(
        || {
            let dir = jstring_to_string(env, lib_dir);
            if crate::gguf_mt::is_runtime_available(dir.as_deref()) {
                JNI_TRUE
            } else {
                JNI_FALSE
            }
        },
        || JNI_FALSE,
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeGgufMtWarmUp(
    env: JniEnv,
    _class: JClass,
    lib_dir: JString,
    model_path: JString,
    n_threads: JInt,
) -> JString {
    jni_catch(
        || {
            let dir = jstring_to_string(env, lib_dir);
            let path = jstring_to_string(env, model_path).unwrap_or_default();
            let json = crate::gguf_mt::warm_up_json(dir.as_deref(), &path, n_threads);
            string_to_jstring(env, &json)
        },
        || string_to_jstring(env, "{\"ok\":false,\"error\":\"panic\"}"),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeGgufMtTranslate(
    env: JniEnv,
    _class: JClass,
    lib_dir: JString,
    model_path: JString,
    src_code: JString,
    src_name: JString,
    tgt_code: JString,
    tgt_name: JString,
    text: JString,
    n_threads: JInt,
    max_tokens: JInt,
) -> JString {
    jni_catch(
        || {
            let dir = jstring_to_string(env, lib_dir);
            let path = jstring_to_string(env, model_path).unwrap_or_default();
            let s_code = jstring_to_string(env, src_code).unwrap_or_default();
            let s_name = jstring_to_string(env, src_name).unwrap_or_default();
            let t_code = jstring_to_string(env, tgt_code).unwrap_or_default();
            let t_name = jstring_to_string(env, tgt_name).unwrap_or_default();
            let txt = jstring_to_string(env, text).unwrap_or_default();
            let json = crate::gguf_mt::translate_json(
                dir.as_deref(),
                &path,
                &s_code,
                &s_name,
                &t_code,
                &t_name,
                &txt,
                n_threads,
                max_tokens,
            );
            string_to_jstring(env, &json)
        },
        || string_to_jstring(env, "{\"ok\":false,\"error\":\"panic\"}"),
    )
}

#[no_mangle]
pub unsafe extern "C" fn Java_com_libretrans_nativecore_LibreTransNative_nativeGgufMtClose(
    _env: JniEnv,
    _class: JClass,
) {
    jni_catch(
        || {
            crate::gguf_mt::close_runtime();
        },
        || (),
    )
}

#[cfg(test)]
mod tests {
    use super::session::*;
    use libretrans_core::audio::{peak_amplitude, rms_energy, synth_speech_like_16k};

    #[test]
    fn speech_only_agc_boosts_quiet_speech_and_preserves_silence() {
        let quiet = synth_speech_like_16k(600, 0.008);
        assert!(peak_amplitude(quiet.samples()) < 0.012);

        let untouched_silence = apply_speech_only_agc(quiet.samples(), false);
        assert_eq!(untouched_silence, quiet.samples());

        let boosted = apply_speech_only_agc(quiet.samples(), true);
        assert!(rms_energy(&boosted) > 0.08);
        assert!(peak_amplitude(&boosted) <= 0.92 + 1e-4);

        let pure_silence = vec![0.0_f32; 1600];
        let after_silence = apply_speech_only_agc(&pure_silence, true);
        assert_eq!(peak_amplitude(&after_silence), 0.0);

        let dirty = vec![f32::NAN, 0.02, f32::INFINITY, -0.02, f32::NEG_INFINITY];
        let cleaned_on = apply_speech_only_agc(&dirty, true);
        let cleaned_off = apply_speech_only_agc(&dirty, false);
        assert!(cleaned_on.iter().all(|v| v.is_finite()));
        assert!(cleaned_off.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn normalizes_all_caps_asr_without_mangling_normal_text() {
        assert_eq!(
            normalize_asr_casing("WHERE IS THE EXIT? PLEASE HURRY."),
            "Where is the exit? Please hurry."
        );
        assert_eq!(
            normalize_asr_casing("Meet me at NASA HQ at 5pm."),
            "Meet me at NASA HQ at 5pm."
        );
    }

    #[test]
    fn audio_locked_word_alignment_and_barge_in_truncation_are_exact() {
        let spans = align_words_to_audio_ms("Hello world, welcome home.", 2000, 24_000);
        assert_eq!(spans.len(), 4);
        assert_eq!(spans[0].start_ms, 0);
        assert_eq!(spans.last().unwrap().end_ms, 2000);
        for pair in spans.windows(2) {
            assert!(pair[0].end_ms <= pair[1].start_ms);
        }

        let cut = truncate_spans_at_ms(&spans, spans[1].start_ms + 30);
        assert_eq!(cut.len(), 2);
        assert_eq!(cut[1].word, "world,");
        assert_eq!(cut[1].end_ms, spans[1].start_ms + 30);
    }

    #[test]
    fn native_session_handles_rfc_v3_barge_in_and_offline_sme2_turn() {
        let mut sess = NativeSession::new(true, Some("sme2"), Some("/models/executorch"), 0);
        assert!(sess.sme2_stack.is_none());
        sess.configure("high", 350, 750, 1200, 5, false, true, "le_audio", false, true);

        let bt = sess.negotiate_bt_json(false, false);
        assert!(bt.contains("asymmetric_phone_mic_a2dp_out"));
        assert!(bt.contains("\"wideband\":true"));

        let ep1 = sess.begin_response_streaming("resp_1", "item_1");
        assert!(ep1 >= 1);
        let barge = sess.on_vad_speech_started_json("item_2", 100, 420);
        assert!(barge.contains("\"barge_in\":true"));
        assert!(barge.contains("\"played_ms\":420"));

        let speech = synth_speech_like_16k(1200, 0.01);
        let turn_json = sess.execute_offline_turn_json(
            speech.samples(),
            "en",
            "es",
            Some("WHERE IS THE TRAIN STATION?"),
            0,
        );
        assert!(sess.sme2_stack.is_some());
        assert!(turn_json.contains("\"ok\":true"));
        assert!(turn_json.contains("Where is the train station?"));
        assert!(turn_json.contains("armv9-sme2"));
        assert!(turn_json.contains("kleidiai_matmul_qc8w_sme2_mopa"));
    }

    #[test]
    fn merge_speakers_migrates_focused_track_id_and_prunes_multi_track() {
        let mut sess = NativeSession::new(false, None, None, 0);
        let _ = sess.assign_speaker_json(&[1.0, 0.0, 0.0, 0.0], &[], 0.0, 0.0);
        let _ = sess.assign_speaker_json(&[0.0, 1.0, 0.0, 0.0], &[], 0.0, 0.0);
        let _ = sess.feed_track_clause_chunker(0, "Hello there");
        let _ = sess.feed_track_clause_chunker(1, "Second speaker");
        assert_eq!(sess.multi_track.track_count(), 2);
        sess.set_focus_track(1);
        assert_eq!(sess.spatial_mixer.focused_track(), Some(1));
        assert!(sess.merge_speakers(1, 0));
        assert_eq!(sess.spatial_mixer.focused_track(), Some(0));
        assert_eq!(sess.multi_track.track_count(), 1);
        assert!(sess.forget_speaker(0));
        assert_eq!(sess.multi_track.track_count(), 0);
        assert_eq!(sess.spatial_mixer.focused_track(), None);
    }

    #[test]
    fn render_spatial_block_short_circuits_when_inactive() {
        let mut sess = NativeSession::new(false, None, None, 0);
        let idle = sess.render_spatial_block_48k(1920);
        assert_eq!(idle, "{\"has_active\":false,\"tracks\":[]}");
    }

    #[test]
    fn finite_f32_and_json_builders_never_emit_nan_or_inf() {
        assert_eq!(finite_f32(f32::NAN), 0.0);
        assert_eq!(finite_f32(f32::INFINITY), 0.0);
        assert_eq!(finite_f32(f32::NEG_INFINITY), 0.0);
        assert_eq!(finite_f32(12.5), 12.5);

        let left = vec![0.1_f32; 1024];
        let right = vec![-0.1_f32; 1024];
        let doa_json = estimate_doa_48k_json(&left, &right, f32::NAN);
        assert!(!doa_json.contains("NaN"));
        assert!(!doa_json.contains("inf"));
        assert!(doa_json.contains("\"azimuth_deg\":0.00"));
        assert!(doa_json.contains("\"uncertainty_deg\":45.0"));

        let mut sess = NativeSession::new(false, None, None, 0);
        let spk_json = sess.assign_speaker_json(&[f32::NAN, f32::INFINITY], &[], f32::NAN, f32::NAN);
        assert!(!spk_json.contains("NaN"));
        assert!(!spk_json.contains("inf"));

        let eou_json = sess.score_eou_json(f32::NAN, f32::INFINITY, "hello", 500);
        assert!(!eou_json.contains("NaN"));
        assert!(!eou_json.contains("inf"));
    }

    #[test]
    fn session_mutex_handle_supports_concurrent_locking_and_destroy() {
        let handle = unsafe {
            super::Java_com_libretrans_nativecore_LibreTransNative_nativeCreateSession(
                std::ptr::null(),
                std::ptr::null_mut(),
                super::JNI_FALSE,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            )
        };
        assert_ne!(handle, 0);
        let mut threads = Vec::new();
        for i in 0..4 {
            threads.push(std::thread::spawn(move || {
                for j in 0..20 {
                    let arc = super::get_session(handle).unwrap();
                    let mut guard = arc.lock().unwrap_or_else(|e| e.into_inner());
                    let _ = guard.score_eou_json(0.5, 0.5, "ok", ((i * 20 + j) * 10) as u32);
                    guard.set_focus_track(-1);
                }
            }));
        }
        for t in threads {
            t.join().unwrap();
        }
        unsafe {
            assert_eq!(
                super::Java_com_libretrans_nativecore_LibreTransNative_nativeForgetSpeaker(
                    std::ptr::null(),
                    std::ptr::null_mut(),
                    handle,
                    -1,
                ),
                super::JNI_FALSE
            );
            super::Java_com_libretrans_nativecore_LibreTransNative_nativeDestroySession(
                std::ptr::null(),
                std::ptr::null_mut(),
                handle,
            );
            super::Java_com_libretrans_nativecore_LibreTransNative_nativeDestroySession(
                std::ptr::null(),
                std::ptr::null_mut(),
                handle,
            );
        }
        assert!(super::get_session(handle).is_none());
    }

    #[test]
    fn native_session_aec_cancels_far_end_speaker_echo() {
        let mut sess = NativeSession::new(false, None, None, 0);
        let far = synth_speech_like_16k(2000, 0.35);
        let delay = 640usize;
        let frame = 512usize;
        let mut in_e = 0.0_f64;
        let mut out_e = 0.0_f64;
        let mut pos = 0usize;
        while pos + frame <= far.samples().len() {
            sess.aec_feed_far_end_16k(&far.samples()[pos..pos + frame]);
            let mut mic = vec![0.0_f32; frame];
            for i in 0..frame {
                let g = pos + i;
                mic[i] = if g >= delay {
                    0.55 * far.samples()[g - delay]
                } else {
                    0.0
                };
            }
            let e_before: f64 = mic.iter().map(|&v| (v as f64) * (v as f64)).sum();
            let metrics = sess.aec_process_near_end_16k(&mut mic);
            let e_after: f64 = mic.iter().map(|&v| (v as f64) * (v as f64)).sum();
            if pos >= 12_000 {
                assert!(metrics.active);
                in_e += e_before;
                out_e += e_after;
            }
            pos += frame;
        }
        let erle_db = 10.0 * ((in_e + 1e-12) / (out_e + 1e-12)).log10();
        assert!(erle_db >= 12.0, "expected NativeSession AEC ERLE >= 12 dB, got {:.2}", erle_db);
        sess.aec_reset();
    }
}
