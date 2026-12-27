pub mod session;

use std::ffi::{c_char, CStr, CString};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::slice;

use libretrans_core::spatial::estimate_f0_hz;

use crate::session::{
    align_words_to_audio_ms, apply_speech_only_agc, normalize_asr_casing, word_spans_to_json,
    LtSession,
};

fn ffi_catch<T, F: FnOnce() -> T, G: FnOnce() -> T>(f: F, on_panic: G) -> T {
    catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| on_panic())
}

fn into_c_string(s: String) -> *mut c_char {
    let clean = if s.contains('\0') {
        s.replace('\0', " ")
    } else {
        s
    };
    match CString::new(clean) {
        Ok(cs) => cs.into_raw(),
        Err(_) => ptr::null_mut(),
    }
}

unsafe fn c_str_opt<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        None
    } else {
        CStr::from_ptr(ptr).to_str().ok()
    }
}

unsafe fn f32_slice<'a>(ptr: *const f32, len: usize) -> &'a [f32] {
    if ptr.is_null() || len == 0 {
        &[]
    } else {
        slice::from_raw_parts(ptr, len)
    }
}

unsafe fn session_mut<'a>(ptr: *mut LtSession) -> Option<&'a mut LtSession> {
    if ptr.is_null() {
        None
    } else {
        Some(&mut *ptr)
    }
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_create() -> *mut LtSession {
    ffi_catch(|| Box::into_raw(Box::new(LtSession::new())), ptr::null_mut)
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_destroy(ptr: *mut LtSession) {
    ffi_catch(
        || {
            if !ptr.is_null() {
                drop(Box::from_raw(ptr));
            }
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_free_string(ptr: *mut c_char) {
    ffi_catch(
        || {
            if !ptr.is_null() {
                drop(CString::from_raw(ptr));
            }
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_assign_speaker(
    ptr: *mut LtSession,
    emb_ptr: *const f32,
    emb_len: usize,
    pcm_ptr: *const f32,
    pcm_len: usize,
    az_deg: f32,
    unc_deg: f32,
) -> *mut c_char {
    ffi_catch(
        || {
            let Some(sess) = session_mut(ptr) else {
                return into_c_string(
                    "{\"speaker_id\":0,\"is_new\":true,\"azimuth_deg\":-35.0,\"uncertainty_deg\":24.0,\"has_direction\":false,\"alt_azimuth_deg\":null,\"seat_label\":\"L\",\"cosine_similarity\":0.0,\"f0_hz\":0.0,\"voice_slot\":0,\"possible_match_speaker_id\":-1,\"possible_match_similarity\":0.0}".to_string(),
                );
            };
            let emb = f32_slice(emb_ptr, emb_len);
            let pcm = f32_slice(pcm_ptr, pcm_len);
            into_c_string(sess.assign_speaker_json(emb, pcm, az_deg, unc_deg))
        },
        || {
            into_c_string(
                "{\"speaker_id\":0,\"is_new\":true,\"azimuth_deg\":-35.0,\"uncertainty_deg\":24.0,\"has_direction\":false,\"alt_azimuth_deg\":null,\"seat_label\":\"L\",\"cosine_similarity\":0.0,\"f0_hz\":0.0,\"voice_slot\":0,\"possible_match_speaker_id\":-1,\"possible_match_similarity\":0.0}".to_string(),
            )
        },
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_merge_speakers(
    ptr: *mut LtSession,
    from_id: u32,
    into_id: u32,
) -> i32 {
    ffi_catch(
        || {
            let Some(sess) = session_mut(ptr) else {
                return 0;
            };
            if sess.merge_speakers(from_id, into_id) {
                1
            } else {
                0
            }
        },
        || 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_forget_speaker(ptr: *mut LtSession, id: u32) -> i32 {
    ffi_catch(
        || {
            let Some(sess) = session_mut(ptr) else {
                return 0;
            };
            if sess.forget_speaker(id) {
                1
            } else {
                0
            }
        },
        || 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_reset_speakers(ptr: *mut LtSession) {
    ffi_catch(
        || {
            if let Some(sess) = session_mut(ptr) {
                sess.reset_speakers();
            }
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_set_focus_track(ptr: *mut LtSession, track_id: i32) -> i32 {
    ffi_catch(
        || {
            let Some(sess) = session_mut(ptr) else {
                return 0;
            };
            if sess.set_focus_track(track_id) {
                1
            } else {
                0
            }
        },
        || 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_set_spatial_config(
    ptr: *mut LtSession,
    policy: *const c_char,
    spatial_bypass: i32,
) {
    ffi_catch(
        || {
            if let Some(sess) = session_mut(ptr) {
                let pol = c_str_opt(policy).unwrap_or("smart_stagger");
                sess.set_spatial_config(pol, spatial_bypass != 0);
            }
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_push_track_pcm24k(
    ptr: *mut LtSession,
    track_id: u32,
    epoch: u64,
    pcm_ptr: *const f32,
    pcm_len: usize,
    az_deg: f32,
    unc_deg: f32,
    word_spans_json: *const c_char,
) -> i32 {
    ffi_catch(
        || {
            let Some(sess) = session_mut(ptr) else {
                return 0;
            };
            let pcm = f32_slice(pcm_ptr, pcm_len);
            let spans = c_str_opt(word_spans_json);
            if sess.push_track_pcm24k(track_id, epoch, pcm, az_deg, unc_deg, spans) {
                1
            } else {
                0
            }
        },
        || 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_render_spatial_block48k(
    ptr: *mut LtSession,
    out_stereo_f32: *mut f32,
    out_len: usize,
) -> *mut c_char {
    ffi_catch(
        || {
            let Some(sess) = session_mut(ptr) else {
                if !out_stereo_f32.is_null() && out_len > 0 {
                    slice::from_raw_parts_mut(out_stereo_f32, out_len).fill(0.0);
                }
                return into_c_string("{\"has_active\":false,\"tracks\":[]}".to_string());
            };
            if out_stereo_f32.is_null() || out_len < 2 {
                return into_c_string("{\"has_active\":false,\"tracks\":[]}".to_string());
            }
            let out_slice = slice::from_raw_parts_mut(out_stereo_f32, out_len);
            into_c_string(sess.render_spatial_block_48k(out_slice))
        },
        || into_c_string("{\"has_active\":false,\"tracks\":[]}".to_string()),
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_barge_in(ptr: *mut LtSession, track_id: i32) -> u64 {
    ffi_catch(
        || {
            let Some(sess) = session_mut(ptr) else {
                return 0;
            };
            sess.barge_in(track_id)
        },
        || 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_push_clause_delta(
    ptr: *mut LtSession,
    track_id: u32,
    delta_utf8: *const c_char,
) -> *mut c_char {
    ffi_catch(
        || {
            let Some(sess) = session_mut(ptr) else {
                return into_c_string(String::new());
            };
            let delta = c_str_opt(delta_utf8).unwrap_or("");
            into_c_string(sess.push_clause_delta(track_id, delta))
        },
        || into_c_string(String::new()),
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_flush_clause(
    ptr: *mut LtSession,
    track_id: u32,
) -> *mut c_char {
    ffi_catch(
        || {
            let Some(sess) = session_mut(ptr) else {
                return into_c_string(String::new());
            };
            into_c_string(sess.flush_clause(track_id))
        },
        || into_c_string(String::new()),
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_normalize_asr(text_utf8: *const c_char) -> *mut c_char {
    ffi_catch(
        || {
            let raw = c_str_opt(text_utf8).unwrap_or("");
            into_c_string(normalize_asr_casing(raw))
        },
        || into_c_string(String::new()),
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_apply_agc(
    in_pcm: *const f32,
    len: usize,
    speech_active: i32,
    out_pcm: *mut f32,
) -> usize {
    ffi_catch(
        || {
            if in_pcm.is_null() || out_pcm.is_null() || len == 0 {
                return 0;
            }
            let input = slice::from_raw_parts(in_pcm, len);
            let processed = apply_speech_only_agc(input, speech_active != 0);
            let out = slice::from_raw_parts_mut(out_pcm, len);
            let n = processed.len().min(len);
            out[..n].copy_from_slice(&processed[..n]);
            n
        },
        || 0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_estimate_f0_hz(pcm16k: *const f32, len: usize) -> f32 {
    ffi_catch(
        || {
            let pcm = f32_slice(pcm16k, len);
            estimate_f0_hz(pcm)
        },
        || 0.0,
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_negotiate_bluetooth(
    ptr: *mut LtSession,
    preferred_policy: *const c_char,
    allow_sco_fallback: i32,
    peer_le_audio: i32,
    has_nearby_peer: i32,
) -> *mut c_char {
    ffi_catch(
        || {
            let Some(sess) = session_mut(ptr) else {
                return into_c_string(
                    "{\"profile\":\"asymmetric_phone_mic_a2dp_out\",\"wideband\":true,\"sco_warning\":false,\"aec\":true}".to_string(),
                );
            };
            let pref = c_str_opt(preferred_policy);
            into_c_string(sess.negotiate_bluetooth_json(
                pref,
                allow_sco_fallback != 0,
                peer_le_audio != 0,
                has_nearby_peer != 0,
            ))
        },
        || {
            into_c_string(
                "{\"profile\":\"asymmetric_phone_mic_a2dp_out\",\"wideband\":true,\"sco_warning\":false,\"aec\":true}".to_string(),
            )
        },
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_align_words(
    text_utf8: *const c_char,
    total_audio_ms: u64,
    sample_rate: u32,
) -> *mut c_char {
    ffi_catch(
        || {
            let text = c_str_opt(text_utf8).unwrap_or("");
            let spans = align_words_to_audio_ms(text, total_audio_ms, sample_rate);
            into_c_string(word_spans_to_json(&spans))
        },
        || into_c_string("[]".to_string()),
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_configure_chunker(
    ptr: *mut LtSession,
    clause_min_words: usize,
    sentence_only: i32,
) {
    ffi_catch(
        || {
            if let Some(sess) = session_mut(ptr) {
                sess.configure_chunker(clause_min_words, sentence_only != 0);
            }
        },
        || (),
    )
}

#[no_mangle]
pub unsafe extern "C" fn lt_session_score_eou(
    ptr: *mut LtSession,
    p_text: f32,
    p_audio: f32,
    transcript_utf8: *const c_char,
    audio_ms: u32,
) -> *mut c_char {
    ffi_catch(
        || {
            let Some(sess) = session_mut(ptr) else {
                return into_c_string(
                    "{\"prob\":0.0,\"delay_ms\":500,\"suppress_backchannel\":true}".to_string(),
                );
            };
            let text = c_str_opt(transcript_utf8).unwrap_or("");
            into_c_string(sess.score_eou_json(p_text, p_audio, text, audio_ms))
        },
        || {
            into_c_string(
                "{\"prob\":0.0,\"delay_ms\":500,\"suppress_backchannel\":true}".to_string(),
            )
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    unsafe fn take_string(ptr: *mut c_char) -> String {
        assert!(!ptr.is_null());
        let s = CStr::from_ptr(ptr).to_string_lossy().into_owned();
        lt_session_free_string(ptr);
        s
    }

    #[test]
    fn null_pointer_safety_never_crashes_or_panics() {
        unsafe {
            lt_session_destroy(ptr::null_mut());
            lt_session_free_string(ptr::null_mut());
            lt_session_reset_speakers(ptr::null_mut());
            lt_session_set_spatial_config(ptr::null_mut(), ptr::null(), 0);
            lt_session_configure_chunker(ptr::null_mut(), 5, 0);

            assert_eq!(lt_session_merge_speakers(ptr::null_mut(), 0, 1), 0);
            assert_eq!(lt_session_forget_speaker(ptr::null_mut(), 0), 0);
            assert_eq!(lt_session_set_focus_track(ptr::null_mut(), 0), 0);
            assert_eq!(
                lt_session_push_track_pcm24k(
                    ptr::null_mut(),
                    0,
                    1,
                    ptr::null(),
                    0,
                    0.0,
                    24.0,
                    ptr::null()
                ),
                0
            );
            assert_eq!(lt_session_barge_in(ptr::null_mut(), -1), 0);
            assert_eq!(lt_session_apply_agc(ptr::null(), 0, 1, ptr::null_mut()), 0);
            assert_eq!(lt_session_estimate_f0_hz(ptr::null(), 0), 0.0);

            let s1 = take_string(lt_session_assign_speaker(
                ptr::null_mut(),
                ptr::null(),
                0,
                ptr::null(),
                0,
                0.0,
                0.0,
            ));
            assert!(s1.contains("\"speaker_id\":0"));

            let s2 = take_string(lt_session_render_spatial_block48k(
                ptr::null_mut(),
                ptr::null_mut(),
                0,
            ));
            assert!(s2.contains("\"has_active\":false"));

            let s3 = take_string(lt_session_push_clause_delta(ptr::null_mut(), 0, ptr::null()));
            assert!(s3.is_empty());

            let s4 = take_string(lt_session_flush_clause(ptr::null_mut(), 0));
            assert!(s4.is_empty());

            let s5 = take_string(lt_session_normalize_asr(ptr::null()));
            assert!(s5.is_empty());
        }
    }

    #[test]
    fn unlimited_ten_speakers_merge_forget_and_focus_end_to_end() {
        unsafe {
            let sess = lt_session_create();
            assert!(!sess.is_null());

            let dim = 10usize;
            for i in 0..dim {
                let mut emb = vec![0.0_f32; dim];
                emb[i] = 1.0;
                let json = take_string(lt_session_assign_speaker(
                    sess,
                    emb.as_ptr(),
                    emb.len(),
                    ptr::null(),
                    0,
                    0.0,
                    0.0,
                ));
                assert!(
                    json.contains(&format!("\"speaker_id\":{}", i)),
                    "expected speaker_id {}, got {}",
                    i,
                    json
                );
                assert!(json.contains("\"is_new\":true"));
            }

            for i in 0..dim {
                let mut emb = vec![0.0_f32; dim];
                emb[i] = 1.0;
                let json = take_string(lt_session_assign_speaker(
                    sess,
                    emb.as_ptr(),
                    emb.len(),
                    ptr::null(),
                    0,
                    0.0,
                    0.0,
                ));
                assert!(json.contains(&format!("\"speaker_id\":{}", i)));
                assert!(json.contains("\"is_new\":false"));
            }

            assert_eq!(lt_session_set_focus_track(sess, 999), 0);
            assert_eq!(lt_session_set_focus_track(sess, 2), 1);

            assert_eq!(lt_session_merge_speakers(sess, 2, 1), 1);
            assert_eq!(lt_session_merge_speakers(sess, 2, 1), 0);
            assert_eq!(lt_session_set_focus_track(sess, 2), 0);

            assert_eq!(lt_session_forget_speaker(sess, 9), 1);
            assert_eq!(lt_session_forget_speaker(sess, 9), 0);
            assert_eq!(lt_session_set_focus_track(sess, -1), 1);

            lt_session_reset_speakers(sess);
            assert_eq!(lt_session_set_focus_track(sess, 0), 0);

            lt_session_destroy(sess);
        }
    }

    #[test]
    fn spatial_render_idle_short_circuit_stale_epoch_rejection_and_barge_in() {
        unsafe {
            let sess = lt_session_create();
            let pol = CString::new("smart_stagger").unwrap();
            lt_session_set_spatial_config(sess, pol.as_ptr(), 0);

            let mut out = vec![1.0_f32; 1920];
            let idle_json = take_string(lt_session_render_spatial_block48k(
                sess,
                out.as_mut_ptr(),
                out.len(),
            ));
            assert!(idle_json.contains("\"has_active\":false"));
            assert!(out.iter().all(|&v| v == 0.0));

            let tone: Vec<f32> = (0..2400)
                .map(|i| 0.35 * (2.0 * PI * 440.0 * i as f32 / 24_000.0).sin())
                .collect();
            let spans = CString::new("[{\"word\":\"Hello\",\"start_ms\":0,\"end_ms\":100}]").unwrap();
            assert_eq!(
                lt_session_push_track_pcm24k(
                    sess,
                    0,
                    2,
                    tone.as_ptr(),
                    tone.len(),
                    -35.0,
                    18.0,
                    spans.as_ptr(),
                ),
                1
            );
            assert_eq!(
                lt_session_push_track_pcm24k(
                    sess,
                    0,
                    1,
                    tone.as_ptr(),
                    tone.len(),
                    -35.0,
                    18.0,
                    ptr::null(),
                ),
                0
            );

            let active_json = take_string(lt_session_render_spatial_block48k(
                sess,
                out.as_mut_ptr(),
                out.len(),
            ));
            assert!(active_json.contains("\"has_active\":true"));
            assert!(out.iter().any(|&v| v.abs() > 0.01));

            let new_ep = lt_session_barge_in(sess, 0);
            assert!(new_ep > 2);
            assert_eq!(
                lt_session_push_track_pcm24k(
                    sess,
                    0,
                    2,
                    tone.as_ptr(),
                    tone.len(),
                    -35.0,
                    18.0,
                    ptr::null(),
                ),
                0
            );
            assert_eq!(
                lt_session_push_track_pcm24k(
                    sess,
                    0,
                    new_ep,
                    tone.as_ptr(),
                    tone.len(),
                    35.0,
                    18.0,
                    ptr::null(),
                ),
                1
            );

            let global_ep = lt_session_barge_in(sess, -1);
            assert!(global_ep > new_ep);
            let after_global = take_string(lt_session_render_spatial_block48k(
                sess,
                out.as_mut_ptr(),
                out.len(),
            ));
            assert!(after_global.contains("\"has_active\":false"));

            lt_session_destroy(sess);
        }
    }

    #[test]
    fn clause_chunking_asr_normalization_agc_f0_and_bluetooth_policy() {
        unsafe {
            let sess = lt_session_create();
            lt_session_configure_chunker(sess, 4, 0);

            let d1 = CString::new("Good morning everyone, ").unwrap();
            let d2 = CString::new("let us begin the meeting. And one more").unwrap();
            let c1 = take_string(lt_session_push_clause_delta(sess, 0, d1.as_ptr()));
            let c2 = take_string(lt_session_push_clause_delta(sess, 0, d2.as_ptr()));
            let c3 = take_string(lt_session_flush_clause(sess, 0));
            let combined = format!("{}\n{}\n{}", c1, c2, c3);
            assert!(combined.contains("Good morning everyone"));
            assert!(combined.contains("And one more"));

            let shout = CString::new("HELLO WORLD. HOW ARE YOU?").unwrap();
            let norm = take_string(lt_session_normalize_asr(shout.as_ptr()));
            assert_eq!(norm, "Hello world. How are you?");

            let quiet: Vec<f32> = (0..1600)
                .map(|i| 0.01 * (2.0 * PI * 180.0 * i as f32 / 16_000.0).sin())
                .collect();
            let mut out_agc = vec![0.0_f32; quiet.len()];
            let n_written = lt_session_apply_agc(quiet.as_ptr(), quiet.len(), 1, out_agc.as_mut_ptr());
            assert_eq!(n_written, quiet.len());
            let in_peak = quiet.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
            let out_peak = out_agc.iter().fold(0.0_f32, |a, &b| a.max(b.abs()));
            assert!(out_peak > in_peak * 5.0);
            assert!(out_peak <= 0.93);

            let mut out_silent = vec![0.0_f32; quiet.len()];
            let _ = lt_session_apply_agc(quiet.as_ptr(), quiet.len(), 0, out_silent.as_mut_ptr());
            assert!((out_silent[10] - quiet[10]).abs() < 1e-6);

            let voiced: Vec<f32> = (0..8000)
                .map(|i| 0.35 * (2.0 * PI * 160.0 * i as f32 / 16_000.0).sin())
                .collect();
            let f0 = lt_session_estimate_f0_hz(voiced.as_ptr(), voiced.len());
            assert!((f0 - 160.0).abs() < 8.0, "expected ~160 Hz, got {}", f0);

            let sco_pref = CString::new("sco").unwrap();
            let bt_json = take_string(lt_session_negotiate_bluetooth(
                sess,
                sco_pref.as_ptr(),
                0,
                0,
                0,
            ));
            assert!(bt_json.contains("asymmetric_phone_mic_a2dp_out"));
            assert!(bt_json.contains("\"wideband\":true"));

            let phrase = CString::new("Good morning everyone.").unwrap();
            let spans_json = take_string(lt_session_align_words(phrase.as_ptr(), 1200, 24_000));
            assert!(spans_json.contains("\"word\":\"Good\""));
            assert!(spans_json.contains("\"end_ms\":1200"));

            let eou_json = take_string(lt_session_score_eou(sess, 0.9, 0.85, phrase.as_ptr(), 1200));
            assert!(eou_json.contains("\"suppress_backchannel\":false"));

            lt_session_destroy(sess);
        }
    }

    #[test]
    fn borderline_match_doa_hint_and_focus_redirect_on_merge() {
        unsafe {
            let sess = lt_session_create();
            let emb_a = [1.0_f32, 0.0, 0.0, 0.0];
            let emb_near = [0.40_f32, 0.9165, 0.0, 0.0];

            let a_json = take_string(lt_session_assign_speaker(
                sess,
                emb_a.as_ptr(),
                emb_a.len(),
                ptr::null(),
                0,
                -35.0,
                18.0,
            ));
            assert!(a_json.contains("\"speaker_id\":0"));
            assert!(a_json.contains("\"has_direction\":true"));

            let b_json = take_string(lt_session_assign_speaker(
                sess,
                emb_near.as_ptr(),
                emb_near.len(),
                ptr::null(),
                0,
                35.0,
                0.8,
            ));
            assert!(b_json.contains("\"speaker_id\":1"));
            assert!(b_json.contains("\"possible_match_speaker_id\":0"));

            assert_eq!(lt_session_set_focus_track(sess, 1), 1);
            assert_eq!(lt_session_merge_speakers(sess, 1, 0), 1);
            assert_eq!((*sess).spatial_mixer.focused_track(), Some(0));

            lt_session_destroy(sess);
        }
    }
}
