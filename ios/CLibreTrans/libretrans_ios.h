#ifndef LIBRETRANS_IOS_H
#define LIBRETRANS_IOS_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct LtSession LtSession;

LtSession *lt_session_create(void);
void lt_session_destroy(LtSession *ptr);
void lt_session_free_string(char *ptr);

char *lt_session_assign_speaker(
    LtSession *ptr,
    const float *emb_ptr,
    size_t emb_len,
    const float *pcm_ptr,
    size_t pcm_len,
    float az_deg,
    float unc_deg
);

int32_t lt_session_merge_speakers(LtSession *ptr, uint32_t from_id, uint32_t into_id);
int32_t lt_session_forget_speaker(LtSession *ptr, uint32_t id);
void lt_session_reset_speakers(LtSession *ptr);

int32_t lt_session_set_focus_track(LtSession *ptr, int32_t track_id);
void lt_session_set_spatial_config(
    LtSession *ptr,
    const char *policy,
    int32_t spatial_bypass
);

int32_t lt_session_push_track_pcm24k(
    LtSession *ptr,
    uint32_t track_id,
    uint64_t epoch,
    const float *pcm_ptr,
    size_t pcm_len,
    float az_deg,
    float unc_deg,
    const char *word_spans_json
);

char *lt_session_render_spatial_block48k(
    LtSession *ptr,
    float *out_stereo_f32,
    size_t out_len
);

uint64_t lt_session_barge_in(LtSession *ptr, int32_t track_id);

char *lt_session_push_clause_delta(
    LtSession *ptr,
    uint32_t track_id,
    const char *delta_utf8
);

char *lt_session_flush_clause(LtSession *ptr, uint32_t track_id);

char *lt_session_normalize_asr(const char *text_utf8);

size_t lt_session_apply_agc(
    const float *in_pcm,
    size_t len,
    int32_t speech_active,
    float *out_pcm
);

float lt_session_estimate_f0_hz(const float *pcm16k, size_t len);

char *lt_session_negotiate_bluetooth(
    LtSession *ptr,
    const char *preferred_policy,
    int32_t allow_sco_fallback,
    int32_t peer_le_audio,
    int32_t has_nearby_peer
);

char *lt_session_align_words(
    const char *text_utf8,
    uint64_t total_audio_ms,
    uint32_t sample_rate
);

void lt_session_configure_chunker(
    LtSession *ptr,
    size_t clause_min_words,
    int32_t sentence_only
);

char *lt_session_score_eou(
    LtSession *ptr,
    float p_text,
    float p_audio,
    const char *transcript_utf8,
    uint32_t audio_ms
);

#ifdef __cplusplus
}
#endif

#endif
