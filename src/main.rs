use std::fs;
use std::path::PathBuf;
use std::process::ExitCode;

use libretrans::core::audio::synth_speech_like_16k;
use libretrans::core::defaults;
use libretrans::core::pipeline::{StackKind, TranslationRequest};
use libretrans::core::runtime::{
    json_escape, json_get_string, read_wav_as_16k, write_wav_24k,
};
use libretrans::StackRegistry;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.is_empty() || args.iter().any(|a| a == "--list-stacks" || a == "--capabilities") {
        print_registry();
        return ExitCode::SUCCESS;
    }

    let mut stack_kind = StackRegistry::active_stack_kind_from_env();
    let mut explicit_opt_in = false;
    let mut src_lang = "en".to_string();
    let mut tgt_lang = "es".to_string();
    let mut text: Option<String> = None;
    let mut wav_path: Option<PathBuf> = None;
    let mut out_wav_path: Option<PathBuf> = None;
    let mut eval_batch_path: Option<PathBuf> = None;
    let mut eval_out_dir: Option<PathBuf> = None;
    let mut simulate = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--stack" => {
                i += 1;
                if let Some(val) = args.get(i) {
                    match StackKind::parse(val) {
                        Some(k) => stack_kind = k,
                        None => {
                            eprintln!("unknown stack: {val}");
                            return ExitCode::FAILURE;
                        }
                    }
                }
            }
            "--enable-alt" => explicit_opt_in = true,
            "--real" => std::env::set_var(defaults::env::LIBRETRANS_REAL_INFERENCE, "1"),
            "--src" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    src_lang = v.clone();
                }
            }
            "--tgt" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    tgt_lang = v.clone();
                }
            }
            "--text" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    text = Some(v.clone());
                }
            }
            "--wav" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    wav_path = Some(PathBuf::from(v));
                    simulate = true;
                }
            }
            "--out-wav" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    out_wav_path = Some(PathBuf::from(v));
                }
            }
            "--eval-batch" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    eval_batch_path = Some(PathBuf::from(v));
                }
            }
            "--out-dir" => {
                i += 1;
                if let Some(v) = args.get(i) {
                    eval_out_dir = Some(PathBuf::from(v));
                }
            }
            "--simulate-turn" => simulate = true,
            other => {
                eprintln!("unknown flag: {other}");
                return ExitCode::FAILURE;
            }
        }
        i += 1;
    }

    if let Some(manifest) = eval_batch_path {
        return run_eval_batch(
            stack_kind,
            explicit_opt_in,
            &manifest,
            eval_out_dir.unwrap_or_else(|| PathBuf::from("results/audio")),
        );
    }

    if !simulate {
        print_registry();
        return ExitCode::SUCCESS;
    }

    let mut stack = match StackRegistry::build(stack_kind, explicit_opt_in) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("error: {err}");
            return ExitCode::FAILURE;
        }
    };

    let audio = match &wav_path {
        Some(p) => match read_wav_as_16k(p) {
            Ok(a) => a,
            Err(err) => {
                eprintln!("read wav failed: {err}");
                return ExitCode::FAILURE;
            }
        },
        None => synth_speech_like_16k(1200, 0.5),
    };

    let mut req = TranslationRequest::new(&src_lang, &tgt_lang, audio);
    req.transcript_hint = text.or_else(|| {
        if wav_path.is_none() {
            Some("Good evening, where is the nearest train station?".to_string())
        } else {
            None
        }
    });

    match stack.translate_turn(&req) {
        Ok(out) => {
            if let Some(p) = &out_wav_path {
                if !out.audio_24k.is_empty() {
                    if let Err(err) = write_wav_24k(p, &out.audio_24k) {
                        eprintln!("write out wav failed: {err}");
                        return ExitCode::FAILURE;
                    }
                }
            }
            println!("stack={}", out.stack.id());
            println!("source={}", out.source_transcript);
            println!("translated={}", out.translated_text);
            println!("clauses={}", out.emitted_clauses.len());
            println!("audio_24k_ms={}", out.audio_24k.duration_ms().raw());
            println!("vad_ms={}", out.metrics.vad_ms);
            println!("stt_ms={}", out.metrics.stt_ms);
            println!("eou_ms={}", out.metrics.eou_ms);
            println!("translation_ms={}", out.metrics.translation_ms);
            println!("tts_first_chunk_ms={}", out.metrics.tts_first_chunk_ms);
            println!("first_audio_ms={}", out.metrics.first_audio_ms);
            println!("total_ms={}", out.metrics.total_ms);
            println!("peak_ram_mb={}", out.metrics.peak_ram_mb);
            println!("bt_profile={}", out.negotiated_bt.as_str());
            ExitCode::SUCCESS
        }
        Err(err) => {
            eprintln!("translation failed: {err}");
            ExitCode::FAILURE
        }
    }
}

fn run_eval_batch(
    stack_kind: StackKind,
    explicit_opt_in: bool,
    manifest: &PathBuf,
    out_dir: PathBuf,
) -> ExitCode {
    let content = match fs::read_to_string(manifest) {
        Ok(c) => c,
        Err(err) => {
            eprintln!("read manifest {}: {err}", manifest.display());
            return ExitCode::FAILURE;
        }
    };
    if let Err(err) = fs::create_dir_all(&out_dir) {
        eprintln!("mkdir {}: {err}", out_dir.display());
        return ExitCode::FAILURE;
    }
    let mut stack = match StackRegistry::build(stack_kind, explicit_opt_in) {
        Ok(s) => s,
        Err(err) => {
            eprintln!("build stack failed: {err}");
            return ExitCode::FAILURE;
        }
    };

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let id = json_get_string(line, "id").unwrap_or_else(|| "sample".to_string());
        let wav = match json_get_string(line, "audio_wav") {
            Some(w) => PathBuf::from(w),
            None => continue,
        };
        let src = json_get_string(line, "src").unwrap_or_else(|| "fr".to_string());
        let tgt = json_get_string(line, "tgt").unwrap_or_else(|| "en".to_string());
        let audio = match read_wav_as_16k(&wav) {
            Ok(a) => a,
            Err(err) => {
                println!(
                    "{{\"id\":\"{}\",\"stack\":\"{}\",\"ok\":false,\"error\":\"{}\"}}",
                    json_escape(&id),
                    stack_kind.id(),
                    json_escape(&err.to_string())
                );
                continue;
            }
        };
        let req = TranslationRequest::new(&src, &tgt, audio);
        match stack.translate_turn(&req) {
            Ok(out) => {
                let out_wav = out_dir.join(format!("{}_{}.wav", stack_kind.id(), id));
                let wav_saved = if !out.audio_24k.is_empty() {
                    write_wav_24k(&out_wav, &out.audio_24k).is_ok()
                } else {
                    false
                };
                println!(
                    "{{\"id\":\"{}\",\"stack\":\"{}\",\"ok\":true,\"src\":\"{}\",\"tgt\":\"{}\",\"source_transcript\":\"{}\",\"translated_text\":\"{}\",\"audio_wav\":\"{}\",\"audio_24k_ms\":{},\"bailed_backchannel\":{},\"eou_prob\":{:.4},\"vad_ms\":{},\"stt_ms\":{},\"eou_ms\":{},\"translation_ms\":{},\"tts_first_chunk_ms\":{},\"first_audio_ms\":{},\"total_ms\":{},\"peak_ram_mb\":{}}}",
                    json_escape(&id),
                    out.stack.id(),
                    json_escape(&src),
                    json_escape(&tgt),
                    json_escape(&out.source_transcript),
                    json_escape(&out.translated_text),
                    if wav_saved { json_escape(&out_wav.to_string_lossy()) } else { String::new() },
                    out.audio_24k.duration_ms().raw(),
                    out.bailed_backchannel,
                    out.eou_probability,
                    out.metrics.vad_ms,
                    out.metrics.stt_ms,
                    out.metrics.eou_ms,
                    out.metrics.translation_ms,
                    out.metrics.tts_first_chunk_ms,
                    out.metrics.first_audio_ms,
                    out.metrics.total_ms,
                    out.metrics.peak_ram_mb,
                );
            }
            Err(err) => {
                println!(
                    "{{\"id\":\"{}\",\"stack\":\"{}\",\"ok\":false,\"error\":\"{}\"}}",
                    json_escape(&id),
                    stack_kind.id(),
                    json_escape(&err.to_string())
                );
            }
        }
    }
    ExitCode::SUCCESS
}

fn print_registry() {
    for entry in StackRegistry::list() {
        let status = if entry.enabled_by_default {
            "enabled(default)"
        } else if !entry.compiled_in {
            "disabled(feature-off)"
        } else if entry.enabled_in_env {
            "enabled(env-opt-in)"
        } else {
            "disabled(default)"
        };
        if let Some(caps) = entry.capabilities {
            println!(
                "{:<22} {:<22} ram={}MB first_audio={}ms power={:.2}W accel={:?}",
                entry.kind.id(),
                status,
                caps.estimated_ram_mb,
                caps.estimated_first_audio_ms,
                caps.estimated_power_watts,
                caps.accelerator
            );
        } else {
            println!(
                "{:<22} {:<22} feature={} env={}",
                entry.kind.id(),
                status,
                entry.cargo_feature.unwrap_or("-"),
                entry.opt_in_env.unwrap_or("-")
            );
        }
    }
}
