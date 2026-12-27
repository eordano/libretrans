import Foundation

public protocol OfflineModelBackend: Sendable {
    var name: String { get }
    func transcribe(pcm16k: [Float], srcLang: String) async -> String?
    func translate(text: String, srcLang: String, tgtLang: String) async -> String?
    func synthesize24k(text: String, tgtLang: String, speechRate: Float) async -> [Float]?
}

public protocol OfflineEngineRunning: AnyObject, Sendable {
    func translateTurnOffline(
        pcm16kSpeech: [Float],
        srcLang: String,
        tgtLang: String,
        settings: InterpreterSettings,
        nativeBridge: NativeSessionBridge,
        epoch: UInt64,
        onTranscriptReady: @escaping @Sendable (String) -> Void,
        onPcm24kReady: @escaping @Sendable ([Float]) -> Void
    ) async -> EngineTurnResult

    func synthesizeSpeech24k(text: String, langCode: String, speechRate: Float) async -> [Float]
}

#if os(iOS)
import AVFoundation
import Speech
#if canImport(Translation)
import Translation
#endif

public final class OfflineAppleEngine: OfflineEngineRunning, @unchecked Sendable {
    private let customBackend: OfflineModelBackend?
    private let synthesizer = AVSpeechSynthesizer()

    public init(customBackend: OfflineModelBackend? = nil) {
        self.customBackend = customBackend
    }

    public func requestSpeechPermission() async -> Bool {
        let status = SFSpeechRecognizer.authorizationStatus()
        if status == .authorized { return true }
        return await withCheckedContinuation { cont in
            SFSpeechRecognizer.requestAuthorization { newStatus in
                cont.resume(returning: newStatus == .authorized)
            }
        }
    }

    public func translateTurnOffline(
        pcm16kSpeech: [Float],
        srcLang: String,
        tgtLang: String,
        settings: InterpreterSettings,
        nativeBridge: NativeSessionBridge,
        epoch: UInt64,
        onTranscriptReady: @escaping @Sendable (String) -> Void,
        onPcm24kReady: @escaping @Sendable ([Float]) -> Void
    ) async -> EngineTurnResult {
        let t0 = Int64(Date().timeIntervalSince1970 * 1000)

        let rawTranscript: String
        if let custom = customBackend, let text = await custom.transcribe(pcm16k: pcm16kSpeech, srcLang: srcLang), !text.isEmpty {
            rawTranscript = text
        } else if let appleText = await recognizeOnDevice(pcm16k: pcm16kSpeech, srcLang: srcLang), !appleText.isEmpty {
            rawTranscript = appleText
        } else {
            return EngineTurnResult(
                ok: false,
                sourceTranscript: "",
                translatedText: "",
                telemetry: PipelineTelemetry(modeUsed: .offlineApple, epoch: epoch, hostLabel: "on-device", modelLabel: "Apple Speech"),
                error: "On-device speech recognition returned no transcript"
            )
        }

        let transcript = nativeBridge.normalizeAsr(rawTranscript)
        let sttMs = Int64(Date().timeIntervalSince1970 * 1000) - t0
        onTranscriptReady(transcript)

        let tMt = Int64(Date().timeIntervalSince1970 * 1000)
        let translated: String
        if let custom = customBackend, let mt = await custom.translate(text: transcript, srcLang: srcLang, tgtLang: tgtLang), !mt.isEmpty {
            translated = mt
        } else {
            translated = translateOfflineFallback(transcript, srcLang: srcLang, tgtLang: tgtLang)
        }
        let mtMs = Int64(Date().timeIntervalSince1970 * 1000) - tMt

        let tTts = Int64(Date().timeIntervalSince1970 * 1000)
        var pcm24k: [Float] = []
        if settings.readAloud && !translated.isEmpty {
            if let custom = customBackend, let audio = await custom.synthesize24k(text: translated, tgtLang: tgtLang, speechRate: settings.speechRate), !audio.isEmpty {
                pcm24k = audio
            } else {
                pcm24k = await synthesizeSpeech24k(text: translated, langCode: tgtLang, speechRate: settings.speechRate)
            }
            if !pcm24k.isEmpty {
                onPcm24kReady(pcm24k)
            }
        }
        let ttsMs = Int64(Date().timeIntervalSince1970 * 1000) - tTts
        let totalAudioMs = UInt64((pcm24k.count * 1000) / 24_000)
        let spans = totalAudioMs > 0
            ? nativeBridge.alignWords(text: translated, totalAudioMs: totalAudioMs, sampleRate: 24_000)
            : []
        let totalMs = Int64(Date().timeIntervalSince1970 * 1000) - t0

        return EngineTurnResult(
            ok: true,
            sourceTranscript: transcript,
            translatedText: translated,
            sampleRate: 24_000,
            wordSpans: spans,
            telemetry: PipelineTelemetry(
                modeUsed: .offlineApple,
                ttfaMs: sttMs + mtMs + ttsMs,
                sttMs: sttMs,
                mtMs: mtMs,
                ttsMs: ttsMs,
                totalMs: totalMs,
                epoch: epoch,
                hostLabel: "on-device",
                modelLabel: customBackend?.name ?? "Apple On-Device"
            ),
            totalAudioMs: totalAudioMs
        )
    }

    public func synthesizeSpeech24k(text: String, langCode: String, speechRate: Float) async -> [Float] {
        let trimmed = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !trimmed.isEmpty else { return [] }

        let utterance = AVSpeechUtterance(string: trimmed)
        utterance.voice = AVSpeechSynthesisVoice(language: bcp47Locale(for: langCode))
        let baseRate = AVSpeechUtteranceDefaultSpeechRate
        utterance.rate = max(AVSpeechUtteranceMinimumSpeechRate, min(AVSpeechUtteranceMaximumSpeechRate, baseRate * speechRate))

        return await withCheckedContinuation { cont in
            let lock = NSLock()
            var collected: [Float] = []
            var finished = false
            synthesizer.write(utterance) { buffer in
                guard let pcmBuf = buffer as? AVAudioPCMBuffer else { return }
                let n = Int(pcmBuf.frameLength)
                if n == 0 {
                    lock.lock()
                    let shouldResume = !finished
                    finished = true
                    let out = collected
                    lock.unlock()
                    if shouldResume {
                        cont.resume(returning: out)
                    }
                    return
                }
                let srcRate = Int(pcmBuf.format.sampleRate)
                var chunk: [Float] = []
                if let fPtr = pcmBuf.floatChannelData?[0] {
                    chunk = Array(UnsafeBufferPointer(start: fPtr, count: n))
                } else if let i16Ptr = pcmBuf.int16ChannelData?[0] {
                    chunk = (0..<n).map { Float(i16Ptr[$0]) / 32768.0 }
                }
                if !chunk.isEmpty {
                    let resampled = srcRate == 24_000 ? chunk : WavCodec.resampleLinear(chunk, fromRate: max(8_000, srcRate), toRate: 24_000)
                    lock.lock()
                    collected.append(contentsOf: resampled)
                    lock.unlock()
                }
            }
        }
    }

    private func recognizeOnDevice(pcm16k: [Float], srcLang: String) async -> String? {
        guard !pcm16k.isEmpty else { return nil }
        guard SFSpeechRecognizer.authorizationStatus() == .authorized else { return nil }

        let localeId = srcLang == "auto" ? Locale.current.identifier : bcp47Locale(for: srcLang)
        guard let recognizer = SFSpeechRecognizer(locale: Locale(identifier: localeId)),
              recognizer.isAvailable
        else { return nil }

        guard let format = AVAudioFormat(commonFormat: .pcmFormatFloat32, sampleRate: 16_000, channels: 1, interleaved: false),
              let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(pcm16k.count)),
              let ch = buffer.floatChannelData?[0]
        else { return nil }

        buffer.frameLength = AVAudioFrameCount(pcm16k.count)
        pcm16k.withUnsafeBufferPointer { src in
            if let base = src.baseAddress {
                ch.update(from: base, count: pcm16k.count)
            }
        }

        let request = SFSpeechAudioBufferRecognitionRequest()
        if recognizer.supportsOnDeviceRecognition {
            request.requiresOnDeviceRecognition = true
        }
        request.shouldReportPartialResults = false
        request.append(buffer)
        request.endAudio()

        return await withCheckedContinuation { cont in
            let lock = NSLock()
            var resumed = false
            var task: SFSpeechRecognitionTask?
            task = recognizer.recognitionTask(with: request) { result, error in
                if let result, result.isFinal {
                    lock.lock()
                    let shouldResume = !resumed
                    resumed = true
                    lock.unlock()
                    if shouldResume {
                        cont.resume(returning: result.bestTranscription.formattedString)
                    }
                    task?.cancel()
                } else if error != nil {
                    lock.lock()
                    let shouldResume = !resumed
                    resumed = true
                    lock.unlock()
                    if shouldResume {
                        cont.resume(returning: result?.bestTranscription.formattedString)
                    }
                    task?.cancel()
                }
            }
        }
    }

    private func translateOfflineFallback(_ text: String, srcLang: String, tgtLang: String) -> String {
        if srcLang.lowercased() == tgtLang.lowercased() {
            return text
        }
        let lower = text.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        let quickPhrases: [String: [String: String]] = [
            "en": [
                "guten tag": "Good afternoon",
                "guten morgen": "Good morning",
                "hallo": "Hello",
                "danke": "Thank you",
                "wie geht es dir": "How are you?",
                "bonjour": "Hello",
                "merci": "Thank you",
                "hola": "Hello",
                "gracias": "Thank you",
            ],
            "de": [
                "hello": "Hallo",
                "good morning": "Guten Morgen",
                "thank you": "Danke",
                "how are you": "Wie geht es dir?",
            ],
        ]
        if let table = quickPhrases[tgtLang.lowercased()], let hit = table[lower.trimmingCharacters(in: .punctuationCharacters)] {
            return hit
        }
        return text
    }

    private func bcp47Locale(for code: String) -> String {
        switch code.lowercased() {
        case "de": return "de-DE"
        case "fr": return "fr-FR"
        case "es": return "es-ES"
        case "it": return "it-IT"
        case "pt": return "pt-PT"
        case "ja": return "ja-JP"
        case "zh": return "zh-CN"
        case "ko": return "ko-KR"
        case "ar": return "ar-SA"
        case "nl": return "nl-NL"
        case "pl": return "pl-PL"
        case "vi": return "vi-VN"
        default: return "en-US"
        }
    }
}
#else
public final class OfflineAppleEngine: OfflineEngineRunning, @unchecked Sendable {
    private let customBackend: OfflineModelBackend?

    public init(customBackend: OfflineModelBackend? = nil) {
        self.customBackend = customBackend
    }

    public func translateTurnOffline(
        pcm16kSpeech: [Float],
        srcLang: String,
        tgtLang: String,
        settings: InterpreterSettings,
        nativeBridge: NativeSessionBridge,
        epoch: UInt64,
        onTranscriptReady: @escaping @Sendable (String) -> Void,
        onPcm24kReady: @escaping @Sendable ([Float]) -> Void
    ) async -> EngineTurnResult {
        _ = (pcm16kSpeech, srcLang, tgtLang, settings, nativeBridge, onTranscriptReady, onPcm24kReady)
        return EngineTurnResult(
            ok: false,
            sourceTranscript: "",
            translatedText: "",
            telemetry: PipelineTelemetry(modeUsed: .offlineApple, epoch: epoch),
            error: "Offline Apple Speech requires iOS runtime"
        )
    }

    public func synthesizeSpeech24k(text: String, langCode: String, speechRate: Float) async -> [Float] {
        _ = (text, langCode, speechRate)
        return []
    }
}
#endif
