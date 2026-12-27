import Foundation
import CLibreTrans

public struct SpeakerAssignmentResult: Codable, Equatable, Sendable {
    public let speakerId: Int
    public let isNew: Bool
    public let azimuthDeg: Float
    public let uncertaintyDeg: Float
    public let hasDirection: Bool
    public let altAzimuthDeg: Float?
    public let seatLabel: String
    public let cosineSimilarity: Float
    public let f0Hz: Float
    public let voiceSlot: Int
    public let possibleMatchSpeakerId: Int
    public let possibleMatchSimilarity: Float

    enum CodingKeys: String, CodingKey {
        case speakerId = "speaker_id"
        case isNew = "is_new"
        case azimuthDeg = "azimuth_deg"
        case uncertaintyDeg = "uncertainty_deg"
        case hasDirection = "has_direction"
        case altAzimuthDeg = "alt_azimuth_deg"
        case seatLabel = "seat_label"
        case cosineSimilarity = "cosine_similarity"
        case f0Hz = "f0_hz"
        case voiceSlot = "voice_slot"
        case possibleMatchSpeakerId = "possible_match_speaker_id"
        case possibleMatchSimilarity = "possible_match_similarity"
    }

    public static let fallback = SpeakerAssignmentResult(
        speakerId: 0,
        isNew: true,
        azimuthDeg: -35,
        uncertaintyDeg: 24,
        hasDirection: false,
        altAzimuthDeg: nil,
        seatLabel: "L",
        cosineSimilarity: 0,
        f0Hz: 0,
        voiceSlot: 0,
        possibleMatchSpeakerId: -1,
        possibleMatchSimilarity: 0
    )
}

public struct TrackPlaybackSnapshot: Codable, Equatable, Sendable {
    public let trackId: Int
    public let playedMs: UInt64
    public let remainingMs: UInt64
    public let azimuthDeg: Float
    public let active: Bool
    public let waitingForTurn: Bool

    enum CodingKeys: String, CodingKey {
        case trackId = "track_id"
        case playedMs = "played_ms"
        case remainingMs = "remaining_ms"
        case azimuthDeg = "azimuth_deg"
        case active
        case waitingForTurn = "waiting_for_turn"
    }
}

public struct SpatialRenderResult: Codable, Equatable, Sendable {
    public let hasActive: Bool
    public let tracks: [TrackPlaybackSnapshot]

    enum CodingKeys: String, CodingKey {
        case hasActive = "has_active"
        case tracks
    }

    public static let idle = SpatialRenderResult(hasActive: false, tracks: [])
}

public struct BluetoothNegotiationResult: Codable, Equatable, Sendable {
    public let profile: String
    public let wideband: Bool
    public let scoWarning: Bool
    public let aec: Bool

    enum CodingKeys: String, CodingKey {
        case profile
        case wideband
        case scoWarning = "sco_warning"
        case aec
    }

    public static let fallback = BluetoothNegotiationResult(
        profile: "asymmetric_phone_mic_a2dp_out",
        wideband: true,
        scoWarning: false,
        aec: true
    )
}

public struct EouScoreResult: Codable, Equatable, Sendable {
    public let prob: Float
    public let delayMs: UInt64
    public let suppressBackchannel: Bool

    enum CodingKeys: String, CodingKey {
        case prob
        case delayMs = "delay_ms"
        case suppressBackchannel = "suppress_backchannel"
    }

    public static let fallback = EouScoreResult(prob: 0.75, delayMs: 500, suppressBackchannel: false)
}

public final class NativeSessionBridge: @unchecked Sendable {
    private let lock = NSLock()
    private var handle: OpaquePointer?
    private let decoder = JSONDecoder()

    public init() {
        self.handle = lt_session_create()
    }

    deinit {
        lock.lock()
        let ptr = handle
        handle = nil
        lock.unlock()
        if let ptr {
            lt_session_destroy(ptr)
        }
    }

    private static func takeOwnedString(_ raw: UnsafeMutablePointer<CChar>?) -> String {
        guard let raw else { return "" }
        defer { lt_session_free_string(raw) }
        return String(cString: raw)
    }

    private func decodeJSON<T: Decodable>(_ json: String, as type: T.Type, fallback: T) -> T {
        guard let data = json.data(using: .utf8),
              let parsed = try? decoder.decode(type, from: data)
        else {
            return fallback
        }
        return parsed
    }

    public func assignSpeaker(
        embedding: [Float],
        pcm16k: [Float] = [],
        azimuthDeg: Float = 0,
        uncertaintyDeg: Float = 0
    ) -> SpeakerAssignmentResult {
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else { return .fallback }
        let json: String = embedding.withUnsafeBufferPointer { embBuf in
            pcm16k.withUnsafeBufferPointer { pcmBuf in
                let raw = lt_session_assign_speaker(
                    ptr,
                    embBuf.baseAddress,
                    embBuf.count,
                    pcmBuf.baseAddress,
                    pcmBuf.count,
                    azimuthDeg,
                    uncertaintyDeg
                )
                return Self.takeOwnedString(raw)
            }
        }
        return decodeJSON(json, as: SpeakerAssignmentResult.self, fallback: .fallback)
    }

    @discardableResult
    public func mergeSpeakers(from fromId: Int, into intoId: Int) -> Bool {
        guard fromId >= 0, intoId >= 0 else { return false }
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else { return false }
        return lt_session_merge_speakers(ptr, UInt32(fromId), UInt32(intoId)) != 0
    }

    @discardableResult
    public func forgetSpeaker(_ speakerId: Int) -> Bool {
        guard speakerId >= 0 else { return false }
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else { return false }
        return lt_session_forget_speaker(ptr, UInt32(speakerId)) != 0
    }

    public func resetSpeakers() {
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else { return }
        lt_session_reset_speakers(ptr)
    }

    @discardableResult
    public func setFocusTrack(_ trackId: Int?) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else { return false }
        let wireId: Int32 = trackId.map { Int32($0) } ?? -1
        return lt_session_set_focus_track(ptr, wireId) != 0
    }

    public func setSpatialConfig(policy: SpatialMixPolicy, spatialBypass: Bool) {
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else { return }
        policy.rawValue.withCString { cPolicy in
            lt_session_set_spatial_config(ptr, cPolicy, spatialBypass ? 1 : 0)
        }
    }

    public func configureChunker(minWords: Int, sentenceOnly: Bool) {
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else { return }
        lt_session_configure_chunker(ptr, max(1, minWords), sentenceOnly ? 1 : 0)
    }

    @discardableResult
    public func pushTrackPcm24k(
        trackId: Int,
        epoch: UInt64,
        pcm24k: [Float],
        azimuthDeg: Float,
        uncertaintyDeg: Float = 24,
        wordSpansJson: String? = nil
    ) -> Bool {
        guard trackId >= 0, !pcm24k.isEmpty else { return false }
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else { return false }
        return pcm24k.withUnsafeBufferPointer { pcmBuf in
            if let ws = wordSpansJson {
                return ws.withCString { cWs in
                    lt_session_push_track_pcm24k(
                        ptr,
                        UInt32(trackId),
                        epoch,
                        pcmBuf.baseAddress,
                        pcmBuf.count,
                        azimuthDeg,
                        uncertaintyDeg,
                        cWs
                    ) != 0
                }
            } else {
                return lt_session_push_track_pcm24k(
                    ptr,
                    UInt32(trackId),
                    epoch,
                    pcmBuf.baseAddress,
                    pcmBuf.count,
                    azimuthDeg,
                    uncertaintyDeg,
                    nil
                ) != 0
            }
        }
    }

    public func renderSpatialBlock48k(into outStereoInterleaved: inout [Float]) -> SpatialRenderResult {
        guard outStereoInterleaved.count >= 2 else { return .idle }
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else {
            for i in outStereoInterleaved.indices {
                outStereoInterleaved[i] = 0
            }
            return .idle
        }
        let count = outStereoInterleaved.count
        let json: String = outStereoInterleaved.withUnsafeMutableBufferPointer { buf in
            let raw = lt_session_render_spatial_block48k(ptr, buf.baseAddress, count)
            return Self.takeOwnedString(raw)
        }
        return decodeJSON(json, as: SpatialRenderResult.self, fallback: .idle)
    }

    @discardableResult
    public func bargeIn(trackId: Int?) -> UInt64 {
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else { return 0 }
        let wireId: Int32 = trackId.map { Int32($0) } ?? -1
        return lt_session_barge_in(ptr, wireId)
    }

    public func pushClauseDelta(trackId: Int, delta: String) -> [String] {
        guard trackId >= 0, !delta.isEmpty else { return [] }
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else { return [] }
        let joined = delta.withCString { cDelta in
            Self.takeOwnedString(lt_session_push_clause_delta(ptr, UInt32(trackId), cDelta))
        }
        return joined
            .split(separator: "\n")
            .map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
            .filter { !$0.isEmpty }
    }

    public func flushClause(trackId: Int) -> String? {
        guard trackId >= 0 else { return nil }
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else { return nil }
        let text = Self.takeOwnedString(lt_session_flush_clause(ptr, UInt32(trackId)))
            .trimmingCharacters(in: .whitespacesAndNewlines)
        return text.isEmpty ? nil : text
    }

    public func normalizeAsr(_ text: String) -> String {
        text.withCString { cText in
            Self.takeOwnedString(lt_session_normalize_asr(cText))
        }
    }

    public func applyAgc(pcm16k: [Float], speechActive: Bool) -> [Float] {
        guard !pcm16k.isEmpty else { return [] }
        var out = [Float](repeating: 0, count: pcm16k.count)
        let written: Int = pcm16k.withUnsafeBufferPointer { inBuf in
            out.withUnsafeMutableBufferPointer { outBuf in
                lt_session_apply_agc(inBuf.baseAddress, inBuf.count, speechActive ? 1 : 0, outBuf.baseAddress)
            }
        }
        if written < out.count {
            return Array(out.prefix(written))
        }
        return out
    }

    public func estimateF0Hz(pcm16k: [Float]) -> Float {
        guard !pcm16k.isEmpty else { return 0 }
        return pcm16k.withUnsafeBufferPointer { buf in
            lt_session_estimate_f0_hz(buf.baseAddress, buf.count)
        }
    }

    public func negotiateBluetooth(
        preferredPolicy: BluetoothPolicyOption,
        allowScoFallback: Bool,
        peerLeAudio: Bool,
        hasNearbyPeer: Bool
    ) -> BluetoothNegotiationResult {
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else { return .fallback }
        let json = preferredPolicy.rawValue.withCString { cPref in
            Self.takeOwnedString(
                lt_session_negotiate_bluetooth(
                    ptr,
                    cPref,
                    allowScoFallback ? 1 : 0,
                    peerLeAudio ? 1 : 0,
                    hasNearbyPeer ? 1 : 0
                )
            )
        }
        return decodeJSON(json, as: BluetoothNegotiationResult.self, fallback: .fallback)
    }

    public func alignWords(
        text: String,
        totalAudioMs: UInt64,
        sampleRate: UInt32 = 24_000
    ) -> [WordAudioSpan] {
        guard !text.isEmpty, totalAudioMs > 0 else { return [] }
        let json = text.withCString { cText in
            Self.takeOwnedString(lt_session_align_words(cText, totalAudioMs, sampleRate))
        }
        return decodeJSON(json, as: [WordAudioSpan].self, fallback: [])
    }

    public func scoreEou(
        pText: Float,
        pAudio: Float,
        transcript: String,
        audioMs: UInt32
    ) -> EouScoreResult {
        lock.lock()
        defer { lock.unlock() }
        guard let ptr = handle else { return .fallback }
        let json = transcript.withCString { cText in
            Self.takeOwnedString(lt_session_score_eou(ptr, pText, pAudio, cText, audioMs))
        }
        return decodeJSON(json, as: EouScoreResult.self, fallback: .fallback)
    }
}
