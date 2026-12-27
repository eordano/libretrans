import Foundation

public struct DecodedWav: Equatable, Sendable {
    public let sampleRate: Int
    public let samples: [Float]

    public init(sampleRate: Int, samples: [Float]) {
        self.sampleRate = sampleRate
        self.samples = samples
    }
}

public enum WavCodec {
    public static func floatToPcm16LeBytes(_ samples: [Float]) -> Data {
        var data = Data(capacity: samples.count * 2)
        for raw in samples {
            let clamped = raw.isFinite ? max(-1.0, min(1.0, raw)) : 0.0
            let scaled = Int16(clamped * 32767.0)
            var le = scaled.littleEndian
            withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
        }
        return data
    }

    public static func pcm16LeBytesToFloat(_ data: Data) -> [Float] {
        let count = data.count / 2
        guard count > 0 else { return [] }
        var out = [Float](repeating: 0, count: count)
        data.withUnsafeBytes { rawBuf in
            let bytes = rawBuf.bindMemory(to: UInt8.self)
            for i in 0..<count {
                let lo = UInt16(bytes[i * 2])
                let hi = UInt16(bytes[i * 2 + 1]) << 8
                let s = Int16(bitPattern: lo | hi)
                out[i] = Float(s) / 32768.0
            }
        }
        return out
    }

    public static func encodePcm16Wav(samples: [Float], sampleRate: Int) -> Data {
        let pcm = floatToPcm16LeBytes(samples)
        let dataSize = UInt32(pcm.count)
        let riffSize = UInt32(36) + dataSize
        let sr = UInt32(max(8_000, sampleRate))
        let byteRate = sr * 2

        var wav = Data(capacity: 44 + pcm.count)
        wav.append(contentsOf: [0x52, 0x49, 0x46, 0x46])
        appendLE(&wav, riffSize)
        wav.append(contentsOf: [0x57, 0x41, 0x56, 0x45])
        wav.append(contentsOf: [0x66, 0x6D, 0x74, 0x20])
        appendLE(&wav, UInt32(16))
        appendLE(&wav, UInt16(1))
        appendLE(&wav, UInt16(1))
        appendLE(&wav, sr)
        appendLE(&wav, byteRate)
        appendLE(&wav, UInt16(2))
        appendLE(&wav, UInt16(16))
        wav.append(contentsOf: [0x64, 0x61, 0x74, 0x61])
        appendLE(&wav, dataSize)
        wav.append(pcm)
        return wav
    }

    public static func decodeWav(_ data: Data) -> DecodedWav? {
        guard data.count >= 44 else { return nil }
        let bytes = [UInt8](data)
        guard bytes[0] == 0x52, bytes[1] == 0x49, bytes[2] == 0x46, bytes[3] == 0x46,
              bytes[8] == 0x57, bytes[9] == 0x41, bytes[10] == 0x56, bytes[11] == 0x45
        else {
            return nil
        }

        var sampleRate = 16_000
        var channels = 1
        var bitsPerSample = 16
        var offset = 12

        while offset + 8 <= bytes.count {
            let chunkId = String(bytes: bytes[offset..<(offset + 4)], encoding: .ascii) ?? ""
            let chunkSize = Int(readUInt32LE(bytes, at: offset + 4))
            let bodyStart = offset + 8
            let bodyEnd = min(bytes.count, bodyStart + chunkSize)

            if chunkId == "fmt ", bodyStart + 16 <= bodyEnd {
                channels = max(1, Int(readUInt16LE(bytes, at: bodyStart + 2)))
                sampleRate = max(8_000, Int(readUInt32LE(bytes, at: bodyStart + 4)))
                bitsPerSample = Int(readUInt16LE(bytes, at: bodyStart + 14))
            } else if chunkId == "data", bitsPerSample == 16, bodyEnd > bodyStart {
                let pcmSlice = Data(bytes[bodyStart..<bodyEnd])
                let interleaved = pcm16LeBytesToFloat(pcmSlice)
                if channels == 1 {
                    return DecodedWav(sampleRate: sampleRate, samples: interleaved)
                }
                let frameCount = interleaved.count / channels
                var mono = [Float](repeating: 0, count: frameCount)
                for f in 0..<frameCount {
                    var sum: Float = 0
                    for c in 0..<channels {
                        sum += interleaved[f * channels + c]
                    }
                    mono[f] = sum / Float(channels)
                }
                return DecodedWav(sampleRate: sampleRate, samples: mono)
            }

            let step = 8 + chunkSize + (chunkSize & 1)
            if step <= 8 {
                break
            }
            offset += step
        }
        return nil
    }

    public static func resampleLinear(_ samples: [Float], fromRate: Int, toRate: Int) -> [Float] {
        guard !samples.isEmpty, fromRate > 0, toRate > 0 else { return [] }
        if fromRate == toRate { return samples }
        let ratio = Double(fromRate) / Double(toRate)
        let outCount = max(1, Int(Double(samples.count) / ratio))
        var out = [Float](repeating: 0, count: outCount)
        let maxIdx = samples.count - 1
        for i in 0..<outCount {
            let srcPos = Double(i) * ratio
            let idx0 = min(maxIdx, Int(srcPos))
            let idx1 = min(maxIdx, idx0 + 1)
            let frac = Float(srcPos - Double(idx0))
            out[i] = samples[idx0] * (1.0 - frac) + samples[idx1] * frac
        }
        return out
    }

    public static func rmsEnergy(_ samples: [Float]) -> Float {
        guard !samples.isEmpty else { return 0 }
        var sumSq: Double = 0
        for s in samples where s.isFinite {
            let v = Double(s)
            sumSq += v * v
        }
        return Float((sumSq / Double(samples.count)).squareRoot())
    }

    public static func extractSimpleSpectralEmbedding(_ pcm16k: [Float], dims: Int = 16) -> [Float] {
        guard pcm16k.count >= 512, dims >= 4 else { return [] }
        let step = max(1, pcm16k.count / 2048)
        var bands = [Float](repeating: 0, count: dims)
        var count = 0
        var idx = 0
        while idx + dims < pcm16k.count {
            for d in 0..<dims {
                let s = pcm16k[idx + d]
                if s.isFinite {
                    bands[d] += s * s
                }
            }
            count += 1
            idx += step * 8
        }
        guard count > 0 else { return [] }
        var normSq: Float = 0
        for d in 0..<dims {
            let val = (bands[d] / Float(count)).squareRoot()
            bands[d] = val
            normSq += val * val
        }
        let norm = normSq.squareRoot()
        guard norm > 1e-6 else { return [] }
        return bands.map { $0 / norm }
    }

    private static func appendLE<T: FixedWidthInteger>(_ data: inout Data, _ value: T) {
        var le = value.littleEndian
        withUnsafeBytes(of: &le) { data.append(contentsOf: $0) }
    }

    private static func readUInt16LE(_ bytes: [UInt8], at offset: Int) -> UInt16 {
        UInt16(bytes[offset]) | (UInt16(bytes[offset + 1]) << 8)
    }

    private static func readUInt32LE(_ bytes: [UInt8], at offset: Int) -> UInt32 {
        UInt32(bytes[offset])
            | (UInt32(bytes[offset + 1]) << 8)
            | (UInt32(bytes[offset + 2]) << 16)
            | (UInt32(bytes[offset + 3]) << 24)
    }
}
