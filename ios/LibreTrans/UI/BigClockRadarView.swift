import SwiftUI

public struct PlacedRadarSpot: Identifiable, Sendable {
    public let speaker: SpeakerProfile
    public let rawAngleDeg: Float
    public var displayAngleDeg: Float
    public let altAngleDeg: Float?

    public var id: Int { speaker.id }
}

public func computeRepelledRadarAngles(
    speakers: [SpeakerProfile],
    headingDeg: Float
) -> [PlacedRadarSpot] {
    var spots: [PlacedRadarSpot] = speakers.compactMap { spk in
        guard let az = spk.azimuthDeg else { return nil }
        let rel = ClockDirection.normalizeAngleDeg(az - headingDeg)
        let altRel = spk.altAzimuthDeg.map { ClockDirection.normalizeAngleDeg($0 - headingDeg) }
        return PlacedRadarSpot(
            speaker: spk,
            rawAngleDeg: rel,
            displayAngleDeg: rel,
            altAngleDeg: altRel
        )
    }
    .sorted { $0.rawAngleDeg < $1.rawAngleDeg }

    if spots.count > 1 {
        for _ in 0..<20 {
            for i in 0..<spots.count {
                let nextIdx = (i + 1) % spots.count
                let diff = spots[nextIdx].displayAngleDeg - spots[i].displayAngleDeg
                let gap = (diff.truncatingRemainder(dividingBy: 360) + 360).truncatingRemainder(dividingBy: 360)
                if gap < 18 {
                    let push = (18 - gap) / 2
                    spots[i].displayAngleDeg -= push
                    spots[nextIdx].displayAngleDeg += push
                }
            }
        }
    }
    return spots
}

public struct BigClockRadarView: View {
    public let speakers: [Int: SpeakerProfile]
    public let spotlightTurn: ConversationTurn?
    public let headingDeg: Float
    public let isListening: Bool
    public let acousticState: AcousticState
    public let rmsLevel: Float
    public let largeText: Bool
    public let highlightEnabled: Bool
    public let focusedSpeakerId: Int?
    public let palette: AcousticPalette
    public let onTapSpeaker: (Int) -> Void
    public let onLongPressSpeaker: (Int) -> Void
    public let onSetTwelveOClock: () -> Void

    @State private var nowMs: Int64 = Int64(Date().timeIntervalSince1970 * 1000)

    public init(
        speakers: [Int: SpeakerProfile],
        spotlightTurn: ConversationTurn?,
        headingDeg: Float,
        isListening: Bool,
        acousticState: AcousticState,
        rmsLevel: Float,
        largeText: Bool,
        highlightEnabled: Bool,
        focusedSpeakerId: Int?,
        palette: AcousticPalette,
        onTapSpeaker: @escaping (Int) -> Void,
        onLongPressSpeaker: @escaping (Int) -> Void,
        onSetTwelveOClock: @escaping () -> Void
    ) {
        self.speakers = speakers
        self.spotlightTurn = spotlightTurn
        self.headingDeg = headingDeg
        self.isListening = isListening
        self.acousticState = acousticState
        self.rmsLevel = rmsLevel
        self.largeText = largeText
        self.highlightEnabled = highlightEnabled
        self.focusedSpeakerId = focusedSpeakerId
        self.palette = palette
        self.onTapSpeaker = onTapSpeaker
        self.onLongPressSpeaker = onLongPressSpeaker
        self.onSetTwelveOClock = onSetTwelveOClock
    }

    private var quietTimerTriggerKey: String {
        let stamps = speakers.values
            .sorted { $0.id < $1.id }
            .map { "\($0.id):\($0.lastHeardMs)" }
            .joined(separator: ",")
        return "\(isListening)|\(stamps)"
    }

    public var body: some View {
        let sortedSpeakers = speakers.values.sorted { $0.id < $1.id }
        let placedSpots = computeRepelledRadarAngles(speakers: sortedSpeakers, headingDeg: headingDeg)
        let unplacedSpeakers = sortedSpeakers.filter { $0.azimuthDeg == nil }

        GeometryReader { geo in
            let w = geo.size.width
            let h = geo.size.height
            let scale = min(w / 390.0, h / 340.0)
            let cx = w * 0.5
            let cy = h * 0.5
            let outerRadius = 142.0 * scale
            let arcRadius = 131.0 * scale
            let arcStroke = 20.0 * scale
            let tickInner = 132.0 * scale
            let tickOuter = 142.0 * scale
            let badgeRadius = 142.0 * scale
            let labelOffset = 115.0 * scale

            ZStack {
                palette.radarCard

                Canvas { context, _ in
                    let center = CGPoint(x: cx, y: cy)

                    if isListening {
                        let normRms = min(1.0, max(0.0, Double(rmsLevel) * 6.5))
                        let breathAlpha = 0.12 + normRms * 0.28
                        let breathWidth = 2.0 + normRms * 4.0
                        let breathPath = Path(ellipseIn: CGRect(
                            x: cx - outerRadius,
                            y: cy - outerRadius,
                            width: outerRadius * 2,
                            height: outerRadius * 2
                        ))
                        context.stroke(
                            breathPath,
                            with: .color(palette.color(for: acousticState).opacity(breathAlpha)),
                            lineWidth: breathWidth
                        )
                    }

                    let ringPath = Path(ellipseIn: CGRect(
                        x: cx - outerRadius,
                        y: cy - outerRadius,
                        width: outerRadius * 2,
                        height: outerRadius * 2
                    ))
                    context.stroke(ringPath, with: .color(palette.ringLine), lineWidth: 1.2)

                    for hour in 0..<12 {
                        let rad = (Double(hour) * 30.0 - 90.0) * .pi / 180.0
                        var tick = Path()
                        tick.move(to: CGPoint(x: cx + tickInner * cos(rad), y: cy + tickInner * sin(rad)))
                        tick.addLine(to: CGPoint(x: cx + tickOuter * cos(rad), y: cy + tickOuter * sin(rad)))
                        context.stroke(tick, with: .color(palette.dimInk), lineWidth: 1.5)
                    }

                    for spot in placedSpots {
                        let spk = spot.speaker
                        let color = palette.color(forSpeaker: spk.id)
                        let quiet = spk.lastHeardMs > 0 && (nowMs - spk.lastHeardMs) > 5_000
                        let alpha: Double = quiet ? 0.16 : (spk.isTalking ? 0.60 : 0.36)
                        let halfSweep = Double(min(60, max(8, spk.uncertaintyDeg)))

                        drawUncertaintyArc(
                            context: &context,
                            center: center,
                            radius: arcRadius,
                            strokeWidth: arcStroke,
                            angleDeg: Double(spot.rawAngleDeg),
                            halfSweepDeg: halfSweep,
                            color: color.opacity(alpha)
                        )
                        if let alt = spot.altAngleDeg {
                            drawUncertaintyArc(
                                context: &context,
                                center: center,
                                radius: arcRadius,
                                strokeWidth: arcStroke,
                                angleDeg: Double(alt),
                                halfSweepDeg: halfSweep,
                                color: color.opacity(alpha * 0.78)
                            )
                        }
                    }
                }

                Button(action: onSetTwelveOClock) {
                    Text("12")
                        .font(.system(size: 13, weight: .semibold, design: .rounded).monospacedDigit())
                        .foregroundStyle(palette.dimInk)
                        .frame(width: 40, height: 40)
                        .contentShape(Circle())
                }
                .buttonStyle(.plain)
                .position(x: cx, y: cy - labelOffset)
                .accessibilityLabel("Set 12 o'clock")
                .accessibilityIdentifier("radar_set_twelve")

                Text("3")
                    .font(.system(size: 13, weight: .medium).monospacedDigit())
                    .foregroundStyle(palette.dimInk)
                    .position(x: cx + labelOffset, y: cy)
                Text("6")
                    .font(.system(size: 13, weight: .medium).monospacedDigit())
                    .foregroundStyle(palette.dimInk)
                    .position(x: cx, y: cy + labelOffset)
                Text("9")
                    .font(.system(size: 13, weight: .medium).monospacedDigit())
                    .foregroundStyle(palette.dimInk)
                    .position(x: cx - labelOffset, y: cy)

                centerSpotlightView
                    .frame(width: outerRadius * 1.42, height: outerRadius * 1.38)
                    .position(x: cx, y: cy)

                ForEach(placedSpots) { spot in
                    let spk = spot.speaker
                    let quiet = spk.lastHeardMs > 0 && (nowMs - spk.lastHeardMs) > 5_000
                    let dashed = quiet || spot.altAngleDeg != nil
                    let rad = Double(spot.displayAngleDeg) * .pi / 180.0
                    let px = cx + badgeRadius * sin(rad)
                    let py = cy - badgeRadius * cos(rad)

                    SpeakerRadarPillView(
                        label: spk.badgeText(),
                        color: palette.color(forSpeaker: spk.id),
                        palette: palette,
                        dashed: dashed,
                        voicePlaying: spk.isVoicePlaying,
                        isFocused: focusedSpeakerId == spk.id,
                        onTap: { onTapSpeaker(spk.id) },
                        onLongPress: { onLongPressSpeaker(spk.id) }
                    )
                    .position(x: px, y: py)
                    .animation(.easeOut(duration: 0.14), value: spot.displayAngleDeg)
                    .accessibilityLabel("Speaker \(spk.displayName()), \(ClockDirection.formatClockHours(azimuthDeg: spk.azimuthDeg, altAzimuthDeg: spk.altAzimuthDeg, headingDeg: headingDeg))")
                    .accessibilityIdentifier("radar_speaker_\(spk.id)")
                }

                ForEach(Array(unplacedSpeakers.enumerated()), id: \.element.id) { idx, spk in
                    SpeakerRadarPillView(
                        label: spk.badgeText(),
                        color: palette.color(forSpeaker: spk.id),
                        palette: palette,
                        dashed: true,
                        voicePlaying: spk.isVoicePlaying,
                        isFocused: focusedSpeakerId == spk.id,
                        onTap: { onTapSpeaker(spk.id) },
                        onLongPress: { onLongPressSpeaker(spk.id) }
                    )
                    .position(x: 36 + CGFloat(idx) * 48, y: h - 30)
                    .accessibilityIdentifier("radar_speaker_\(spk.id)")
                }
            }
        }
        .frame(minHeight: 248, maxHeight: 332)
        .clipShape(RoundedRectangle(cornerRadius: 20, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: 20, style: .continuous)
                .stroke(palette.hairline, lineWidth: 1)
        )
        .accessibilityElement(children: .contain)
        .accessibilityIdentifier("big_clock_radar")
        .task(id: quietTimerTriggerKey) {
            let initialNow = Int64(Date().timeIntervalSince1970 * 1000)
            nowMs = initialNow
            guard isListening, !speakers.isEmpty else { return }

            while !Task.isCancelled {
                let cur = Int64(Date().timeIntervalSince1970 * 1000)
                nowMs = cur
                var nextExpiryMs = Int64.max
                for spk in speakers.values where spk.lastHeardMs > 0 {
                    let remaining = (spk.lastHeardMs + 5_000) - cur
                    if remaining > 0 && remaining < nextExpiryMs {
                        nextExpiryMs = remaining
                    }
                }
                if nextExpiryMs == Int64.max {
                    break
                }
                let sleepNs = UInt64(nextExpiryMs + 16) * 1_000_000
                try? await Task.sleep(nanoseconds: sleepNs)
            }
        }
    }

    @ViewBuilder
    private var centerSpotlightView: some View {
        VStack(spacing: 4) {
            if let turn = spotlightTurn, !turn.translatedText.isEmpty {
                let spkColor = palette.color(forSpeaker: turn.speakerId)
                let spkName = speakers[turn.speakerId]?.displayName()
                    ?? (turn.speakerLabel.isEmpty ? "Speaker \(turn.speakerId + 1)" : turn.speakerLabel)
                Text(spkName)
                    .font(.system(size: largeText ? 16 : 14, weight: .semibold))
                    .foregroundStyle(spkColor)
                    .lineLimit(1)

                WordHighlightText(
                    translatedText: turn.translatedText,
                    wordSpans: turn.wordSpans,
                    activeWordIndex: turn.activeWordIndex,
                    spokenWordCount: turn.spokenWordCount,
                    highlightEnabled: highlightEnabled,
                    speakerColor: spkColor,
                    palette: palette,
                    isPlayingOrWaiting: turn.stage == .playing || turn.stage == .waitingTurn,
                    fontSize: largeText ? 21 : 17,
                    alignment: .center,
                    lineLimit: 4
                )
            } else {
                Text(isListening ? acousticState.label : "Ready")
                    .font(.system(size: 15, weight: .semibold))
                    .foregroundStyle(isListening ? palette.color(for: acousticState) : palette.dimInk)
                Text(isListening ? "Voices appear around the clock" : "Tap Play to start listening")
                    .font(.system(size: 13))
                    .foregroundStyle(palette.dimInk)
                    .multilineTextAlignment(.center)
                    .lineLimit(3)
            }
        }
        .padding(.horizontal, 10)
        .accessibilityIdentifier("radar_center_spotlight")
    }

    private func drawUncertaintyArc(
        context: inout GraphicsContext,
        center: CGPoint,
        radius: CGFloat,
        strokeWidth: CGFloat,
        angleDeg: Double,
        halfSweepDeg: Double,
        color: Color
    ) {
        let start = Angle.degrees(angleDeg - 90.0 - halfSweepDeg)
        let end = Angle.degrees(angleDeg - 90.0 + halfSweepDeg)
        var path = Path()
        path.addArc(center: center, radius: radius, startAngle: start, endAngle: end, clockwise: false)
        context.stroke(path, with: .color(color), style: StrokeStyle(lineWidth: strokeWidth, lineCap: .butt))
    }
}

private struct SpeakerRadarPillView: View {
    let label: String
    let color: Color
    let palette: AcousticPalette
    let dashed: Bool
    let voicePlaying: Bool
    let isFocused: Bool
    let onTap: () -> Void
    let onLongPress: () -> Void

    var body: some View {
        ZStack {
            if voicePlaying || isFocused {
                Circle()
                    .stroke(voicePlaying ? palette.primaryInk : color, lineWidth: 2.5)
                    .frame(width: 46, height: 46)
            }

            Circle()
                .fill(dashed ? palette.radarCard : color)
                .frame(width: 38, height: 38)

            Circle()
                .stroke(
                    color,
                    style: StrokeStyle(
                        lineWidth: 2,
                        dash: dashed ? [5, 4] : []
                    )
                )
                .frame(width: 38, height: 38)

            Text(label)
                .font(.system(size: 14, weight: .bold))
                .foregroundStyle(dashed ? color : palette.background)
                .lineLimit(1)
        }
        .frame(width: 48, height: 48)
        .contentShape(Circle())
        .onTapGesture(perform: onTap)
        .onLongPressGesture(minimumDuration: 0.45, perform: onLongPress)
    }
}
