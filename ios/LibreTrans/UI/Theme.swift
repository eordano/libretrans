import SwiftUI

public struct AcousticPalette: Sendable {
    public let background: Color
    public let surface: Color
    public let radarCard: Color
    public let raisedControl: Color
    public let primaryInk: Color
    public let dimInk: Color
    public let hairline: Color
    public let ringLine: Color
    public let listening: Color
    public let translating: Color
    public let speaking: Color
    public let bargeIn: Color
    public let replyAloud: Color
    public let idle: Color
    public let activeWordBg: Color
    public let activeWordInk: Color
    public let upcomingWordInk: Color
    public let warningBg: Color
    public let warningInk: Color
    public let speakerColors: [Color]

    public func color(for state: AcousticState) -> Color {
        switch state {
        case .idle: return idle
        case .listening: return listening
        case .translating: return translating
        case .speaking: return speaking
        case .bargeIn: return bargeIn
        case .replyAloud: return replyAloud
        }
    }

    public func color(forSpeaker speakerId: Int) -> Color {
        guard speakerId >= 0, !speakerColors.isEmpty else { return dimInk }
        return speakerColors[speakerId % speakerColors.count]
    }

    public static let darkObsidian = AcousticPalette(
        background: Color(hex: 0x0B0D10),
        surface: Color(hex: 0x14181D),
        radarCard: Color(hex: 0x14181D),
        raisedControl: Color(hex: 0x1D232A),
        primaryInk: Color(hex: 0xF2F5F7),
        dimInk: Color(hex: 0x9AA6B2),
        hairline: Color(hex: 0x1D232A),
        ringLine: Color(hex: 0x38424D),
        listening: Color(hex: 0x6CB6FF),
        translating: Color(hex: 0xFFB25C),
        speaking: Color(hex: 0x62D2B6),
        bargeIn: Color(hex: 0xFF9DB0),
        replyAloud: Color(hex: 0xC9A7FF),
        idle: Color(hex: 0x9AA6B2),
        activeWordBg: Color(hex: 0x6CB6FF, alpha: 0.18),
        activeWordInk: Color(hex: 0xF2F5F7),
        upcomingWordInk: Color(hex: 0x9AA6B2),
        warningBg: Color(hex: 0xFFB25C, alpha: 0.18),
        warningInk: Color(hex: 0xFFD08A),
        speakerColors: [
            Color(hex: 0x6CB6FF),
            Color(hex: 0xFFB25C),
            Color(hex: 0xC9A7FF),
            Color(hex: 0x62D2B6),
            Color(hex: 0xFF9DB0),
            Color(hex: 0xD9D36A),
            Color(hex: 0x7BE082),
            Color(hex: 0xFF8F6B),
            Color(hex: 0x64D8E8),
            Color(hex: 0xE69DFB),
            Color(hex: 0xF6C667),
            Color(hex: 0x9FB8FF),
        ]
    )

    public static let lightSlate = AcousticPalette(
        background: Color(hex: 0xF4F6F8),
        surface: Color(hex: 0xFFFFFF),
        radarCard: Color(hex: 0xFFFFFF),
        raisedControl: Color(hex: 0xE6EBF0),
        primaryInk: Color(hex: 0x12181F),
        dimInk: Color(hex: 0x52606D),
        hairline: Color(hex: 0xE6EBF0),
        ringLine: Color(hex: 0xB9C3CD),
        listening: Color(hex: 0x1257A8),
        translating: Color(hex: 0x8F4A00),
        speaking: Color(hex: 0x00695A),
        bargeIn: Color(hex: 0xA8224A),
        replyAloud: Color(hex: 0x6236B0),
        idle: Color(hex: 0x52606D),
        activeWordBg: Color(hex: 0x1257A8, alpha: 0.14),
        activeWordInk: Color(hex: 0x12181F),
        upcomingWordInk: Color(hex: 0x52606D),
        warningBg: Color(hex: 0x8F4A00, alpha: 0.14),
        warningInk: Color(hex: 0x7A3E00),
        speakerColors: [
            Color(hex: 0x1257A8),
            Color(hex: 0x8F4A00),
            Color(hex: 0x6236B0),
            Color(hex: 0x00695A),
            Color(hex: 0xA8224A),
            Color(hex: 0x665C00),
            Color(hex: 0x1E6E30),
            Color(hex: 0xB23B1A),
            Color(hex: 0x006778),
            Color(hex: 0x88269C),
            Color(hex: 0x8A5E00),
            Color(hex: 0x344FA8),
        ]
    )

    public static func resolve(preference: ThemePreference, colorScheme: ColorScheme) -> AcousticPalette {
        switch preference {
        case .darkObsidian: return .darkObsidian
        case .lightSlate: return .lightSlate
        case .system: return colorScheme == .dark ? .darkObsidian : .lightSlate
        }
    }
}

public extension Color {
    init(hex: UInt32, alpha: Double = 1.0) {
        let r = Double((hex >> 16) & 0xFF) / 255.0
        let g = Double((hex >> 8) & 0xFF) / 255.0
        let b = Double(hex & 0xFF) / 255.0
        self.init(.sRGB, red: r, green: g, blue: b, opacity: alpha)
    }
}

public extension ThemePreference {
    var preferredColorScheme: ColorScheme? {
        switch self {
        case .darkObsidian: return .dark
        case .lightSlate: return .light
        case .system: return nil
        }
    }
}
