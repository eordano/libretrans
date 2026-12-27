import SwiftUI

public struct WordHighlightText: View {
    public let translatedText: String
    public let wordSpans: [WordAudioSpan]
    public let activeWordIndex: Int
    public let spokenWordCount: Int
    public let highlightEnabled: Bool
    public let speakerColor: Color
    public let palette: AcousticPalette
    public let isPlayingOrWaiting: Bool
    public let fontSize: CGFloat
    public let alignment: TextAlignment
    public let lineLimit: Int?

    public init(
        translatedText: String,
        wordSpans: [WordAudioSpan],
        activeWordIndex: Int,
        spokenWordCount: Int,
        highlightEnabled: Bool,
        speakerColor: Color,
        palette: AcousticPalette,
        isPlayingOrWaiting: Bool,
        fontSize: CGFloat = 19,
        alignment: TextAlignment = .leading,
        lineLimit: Int? = nil
    ) {
        self.translatedText = translatedText
        self.wordSpans = wordSpans
        self.activeWordIndex = activeWordIndex
        self.spokenWordCount = spokenWordCount
        self.highlightEnabled = highlightEnabled
        self.speakerColor = speakerColor
        self.palette = palette
        self.isPlayingOrWaiting = isPlayingOrWaiting
        self.fontSize = fontSize
        self.alignment = alignment
        self.lineLimit = lineLimit
    }

    public var body: some View {
        Text(buildAttributedString())
            .font(.system(size: fontSize, weight: .regular, design: .serif))
            .multilineTextAlignment(alignment)
            .lineLimit(lineLimit)
    }

    private func buildAttributedString() -> AttributedString {
        guard highlightEnabled, !wordSpans.isEmpty, isPlayingOrWaiting else {
            var plain = AttributedString(translatedText)
            plain.foregroundColor = palette.primaryInk
            return plain
        }

        var result = AttributedString()
        for (idx, span) in wordSpans.enumerated() {
            var piece = AttributedString(idx == 0 ? span.word : " \(span.word)")
            if idx == activeWordIndex {
                piece.foregroundColor = palette.activeWordInk
                piece.backgroundColor = speakerColor.opacity(0.26)
                piece.font = .system(size: fontSize, weight: .semibold, design: .serif)
            } else if idx < spokenWordCount {
                piece.foregroundColor = palette.primaryInk
            } else {
                piece.foregroundColor = palette.upcomingWordInk
            }
            result.append(piece)
        }
        return result
    }
}
