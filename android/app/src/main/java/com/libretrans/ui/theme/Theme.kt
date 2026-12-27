package com.libretrans.ui.theme

import androidx.compose.foundation.isSystemInDarkTheme
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Typography
import androidx.compose.material3.darkColorScheme
import androidx.compose.material3.lightColorScheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.Immutable
import androidx.compose.runtime.staticCompositionLocalOf
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.text.TextStyle
import androidx.compose.ui.text.font.FontFamily
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.sp
import com.libretrans.domain.AcousticState
import com.libretrans.domain.ThemePreference

@Immutable
data class AcousticPalette(
    val listening: Color,
    val translating: Color,
    val speaking: Color,
    val bargeIn: Color,
    val replyAloud: Color,
    val idle: Color,
    val hairline: Color,
    val ringLine: Color,
    val radarCard: Color,
    val raisedControl: Color,
    val dimInk: Color,
    val activeWordBg: Color,
    val activeWordInk: Color,
    val upcomingWordInk: Color,
    val unstableAsrInk: Color,
    val warningBg: Color,
    val warningInk: Color,
    val speakerColors: List<Color>,
) {
    fun colorForState(state: AcousticState): Color = when (state) {
        AcousticState.IDLE -> idle
        AcousticState.LISTENING -> listening
        AcousticState.TRANSLATING -> translating
        AcousticState.SPEAKING -> speaking
        AcousticState.BARGE_IN -> bargeIn
        AcousticState.REPLY_ALOUD -> replyAloud
    }

    fun colorForSpeaker(speakerId: Int): Color =
        if (speakerId < 0) dimInk else speakerColors[speakerId % speakerColors.size]
}

val DarkAcousticPalette = AcousticPalette(
    listening = Color(0xFF6CB6FF),
    translating = Color(0xFFFFB25C),
    speaking = Color(0xFF62D2B6),
    bargeIn = Color(0xFFFF9DB0),
    replyAloud = Color(0xFFC9A7FF),
    idle = Color(0xFF9AA6B2),
    hairline = Color(0xFF1D232A),
    ringLine = Color(0xFF38424D),
    radarCard = Color(0xFF14181D),
    raisedControl = Color(0xFF1D232A),
    dimInk = Color(0xFF9AA6B2),
    activeWordBg = Color(0x286CB6FF),
    activeWordInk = Color(0xFFF2F5F7),
    upcomingWordInk = Color(0xFF9AA6B2),
    unstableAsrInk = Color(0xFF9AA6B2),
    warningBg = Color(0x2EFFB25C),
    warningInk = Color(0xFFFFD08A),
    speakerColors = listOf(
        Color(0xFF6CB6FF),
        Color(0xFFFFB25C),
        Color(0xFFC9A7FF),
        Color(0xFF62D2B6),
        Color(0xFFFF9DB0),
        Color(0xFFD9D36A),
        Color(0xFF7BE082),
        Color(0xFFFF8F6B),
        Color(0xFF64D8E8),
        Color(0xFFE69DFB),
        Color(0xFFF6C667),
        Color(0xFF9FB8FF),
    ),
)

val LightAcousticPalette = AcousticPalette(
    listening = Color(0xFF1257A8),
    translating = Color(0xFF8F4A00),
    speaking = Color(0xFF00695A),
    bargeIn = Color(0xFFA8224A),
    replyAloud = Color(0xFF6236B0),
    idle = Color(0xFF52606D),
    hairline = Color(0xFFE6EBF0),
    ringLine = Color(0xFFB9C3CD),
    radarCard = Color(0xFFFFFFFF),
    raisedControl = Color(0xFFE6EBF0),
    dimInk = Color(0xFF52606D),
    activeWordBg = Color(0x241257A8),
    activeWordInk = Color(0xFF12181F),
    upcomingWordInk = Color(0xFF52606D),
    unstableAsrInk = Color(0xFF52606D),
    warningBg = Color(0x248F4A00),
    warningInk = Color(0xFF7A3E00),
    speakerColors = listOf(
        Color(0xFF1257A8),
        Color(0xFF8F4A00),
        Color(0xFF6236B0),
        Color(0xFF00695A),
        Color(0xFFA8224A),
        Color(0xFF665C00),
        Color(0xFF1E6E30),
        Color(0xFFB23B1A),
        Color(0xFF006778),
        Color(0xFF88269C),
        Color(0xFF8A5E00),
        Color(0xFF344FA8),
    ),
)

val LocalAcousticPalette = staticCompositionLocalOf { DarkAcousticPalette }

private val ObsidianDarkScheme = darkColorScheme(
    primary = Color(0xFFF2F5F7),
    onPrimary = Color(0xFF0B0D10),
    primaryContainer = Color(0xFF1D232A),
    onPrimaryContainer = Color(0xFFF2F5F7),
    secondary = Color(0xFF62D2B6),
    onSecondary = Color(0xFF0B0D10),
    secondaryContainer = Color(0xFF172724),
    onSecondaryContainer = Color(0xFFC2F5E7),
    tertiary = Color(0xFFFFB25C),
    onTertiary = Color(0xFF0B0D10),
    tertiaryContainer = Color(0xFF2B2014),
    onTertiaryContainer = Color(0xFFFFDFBA),
    background = Color(0xFF0B0D10),
    onBackground = Color(0xFFF2F5F7),
    surface = Color(0xFF0B0D10),
    onSurface = Color(0xFFF2F5F7),
    surfaceVariant = Color(0xFF14181D),
    onSurfaceVariant = Color(0xFF9AA6B2),
    surfaceContainerLowest = Color(0xFF080A0C),
    surfaceContainerLow = Color(0xFF14181D),
    surfaceContainer = Color(0xFF14181D),
    surfaceContainerHigh = Color(0xFF1D232A),
    surfaceContainerHighest = Color(0xFF262E37),
    outline = Color(0xFF38424D),
    outlineVariant = Color(0xFF1D232A),
    error = Color(0xFFFF9DB0),
    onError = Color(0xFF0B0D10),
    errorContainer = Color(0xFF3B1721),
    onErrorContainer = Color(0xFFFFD6DF),
)

private val DaylightSlateScheme = lightColorScheme(
    primary = Color(0xFF12181F),
    onPrimary = Color(0xFFF4F6F8),
    primaryContainer = Color(0xFFE6EBF0),
    onPrimaryContainer = Color(0xFF12181F),
    secondary = Color(0xFF00695A),
    onSecondary = Color(0xFFFFFFFF),
    secondaryContainer = Color(0xFFD6F2EC),
    onSecondaryContainer = Color(0xFF003D34),
    tertiary = Color(0xFF8F4A00),
    onTertiary = Color(0xFFFFFFFF),
    tertiaryContainer = Color(0xFFFCE8D2),
    onTertiaryContainer = Color(0xFF4F2700),
    background = Color(0xFFF4F6F8),
    onBackground = Color(0xFF12181F),
    surface = Color(0xFFF4F6F8),
    onSurface = Color(0xFF12181F),
    surfaceVariant = Color(0xFFE6EBF0),
    onSurfaceVariant = Color(0xFF52606D),
    surfaceContainerLowest = Color(0xFFFFFFFF),
    surfaceContainerLow = Color(0xFFFFFFFF),
    surfaceContainer = Color(0xFFFFFFFF),
    surfaceContainerHigh = Color(0xFFE6EBF0),
    surfaceContainerHighest = Color(0xFFD7DFE7),
    outline = Color(0xFF52606D),
    outlineVariant = Color(0xFFB9C3CD),
    error = Color(0xFFA8224A),
    onError = Color(0xFFFFFFFF),
    errorContainer = Color(0xFFFFDCE5),
    onErrorContainer = Color(0xFF5E0D26),
)

val LibreTransTypography = Typography(
    displaySmall = TextStyle(
        fontFamily = FontFamily.Serif,
        fontWeight = FontWeight.Medium,
        fontSize = 30.sp,
        lineHeight = 35.sp,
        letterSpacing = (-0.2).sp,
    ),
    headlineSmall = TextStyle(
        fontFamily = FontFamily.Serif,
        fontWeight = FontWeight.Normal,
        fontSize = 22.sp,
        lineHeight = 29.sp,
    ),
    titleLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Bold,
        fontSize = 19.sp,
        lineHeight = 24.sp,
    ),
    titleMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 16.sp,
        lineHeight = 22.sp,
    ),
    titleSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 15.sp,
        lineHeight = 20.sp,
    ),
    bodyLarge = TextStyle(
        fontFamily = FontFamily.Serif,
        fontWeight = FontWeight.Normal,
        fontSize = 19.sp,
        lineHeight = 26.sp,
    ),
    bodyMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 15.sp,
        lineHeight = 21.sp,
    ),
    bodySmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Normal,
        fontSize = 14.sp,
        lineHeight = 19.sp,
    ),
    labelLarge = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.SemiBold,
        fontSize = 15.sp,
        lineHeight = 20.sp,
    ),
    labelMedium = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 13.sp,
        lineHeight = 17.sp,
        fontFeatureSettings = "tnum",
    ),
    labelSmall = TextStyle(
        fontFamily = FontFamily.SansSerif,
        fontWeight = FontWeight.Medium,
        fontSize = 12.sp,
        lineHeight = 16.sp,
        fontFeatureSettings = "tnum",
    ),
)

@Composable
fun LibreTransTheme(
    preference: ThemePreference = ThemePreference.DARK_OBSIDIAN,
    content: @Composable () -> Unit,
) {
    val isDark = when (preference) {
        ThemePreference.DARK_OBSIDIAN -> true
        ThemePreference.LIGHT_SLATE -> false
        ThemePreference.SYSTEM -> isSystemInDarkTheme()
    }
    val scheme = if (isDark) ObsidianDarkScheme else DaylightSlateScheme
    val acoustic = if (isDark) DarkAcousticPalette else LightAcousticPalette

    CompositionLocalProvider(LocalAcousticPalette provides acoustic) {
        MaterialTheme(
            colorScheme = scheme,
            typography = LibreTransTypography,
            content = content,
        )
    }
}
