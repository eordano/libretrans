# Design System: `libretrans` Android (Obsidian Acoustic Instrument)

Derived from the implemented Jetpack Compose + Material 3 design system in [Theme.kt](android/app/src/main/java/com/libretrans/ui/theme/Theme.kt), [AcousticPresenceOrb.kt](android/app/src/main/java/com/libretrans/ui/components/AcousticPresenceOrb.kt), [WordHighlightText.kt](android/app/src/main/java/com/libretrans/ui/components/WordHighlightText.kt), [LiveInterpreterScreen.kt](android/app/src/main/java/com/libretrans/ui/screens/LiveInterpreterScreen.kt), and [SettingsScreen.kt](android/app/src/main/java/com/libretrans/ui/screens/SettingsScreen.kt).

## Platform & Mode

- **Platform:** Native Android (Jetpack Compose + Material Design 3, edge-to-edge, zero GMS).
- **Visitor Mode:** Operate (voice-first acoustic instrument for dimly lit cafés, airports, pockets, and across-table conversations on GrapheneOS Pixel 10 Pro).

## Color Roles

### Obsidian Dark (Primary OLED Scheme)
- `background` / `surface`: `#07090D` (OLED obsidian ground)
- Tonal surface ramp: `surfaceContainerLowest` `#05070A` → `surfaceContainerLow` `#0E121A` → `surfaceContainer` `#141A24` → `surfaceContainerHigh` `#1B2331` → `surfaceContainerHighest` `#242E40`
- `onSurface`: `#F2F5FA` (chalk-ivory, >15:1 contrast)
- `onSurfaceVariant`: `#A3B1C6` (>7.5:1 contrast)
- Hairline border: `#232C3D` (1 dp structural separation; no drop-shadow clutter)

### Daylight Slate (First-Class Light Scheme)
- `background` / `surface`: `#F4F6FA`
- Tonal surface ramp: `#FFFFFF` → `#EDF1F7` → `#E5EBF3` → `#DCE4EE` → `#D1DCE9`
- `onSurface`: `#0E1525` | `onSurfaceVariant`: `#475569` | Hairline: `#D5DDE8`

### Semantic Acoustic State Signals (State-Bound Only)
- `Listening`: `#38BDF8` (Dark) / `#0284C7` (Light) — Acoustic Cyan
- `Translating`: `#F59E0B` (Dark) / `#D97706` (Light) — Warm Studio Amber
- `Speaking` / Active Word Highlight: `#34D399` (Dark) / `#059669` (Light) — Luminous Emerald (`activeWordBg` `#3334D399`, `activeWordInk` `#6EE7B7`)
- `Barge-In` / Error: `#FB7185` (Dark) / `#E11D48` (Light) — Crisp Signal Coral
- `Reply Aloud`: `#818CF8` (Dark) / `#4F46E5` (Light) — Outward Broadcast Indigo

## Typography

Single workhorse SansSerif family across the Material 3 type scale in `sp` units:
- `displaySmall` 30sp / 36sp · `headlineSmall` 22sp / 28sp (live translated utterances)
- `titleLarge` 19sp · `titleMedium` 16sp (language pair, section headers) · `titleSmall` 14sp
- `bodyLarge` 18sp / 26sp · `bodyMedium` 15sp / 21sp (source utterances) · `bodySmall` 13sp / 18sp
- `labelLarge` 14sp · `labelMedium` 12sp (`tnum`) · `labelSmall` 11sp (`tnum`) — tabular numerals enforced on all TTFA, EOU, Epoch, RAM, and latency readouts.

## Layout, Motion & Native Guarantees

- **Edge-to-edge:** `enableEdgeToEdge()` with `statusBarsPadding()`, `navigationBarsPadding()`, and `imePadding()` on full-bleed surfaces.
- **Touch targets:** All interactive controls meet or exceed `48 × 48 dp` (`72 dp` primary `AcousticPresenceOrb`, `56 dp` dock actions, `48 dp` icon buttons and language selectors) with `>= 8 dp` separation.
- **Signature Interaction:** `AcousticPresenceOrb` custom Compose `Canvas` ring morphing organically with real-time RMS energy (`Listening` breathing halo → `Translating` rotating amber telemetry arc → `Speaking` emerald wave → `Barge-In` coral flash), honoring `Settings.Global.ANIMATOR_DURATION_SCALE == 0` reduced-motion preference.
- **Audio-Locked Highlighting:** `AudioLockedTranslationText` binds `AudioTrack.playbackHeadPosition` ms to Rust-aligned `WordAudioSpan`s, distinguishing active, spoken, upcoming, unstable ASR, and barge-in-truncated spans.
- **Adaptive Modes:** 180° Face-to-Face Split View for table placement and Picture-in-Picture Floating Live Captions layout (`supportsPictureInPicture="true"`).
- **Navigation & System Contracts:** System predictive `BackHandler` in Settings, `ModalBottomSheet` for language selection, `SnackbarHost` for non-blocking fallback/status feedback, inline permission & Bluetooth SCO warning banners (never blocking modals).
