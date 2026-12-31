package com.libretrans.ui

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import com.libretrans.LibreTransApp
import com.libretrans.data.FeedbackCategory
import com.libretrans.domain.InterpreterSettings
import com.libretrans.domain.JabraSpatialMode
import com.libretrans.domain.RuntimeMode
import com.libretrans.domain.SpeedQualityPreset
import com.libretrans.engine.InterpreterCoordinator
import java.io.File

class LibreTransViewModel(application: Application) : AndroidViewModel(application) {
    val coordinator: InterpreterCoordinator = (application as LibreTransApp).coordinator

    val settings = coordinator.settings
    val settingsLoaded = coordinator.settingsLoaded
    val availableOfflinePairsFlow = coordinator.availableOfflinePairsFlow
    val acousticState = coordinator.acousticState
    val isListening = coordinator.isListening
    val isFaceToFaceSplit = coordinator.isFaceToFaceSplit
    val turns = coordinator.turns
    val speakers = coordinator.speakers
    val mergePrompts = coordinator.mergePrompts
    val playingPreviewSpeakerId = coordinator.playingPreviewSpeakerId
    val voiceComparePreview = coordinator.voiceComparePreview
    val headingDeg = coordinator.headingDeg
    val hasMotionSensor = coordinator.hasMotionSensor
    val jabraStatus = coordinator.jabraStatus
    val focusedSpeakerId = coordinator.focusedSpeakerId
    val liveUnstableAsr = coordinator.liveUnstableAsr
    val telemetry = coordinator.telemetry
    val routeStatus = coordinator.routeStatus
    val rmsLevel = coordinator.rmsLevel
    val feedbackCount = coordinator.feedbackCount
    val connectionHealth = coordinator.connectionHealth
    val loopbackResult = coordinator.loopbackResult
    val modelPacks = coordinator.modelPacks
    val modelDownloadPlan = coordinator.modelDownloadPlan
    val modelDownloadQueue = coordinator.modelDownloadQueue
    val storageStatus = coordinator.storageStatus
    val offlineSwitchPromptPlan = coordinator.offlineSwitchPromptPlan
    val modelWarmupState = coordinator.modelWarmupState
    val recordedSessions = coordinator.recordedSessions
    val sessionReplayProgress = coordinator.sessionReplayProgress
    val snackbarEvents = coordinator.snackbarEvents
    val hostCapabilities = coordinator.hostCapabilities

    fun availableOfflinePairs(): Set<String> = coordinator.availableOfflinePairs()
    fun onForegroundChanged(isForeground: Boolean) = coordinator.onForegroundChanged(isForeground)
    fun completeSetup() = coordinator.completeSetup()
    fun setTwelveOClock() = coordinator.setTwelveOClock()
    fun refreshJabraStatus() = coordinator.refreshJabraStatus()
    fun setJabraSpatialMode(mode: JabraSpatialMode) = coordinator.setJabraSpatialMode(mode)
    fun renameSpeaker(speakerId: Int, name: String) = coordinator.renameSpeaker(speakerId, name)
    fun forgetSpeaker(speakerId: Int) = coordinator.forgetSpeaker(speakerId)
    fun playSpeakerVoiceSample(speakerId: Int) = coordinator.playSpeakerVoiceSample(speakerId)
    fun playMergeVoiceComparison(speakerAId: Int, speakerBId: Int) =
        coordinator.playMergeVoiceComparison(speakerAId, speakerBId)
    fun stopReplayPreview() = coordinator.stopReplayPreview()
    fun mergeSpeakersManual(fromId: Int, intoId: Int) = coordinator.mergeSpeakersManual(fromId, intoId)
    fun undoLastSpeakerMerge() = coordinator.undoLastSpeakerMerge()
    fun reassignTurnToSpeaker(turnId: String, targetSpeakerId: Int) =
        coordinator.reassignTurnToSpeaker(turnId, targetSpeakerId)
    fun splitTurnToNewSpeaker(turnId: String) = coordinator.splitTurnToNewSpeaker(turnId)
    fun resolveMergePrompt(candidateId: Int, existingId: Int, samePerson: Boolean) =
        coordinator.resolveMergePrompt(candidateId, existingId, samePerson)
    fun skipMergePrompt(candidateId: Int, existingId: Int) =
        coordinator.skipMergePrompt(candidateId, existingId)
    fun clearAllMergePrompts() = coordinator.clearAllMergePrompts()
    fun dismissMergePromptsForSession() = coordinator.dismissMergePromptsForSession()
    fun refreshRecordedSessions() = coordinator.refreshRecordedSessions()
    fun replaySavedSession(sessionId: String) = coordinator.replaySavedSession(sessionId)
    fun cancelSessionReplay() = coordinator.cancelSessionReplay()
    fun exportSavedSessionToFile(sessionId: String, destFile: File, onComplete: (Boolean) -> Unit = {}) =
        coordinator.exportSavedSessionToFile(sessionId, destFile, onComplete)
    fun deleteSavedSession(sessionId: String) = coordinator.deleteSavedSession(sessionId)
    fun deleteAllSavedSessions() = coordinator.deleteAllSavedSessions()
    fun toggleListening() = coordinator.toggleListening()
    fun startListening() = coordinator.startListening(isReplyAloud = false)
    fun stopListening() = coordinator.stopListening()
    fun triggerReplyAloud() = coordinator.triggerReplyAloud()
    fun triggerBargeIn() = coordinator.triggerBargeIn("tap")
    fun toggleFocusSpeaker(speakerId: Int) = coordinator.toggleFocusSpeaker(speakerId)
    fun swapLanguages() = coordinator.swapLanguages()
    fun toggleFaceToFaceSplit() = coordinator.toggleFaceToFaceSplit()
    fun clearConversation() = coordinator.clearConversation()
    fun replayTurnFromWord(turnId: String, wordIndex: Int) = coordinator.replayTurnFromWord(turnId, wordIndex)
    fun switchModeInstant(mode: RuntimeMode) = coordinator.switchModeInstant(mode)
    fun applyPreset(preset: SpeedQualityPreset) = coordinator.applyPreset(preset)
    fun updateSettings(transform: (InterpreterSettings) -> InterpreterSettings) =
        coordinator.updateSettings(transform)
    fun testServerConnection() = coordinator.testServerConnection()
    fun runFleursLoopback(pairKey: String) =
        coordinator.runBuiltInFleursLoopback(pairKey)
    fun downloadModelPack(packId: String) = coordinator.downloadModelPack(packId)
    fun downloadMissingModels(includeRecommended: Boolean = false) =
        coordinator.downloadMissingModels(includeRecommended)
    fun downloadModelPacks(packIds: List<String>) = coordinator.downloadModelPacks(packIds)
    fun cancelModelDownloads() = coordinator.cancelModelDownloads()
    fun cancelSingleModelDownload(packId: String) = coordinator.cancelSingleModelDownload(packId)
    fun retryFailedModelDownloads() = coordinator.retryFailedModelDownloads()
    fun dismissOfflineSwitchPrompt() = coordinator.dismissOfflineSwitchPrompt()
    fun warmUpModels() = coordinator.warmUpModels()
    fun refreshStorageStatus() = coordinator.refreshStorageStatus()
    fun importModelPack(packId: String, file: File) = coordinator.importModelPack(packId, file)
    fun deleteModelPack(packId: String) = coordinator.deleteModelPack(packId)
    fun submitFeedback(category: FeedbackCategory, note: String, turnId: String? = null) =
        coordinator.submitFeedback(category, note, turnId)
}
