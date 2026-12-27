package com.libretrans.audio

import android.annotation.SuppressLint
import android.content.Context
import android.media.AudioAttributes
import android.media.AudioDeviceCallback
import android.media.AudioDeviceInfo
import android.media.AudioFocusRequest
import android.media.AudioFormat
import android.media.AudioManager
import android.media.AudioRecord
import android.media.AudioRecordingConfiguration
import android.media.AudioTrack
import android.media.MediaRecorder
import android.media.audiofx.AcousticEchoCanceler
import android.os.Build
import android.os.PowerManager
import android.os.SystemClock
import android.util.Log
import com.libretrans.BuildConfig
import com.libretrans.domain.BluetoothPolicyOption
import com.libretrans.domain.BluetoothRouteStatus
import com.libretrans.domain.ThermalLevel
import com.libretrans.nativecore.LibreTransNative
import com.libretrans.nativecore.NativeSessionHandle
import com.libretrans.nativecore.SpatialBlockResult
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.channels.Channel
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.concurrent.CountDownLatch
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean
import kotlin.math.abs
import kotlin.math.sqrt

class AudioRouter(
    private val context: Context,
    private val nativeSession: NativeSessionHandle,
) {
    companion object {
        private const val TAG = "LibreTransAudio"
        private const val RMS_SILENCE_CLAMP = 0.005f
        private const val RMS_MIN_DELTA = 0.015f
        private const val RMS_MIN_EMIT_INTERVAL_MS = 75L
        private const val SPATIAL_IDLE_PARK_BLOCKS = 40
    }

    private val audioManager = context.getSystemService(Context.AUDIO_SERVICE) as AudioManager
    private val powerManager = context.getSystemService(Context.POWER_SERVICE) as PowerManager

    private val _routeStatus = MutableStateFlow(BluetoothRouteStatus())
    val routeStatus: StateFlow<BluetoothRouteStatus> = _routeStatus.asStateFlow()

    private val _rmsLevel = MutableStateFlow(0f)
    val rmsLevel: StateFlow<Float> = _rmsLevel.asStateFlow()

    private val _playbackMs = MutableStateFlow(0L)
    val playbackMs: StateFlow<Long> = _playbackMs.asStateFlow()

    private val _thermalLevel = MutableStateFlow(ThermalLevel.NOMINAL)
    val thermalLevel: StateFlow<ThermalLevel> = _thermalLevel.asStateFlow()

    private val _micSilenced = MutableStateFlow(false)
    val micSilenced: StateFlow<Boolean> = _micSilenced.asStateFlow()

    private val captureLock = Any()
    private val playbackLock = Any()
    private val focusLock = Any()

    @Volatile
    private var activePolicy: BluetoothPolicyOption = BluetoothPolicyOption.AUTO_LE_AUDIO_OR_ASYM
    @Volatile
    private var allowScoFallback: Boolean = false
    @Volatile
    private var hardwareAecEnabled: Boolean = true
    private var thermalListener: Any? = null
    private var recordingCallback: Any? = null
    private var activeFocusRequest: AudioFocusRequest? = null
    @Volatile
    private var audioFocusGranted: Boolean = false

    @Volatile
    private var audioRecord: AudioRecord? = null

    @Volatile
    private var aec: AcousticEchoCanceler? = null

    @Volatile
    private var audioTrack: AudioTrack? = null

    @Volatile
    private var activeTrackSampleRate: Int = 24_000

    @Volatile
    private var spatialTrack: AudioTrack? = null

    @Volatile
    private var spatialForceSpeaker: Boolean = false

    @Volatile
    private var routeIsBuiltInSpeaker: Boolean = true

    @Volatile
    private var spatialOnTracksUpdated: ((SpatialBlockResult) -> Unit)? = null

    private val audioCaptureDispatcher = Executors.newCachedThreadPool { r ->
        Thread({
            LibreTransNative.pinThreadRole(LibreTransNative.THREAD_ROLE_AUDIO_LITTLE)
            r.run()
        }, "LibreTransAudioCap").apply { isDaemon = true }
    }.asCoroutineDispatcher()

    private val spatialOutputDispatcher = Executors.newCachedThreadPool { r ->
        Thread({
            LibreTransNative.pinThreadRole(LibreTransNative.THREAD_ROLE_AUDIO_LITTLE)
            r.run()
        }, "LibreTransSpatialOut").apply { isDaemon = true }
    }.asCoroutineDispatcher()

    private val spatialWakeChannel = Channel<Unit>(Channel.CONFLATED)
    private var spatialMixerJob: Job? = null

    private var playbackObserverJob: Job? = null
    private var captureJob: Job? = null
    @Volatile
    private var captureCleanupLatch: CountDownLatch? = null

    private val deviceCallback = object : AudioDeviceCallback() {
        override fun onAudioDevicesAdded(addedDevices: Array<out AudioDeviceInfo>?) {
            refreshRouteStatus()
        }

        override fun onAudioDevicesRemoved(removedDevices: Array<out AudioDeviceInfo>?) {
            refreshRouteStatus()
        }
    }

    fun startMonitoring() {
        audioManager.registerAudioDeviceCallback(deviceCallback, null)
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && recordingCallback == null) {
            val recCb = object : AudioManager.AudioRecordingCallback() {
                override fun onRecordingConfigChanged(configs: MutableList<AudioRecordingConfiguration>?) {
                    val recSession = audioRecord?.audioSessionId ?: -1
                    if (recSession < 0 || configs == null) {
                        _micSilenced.value = false
                        return
                    }
                    val mine = configs.firstOrNull { it.clientAudioSessionId == recSession }
                    val silenced = mine?.isClientSilenced == true
                    if (_micSilenced.value != silenced) {
                        Log.w(TAG, "AudioRecord clientSilenced=$silenced (session=$recSession)")
                        _micSilenced.value = silenced
                    }
                }
            }
            runCatching {
                audioManager.registerAudioRecordingCallback(recCb, null)
                recordingCallback = recCb
            }
        }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && thermalListener == null) {
            val listener = PowerManager.OnThermalStatusChangedListener { status ->
                _thermalLevel.value = mapThermalStatus(status)
            }
            runCatching {
                powerManager.addThermalStatusListener(listener)
                thermalListener = listener
            }
        }
        refreshRouteStatus()
        refreshThermalStatus()
    }

    fun stopMonitoring() {
        runCatching { audioManager.unregisterAudioDeviceCallback(deviceCallback) }
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            (recordingCallback as? AudioManager.AudioRecordingCallback)?.let { cb ->
                runCatching { audioManager.unregisterAudioRecordingCallback(cb) }
            }
            recordingCallback = null
            (thermalListener as? PowerManager.OnThermalStatusChangedListener)?.let { listener ->
                runCatching { powerManager.removeThermalStatusListener(listener) }
            }
            thermalListener = null
        }
        stopCapture()
        cleanupSpatialTrackOnly()
        stopPlaybackImmediate()
        abandonPlaybackAudioFocus()
    }

    fun close() {
        stopMonitoring()
        runCatching { audioCaptureDispatcher.close() }
        runCatching { spatialOutputDispatcher.close() }
    }

    private fun requestPlaybackAudioFocus() {
        synchronized(focusLock) {
            if (audioFocusGranted) return
            runCatching {
                val attrs = AudioAttributes.Builder()
                    .setUsage(AudioAttributes.USAGE_MEDIA)
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                    .build()
                val req = AudioFocusRequest.Builder(AudioManager.AUDIOFOCUS_GAIN_TRANSIENT_MAY_DUCK)
                    .setAudioAttributes(attrs)
                    .setWillPauseWhenDucked(false)
                    .setAcceptsDelayedFocusGain(false)
                    .setOnAudioFocusChangeListener { change ->
                        if (change == AudioManager.AUDIOFOCUS_LOSS || change == AudioManager.AUDIOFOCUS_LOSS_TRANSIENT) {
                            audioFocusGranted = false
                        }
                    }
                    .build()
                val res = audioManager.requestAudioFocus(req)
                if (res == AudioManager.AUDIOFOCUS_REQUEST_GRANTED) {
                    activeFocusRequest = req
                    audioFocusGranted = true
                } else {
                    Log.w(TAG, "AudioFocus request returned $res")
                }
            }
        }
    }

    private fun abandonPlaybackAudioFocus() {
        val req = synchronized(focusLock) {
            val existing = activeFocusRequest
            activeFocusRequest = null
            audioFocusGranted = false
            existing
        }
        if (req != null) {
            runCatching { audioManager.abandonAudioFocusRequest(req) }
        }
    }

    private fun preferredDeviceForTrack(
        forceSpeaker: Boolean,
        forceBuiltInSpeaker: Boolean = false,
    ): AudioDeviceInfo? {
        if (forceSpeaker || forceBuiltInSpeaker || activePolicy == BluetoothPolicyOption.SPEAKERPHONE) {
            return audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
                .firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
        }
        return null
    }

    private fun hasAnyBluetoothOutputConnected(): Boolean {
        val outputs = audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
        return outputs.any { d ->
            d.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP ||
                d.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO ||
                (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S && d.type == AudioDeviceInfo.TYPE_BLE_HEADSET)
        }
    }

    private fun isBuiltInSpeakerOutput(forceSpeaker: Boolean = false): Boolean {
        val out = findPreferredOutput(forceSpeaker)
        return out == null || out.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER
    }

    private fun shouldUseHardwareCommAec(forceSpeaker: Boolean = false): Boolean =
        hardwareAecEnabled && isBuiltInSpeakerOutput(forceSpeaker) && !hasAnyBluetoothOutputConnected()

    fun updatePolicy(
        policy: BluetoothPolicyOption,
        allowScoFallback: Boolean,
        hardwareAec: Boolean,
    ) {
        this.activePolicy = policy
        this.allowScoFallback = allowScoFallback
        this.hardwareAecEnabled = hardwareAec
        refreshRouteStatus()
    }

    private fun mapThermalStatus(status: Int): ThermalLevel {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.Q) return ThermalLevel.NOMINAL
        return when (status) {
            PowerManager.THERMAL_STATUS_NONE,
            PowerManager.THERMAL_STATUS_LIGHT -> ThermalLevel.NOMINAL
            PowerManager.THERMAL_STATUS_MODERATE -> ThermalLevel.FAIR
            PowerManager.THERMAL_STATUS_SEVERE -> ThermalLevel.SERIOUS
            else -> ThermalLevel.CRITICAL
        }
    }

    fun currentThermalLevel(): ThermalLevel = _thermalLevel.value

    fun refreshThermalStatus(): ThermalLevel {
        val level = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            mapThermalStatus(powerManager.currentThermalStatus)
        } else {
            ThermalLevel.NOMINAL
        }
        _thermalLevel.value = level
        return level
    }

    fun refreshRouteStatus(): BluetoothRouteStatus {
        val outputs = audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
        val leHeadset = outputs.firstOrNull {
            Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
                it.type == AudioDeviceInfo.TYPE_BLE_HEADSET
        }
        val a2dpHeadset = outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP }
        val scoHeadset = outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO }
        val wired = outputs.firstOrNull {
            it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET ||
                it.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES ||
                it.type == AudioDeviceInfo.TYPE_USB_HEADSET
        }

        val scoActiveNow = isScoActive()
        val nativeNegotiation = nativeSession.negotiateBluetooth(
            peerLeAudio = leHeadset != null,
            hasNearbyPeer = false,
        )

        val status = when {
            activePolicy == BluetoothPolicyOption.SPEAKERPHONE -> BluetoothRouteStatus(
                profileCode = "speakerphone",
                badgeLabel = "Speaker",
                inputLabel = "Phone Mic",
                outputLabel = "Phone Speaker",
                preservesWideband = true,
                scoDowngradeDetected = scoActiveNow,
                leAudioAvailable = leHeadset != null,
                connectedDeviceName = null,
            )

            leHeadset != null && activePolicy != BluetoothPolicyOption.SPEAKERPHONE -> BluetoothRouteStatus(
                profileCode = nativeNegotiation.profile,
                badgeLabel = if (scoActiveNow) "SCO Degraded" else "LE Audio LC3",
                inputLabel = "LE Audio / Phone Mic",
                outputLabel = leHeadset.productName?.toString() ?: "LE Audio Earbuds",
                preservesWideband = !scoActiveNow,
                scoDowngradeDetected = scoActiveNow,
                leAudioAvailable = true,
                connectedDeviceName = leHeadset.productName?.toString(),
            )

            a2dpHeadset != null -> BluetoothRouteStatus(
                profileCode = "asymmetric_phone_mic_a2dp_out",
                badgeLabel = if (scoActiveNow) "SCO Degraded" else "A2DP Asym",
                inputLabel = "Phone Mic (Wideband)",
                outputLabel = a2dpHeadset.productName?.toString() ?: "Stereo A2DP Earbuds",
                preservesWideband = !scoActiveNow,
                scoDowngradeDetected = scoActiveNow,
                leAudioAvailable = false,
                connectedDeviceName = a2dpHeadset.productName?.toString(),
            )

            wired != null -> BluetoothRouteStatus(
                profileCode = "wired_headset",
                badgeLabel = "Wired",
                inputLabel = "Headset / Phone Mic",
                outputLabel = wired.productName?.toString() ?: "Wired Audio",
                preservesWideband = true,
                scoDowngradeDetected = false,
                leAudioAvailable = false,
                connectedDeviceName = wired.productName?.toString(),
            )

            scoHeadset != null -> BluetoothRouteStatus(
                profileCode = if (allowScoFallback) "classic_hfp_sco_fallback" else "asymmetric_phone_mic_a2dp_out",
                badgeLabel = if (allowScoFallback) "HFP SCO (8kHz)" else "SCO Blocked",
                inputLabel = "Phone Mic",
                outputLabel = scoHeadset.productName?.toString() ?: "Bluetooth Headset",
                preservesWideband = false,
                scoDowngradeDetected = true,
                leAudioAvailable = false,
                connectedDeviceName = scoHeadset.productName?.toString(),
            )

            else -> BluetoothRouteStatus(
                profileCode = "speakerphone",
                badgeLabel = "Speaker",
                inputLabel = "Phone Beamforming Mic",
                outputLabel = "Built-in Speaker",
                preservesWideband = true,
                scoDowngradeDetected = false,
                leAudioAvailable = false,
                connectedDeviceName = null,
            )
        }

        _routeStatus.value = status
        routeIsBuiltInSpeaker = status.profileCode == "speakerphone"
        synchronized(playbackLock) {
            spatialTrack?.let { track ->
                val desired = preferredDeviceForTrack(spatialForceSpeaker)
                val currentId = runCatching { track.preferredDevice?.id }.getOrNull()
                if (desired?.id != currentId) {
                    runCatching { track.preferredDevice = desired }
                }
            }
        }
        return status
    }

    private fun isScoActive(): Boolean {
        return if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            audioManager.communicationDevice?.type == AudioDeviceInfo.TYPE_BLUETOOTH_SCO
        } else {
            @Suppress("DEPRECATION")
            audioManager.isBluetoothScoOn
        }
    }

    private fun findBuiltInMic(): AudioDeviceInfo? =
        audioManager.getDevices(AudioManager.GET_DEVICES_INPUTS)
            .firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_MIC }

    private fun findPreferredOutput(forceSpeaker: Boolean): AudioDeviceInfo? {
        val outputs = audioManager.getDevices(AudioManager.GET_DEVICES_OUTPUTS)
        if (forceSpeaker || activePolicy == BluetoothPolicyOption.SPEAKERPHONE) {
            return outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
        }
        if (activePolicy != BluetoothPolicyOption.SPEAKERPHONE && Build.VERSION.SDK_INT >= Build.VERSION_CODES.S) {
            outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BLE_HEADSET }?.let { return it }
        }
        outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP }?.let { return it }
        outputs.firstOrNull {
            it.type == AudioDeviceInfo.TYPE_WIRED_HEADSET ||
                it.type == AudioDeviceInfo.TYPE_WIRED_HEADPHONES ||
                it.type == AudioDeviceInfo.TYPE_USB_HEADSET
        }?.let { return it }
        return outputs.firstOrNull { it.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER }
    }

    private fun isBluetoothInEarOutput(device: AudioDeviceInfo?): Boolean {
        if (device == null) return false
        if (device.type == AudioDeviceInfo.TYPE_BLUETOOTH_A2DP) return true
        return Build.VERSION.SDK_INT >= Build.VERSION_CODES.S &&
            device.type == AudioDeviceInfo.TYPE_BLE_HEADSET
    }

    @SuppressLint("MissingPermission")
    fun startCapture(
        scope: CoroutineScope,
        onFrame16k: suspend (FloatArray, Float) -> Unit,
    ): Boolean {
        stopCapture()
        val sampleRate = 16_000
        val frameSamples = 512
        synchronized(captureLock) {
            var createdRecord: AudioRecord? = null
            var createdAec: AcousticEchoCanceler? = null
            val record: AudioRecord
            val localAec: AcousticEchoCanceler?
            try {
                val minBuf = AudioRecord.getMinBufferSize(
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                ).coerceAtLeast(frameSamples * 4)

                nativeSession.aecReset()
                val preferredOut = findPreferredOutput(forceSpeaker = false)
                routeIsBuiltInSpeaker = preferredOut == null || preferredOut.type == AudioDeviceInfo.TYPE_BUILTIN_SPEAKER
                val useCommSource = shouldUseHardwareCommAec(forceSpeaker = false)
                val audioSource = if (useCommSource) {
                    MediaRecorder.AudioSource.VOICE_COMMUNICATION
                } else {
                    MediaRecorder.AudioSource.VOICE_RECOGNITION
                }

                val rec = AudioRecord(
                    audioSource,
                    sampleRate,
                    AudioFormat.CHANNEL_IN_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                    minBuf * 2,
                )
                createdRecord = rec
                if (rec.state != AudioRecord.STATE_INITIALIZED) {
                    Log.w(TAG, "AudioRecord failed to initialize (state=${rec.state})")
                    runCatching { rec.release() }
                    return false
                }

                if (!allowScoFallback) {
                    findBuiltInMic()?.let { runCatching { rec.preferredDevice = it } }
                }

                val shouldAttachAec = hardwareAecEnabled &&
                    !isBluetoothInEarOutput(preferredOut) &&
                    AcousticEchoCanceler.isAvailable()

                createdAec = if (shouldAttachAec) {
                    runCatching {
                        AcousticEchoCanceler.create(rec.audioSessionId)?.apply {
                            enabled = true
                        }
                    }.getOrNull()
                } else {
                    null
                }

                rec.startRecording()
                Log.i(
                    TAG,
                    "AudioRecord started (source=${if (useCommSource) "VOICE_COMMUNICATION" else "VOICE_RECOGNITION"}, hwAec=${createdAec != null}, swNlmsAec=${hardwareAecEnabled && (routeIsBuiltInSpeaker || spatialForceSpeaker)})",
                )
                aec = createdAec
                audioRecord = rec
                record = rec
                localAec = createdAec
            } catch (e: Exception) {
                Log.e(TAG, "AudioRecord startCapture failed: ${e.message}", e)
                runCatching { createdAec?.release() }
                runCatching { createdRecord?.release() }
                if (aec === createdAec) aec = null
                if (audioRecord === createdRecord) audioRecord = null
                return false
            }

            val cleanupLatch = CountDownLatch(1)
            val released = AtomicBoolean(false)
            fun releaseOnce() {
                if (!released.compareAndSet(false, true)) return
                synchronized(captureLock) {
                    if (aec === localAec) aec = null
                    if (audioRecord === record) {
                        audioRecord = null
                        _rmsLevel.value = 0f
                    }
                    if (captureCleanupLatch === cleanupLatch) {
                        captureCleanupLatch = null
                    }
                }
                runCatching { record.stop() }
                runCatching { localAec?.release() }
                runCatching { record.release() }
                cleanupLatch.countDown()
            }

            captureCleanupLatch = cleanupLatch
            val job = scope.launch(audioCaptureDispatcher) {
                LibreTransNative.pinThreadRole(LibreTransNative.THREAD_ROLE_AUDIO_LITTLE)
                val shortBuf = ShortArray(frameSamples)
                val floatBuf = FloatArray(frameSamples)
                var filled = 0
                var frameCount = 0
                var peakWindowRms = 0f
                var lastEmittedRms = 0f
                var lastRmsEmitMs = 0L
                try {
                    while (isActive) {
                        val read = record.read(shortBuf, filled, frameSamples - filled)
                        if (read < 0) {
                            Log.w(TAG, "AudioRecord.read failed with error=$read; stopping capture loop")
                            break
                        }
                        if (read == 0) {
                            delay(10L)
                            continue
                        }
                        filled += read
                        if (filled < frameSamples) continue
                        filled = 0

                        for (i in 0 until frameSamples) {
                            floatBuf[i] = shortBuf[i] / 32768f
                        }
                        if (hardwareAecEnabled && (routeIsBuiltInSpeaker || spatialForceSpeaker)) {
                            nativeSession.aecProcessNearEnd16k(floatBuf)
                        }
                        var sumSq = 0.0
                        for (i in 0 until frameSamples) {
                            val v = floatBuf[i]
                            sumSq += (v * v).toDouble()
                        }
                        val rms = sqrt(sumSq / frameSamples).toFloat()
                        val displayRms = if (rms < RMS_SILENCE_CLAMP) 0f else rms
                        val nowMs = SystemClock.elapsedRealtime()
                        val transitionedZero = (displayRms == 0f) != (lastEmittedRms == 0f)
                        val significantDelta = abs(displayRms - lastEmittedRms) >= RMS_MIN_DELTA
                        if ((transitionedZero || significantDelta) &&
                            (nowMs - lastRmsEmitMs >= RMS_MIN_EMIT_INTERVAL_MS)
                        ) {
                            _rmsLevel.value = displayRms
                            lastEmittedRms = displayRms
                            lastRmsEmitMs = nowMs
                        }
                        if (BuildConfig.DEBUG) {
                            if (rms > peakWindowRms) peakWindowRms = rms
                            frameCount++
                            if (frameCount % 32 == 0) {
                                Log.i(TAG, "AudioRecord 1s peakRms=$peakWindowRms frames=$frameCount")
                                peakWindowRms = 0f
                            }
                        }
                        onFrame16k(floatBuf, rms)
                    }
                } catch (e: CancellationException) {
                    throw e
                } catch (e: Exception) {
                    Log.w(TAG, "AudioRecord capture loop aborted: ${e.message}")
                } finally {
                    releaseOnce()
                }
            }
            job.invokeOnCompletion { releaseOnce() }
            captureJob = job
            return true
        }
    }

    fun stopCapture() {
        val job: Job?
        val latch: CountDownLatch?
        val rec: AudioRecord?
        val activeAec: AcousticEchoCanceler?
        synchronized(captureLock) {
            job = captureJob
            captureJob = null
            latch = captureCleanupLatch
            rec = audioRecord
            audioRecord = null
            activeAec = aec
            aec = null
        }
        job?.cancel()
        rec?.let { runCatching { it.stop() } }
        if (job == null) {
            activeAec?.let { runCatching { it.release() } }
            rec?.let { runCatching { it.release() } }
            latch?.countDown()
            synchronized(captureLock) {
                if (captureCleanupLatch === latch) captureCleanupLatch = null
            }
        } else if (latch != null) {
            runCatching { latch.await(500L, TimeUnit.MILLISECONDS) }
        }
        _rmsLevel.value = 0f
        _micSilenced.value = false
        nativeSession.aecReset()
    }

    fun startStreamingTrack(
        sampleRate: Int,
        forceSpeaker: Boolean,
        scope: CoroutineScope,
        onPlaybackTickMs: (Long) -> Unit,
    ): AudioTrack? {
        stopPlaybackImmediate()
        synchronized(playbackLock) {
            activeTrackSampleRate = sampleRate
            var createdTrack: AudioTrack? = null
            val track = try {
                val minBuf = AudioTrack.getMinBufferSize(
                    sampleRate,
                    AudioFormat.CHANNEL_OUT_MONO,
                    AudioFormat.ENCODING_PCM_16BIT,
                ).coerceAtLeast(sampleRate / 5 * 2)

                val useCommUsage = shouldUseHardwareCommAec(forceSpeaker)
                val attrsBuilder = AudioAttributes.Builder()
                    .setUsage(
                        if (useCommUsage) {
                            AudioAttributes.USAGE_VOICE_COMMUNICATION
                        } else {
                            AudioAttributes.USAGE_MEDIA
                        }
                    )
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S_V2) {
                    attrsBuilder.setSpatializationBehavior(AudioAttributes.SPATIALIZATION_BEHAVIOR_NEVER)
                }
                val attrs = attrsBuilder.build()

                val format = AudioFormat.Builder()
                    .setSampleRate(sampleRate)
                    .setEncoding(AudioFormat.ENCODING_PCM_16BIT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_MONO)
                    .build()

                val built = AudioTrack.Builder()
                    .setAudioAttributes(attrs)
                    .setAudioFormat(format)
                    .setBufferSizeInBytes(minBuf * 2)
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .setPerformanceMode(AudioTrack.PERFORMANCE_MODE_NONE)
                    .build()
                createdTrack = built
                if (built.state != AudioTrack.STATE_INITIALIZED) {
                    Log.w(TAG, "Streaming AudioTrack failed to initialize (state=${built.state})")
                    runCatching { built.release() }
                    return null
                }
                val preferredOut = preferredDeviceForTrack(forceSpeaker, forceBuiltInSpeaker = useCommUsage)
                runCatching { built.preferredDevice = preferredOut }
                requestPlaybackAudioFocus()
                built.play()
                Log.i(
                    TAG,
                    "Streaming AudioTrack started (${sampleRate}Hz mono i16, buf=${minBuf * 2}, usage=${if (useCommUsage) "VOICE_COMM" else "MEDIA"}, forceSpeaker=$forceSpeaker, out=${preferredOut?.productName ?: preferredOut?.type ?: "system-auto"})",
                )
                built
            } catch (e: Exception) {
                Log.e(TAG, "Failed to start streaming AudioTrack: ${e.message}", e)
                runCatching { createdTrack?.release() }
                return null
            }

            val released = AtomicBoolean(false)
            fun releaseTrackOnce() {
                if (!released.compareAndSet(false, true)) return
                synchronized(playbackLock) {
                    if (audioTrack === track) {
                        audioTrack = null
                    }
                }
                runCatching {
                    track.pause()
                    track.flush()
                    track.stop()
                }
                runCatching { track.release() }
            }

            audioTrack = track
            _playbackMs.value = 0L

            val job = scope.launch(Dispatchers.Default) {
                try {
                    while (isActive) {
                        if (audioTrack !== track) break
                        val playState = runCatching { track.playState }.getOrElse { break }
                        if (playState == AudioTrack.PLAYSTATE_PLAYING) {
                            val headFrames = runCatching { track.playbackHeadPosition.toLong() and 0xFFFFFFFFL }
                                .getOrElse { break }
                            val ms = (headFrames * 1000L) / sampleRate.coerceAtLeast(1)
                            _playbackMs.value = ms
                            onPlaybackTickMs(ms)
                        }
                        delay(40L)
                    }
                } finally {
                    releaseTrackOnce()
                }
            }
            job.invokeOnCompletion { releaseTrackOnce() }
            playbackObserverJob = job
            return track
        }
    }

    fun writePcm16(pcm16Bytes: ByteArray, offset: Int = 0, length: Int = pcm16Bytes.size) {
        val track = audioTrack ?: return
        if (runCatching { track.playState }.getOrNull() != AudioTrack.PLAYSTATE_PLAYING) return
        if (hardwareAecEnabled && (routeIsBuiltInSpeaker || activePolicy == BluetoothPolicyOption.SPEAKERPHONE)) {
            feedPcm16ToAecReference(pcm16Bytes, offset, length, activeTrackSampleRate)
        }
        runCatching {
            track.write(pcm16Bytes, offset, length, AudioTrack.WRITE_BLOCKING)
        }
    }

    private fun feedPcm16ToAecReference(
        pcm16Bytes: ByteArray,
        offset: Int,
        length: Int,
        srcRate: Int,
    ) {
        val sampleCount = (length / 2).coerceAtMost((pcm16Bytes.size - offset).coerceAtLeast(0) / 2)
        if (sampleCount <= 0 || srcRate <= 0) return
        val outCount = ((sampleCount.toLong() * 16_000L) / srcRate).toInt().coerceAtLeast(1)
        val out16k = FloatArray(outCount)
        val ratio = srcRate.toFloat() / 16_000f
        for (i in 0 until outCount) {
            val pos = i * ratio
            val idx0 = pos.toInt().coerceIn(0, sampleCount - 1)
            val idx1 = (idx0 + 1).coerceAtMost(sampleCount - 1)
            val frac = pos - idx0
            val b0 = offset + idx0 * 2
            val s0 = ((pcm16Bytes[b0].toInt() and 0xFF) or (pcm16Bytes[b0 + 1].toInt() shl 8)).toShort() / 32768f
            val b1 = offset + idx1 * 2
            val s1 = ((pcm16Bytes[b1].toInt() and 0xFF) or (pcm16Bytes[b1 + 1].toInt() shl 8)).toShort() / 32768f
            out16k[i] = s0 + (s1 - s0) * frac
        }
        nativeSession.aecFeedFarEnd16k(out16k)
    }

    fun currentPlayedMs(): Long {
        val track = audioTrack
        if (track != null) {
            return runCatching {
                val headFrames = track.playbackHeadPosition.toLong() and 0xFFFFFFFFL
                (headFrames * 1000L) / activeTrackSampleRate.coerceAtLeast(1)
            }.getOrDefault(_playbackMs.value)
        }
        val st = spatialTrack
        if (st != null) {
            return runCatching {
                val headFrames = st.playbackHeadPosition.toLong() and 0xFFFFFFFFL
                (headFrames * 1000L) / 48_000L
            }.getOrDefault(_playbackMs.value)
        }
        return _playbackMs.value
    }

    fun stopPlaybackImmediate(): Long {
        val played = currentPlayedMs()
        val job: Job?
        val track: AudioTrack?
        synchronized(playbackLock) {
            job = playbackObserverJob
            playbackObserverJob = null
            track = audioTrack
            audioTrack = null
        }
        job?.cancel()
        track?.let { t ->
            runCatching {
                t.pause()
                t.flush()
                t.stop()
            }
            if (job == null) {
                runCatching { t.release() }
            }
        }
        _playbackMs.value = 0L
        return played
    }

    fun ensureSpatialMixerLoop(
        scope: CoroutineScope,
        forceSpeaker: Boolean = false,
        onTracksUpdated: (SpatialBlockResult) -> Unit,
    ) {
        synchronized(playbackLock) {
            spatialOnTracksUpdated = onTracksUpdated
            val existingTrack = spatialTrack
            if (spatialMixerJob?.isActive == true && existingTrack != null) {
                if (spatialForceSpeaker != forceSpeaker) {
                    spatialForceSpeaker = forceSpeaker
                    val desired = preferredDeviceForTrack(forceSpeaker)
                    val currentId = runCatching { existingTrack.preferredDevice?.id }.getOrNull()
                    if (desired?.id != currentId) {
                        runCatching { existingTrack.preferredDevice = desired }
                    }
                }
                requestPlaybackAudioFocus()
                spatialWakeChannel.trySend(Unit)
                return
            }
            cleanupSpatialTrackOnlyLocked()

            var createdTrack: AudioTrack? = null
            val track = try {
                val sampleRate = 48_000
                val minBuf = AudioTrack.getMinBufferSize(
                    sampleRate,
                    AudioFormat.CHANNEL_OUT_STEREO,
                    AudioFormat.ENCODING_PCM_FLOAT,
                ).coerceAtLeast(960 * 2 * 4 * 4)

                val useCommUsage = shouldUseHardwareCommAec(forceSpeaker)
                val attrsBuilder = AudioAttributes.Builder()
                    .setUsage(
                        if (useCommUsage) {
                            AudioAttributes.USAGE_VOICE_COMMUNICATION
                        } else {
                            AudioAttributes.USAGE_MEDIA
                        }
                    )
                    .setContentType(AudioAttributes.CONTENT_TYPE_SPEECH)
                if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.S_V2) {
                    attrsBuilder.setSpatializationBehavior(AudioAttributes.SPATIALIZATION_BEHAVIOR_NEVER)
                }
                val format = AudioFormat.Builder()
                    .setSampleRate(sampleRate)
                    .setEncoding(AudioFormat.ENCODING_PCM_FLOAT)
                    .setChannelMask(AudioFormat.CHANNEL_OUT_STEREO)
                    .build()

                val built = AudioTrack.Builder()
                    .setAudioAttributes(attrsBuilder.build())
                    .setAudioFormat(format)
                    .setBufferSizeInBytes(minBuf * 2)
                    .setTransferMode(AudioTrack.MODE_STREAM)
                    .setPerformanceMode(AudioTrack.PERFORMANCE_MODE_NONE)
                    .build()
                createdTrack = built
                if (built.state != AudioTrack.STATE_INITIALIZED) {
                    Log.w(TAG, "Spatial AudioTrack failed to initialize (state=${built.state})")
                    runCatching { built.release() }
                    return
                }
                val preferredOut = preferredDeviceForTrack(forceSpeaker, forceBuiltInSpeaker = useCommUsage)
                runCatching { built.preferredDevice = preferredOut }
                requestPlaybackAudioFocus()
                built.play()
                Log.i(
                    TAG,
                    "Spatial AudioTrack started (48kHz stereo f32, buf=${minBuf * 2}, usage=${if (useCommUsage) "VOICE_COMM" else "MEDIA"}, forceSpeaker=$forceSpeaker, out=${preferredOut?.productName ?: preferredOut?.type ?: "system-auto"})",
                )
                built
            } catch (e: Exception) {
                Log.e(TAG, "Failed to start spatial AudioTrack: ${e.message}", e)
                runCatching { createdTrack?.release() }
                return
            }

            val released = AtomicBoolean(false)
            var launchedJob: Job? = null
            fun releaseSpatialOnce() {
                if (!released.compareAndSet(false, true)) return
                synchronized(playbackLock) {
                    if (spatialTrack === track) {
                        spatialTrack = null
                    }
                    if (launchedJob != null && spatialMixerJob === launchedJob) {
                        spatialMixerJob = null
                    }
                }
                runCatching {
                    track.pause()
                    track.flush()
                    track.stop()
                }
                runCatching { track.release() }
            }

            spatialForceSpeaker = forceSpeaker
            spatialOnTracksUpdated = onTracksUpdated
            spatialTrack = track
            spatialWakeChannel.tryReceive()

            val job = scope.launch(spatialOutputDispatcher) {
                LibreTransNative.pinThreadRole(LibreTransNative.THREAD_ROLE_AUDIO_LITTLE)
                val stereoF32 = FloatArray(960 * 2)
                var idleBlocks = 0
                var reportedIdle = false
                var loggedFirstBlock = false
                try {
                    while (isActive) {
                        val res = nativeSession.renderSpatialBlock48k(stereoF32)
                        if (res.hasActive) {
                            idleBlocks = 0
                            reportedIdle = false
                            spatialWakeChannel.tryReceive()
                            val initialState = runCatching { track.playState }.getOrElse {
                                Log.w(TAG, "Spatial AudioTrack.playState failed: ${it.message}")
                                break
                            }
                            if (initialState != AudioTrack.PLAYSTATE_PLAYING) {
                                requestPlaybackAudioFocus()
                                if (runCatching { track.play() }.isFailure) {
                                    Log.w(TAG, "Spatial AudioTrack.play failed; stopping spatial loop")
                                    break
                                }
                            }
                            val playingNow = runCatching { track.playState }.getOrElse { break } == AudioTrack.PLAYSTATE_PLAYING
                            if (playingNow) {
                                val written = runCatching {
                                    track.write(stereoF32, 0, stereoF32.size, AudioTrack.WRITE_BLOCKING)
                                }.getOrElse {
                                    Log.w(TAG, "Spatial AudioTrack.write threw: ${it.message}")
                                    break
                                }
                                if (!loggedFirstBlock && written > 0) {
                                    var peak = 0f
                                    for (s in stereoF32) {
                                        val a = abs(s)
                                        if (a > peak) peak = a
                                    }
                                    if (peak > 0.001f) {
                                        loggedFirstBlock = true
                                        Log.i(TAG, "Spatial AudioTrack writing live audio (written=$written, peak=${"%.3f".format(peak)}, tracks=${res.tracks.size})")
                                    }
                                }
                                if (written == AudioTrack.ERROR_DEAD_OBJECT || written == AudioTrack.ERROR_INVALID_OPERATION) {
                                    Log.w(TAG, "Spatial AudioTrack uninitialized/dead ($written); stopping spatial loop")
                                    break
                                }
                                if (written < 0) {
                                    Log.w(TAG, "Spatial AudioTrack.write error=$written")
                                    delay(16L)
                                }
                            } else {
                                delay(16L)
                            }
                            spatialOnTracksUpdated?.invoke(res)
                        } else {
                            if (!reportedIdle) {
                                reportedIdle = true
                                spatialOnTracksUpdated?.invoke(res)
                            }
                            idleBlocks++
                            if (idleBlocks >= SPATIAL_IDLE_PARK_BLOCKS) {
                                runCatching {
                                    track.pause()
                                }
                                abandonPlaybackAudioFocus()
                                spatialWakeChannel.receive()
                                if (!isActive) break
                                idleBlocks = 0
                                loggedFirstBlock = false
                                requestPlaybackAudioFocus()
                                if (runCatching { track.play() }.isFailure) {
                                    Log.w(TAG, "Spatial AudioTrack.play on wake failed; stopping spatial loop")
                                    break
                                }
                            } else {
                                delay(16L)
                            }
                        }
                    }
                } finally {
                    releaseSpatialOnce()
                }
            }
            launchedJob = job
            job.invokeOnCompletion { releaseSpatialOnce() }
            spatialMixerJob = job
        }
    }

    private fun cleanupSpatialTrackOnlyLocked() {
        val job = spatialMixerJob
        spatialMixerJob = null
        val track = spatialTrack
        spatialTrack = null
        spatialOnTracksUpdated = null
        job?.cancel()
        track?.let { t ->
            runCatching {
                t.pause()
                t.flush()
                t.stop()
            }
            if (job == null) {
                runCatching { t.release() }
            }
        }
    }

    private fun cleanupSpatialTrackOnly() {
        synchronized(playbackLock) {
            cleanupSpatialTrackOnlyLocked()
        }
    }

    fun stopSpatialMixerLoop() {
        cleanupSpatialTrackOnly()
        nativeSession.stopSpatialMixer()
        abandonPlaybackAudioFocus()
    }
}
