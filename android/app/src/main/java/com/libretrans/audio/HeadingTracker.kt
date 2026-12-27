package com.libretrans.audio

import android.content.Context
import android.hardware.Sensor
import android.hardware.SensorEvent
import android.hardware.SensorEventListener
import android.hardware.SensorManager
import com.libretrans.domain.ClockDirection
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlin.math.abs

class HeadingTracker(context: Context) : SensorEventListener {
    private val sensorManager = context.getSystemService(Context.SENSOR_SERVICE) as? SensorManager
    private val sensor: Sensor? = sensorManager?.getDefaultSensor(Sensor.TYPE_GAME_ROTATION_VECTOR)
        ?: sensorManager?.getDefaultSensor(Sensor.TYPE_ROTATION_VECTOR)

    private val rotationMatrix = FloatArray(9)
    private val orientation = FloatArray(3)

    @Volatile
    private var rawAzimuthDeg: Float? = null

    @Volatile
    private var zeroAzimuthDeg: Float? = null

    @Volatile
    private var running: Boolean = false

    private val _headingDeg = MutableStateFlow(0f)
    val headingDeg: StateFlow<Float> = _headingDeg.asStateFlow()

    val hasSensor: Boolean get() = sensor != null

    companion object {
        private const val SAMPLING_PERIOD_US = 120_000
        private const val MAX_REPORT_LATENCY_US = 240_000
    }

    @Synchronized
    fun start() {
        val mgr = sensorManager ?: return
        val s = sensor ?: return
        if (running) return
        val ok = runCatching {
            mgr.registerListener(this, s, SAMPLING_PERIOD_US, MAX_REPORT_LATENCY_US)
        }.getOrDefault(false)
        running = ok
    }

    @Synchronized
    fun stop() {
        if (!running) return
        running = false
        runCatching {
            sensorManager?.unregisterListener(this)
        }
    }

    fun setTwelveOClock() {
        val raw = rawAzimuthDeg
        zeroAzimuthDeg = if (raw != null && raw.isFinite()) raw else null
        _headingDeg.value = 0f
    }

    override fun onSensorChanged(event: SensorEvent?) {
        if (event == null || event.values.size < 3) return
        if (runCatching { SensorManager.getRotationMatrixFromVector(rotationMatrix, event.values) }.isFailure) {
            return
        }
        SensorManager.getOrientation(rotationMatrix, orientation)
        val azimuth = Math.toDegrees(orientation[0].toDouble()).toFloat()
        if (!azimuth.isFinite()) return
        rawAzimuthDeg = azimuth
        val ref = zeroAzimuthDeg ?: azimuth.also { zeroAzimuthDeg = it }
        val relative = ClockDirection.normalizeAngleDeg(azimuth - ref)
        if (!relative.isFinite()) return
        if (abs(ClockDirection.normalizeAngleDeg(relative - _headingDeg.value)) >= 2.0f) {
            _headingDeg.value = relative
        }
    }

    override fun onAccuracyChanged(sensor: Sensor?, accuracy: Int) = Unit
}
