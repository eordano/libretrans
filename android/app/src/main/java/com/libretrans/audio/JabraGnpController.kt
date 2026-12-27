package com.libretrans.audio

import android.annotation.SuppressLint
import android.bluetooth.BluetoothAdapter
import android.bluetooth.BluetoothDevice
import android.bluetooth.BluetoothManager
import android.bluetooth.BluetoothProfile
import android.bluetooth.BluetoothSocket
import android.content.Context
import android.util.Log
import com.libretrans.domain.JabraHeadsetStatus
import com.libretrans.domain.JabraSpatialMode
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.sync.Mutex
import kotlinx.coroutines.sync.withLock
import kotlinx.coroutines.withContext
import java.io.ByteArrayOutputStream
import java.io.IOException
import java.io.InputStream
import java.io.OutputStream
import java.util.UUID
import java.util.concurrent.ConcurrentHashMap

class JabraGnpController(private val context: Context) {
    private sealed interface RfcommEndpoint {
        data class Channel(val channel: Int, val insecure: Boolean) : RfcommEndpoint
        data class ServiceUuid(val uuid: UUID) : RfcommEndpoint
    }

    private val btManager = context.getSystemService(Context.BLUETOOTH_SERVICE) as? BluetoothManager
    private val mutex = Mutex()
    private val endpointCache = ConcurrentHashMap<String, RfcommEndpoint>()
    private var seq = 0x09
    private var savedModeBeforeTranslation: JabraSpatialMode? = null
    @Volatile
    private var desiredPausedForTranslation: Boolean = false

    private val _status = MutableStateFlow(JabraHeadsetStatus())
    val status: StateFlow<JabraHeadsetStatus> = _status.asStateFlow()

    companion object {
        private const val TAG = "LibreTransJabra"
        private const val DST_HEADSET = 0x04
        private const val SRC_HOST = 0x09
        private const val ATTR_READ = 1
        private const val ATTR_WRITE = 2
        private const val ATTR_REPLY = 3
        private const val MAIN_IDENT = 0x02
        private const val MAIN_CONFIG = 0x13
        private const val SUB_VERSION = 0x03
        private const val SUB_PID = 0x11
        private const val SUB_SPATIAL = 0xE4

        private val CANDIDATE_UUIDS = listOf(
            UUID.fromString("81c2e72a-0591-443e-a1ff-05f988593351"),
            UUID.fromString("00001101-0000-1000-8000-00805f9b34fb"),
            UUID.fromString("32bf2fe6-297c-4ceb-839c-1bf26a1155ac"),
            UUID.fromString("9b26d8c0-a8ed-440b-95b0-c4714a518bcc"),
            UUID.fromString("f8d1fbe4-7966-4334-8024-ff96c9330e15"),
        )
        private val CANDIDATE_CHANNELS = intArrayOf(29, 28, 30, 3)

        fun decodeSpatialMode(body: ByteArray): JabraSpatialMode {
            if (body.size == 3) {
                val media = body[1].toInt() and 0xFF
                val spatialOn = (media and 0x01) != 0
                val headTrackingOn = (media and 0x02) != 0
                return when {
                    spatialOn && headTrackingOn -> JabraSpatialMode.HEAD_TRACKING
                    spatialOn -> JabraSpatialMode.SPATIAL
                    else -> JabraSpatialMode.OFF
                }
            }
            if (body.size == 1) {
                return when (body[0].toInt() and 0xFF) {
                    4 -> JabraSpatialMode.HEAD_TRACKING
                    2, 3 -> JabraSpatialMode.SPATIAL
                    0 -> JabraSpatialMode.OFF
                    else -> JabraSpatialMode.UNKNOWN
                }
            }
            return JabraSpatialMode.UNKNOWN
        }

        fun encodeSpatialUpdate(current: ByteArray, desired: JabraSpatialMode): ByteArray {
            if (current.size == 3) {
                val callB = current[0].toInt() and 0xFF
                var mediaB = current[1].toInt() and 0xFF
                val dolbyB = current[2].toInt() and 0xFF
                mediaB = when (desired) {
                    JabraSpatialMode.HEAD_TRACKING -> (mediaB and 0x03.inv()) or 0x03
                    JabraSpatialMode.SPATIAL -> (mediaB and 0x03.inv()) or 0x01
                    JabraSpatialMode.OFF -> mediaB and 0x03.inv()
                    JabraSpatialMode.UNKNOWN -> mediaB
                }
                return byteArrayOf(callB.toByte(), mediaB.toByte(), dolbyB.toByte())
            }
            if (current.size == 1) {
                val m = when (desired) {
                    JabraSpatialMode.HEAD_TRACKING -> 4
                    JabraSpatialMode.SPATIAL -> 2
                    JabraSpatialMode.OFF -> 0
                    JabraSpatialMode.UNKNOWN -> current[0].toInt() and 0xFF
                }
                return byteArrayOf(m.toByte())
            }
            throw IllegalStateException("Unexpected 13/E4 payload length: ${current.size}")
        }

        fun toHex(bytes: ByteArray): String =
            bytes.joinToString(" ") { "%02x".format(it.toInt() and 0xFF) }
    }

    @SuppressLint("MissingPermission")
    private fun isDeviceConnected(device: BluetoothDevice): Boolean {
        val reflected = runCatching {
            device.javaClass.getMethod("isConnected").invoke(device) as? Boolean
        }.getOrNull()
        if (reflected != null) return reflected
        val adapter = btManager?.adapter ?: return false
        val a2dp = runCatching {
            adapter.getProfileConnectionState(BluetoothProfile.A2DP)
        }.getOrDefault(BluetoothProfile.STATE_DISCONNECTED)
        val headset = runCatching {
            adapter.getProfileConnectionState(BluetoothProfile.HEADSET)
        }.getOrDefault(BluetoothProfile.STATE_DISCONNECTED)
        return a2dp == BluetoothProfile.STATE_CONNECTED || headset == BluetoothProfile.STATE_CONNECTED
    }

    @SuppressLint("MissingPermission")
    private fun findBondedJabraDevice(): BluetoothDevice? {
        val adapter: BluetoothAdapter = btManager?.adapter ?: return null
        if (!adapter.isEnabled) return null
        val bonded = runCatching { adapter.bondedDevices }.getOrNull() ?: return null
        var best: BluetoothDevice? = null
        var bestType = BluetoothDevice.DEVICE_TYPE_UNKNOWN
        for (dev in bonded) {
            val name = runCatching { dev.name }.getOrNull() ?: continue
            if (!name.contains("jabra", ignoreCase = true)) continue
            val devType = runCatching { dev.type }.getOrDefault(BluetoothDevice.DEVICE_TYPE_UNKNOWN)
            val isClassicOrDual = devType != BluetoothDevice.DEVICE_TYPE_LE
            val isConnected = isDeviceConnected(dev)
            if (best == null || (isConnected && isClassicOrDual) || (isClassicOrDual && bestType == BluetoothDevice.DEVICE_TYPE_LE)) {
                best = dev
                bestType = devType
            }
        }
        return best
    }

    @SuppressLint("MissingPermission")
    private fun tryConnectChannel(device: BluetoothDevice, ch: Int, insecure: Boolean): BluetoothSocket? {
        var sock: BluetoothSocket? = null
        return try {
            val m = device.javaClass.getMethod(
                if (insecure) "createInsecureRfcommSocket" else "createRfcommSocket",
                Int::class.javaPrimitiveType,
            )
            sock = m.invoke(device, ch) as BluetoothSocket
            sock.connect()
            sock
        } catch (_: Throwable) {
            runCatching { sock?.close() }
            null
        }
    }

    @SuppressLint("MissingPermission")
    private fun tryConnectUuid(device: BluetoothDevice, uuid: UUID): BluetoothSocket? {
        var sock: BluetoothSocket? = null
        return try {
            sock = device.createInsecureRfcommSocketToServiceRecord(uuid)
            sock.connect()
            sock
        } catch (_: Throwable) {
            runCatching { sock?.close() }
            null
        }
    }

    @SuppressLint("MissingPermission")
    private fun openGnpSocket(device: BluetoothDevice): BluetoothSocket? {
        val devName = runCatching { device.name ?: "Jabra" }.getOrDefault("Jabra")
        val addr = runCatching { device.address }.getOrNull()
        val cached = addr?.let { endpointCache[it] }
        if (cached != null) {
            val cachedSock = when (cached) {
                is RfcommEndpoint.Channel -> tryConnectChannel(device, cached.channel, cached.insecure)
                is RfcommEndpoint.ServiceUuid -> tryConnectUuid(device, cached.uuid)
            }
            if (cachedSock != null) {
                Log.i(TAG, "Connected to $devName via cached endpoint $cached")
                return cachedSock
            }
            endpointCache.remove(addr)
        }
        for (ch in CANDIDATE_CHANNELS) {
            for (insecure in booleanArrayOf(true, false)) {
                val sock = tryConnectChannel(device, ch, insecure)
                if (sock != null) {
                    addr?.let { endpointCache[it] = RfcommEndpoint.Channel(ch, insecure) }
                    Log.i(TAG, "Connected to $devName on RFCOMM ch $ch (insecure=$insecure)")
                    return sock
                }
            }
        }
        for (uuid in CANDIDATE_UUIDS) {
            val sock = tryConnectUuid(device, uuid)
            if (sock != null) {
                addr?.let { endpointCache[it] = RfcommEndpoint.ServiceUuid(uuid) }
                Log.i(TAG, "Connected to $devName via SDP UUID $uuid")
                return sock
            }
        }
        return null
    }

    private fun nextSeq(): Int {
        seq = (seq + 1) and 0xFF
        if (seq == 0) seq = 1
        return seq
    }

    private fun sendAndRecv(
        out: OutputStream,
        input: InputStream,
        attr: Int,
        main: Int,
        payload: ByteArray,
        timeoutMs: Long = 2500L,
    ): ByteArray {
        val s = nextSeq()
        val total = 5 + payload.size
        val pkt = ByteArray(total)
        pkt[0] = DST_HEADSET.toByte()
        pkt[1] = SRC_HOST.toByte()
        pkt[2] = s.toByte()
        pkt[3] = ((attr shl 6) or total).toByte()
        pkt[4] = main.toByte()
        System.arraycopy(payload, 0, pkt, 5, payload.size)
        out.write(pkt)
        out.flush()

        val buf = ByteArrayOutputStream()
        val tmp = ByteArray(512)
        val deadline = System.currentTimeMillis() + timeoutMs
        val sub = if (payload.isNotEmpty()) payload[0].toInt() and 0xFF else -1

        while (System.currentTimeMillis() < deadline) {
            val avail = input.available()
            if (avail <= 0) {
                Thread.sleep(20L)
                continue
            }
            val n = input.read(tmp, 0, minOf(avail, tmp.size))
            if (n < 0) throw IOException("EOF on Jabra RFCOMM")
            buf.write(tmp, 0, n)
            val arr = buf.toByteArray()
            var pos = 0
            while (arr.size - pos >= 4) {
                val flen = arr[pos + 3].toInt() and 0x3F
                if (flen < 5) {
                    pos++
                    continue
                }
                if (arr.size - pos < flen) break
                val fattr = (arr[pos + 3].toInt() and 0xFF) ushr 6
                val fseq = arr[pos + 2].toInt() and 0xFF
                val fmain = arr[pos + 4].toInt() and 0xFF
                val fpay = arr.copyOfRange(pos + 5, pos + flen)
                pos += flen
                if (fattr == ATTR_REPLY) {
                    val matches = fseq == s ||
                        (fmain == main && (sub < 0 || (fpay.isNotEmpty() && (fpay[0].toInt() and 0xFF) == sub)))
                    if (matches) {
                        if (fmain == 0xFE || (fpay.size >= 2 && (fpay[0].toInt() and 0xFF) == 0xFE && (fpay[1].toInt() and 0xFF) == 0xFA)) {
                            throw IOException("Jabra earbuds rejected %02x/%02x: %s".format(main, sub, toHex(fpay)))
                        }
                        return fpay
                    }
                }
            }
            buf.reset()
            if (pos < arr.size) buf.write(arr, pos, arr.size - pos)
        }
        throw IOException("Timeout waiting for Jabra GNP %02x/%02x".format(main, sub))
    }

    private fun readCmd(out: OutputStream, input: InputStream, main: Int, sub: Int): ByteArray {
        val fpay = sendAndRecv(out, input, ATTR_READ, main, byteArrayOf(sub.toByte()))
        return if (fpay.size <= 1) ByteArray(0) else fpay.copyOfRange(1, fpay.size)
    }

    private fun writeCmd(out: OutputStream, input: InputStream, main: Int, sub: Int, body: ByteArray) {
        val payload = ByteArray(1 + body.size)
        payload[0] = sub.toByte()
        System.arraycopy(body, 0, payload, 1, body.size)
        sendAndRecv(out, input, ATTR_WRITE, main, payload)
    }

    @SuppressLint("MissingPermission")
    suspend fun refreshStatus(): JabraHeadsetStatus = withContext(Dispatchers.IO) {
        mutex.withLock {
            refreshStatusLocked()
        }
    }

    @SuppressLint("MissingPermission")
    private fun refreshStatusLocked(): JabraHeadsetStatus {
        val device = findBondedJabraDevice()
        if (device == null) {
            val empty = JabraHeadsetStatus(detected = false)
            _status.value = empty
            return empty
        }
        val devName = runCatching { device.name }.getOrNull() ?: "Jabra"
        _status.value = _status.value.copy(detected = true, deviceName = devName, busy = true, lastError = null)

        val sock = openGnpSocket(device)
        if (sock == null) {
            val disconnected = _status.value.copy(
                detected = true,
                connected = false,
                deviceName = devName,
                busy = false,
                lastError = "Earbuds not in range or sleeping",
            )
            _status.value = disconnected
            return disconnected
        }
        return try {
            val input = sock.inputStream
            val out = sock.outputStream
            val pid = runCatching {
                val b = readCmd(out, input, MAIN_IDENT, SUB_PID)
                if (b.size >= 2) (b[0].toInt() and 0xFF) or ((b[1].toInt() and 0xFF) shl 8) else null
            }.getOrNull()
            val fw = runCatching {
                val b = readCmd(out, input, MAIN_IDENT, SUB_VERSION)
                if (b.size > 1) {
                    val len = minOf(b[0].toInt() and 0xFF, b.size - 1)
                    String(b, 1, len, Charsets.US_ASCII)
                } else {
                    null
                }
            }.getOrNull()
            val cur = readCmd(out, input, MAIN_CONFIG, SUB_SPATIAL)
            val mode = decodeSpatialMode(cur)
            val updated = JabraHeadsetStatus(
                detected = true,
                connected = true,
                deviceName = devName,
                firmware = fw,
                productId = pid,
                mode = mode,
                rawHex = toHex(cur),
                busy = false,
                autoPausedForTranslation = savedModeBeforeTranslation != null,
            )
            Log.i(TAG, "Jabra status: $devName fw=$fw pid=$pid 13/E4=${updated.rawHex} mode=${mode.label}")
            _status.value = updated
            updated
        } catch (t: Throwable) {
            val failed = _status.value.copy(
                detected = true,
                connected = false,
                deviceName = devName,
                busy = false,
                lastError = t.message ?: "GNP read failed",
            )
            _status.value = failed
            failed
        } finally {
            runCatching { sock.close() }
        }
    }

    @SuppressLint("MissingPermission")
    suspend fun setSpatialMode(desired: JabraSpatialMode, clearSaved: Boolean = true): JabraHeadsetStatus =
        withContext(Dispatchers.IO) {
            if (clearSaved) desiredPausedForTranslation = false
            mutex.withLock {
                setSpatialModeLocked(desired, clearSaved)
            }
        }

    @SuppressLint("MissingPermission")
    private fun setSpatialModeLocked(desired: JabraSpatialMode, clearSaved: Boolean): JabraHeadsetStatus {
        val device = findBondedJabraDevice()
        if (device == null) {
            val empty = JabraHeadsetStatus(detected = false)
            _status.value = empty
            return empty
        }
        val devName = runCatching { device.name }.getOrNull() ?: "Jabra"
        _status.value = _status.value.copy(detected = true, deviceName = devName, busy = true, lastError = null)

        val sock = openGnpSocket(device)
        if (sock == null) {
            val failed = _status.value.copy(
                detected = true,
                connected = false,
                deviceName = devName,
                busy = false,
                lastError = "Could not connect to Jabra RFCOMM",
            )
            _status.value = failed
            return failed
        }
        return try {
            val input = sock.inputStream
            val out = sock.outputStream
            val cur = readCmd(out, input, MAIN_CONFIG, SUB_SPATIAL)
            val next = encodeSpatialUpdate(cur, desired)
            writeCmd(out, input, MAIN_CONFIG, SUB_SPATIAL, next)
            Thread.sleep(250L)
            val after = readCmd(out, input, MAIN_CONFIG, SUB_SPATIAL)
            val verifiedMode = decodeSpatialMode(after)
            if (clearSaved) savedModeBeforeTranslation = null
            val updated = _status.value.copy(
                detected = true,
                connected = true,
                deviceName = devName,
                mode = verifiedMode,
                rawHex = toHex(after),
                busy = false,
                lastError = null,
                autoPausedForTranslation = savedModeBeforeTranslation != null,
            )
            Log.i(TAG, "Jabra 13/E4 updated: ${toHex(cur)} -> ${toHex(next)}, verified=${toHex(after)} (${verifiedMode.label})")
            _status.value = updated
            updated
        } catch (t: Throwable) {
            val failed = _status.value.copy(
                busy = false,
                lastError = t.message ?: "GNP write failed",
            )
            _status.value = failed
            failed
        } finally {
            runCatching { sock.close() }
        }
    }

    @SuppressLint("MissingPermission")
    suspend fun pauseOnBudSpatialForTranslation() = withContext(Dispatchers.IO) {
        desiredPausedForTranslation = true
        mutex.withLock {
            if (!desiredPausedForTranslation) return@withLock
            if (savedModeBeforeTranslation != null) return@withLock
            val device = findBondedJabraDevice() ?: return@withLock
            if (!isDeviceConnected(device)) return@withLock
            val current = refreshStatusLocked()
            if (!desiredPausedForTranslation) return@withLock
            if (current.connected && (current.mode == JabraSpatialMode.HEAD_TRACKING || current.mode == JabraSpatialMode.SPATIAL)) {
                val res = setSpatialModeLocked(JabraSpatialMode.OFF, clearSaved = false)
                if (res.connected && res.lastError == null && res.mode == JabraSpatialMode.OFF) {
                    savedModeBeforeTranslation = current.mode
                    _status.value = res.copy(autoPausedForTranslation = true)
                    Log.i(TAG, "Auto-paused Jabra on-bud ${current.mode.label} for clean binaural translation")
                    if (!desiredPausedForTranslation) {
                        val restored = setSpatialModeLocked(current.mode, clearSaved = false)
                        if (restored.connected && restored.lastError == null) {
                            savedModeBeforeTranslation = null
                            _status.value = restored.copy(autoPausedForTranslation = false)
                        }
                    }
                }
            }
        }
    }

    @SuppressLint("MissingPermission")
    suspend fun restoreOnBudSpatialAfterTranslation() = withContext(Dispatchers.IO) {
        desiredPausedForTranslation = false
        mutex.withLock {
            if (desiredPausedForTranslation) return@withLock
            val toRestore = savedModeBeforeTranslation ?: return@withLock
            val device = findBondedJabraDevice() ?: return@withLock
            if (!isDeviceConnected(device)) return@withLock
            val res = setSpatialModeLocked(toRestore, clearSaved = false)
            if (res.connected && res.lastError == null) {
                savedModeBeforeTranslation = null
                _status.value = res.copy(autoPausedForTranslation = false)
                Log.i(TAG, "Restored Jabra on-bud ${toRestore.label} after translation paused")
            }
        }
    }
}
