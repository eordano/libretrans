package com.libretrans.audio

import android.Manifest
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.content.pm.ServiceInfo
import android.os.Build
import android.os.IBinder
import android.util.Log
import androidx.core.app.NotificationCompat
import androidx.core.content.ContextCompat
import com.libretrans.MainActivity
import com.libretrans.R
import kotlinx.coroutines.flow.MutableSharedFlow
import kotlinx.coroutines.flow.SharedFlow
import kotlinx.coroutines.flow.asSharedFlow

class InterpreterForegroundService : Service() {
    companion object {
        const val CHANNEL_ID = "libretrans_live_interpreter"
        const val NOTIFICATION_ID = 1327
        const val ACTION_START = "com.libretrans.action.START"
        const val ACTION_STOP = "com.libretrans.action.STOP"
        const val ACTION_TOGGLE_PAUSE = "com.libretrans.action.TOGGLE_PAUSE"
        const val ACTION_REPLY_ALOUD = "com.libretrans.action.REPLY_ALOUD"
        const val EXTRA_STATUS_TEXT = "extra_status_text"
        const val EXTRA_LANG_PAIR = "extra_lang_pair"

        private val _controlEvents = MutableSharedFlow<String>(extraBufferCapacity = 8)
        val controlEvents: SharedFlow<String> = _controlEvents.asSharedFlow()

        fun start(context: Context, statusText: String, langPair: String) {
            val intent = Intent(context, InterpreterForegroundService::class.java).apply {
                action = ACTION_START
                putExtra(EXTRA_STATUS_TEXT, statusText)
                putExtra(EXTRA_LANG_PAIR, langPair)
            }
            runCatching { context.startForegroundService(intent) }
                .onFailure { Log.w("LibreTransFgs", "startForegroundService rejected: ${it.message}") }
        }

        fun stop(context: Context) {
            runCatching { context.stopService(Intent(context, InterpreterForegroundService::class.java)) }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        ensureChannel()
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        when (intent?.action) {
            ACTION_STOP -> {
                stopForeground(STOP_FOREGROUND_REMOVE)
                stopSelf()
                return START_NOT_STICKY
            }

            ACTION_TOGGLE_PAUSE -> {
                _controlEvents.tryEmit(ACTION_TOGGLE_PAUSE)
                return START_NOT_STICKY
            }

            ACTION_REPLY_ALOUD -> {
                _controlEvents.tryEmit(ACTION_REPLY_ALOUD)
                return START_NOT_STICKY
            }
        }

        val statusText = intent?.getStringExtra(EXTRA_STATUS_TEXT) ?: "Listening · A2DP Asymmetric"
        val langPair = intent?.getStringExtra(EXTRA_LANG_PAIR) ?: "French ⇄ English"
        val notification = buildNotification(langPair, statusText)

        val hasMicPermission = ContextCompat.checkSelfPermission(
            this,
            Manifest.permission.RECORD_AUDIO,
        ) == PackageManager.PERMISSION_GRANTED

        try {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                val serviceType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && hasMicPermission) {
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MICROPHONE or
                        ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK
                } else {
                    ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PLAYBACK
                }
                startForeground(NOTIFICATION_ID, notification, serviceType)
            } else {
                startForeground(NOTIFICATION_ID, notification)
            }
        } catch (e: Exception) {
            Log.w("LibreTransFgs", "startForeground failed: ${e.message}")
            stopSelf()
        }
        return START_NOT_STICKY
    }

    private fun ensureChannel() {
        val manager = getSystemService(NotificationManager::class.java)
        val channel = NotificationChannel(
            CHANNEL_ID,
            getString(R.string.channel_interpreter_name),
            NotificationManager.IMPORTANCE_LOW,
        ).apply {
            description = getString(R.string.channel_interpreter_desc)
            setShowBadge(false)
        }
        manager?.createNotificationChannel(channel)
    }

    private fun buildNotification(langPair: String, statusText: String): Notification {
        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val pauseIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, InterpreterForegroundService::class.java).setAction(ACTION_TOGGLE_PAUSE),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )
        val replyIntent = PendingIntent.getService(
            this,
            2,
            Intent(this, InterpreterForegroundService::class.java).setAction(ACTION_REPLY_ALOUD),
            PendingIntent.FLAG_UPDATE_CURRENT or PendingIntent.FLAG_IMMUTABLE,
        )

        return NotificationCompat.Builder(this, CHANNEL_ID)
            .setSmallIcon(android.R.drawable.ic_btn_speak_now)
            .setContentTitle("libretrans · $langPair")
            .setContentText(statusText)
            .setOngoing(true)
            .setSilent(true)
            .setContentIntent(openIntent)
            .addAction(0, "Pause / Resume", pauseIntent)
            .addAction(0, "Reply Aloud", replyIntent)
            .build()
    }
}
