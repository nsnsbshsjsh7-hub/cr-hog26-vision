package com.crhog26.vision

import android.annotation.SuppressLint
import android.app.Activity
import android.app.Notification
import android.app.NotificationChannel
import android.app.NotificationManager
import android.app.PendingIntent
import android.app.Service
import android.content.Context
import android.content.Intent
import android.content.pm.ServiceInfo
import android.graphics.Bitmap
import android.graphics.Color
import android.graphics.PixelFormat
import android.graphics.Typeface
import android.hardware.display.DisplayManager
import android.hardware.display.VirtualDisplay
import android.media.ImageReader
import android.media.projection.MediaProjection
import android.media.projection.MediaProjectionManager
import android.os.Build
import android.os.Handler
import android.os.HandlerThread
import android.os.IBinder
import android.os.Looper
import android.os.SystemClock
import android.util.DisplayMetrics
import android.view.Gravity
import android.view.MotionEvent
import android.view.View
import android.view.WindowManager
import android.widget.Button
import android.widget.LinearLayout
import android.widget.TextView
import androidx.core.app.NotificationCompat
import androidx.core.app.ServiceCompat
import kotlinx.coroutines.CoroutineScope
import kotlinx.coroutines.Job
import kotlinx.coroutines.SupervisorJob
import kotlinx.coroutines.asCoroutineDispatcher
import kotlinx.coroutines.cancel
import kotlinx.coroutines.delay
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import java.util.concurrent.Executors
import kotlin.math.abs
import kotlin.math.max
import kotlin.random.Random

/**
 * Foreground MediaProjection service v2.0:
 *  - High-speed XNNPACK ONNX VisionEngine -> 1-frame UnitTracker -> OpponentTracker -> ProUtilityBrain
 *  - 3-frame battle-exit debounce (spell flashes never reset match memory!)
 *  - Optimistic elixir debit & snappy 162ms tap deployment
 *  - Compact draggable top-bar floating HUD showing XNNPACK status, latency ms, hand, enemies & tower HP
 */
class BotService : Service() {

    companion object {
        const val ACTION_START = "com.crhog26.vision.ACTION_START"
        const val ACTION_STOP = "com.crhog26.vision.ACTION_STOP"
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_DATA = "projection_data"
        private const val NOTIF_CHANNEL_ID = "cr_hog26_vision_channel"
        private const val NOTIF_ID = 2601

        @Volatile
        var isRunningService: Boolean = false
            private set
    }

    private lateinit var windowManager: WindowManager
    private val mainHandler = Handler(Looper.getMainLooper())
    private val inferenceExecutor = Executors.newSingleThreadExecutor()
    private val serviceScope = CoroutineScope(SupervisorJob() + inferenceExecutor.asCoroutineDispatcher())

    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null
    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null
    private var visionEngine: VisionEngine? = null
    private var loopJob: Job? = null

    private val tracker = UnitTracker()
    private val oppTracker = OpponentTracker()
    private val brain = ProUtilityBrain()

    private var realW = 900
    private var realH = 2000
    private var capW = 450
    private var capH = 1000
    private var densityDpi = 320

    private var rawBitmap: Bitmap? = null
    private var framePixels: IntArray = IntArray(0)
    private var hasFrame = false

    private var hudView: View? = null
    private var tvStatus: TextView? = null
    private var tvTelemetry: TextView? = null
    private var btnStartStop: Button? = null
    private var btnAuto: Button? = null

    @Volatile
    private var botActive = false

    @Volatile
    private var autoLobby = false

    @Volatile
    private var modelsReady = false

    private val projectionCallback = object : MediaProjection.Callback() {
        override fun onStop() {
            mainHandler.post { stopEverything() }
        }
    }

    override fun onBind(intent: Intent?): IBinder? = null

    override fun onCreate() {
        super.onCreate()
        windowManager = getSystemService(Context.WINDOW_SERVICE) as WindowManager
    }

    override fun onStartCommand(intent: Intent?, flags: Int, startId: Int): Int {
        if (intent?.action == ACTION_STOP) {
            stopEverything()
            return START_NOT_STICKY
        }

        // Android 14+ (API 34): startForeground MUST run before getMediaProjection!
        startForegroundCompat()

        val resultCode = intent?.getIntExtra(EXTRA_RESULT_CODE, Activity.RESULT_CANCELED)
            ?: Activity.RESULT_CANCELED
        val data: Intent? = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            intent?.getParcelableExtra(EXTRA_DATA, Intent::class.java)
        } else {
            @Suppress("DEPRECATION")
            intent?.getParcelableExtra(EXTRA_DATA)
        }

        if (resultCode != Activity.RESULT_OK || data == null) {
            stopEverything()
            return START_NOT_STICKY
        }

        isRunningService = true
        resolveDisplayMetrics()
        showFloatingHud()

        if (!initMediaProjection(resultCode, data)) {
            updateHud("خطأ في تصوير الشاشة", "أعد التشغيل واختر الشاشة بالكامل")
            return START_NOT_STICKY
        }

        startVisionLoop()
        return START_NOT_STICKY
    }

    private fun startForegroundCompat() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                NOTIF_CHANNEL_ID,
                "CR Pro Vision Engine v2",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "On-device XNNPACK ONNX Computer Vision engine for Clash Royale"
            }
            val nm = getSystemService(NotificationManager::class.java)
            nm.createNotificationChannel(ch)
        }

        val openIntent = PendingIntent.getActivity(
            this,
            0,
            Intent(this, MainActivity::class.java),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )
        val stopIntent = PendingIntent.getService(
            this,
            1,
            Intent(this, BotService::class.java).setAction(ACTION_STOP),
            PendingIntent.FLAG_IMMUTABLE or PendingIntent.FLAG_UPDATE_CURRENT
        )

        val notif: Notification = NotificationCompat.Builder(this, NOTIF_CHANNEL_ID)
            .setSmallIcon(R.drawable.ic_launcher_fg)
            .setContentTitle("CR Pro Vision v2 (XNNPACK ONNX)")
            .setContentText("محرك الرؤية والاحتراف جاهز فوق كلاش رويال")
            .setOngoing(true)
            .setContentIntent(openIntent)
            .addAction(0, "إيقاف", stopIntent)
            .build()

        val fgType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            ServiceInfo.FOREGROUND_SERVICE_TYPE_MEDIA_PROJECTION
        } else {
            0
        }
        ServiceCompat.startForeground(this, NOTIF_ID, notif, fgType)
    }

    private fun resolveDisplayMetrics() {
        val dm = DisplayMetrics()
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
            val bounds = windowManager.maximumWindowMetrics.bounds
            realW = bounds.width()
            realH = bounds.height()
            densityDpi = resources.configuration.densityDpi
        } else {
            @Suppress("DEPRECATION")
            windowManager.defaultDisplay.getRealMetrics(dm)
            realW = dm.widthPixels
            realH = dm.heightPixels
            densityDpi = dm.densityDpi
        }
        if (realW > realH) {
            val t = realW
            realW = realH
            realH = t
        }
        capW = max(360, (realW / 2) and -2)
        capH = max(640, (realH / 2) and -2)
        framePixels = IntArray(capW * capH)
    }

    private fun initMediaProjection(resultCode: Int, data: Intent): Boolean {
        return try {
            cleanupCapture()
            val thread = HandlerThread("CRCaptureThread").apply { start() }
            captureThread = thread
            val handler = Handler(thread.looper)
            captureHandler = handler

            val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
            val mp = mpm.getMediaProjection(resultCode, data) ?: return false
            mediaProjection = mp

            // Android 14+ (API 34): registerCallback MUST be called BEFORE createVirtualDisplay!
            mp.registerCallback(projectionCallback, handler)

            val reader = ImageReader.newInstance(capW, capH, PixelFormat.RGBA_8888, 2)
            imageReader = reader

            virtualDisplay = mp.createVirtualDisplay(
                "CRProVisionV2",
                capW,
                capH,
                densityDpi,
                DisplayManager.VIRTUAL_DISPLAY_FLAG_AUTO_MIRROR,
                reader.surface,
                null,
                handler
            )
            true
        } catch (e: Exception) {
            updateHud("MediaProjection Err", e.message?.take(36) ?: "Unknown")
            false
        }
    }

    private fun startVisionLoop() {
        loopJob?.cancel()
        loopJob = serviceScope.launch {
            updateHud("تحميل ONNX + XNNPACK...", "تجهيز 5 نماذج + قاعدة 122 بطاقة")
            try {
                if (visionEngine == null) {
                    visionEngine = VisionEngine(applicationContext)
                }
                modelsReady = true
                val ep = if (visionEngine?.xnnpackActive == true) "XNNPACK ⚡" else "CPU"
                updateHud("v2 Pro جاهز ($ep) ✓", "افتح كلاش رويال واضغط Start")
            } catch (e: Throwable) {
                updateHud("خطأ تحميل ONNX", e.message?.take(40) ?: "Error")
                return@launch
            }

            var nonBattleStreak = 0
            var lastStaticReprocessMs = 0L

            while (isActive) {
                if (!botActive) {
                    delay(180L)
                    continue
                }

                if (!BotAccessibilityService.isConnected()) {
                    updateHud("تسهيل الاستخدام مطفأ!", "فعّل CR Hog 2.6 من الإعدادات")
                    delay(800L)
                    continue
                }

                val gotNew = grabLatestFrame()
                val nowMs = SystemClock.elapsedRealtime()
                if (!gotNew) {
                    if (!hasFrame || (nowMs - lastStaticReprocessMs) < 400L) {
                        delay(35L)
                        continue
                    }
                }
                lastStaticReprocessMs = nowMs

                val ve = visionEngine ?: break
                val st = try {
                    ve.parse(framePixels, capW, capH, oppTracker)
                } catch (e: Throwable) {
                    updateHud("Vision Err", e.message?.take(36) ?: "parse failed")
                    delay(300L)
                    continue
                }

                val nowSec = nowMs / 1000.0
                if (st.inBattle) {
                    nonBattleStreak = 0
                    val (allies, enemies) = tracker.update(st.allies, st.enemies, nowSec)
                    oppTracker.update(enemies, nowSec)
                    val act = brain.decide(st, allies, enemies, oppTracker, nowSec)

                    val handStr = st.hand.joinToString(",") { GameConstants.shortCardName(it) }
                    val epTag = if (st.xnnpackActive) "X" else "C"
                    val topEn = enemies.minByOrNull { it.y }
                    val enStr = if (topEn != null) {
                        "${GameConstants.shortCardName(topEn.unit)}(${"%.0f".format(topEn.x)},${"%.0f".format(topEn.y)})"
                    } else {
                        "0"
                    }
                    updateHud(
                        "E:${st.elixir} $epTag | ${act.reason} (${st.inferenceMs}ms)",
                        "[$handStr] En:${enemies.size}:$enStr HP:${st.enemyHp[0]}/${st.enemyHp[1]}"
                    )

                    if (act.action == "play" && act.slot in 0..3) {
                        val (cxPct, cyPct) = GameConstants.cardSlotCenterPct(act.slot, st.tall)
                        val cardX = (realW * cxPct / 100f + Random.nextInt(-5, 6)).coerceIn(10f, realW - 10f)
                        val cardY = (realH * cyPct / 100f + Random.nextInt(-5, 6)).coerceIn(10f, realH - 10f)

                        // Exact calibrated playable Y clamp (9:20 bridge = 43.2%, pocket = 34.5%, spells = 13%)
                        val targetLane = if (act.xPct < 50f) 0 else 1
                        val pocketOpen = st.enemyHp[targetLane] == 0
                        val minYPct = when {
                            act.isSpell || act.isDeployAnywhere -> 13.0f
                            pocketOpen -> if (st.tall) 34.0f else 36.0f
                            else -> if (st.tall) 43.2f else 45.5f
                        }
                        val maxYPct = if (st.tall) 71.0f else 76.0f
                        val clampedYPct = act.yPct.coerceIn(minYPct, maxYPct)

                        val targetX = (realW * act.xPct / 100f + Random.nextInt(-4, 5))
                            .coerceIn(realW * 0.04f, realW * 0.96f)
                        val targetY = (realH * clampedYPct / 100f + Random.nextInt(-4, 5))
                            .coerceIn(realH * (minYPct / 100f), realH * (maxYPct / 100f))

                        BotAccessibilityService.instance?.tapCardAndDeploy(cardX, cardY, targetX, targetY)
                        ve.noteCardPlayed(act.slot, CardDb.cost(act.card))
                        delay(if (act.fastFollowup) 60L else 90L)
                    } else {
                        // Zero-lag reflex cadence when enemy is on our half!
                        val hasCloseThreat = enemies.any { it.y <= 16.5f }
                        delay(if (hasCloseThreat) 12L else 35L)
                    }
                } else {
                    nonBattleStreak++
                    // 3-frame debounce prevents mid-battle spell flashes from resetting memory!
                    if (nonBattleStreak >= 3) {
                        tracker.reset()
                        oppTracker.reset()
                        brain.reset()
                        ve.resetBattleState()
                    }
                    if (autoLobby && nonBattleStreak >= 4) {
                        val btn = ve.findLobbyButton(framePixels, capW, capH)
                        if (btn != null) {
                            val tx = (realW * btn.xPct / 100f).coerceIn(20f, realW - 20f)
                            val ty = (realH * btn.yPct / 100f).coerceIn(20f, realH - 20f)
                            updateHud("Auto: ${btn.label} (${st.inferenceMs}ms)", "نقر تلقائي للبدء...")
                            BotAccessibilityService.instance?.tap(tx, ty, 60L)
                            nonBattleStreak = 0
                            delay(2000L)
                            continue
                        }
                    }
                    updateHud("Lobby ($nonBattleStreak) | ${st.inferenceMs}ms", "في انتظار المعركة...")
                    delay(300L)
                }
            }
        }
    }

    private fun grabLatestFrame(): Boolean {
        val reader = imageReader ?: return false
        val image = try {
            reader.acquireLatestImage()
        } catch (_: Exception) {
            null
        } ?: return false

        return try {
            val plane = image.planes[0]
            val buffer = plane.buffer
            val pixelStride = plane.pixelStride
            val rowStride = plane.rowStride
            val rowPadding = rowStride - pixelStride * capW
            val bmpW = capW + rowPadding / pixelStride

            var bmp = rawBitmap
            if (bmp == null || bmp.width != bmpW || bmp.height != capH) {
                bmp?.recycle()
                bmp = Bitmap.createBitmap(bmpW, capH, Bitmap.Config.ARGB_8888)
                rawBitmap = bmp
            }
            buffer.rewind()
            bmp.copyPixelsFromBuffer(buffer)
            bmp.getPixels(framePixels, 0, capW, 0, 0, capW, capH)
            hasFrame = true
            true
        } catch (_: Exception) {
            false
        } finally {
            image.close()
        }
    }

    @SuppressLint("ClickableViewAccessibility")
    private fun showFloatingHud() {
        mainHandler.post {
            if (hudView != null) return@post
            val dp = resources.displayMetrics.density
            fun Int.dpPx(): Int = (this * dp).toInt()

            val root = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                setBackgroundResource(R.drawable.hud_bg)
                setPadding(8.dpPx(), 4.dpPx(), 8.dpPx(), 4.dpPx())
            }

            val statusTv = TextView(this).apply {
                text = "CR Pro v2 XNNPACK..."
                setTextColor(Color.WHITE)
                textSize = 10.5f
                typeface = Typeface.DEFAULT_BOLD
                maxLines = 1
            }
            val teleTv = TextView(this).apply {
                text = "122-Card Utility AI"
                setTextColor(Color.parseColor("#93C5FD"))
                textSize = 9.0f
                maxLines = 1
            }

            val btnRow = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                setPadding(0, 3.dpPx(), 0, 0)
            }

            fun makeBtn(label: String, bgHex: String, widthDp: Int): Button = Button(this).apply {
                text = label
                textSize = 10f
                setTextColor(Color.WHITE)
                setBackgroundColor(Color.parseColor(bgHex))
                setPadding(2, 0, 2, 0)
                minHeight = 0
                minimumHeight = 0
                minWidth = 0
                minimumWidth = 0
                layoutParams = LinearLayout.LayoutParams(widthDp.dpPx(), 25.dpPx()).apply {
                    marginEnd = 5.dpPx()
                }
            }

            val startBtn = makeBtn("Start", "#16A34A", 56).apply {
                setOnClickListener {
                    if (!modelsReady) {
                        updateHud("انتظر ثانية...", "جاري تجهيز XNNPACK ONNX")
                        return@setOnClickListener
                    }
                    botActive = !botActive
                    text = if (botActive) "Stop" else "Start"
                    setBackgroundColor(Color.parseColor(if (botActive) "#DC2626" else "#16A34A"))
                    if (!botActive) {
                        tracker.reset()
                        oppTracker.reset()
                        brain.reset()
                        updateHud("متوقف مؤقتاً", "اضغط Start للاستئناف")
                    } else {
                        updateHud("v2 Pro يعمل الآن ⚡", "مراقبة الساحة...")
                    }
                }
            }

            val autoBtn = makeBtn("Auto:0", "#334155", 58).apply {
                setOnClickListener {
                    autoLobby = !autoLobby
                    text = if (autoLobby) "Auto:1" else "Auto:0"
                    setBackgroundColor(Color.parseColor(if (autoLobby) "#D97706" else "#334155"))
                }
            }

            val closeBtn = makeBtn("X", "#7F1D1D", 32).apply {
                setOnClickListener { stopEverything() }
            }

            btnRow.addView(startBtn)
            btnRow.addView(autoBtn)
            btnRow.addView(closeBtn)

            root.addView(statusTv)
            root.addView(teleTv)
            root.addView(btnRow)

            val overlayType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
            } else {
                @Suppress("DEPRECATION")
                WindowManager.LayoutParams.TYPE_PHONE
            }

            // Positioned at very top strip (y = 3dp) so it NEVER blocks arena, towers, or hand!
            val params = WindowManager.LayoutParams(
                WindowManager.LayoutParams.WRAP_CONTENT,
                WindowManager.LayoutParams.WRAP_CONTENT,
                overlayType,
                WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                    WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                PixelFormat.TRANSLUCENT
            ).apply {
                gravity = Gravity.TOP or Gravity.START
                x = 8.dpPx()
                y = 3.dpPx()
            }

            var initX = 0
            var initY = 0
            var touchX = 0f
            var touchY = 0f
            root.setOnTouchListener { _, event ->
                when (event.action) {
                    MotionEvent.ACTION_DOWN -> {
                        initX = params.x
                        initY = params.y
                        touchX = event.rawX
                        touchY = event.rawY
                        true
                    }
                    MotionEvent.ACTION_MOVE -> {
                        val dx = (event.rawX - touchX).toInt()
                        val dy = (event.rawY - touchY).toInt()
                        if (abs(dx) > 4 || abs(dy) > 4) {
                            params.x = initX + dx
                            params.y = initY + dy
                            runCatching { windowManager.updateViewLayout(root, params) }
                        }
                        true
                    }
                    else -> false
                }
            }

            runCatching {
                windowManager.addView(root, params)
                hudView = root
                tvStatus = statusTv
                tvTelemetry = teleTv
                btnStartStop = startBtn
                btnAuto = autoBtn
            }
        }
    }

    private fun updateHud(line1: String, line2: String) {
        mainHandler.post {
            tvStatus?.text = line1
            tvTelemetry?.text = line2
        }
    }

    private fun cleanupCapture() {
        runCatching { virtualDisplay?.release() }
        virtualDisplay = null
        runCatching { imageReader?.close() }
        imageReader = null
        runCatching { mediaProjection?.unregisterCallback(projectionCallback) }
        runCatching { mediaProjection?.stop() }
        mediaProjection = null
        runCatching { captureThread?.quitSafely() }
        captureThread = null
        captureHandler = null
        runCatching { rawBitmap?.recycle() }
        rawBitmap = null
    }

    private fun stopEverything() {
        botActive = false
        isRunningService = false
        loopJob?.cancel()
        loopJob = null
        cleanupCapture()
        mainHandler.post {
            hudView?.let { v -> runCatching { windowManager.removeView(v) } }
            hudView = null
            tvStatus = null
            tvTelemetry = null
            btnStartStop = null
            btnAuto = null
        }
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        botActive = false
        isRunningService = false
        loopJob?.cancel()
        cleanupCapture()
        hudView?.let { v -> runCatching { windowManager.removeView(v) } }
        hudView = null
        visionEngine?.close()
        visionEngine = null
        serviceScope.cancel()
        inferenceExecutor.shutdown()
        super.onDestroy()
    }
}
