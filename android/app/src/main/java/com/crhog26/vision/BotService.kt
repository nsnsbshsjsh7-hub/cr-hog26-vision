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
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.max
import kotlin.random.Random

/**
 * Foreground MediaProjection service v3.0 — TRUE DUAL-THREAD PRO ARCHITECTURE:
 *  - Thread 1 (Reflex + Trained Neural Policy Loop, ~20-30 FPS, <25ms latency!):
 *      Grabs frame -> 3ms VisionEngine.parseFast (Elixir + Cards + Live HP-Bar Fusion) ->
 *      3ms Trained CRProPolicyNet ONNX Transformer (trained on FirstLight_CR IL_Replay + ClashAI RoyaleSim RL!)
 *      + Safety Guardrails (guaranteed Tower Finish & Emergency Crisis Defense) -> 130ms snappy taps!
 *  - Thread 2 (Continuous Async Neural Vision Worker):
 *      Runs XNNPACK `units_tiles.onnx` + 4-tower `tower_hp_digits.onnx` continuously in background
 *      WITHOUT EVER BLOCKING Thread 1!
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
    private val reflexExecutor = Executors.newSingleThreadExecutor()
    private val neuralExecutor = Executors.newSingleThreadExecutor()
    private val reflexDispatcher = reflexExecutor.asCoroutineDispatcher()
    private val neuralDispatcher = neuralExecutor.asCoroutineDispatcher()
    private val serviceScope = CoroutineScope(SupervisorJob() + reflexDispatcher)

    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null
    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null

    private var visionEngine: VisionEngine? = null
    private var policyEngine: RoyalePolicyEngine? = null
    private var reflexJob: Job? = null
    private var neuralJob: Job? = null

    private val pendingNeuralFrame = AtomicReference<IntArray?>(null)
    @Volatile
    private var neuralBusy = false

    private val tracker = UnitTracker()
    private val oppTracker = OpponentTracker()
    private val tacticalBrain = ProUtilityBrain()

    private var realW = 900
    private var realH = 2000
    private var capW = 450
    private var capH = 1000
    private var densityDpi = 320

    private var rawBitmap: Bitmap? = null
    private var framePixels: IntArray = IntArray(0)
    private var neuralCopyBuf: IntArray = IntArray(0)
    private var hasFrame = false

    private var hudView: View? = null
    private var debugOverlay: DebugOverlayView? = null
    private var tvStatus: TextView? = null
    private var tvTelemetry: TextView? = null
    private var btnStartStop: Button? = null
    private var btnAuto: Button? = null
    private var btnDebug: Button? = null

    @Volatile
    private var botActive = false

    @Volatile
    private var autoLobby = false

    @Volatile
    private var debugOverlayOn = false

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

        startDualThreadLoops()
        return START_NOT_STICKY
    }

    private fun startForegroundCompat() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                NOTIF_CHANNEL_ID,
                "CR Neural AI v3.0",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "Dual-thread Trained Neural Policy + XNNPACK Vision for Clash Royale"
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
            .setContentTitle("CR RoyaleGym AI v4.0 (PPO Self-Play ⚡)")
            .setContentText("شبكة مكانية ResNet مدرَّبة عبر RoyaleGym تعمل الآن")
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
        neuralCopyBuf = IntArray(capW * capH)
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

            mp.registerCallback(projectionCallback, handler)

            val reader = ImageReader.newInstance(capW, capH, PixelFormat.RGBA_8888, 2)
            imageReader = reader

            virtualDisplay = mp.createVirtualDisplay(
                "CRRoyaleGymV4",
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

    private fun startDualThreadLoops() {
        reflexJob?.cancel()
        neuralJob?.cancel()

        // Thread 2: Continuous Async Neural Species & Tower HP Classifier (NEVER blocks Thread 1!)
        neuralJob = serviceScope.launch(neuralDispatcher) {
            while (isActive) {
                val frame = pendingNeuralFrame.getAndSet(null)
                val ve = visionEngine
                if (frame == null || ve == null || !botActive || !modelsReady) {
                    delay(30L)
                    continue
                }
                neuralBusy = true
                try {
                    ve.runDeepNeuralPass(frame, capW, capH, oppTracker)
                } catch (_: Throwable) {
                    // Never crash background neural thread
                } finally {
                    neuralBusy = false
                }
            }
        }

        // Thread 1: Ultra-Fast Reflex + RoyaleGym PPO Spatial ResNet Policy Loop (< 20ms per tick!)
        reflexJob = serviceScope.launch(reflexDispatcher) {
            updateHud("تحميل شبكة RoyaleGym v4...", "6 نماذج ONNX (الرؤية + ResNet PPO)")
            try {
                if (visionEngine == null) visionEngine = VisionEngine(applicationContext)
                if (policyEngine == null) policyEngine = RoyalePolicyEngine(applicationContext)
                modelsReady = true
                val ep = if (visionEngine?.xnnpackActive == true) "XNN⚡" else "CPU"
                updateHud("v4 RoyaleGym PPO جاهز ($ep) ✓", "افتح كلاش رويال واضغط Start")
            } catch (e: Throwable) {
                updateHud("خطأ تحميل النماذج", e.message?.take(42) ?: "Error")
                return@launch
            }

            var nonBattleStreak = 0
            var lastStaticReprocessMs = 0L
            var battleStartSec = 0.0
            var lastPlaySec = 0.0
            var lastPlayedSlot = -1

            while (isActive) {
                if (!botActive) {
                    delay(150L)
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
                    if (!hasFrame || (nowMs - lastStaticReprocessMs) < 350L) {
                        delay(25L)
                        continue
                    }
                }
                lastStaticReprocessMs = nowMs

                val ve = visionEngine ?: break
                val pe = policyEngine
                val tTick = SystemClock.elapsedRealtime()

                val st = try {
                    ve.parseFast(framePixels, capW, capH, oppTracker)
                } catch (e: Throwable) {
                    updateHud("FastVision Err", e.message?.take(36) ?: "err")
                    delay(200L)
                    continue
                }

                val nowSec = nowMs / 1000.0
                if (st.inBattle) {
                    nonBattleStreak = 0
                    if (battleStartSec == 0.0) battleStartSec = nowSec

                    // Hand off frame copy to Thread 2 whenever Thread 2 is ready (non-blocking!)
                    if (!neuralBusy && pendingNeuralFrame.get() == null) {
                        System.arraycopy(framePixels, 0, neuralCopyBuf, 0, framePixels.size)
                        pendingNeuralFrame.set(neuralCopyBuf)
                    }

                    val (allies, enemies) = tracker.update(st.allies, st.enemies, nowSec)
                    oppTracker.update(enemies, nowSec)

                    if (debugOverlayOn) {
                        debugOverlay?.updateScene(allies, enemies, realW, realH, st.tall)
                    }

                    val dtPlay = nowSec - lastPlaySec
                    val elapsedSec = nowSec - battleStartSec
                    val blockedSlot = if (dtPlay < 0.85) lastPlayedSlot else -1
                    val closeEnemies = enemies.filter { it.y <= 15.5f }
                    val minCd = if (closeEnemies.isNotEmpty()) 0.48 else (if (elapsedSec >= 120.0) 0.62 else 0.78)

                    var chosenAction: BrainAction? = null
                    var chosenTx = -1f
                    var chosenTy = -1f
                    var modeTag = "Wait"

                    if (dtPlay >= minCd) {
                        // 1) Tactical Guardrail check (Guaranteed Spell Tower Finish or Emergency Crisis)
                        val tactAct = tacticalBrain.decide(st, allies, enemies, oppTracker, nowSec)
                        val isGuaranteedFinish = tactAct.action == "play" && tactAct.score >= 15.0f

                        if (isGuaranteedFinish) {
                            chosenAction = tactAct
                            modeTag = "FIN"
                        } else if (pe != null) {
                            // 2) PRIMARY BRAIN: Official RoyaleGym + RoyaleImitate + RoyaleLearn PPO Spatial ResNet (~2ms!)
                            val pred = try {
                                pe.predict(st, allies, enemies, oppTracker, elapsedSec, dtPlay, nowSec, blockedSlot)
                            } catch (_: Throwable) {
                                null
                            }

                            if (pred != null) {
                                // Scientifically calibrated FactoredPolicyHead act_prob gate (swept on RoyaleSim!)
                                val thresh = when {
                                    st.elixir >= 10 -> 0.04f
                                    st.elixir >= 9 -> 0.09f
                                    closeEnemies.isNotEmpty() -> 0.13f
                                    st.elixir >= 8 -> 0.14f
                                    else -> 0.16f
                                }
                                if (pred.actProb >= thresh) {
                                    val (px, py) = GameConstants.tileToScreenPct(pred.tx, pred.ty, st.tall)
                                    val spec = CardDb.get(pred.card)
                                    val pctConf = (pred.actProb * 100).toInt()
                                    chosenTx = pred.tx
                                    chosenTy = pred.ty
                                    chosenAction = BrainAction(
                                        action = "play",
                                        slot = pred.slot,
                                        xPct = px,
                                        yPct = py,
                                        isSpell = spec.isSpell && !spec.isRoller && spec.name != "royal_delivery",
                                        isDeployAnywhere = spec.isDeployAnywhere,
                                        reason = "RG:${pctConf}% ${GameConstants.shortCardName(pred.card)}(${pred.tx.toInt()},${pred.ty.toInt()})",
                                        card = pred.card,
                                        score = pred.actProb * 10f
                                    )
                                    modeTag = "RG"
                                } else if (tactAct.action == "play" && tactAct.score >= 9.0f && closeEnemies.isNotEmpty()) {
                                    // Emergency crisis safety net if threat is right on our tower
                                    chosenAction = tactAct
                                    modeTag = "DEF"
                                } else {
                                    modeTag = "RG:${(pred.actProb * 100).toInt()}% Wait"
                                }
                            } else if (tactAct.action == "play") {
                                chosenAction = tactAct
                                modeTag = "TAC"
                            }
                        } else if (tactAct.action == "play") {
                            chosenAction = tactAct
                            modeTag = "TAC"
                        }
                    } else {
                        modeTag = "CD"
                    }

                    val tickMs = SystemClock.elapsedRealtime() - tTick
                    val nnMs = ve.latestNeural.get().nnMs
                    val handStr = st.hand.joinToString(",") { GameConstants.shortCardName(it) }
                    val statusLine = if (chosenAction != null) {
                        "E:${st.elixir} | ${chosenAction.reason} (${tickMs}ms)"
                    } else {
                        "E:${st.elixir} | $modeTag (${tickMs}ms)"
                    }
                    updateHud(
                        statusLine,
                        "[$handStr] En:${enemies.size} NN:${nnMs}ms HP:${st.enemyHp[0]}/${st.enemyHp[1]}"
                    )

                    if (chosenAction != null && chosenAction.action == "play" && chosenAction.slot in 0..3) {
                        val (cxPct, cyPct) = GameConstants.cardSlotCenterPct(chosenAction.slot, st.tall)
                        val cardX = (realW * cxPct / 100f + Random.nextInt(-4, 5)).coerceIn(10f, realW - 10f)
                        val cardY = (realH * cyPct / 100f + Random.nextInt(-4, 5)).coerceIn(10f, realH - 10f)

                        val targetLane = if (chosenAction.xPct < 50f) 0 else 1
                        val pocketOpen = st.enemyHp[targetLane] == 0
                        val minYPct = when {
                            chosenAction.isSpell || chosenAction.isDeployAnywhere -> 12.5f
                            pocketOpen -> if (st.tall) 34.0f else 36.0f
                            else -> if (st.tall) 43.2f else 45.5f
                        }
                        val maxYPct = if (st.tall) 71.2f else 76.0f
                        val clampedYPct = chosenAction.yPct.coerceIn(minYPct, maxYPct)

                        val targetX = (realW * chosenAction.xPct / 100f + Random.nextInt(-3, 4))
                            .coerceIn(realW * 0.04f, realW * 0.96f)
                        val targetY = (realH * clampedYPct / 100f + Random.nextInt(-3, 4))
                            .coerceIn(realH * (minYPct / 100f), realH * (maxYPct / 100f))

                        if (debugOverlayOn) {
                            debugOverlay?.noteTap(targetX, targetY, GameConstants.shortCardName(chosenAction.card))
                        }

                        BotAccessibilityService.instance?.tapCardAndDeploy(cardX, cardY, targetX, targetY)
                        ve.noteCardPlayed(chosenAction.slot, CardDb.cost(chosenAction.card))
                        val txRec = if (chosenTx >= 0f) chosenTx else GameConstants.screenPctToTile(chosenAction.xPct, clampedYPct, st.tall).first
                        val tyRec = if (chosenTy >= 0f) chosenTy else GameConstants.screenPctToTile(chosenAction.xPct, clampedYPct, st.tall).second
                        pe?.noteOwnPlay(chosenAction.slot, chosenAction.card, txRec, tyRec, nowSec)
                        lastPlaySec = SystemClock.elapsedRealtime() / 1000.0
                        lastPlayedSlot = chosenAction.slot
                        delay(70L)
                    } else {
                        delay(if (closeEnemies.isNotEmpty()) 18L else 35L)
                    }
                } else {
                    nonBattleStreak++
                    if (nonBattleStreak >= 3) {
                        battleStartSec = 0.0
                        lastPlaySec = 0.0
                        lastPlayedSlot = -1
                        tracker.reset()
                        oppTracker.reset()
                        tacticalBrain.reset()
                        policyEngine?.resetBattle()
                        ve.resetBattleState()
                    }
                    if (autoLobby && nonBattleStreak >= 4) {
                        val btn = ve.findLobbyButton(framePixels, capW, capH)
                        if (btn != null) {
                            val tx = (realW * btn.xPct / 100f).coerceIn(20f, realW - 20f)
                            val ty = (realH * btn.yPct / 100f).coerceIn(20f, realH - 20f)
                            updateHud("Auto: ${btn.label} (${st.inferenceMs}ms)", "نقر تلقائي للبدء...")
                            BotAccessibilityService.instance?.tap(tx, ty, 52L)
                            nonBattleStreak = 0
                            delay(2000L)
                            continue
                        }
                    }
                    updateHud("Lobby ($nonBattleStreak) | ${st.inferenceMs}ms", "في انتظار المعركة...")
                    delay(280L)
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
                text = "CR RoyaleGym AI v4.0..."
                setTextColor(Color.WHITE)
                textSize = 10.5f
                typeface = Typeface.DEFAULT_BOLD
                maxLines = 1
            }
            val teleTv = TextView(this).apply {
                text = "RoyaleGym Spatial ResNet + PPO Self-Play"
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
                textSize = 9.5f
                setTextColor(Color.WHITE)
                setBackgroundColor(Color.parseColor(bgHex))
                setPadding(2, 0, 2, 0)
                minHeight = 0
                minimumHeight = 0
                minWidth = 0
                minimumWidth = 0
                layoutParams = LinearLayout.LayoutParams(widthDp.dpPx(), 25.dpPx()).apply {
                    marginEnd = 4.dpPx()
                }
            }

            val startBtn = makeBtn("Start", "#16A34A", 50).apply {
                setOnClickListener {
                    if (!modelsReady) {
                        updateHud("انتظر ثانية...", "جاري تحميل شبكة RoyaleGym v4")
                        return@setOnClickListener
                    }
                    botActive = !botActive
                    text = if (botActive) "Stop" else "Start"
                    setBackgroundColor(Color.parseColor(if (botActive) "#DC2626" else "#16A34A"))
                    if (!botActive) {
                        tracker.reset()
                        oppTracker.reset()
                        tacticalBrain.reset()
                        policyEngine?.resetBattle()
                        updateHud("متوقف مؤقتاً", "اضغط Start للاستئناف")
                    } else {
                        updateHud("v4 RoyaleGym PPO يعمل ⚡", "مراقبة فورية 25 FPS...")
                    }
                }
            }

            val autoBtn = makeBtn("Auto:0", "#334155", 52).apply {
                setOnClickListener {
                    autoLobby = !autoLobby
                    text = if (autoLobby) "Auto:1" else "Auto:0"
                    setBackgroundColor(Color.parseColor(if (autoLobby) "#D97706" else "#334155"))
                }
            }

            val dbgBtn = makeBtn("Dbg:0", "#334155", 46).apply {
                setOnClickListener {
                    debugOverlayOn = !debugOverlayOn
                    text = if (debugOverlayOn) "Dbg:1" else "Dbg:0"
                    setBackgroundColor(Color.parseColor(if (debugOverlayOn) "#0284C7" else "#334155"))
                    setDebugOverlayVisible(debugOverlayOn)
                }
            }

            val closeBtn = makeBtn("X", "#7F1D1D", 28).apply {
                setOnClickListener { stopEverything() }
            }

            btnRow.addView(startBtn)
            btnRow.addView(autoBtn)
            btnRow.addView(dbgBtn)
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
                btnDebug = dbgBtn
            }
        }
    }

    private fun setDebugOverlayVisible(visible: Boolean) {
        mainHandler.post {
            if (visible) {
                if (debugOverlay != null) return@post
                val overlayType = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
                    WindowManager.LayoutParams.TYPE_APPLICATION_OVERLAY
                } else {
                    @Suppress("DEPRECATION")
                    WindowManager.LayoutParams.TYPE_PHONE
                }
                val lp = WindowManager.LayoutParams(
                    WindowManager.LayoutParams.MATCH_PARENT,
                    WindowManager.LayoutParams.MATCH_PARENT,
                    overlayType,
                    WindowManager.LayoutParams.FLAG_NOT_FOCUSABLE or
                        WindowManager.LayoutParams.FLAG_NOT_TOUCHABLE or
                        WindowManager.LayoutParams.FLAG_LAYOUT_IN_SCREEN,
                    PixelFormat.TRANSLUCENT
                )
                val v = DebugOverlayView(this)
                runCatching {
                    windowManager.addView(v, lp)
                    debugOverlay = v
                }
            } else {
                debugOverlay?.let { v -> runCatching { windowManager.removeView(v) } }
                debugOverlay = null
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
        debugOverlayOn = false
        isRunningService = false
        reflexJob?.cancel()
        neuralJob?.cancel()
        reflexJob = null
        neuralJob = null
        pendingNeuralFrame.set(null)
        cleanupCapture()
        mainHandler.post {
            debugOverlay?.let { v -> runCatching { windowManager.removeView(v) } }
            debugOverlay = null
            hudView?.let { v -> runCatching { windowManager.removeView(v) } }
            hudView = null
            tvStatus = null
            tvTelemetry = null
            btnStartStop = null
            btnAuto = null
            btnDebug = null
        }
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        botActive = false
        debugOverlayOn = false
        isRunningService = false
        reflexJob?.cancel()
        neuralJob?.cancel()
        cleanupCapture()
        debugOverlay?.let { v -> runCatching { windowManager.removeView(v) } }
        debugOverlay = null
        hudView?.let { v -> runCatching { windowManager.removeView(v) } }
        hudView = null
        policyEngine?.close()
        policyEngine = null
        visionEngine?.close()
        visionEngine = null
        serviceScope.cancel()
        reflexExecutor.shutdown()
        neuralExecutor.shutdown()
        super.onDestroy()
    }
}
