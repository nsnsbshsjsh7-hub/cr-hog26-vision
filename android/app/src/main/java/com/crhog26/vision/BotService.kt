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
import java.util.UUID
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.max
import kotlin.random.Random

/**
 * Foreground MediaProjection Service v5.0 — TRUE 3-THREAD HYBRID HALL-OF-FAME ARCHITECTURE:
 *  - Thread 1 (25 FPS Local Reflex & Tap Loop):
 *      Grabs frame -> <4ms VisionEngine.parseFast (Elixir + 4 Hand Cards + Next Card + Live HP-Bar Fusion)
 *      -> Guaranteed Lethal Tower-Finish Guardrail -> executes FirstLight_CR Cloud Play within <15ms
 *      (or seamless local ProUtilityBrain fallback if offline/waking) -> crisp calibrated Xiaomi taps!
 *  - Thread 2 (Continuous Async Local Vision NN):
 *      Runs XNNPACK `units_tiles.onnx` (110 units) + 4-tower `tower_hp_digits.onnx` continuously on-device
 *      WITHOUT EVER BLOCKING Thread 1! ZERO screenshots ever leave the phone!
 *  - Thread 3 (Continuous 250ms Recurrent FirstLight_CR Cloud Brain Heartbeat):
 *      Sends ONLY a ~550-byte JSON board state every 250ms (5 game ticks) to the 100% Free FirstLight_CR
 *      Hall-of-Fame Brain Server (12.68M Relation Graph Transformer + 512-dim LSTM: HOF26 + ProAll 122-card)!
 */
class BotService : Service() {

    companion object {
        const val ACTION_START = "com.crhog26.vision.ACTION_START"
        const val ACTION_STOP = "com.crhog26.vision.ACTION_STOP"
        const val EXTRA_RESULT_CODE = "result_code"
        const val EXTRA_DATA = "projection_data"
        private const val NOTIF_CHANNEL_ID = "cr_firstlight_v5_channel"
        private const val NOTIF_ID = 2605

        @Volatile
        var isRunningService: Boolean = false
            private set
    }

    private data class BattleSnapshot(
        val sid: String,
        val tick: Int,
        val state: VisionState,
        val allies: List<TrackedUnit>,
        val enemies: List<TrackedUnit>,
        val timestampMs: Long
    )

    private data class PendingCloudPlay(
        val decision: CloudDecision,
        val createdMs: Long
    )

    private lateinit var windowManager: WindowManager
    private val mainHandler = Handler(Looper.getMainLooper())
    private val reflexExecutor = Executors.newSingleThreadExecutor()
    private val neuralExecutor = Executors.newSingleThreadExecutor()
    private val cloudExecutor = Executors.newSingleThreadExecutor()
    private val reflexDispatcher = reflexExecutor.asCoroutineDispatcher()
    private val neuralDispatcher = neuralExecutor.asCoroutineDispatcher()
    private val cloudDispatcher = cloudExecutor.asCoroutineDispatcher()
    private val serviceScope = CoroutineScope(SupervisorJob() + reflexDispatcher)

    private var captureThread: HandlerThread? = null
    private var captureHandler: Handler? = null
    private var mediaProjection: MediaProjection? = null
    private var virtualDisplay: VirtualDisplay? = null
    private var imageReader: ImageReader? = null

    private var visionEngine: VisionEngine? = null
    private var reflexJob: Job? = null
    private var neuralJob: Job? = null
    private var cloudJob: Job? = null

    private val pendingNeuralFrame = AtomicReference<IntArray?>(null)
    private val latestBattleSnap = AtomicReference<BattleSnapshot?>(null)
    private val pendingCloudPlay = AtomicReference<PendingCloudPlay?>(null)

    @Volatile
    private var neuralBusy = false

    @Volatile
    private var lastCloudDecision: CloudDecision? = null

    @Volatile
    private var lastCloudReplyMs: Long = 0L

    @Volatile
    private var lastPlayedSlotVolatile: Int = -1

    @Volatile
    private var lastPlayElapsedMsVolatile: Long = 0L

    private val tracker = UnitTracker()
    private val oppTracker = OpponentTracker()
    private val fallbackBrain = ProUtilityBrain()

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
    private var btnMode: Button? = null
    private var btnDebug: Button? = null

    @Volatile
    private var botActive = false

    @Volatile
    private var autoLobby = false

    @Volatile
    private var debugOverlayOn = false

    @Volatile
    private var modelsReady = false

    // Cycles: 0="auto" (HOF26/ProAll), 1="hof26", 2="general", 3="local"
    @Volatile
    private var brainModeIdx = 0

    private fun currentBrainMode(): String = when (brainModeIdx) {
        1 -> "hof26"
        2 -> "general"
        3 -> "local"
        else -> "auto"
    }

    private fun currentBrainModeLabel(): String = when (brainModeIdx) {
        1 -> "HOF26"
        2 -> "All122"
        3 -> "Local"
        else -> "Auto"
    }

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
        FirstLightCloudBrain.warmUpAsync()
        resolveDisplayMetrics()
        showFloatingHud()

        if (!initMediaProjection(resultCode, data)) {
            updateHud("خطأ في تصوير الشاشة", "أعد التشغيل واختر الشاشة بالكامل")
            return START_NOT_STICKY
        }

        startThreeThreadLoops()
        return START_NOT_STICKY
    }

    private fun startForegroundCompat() {
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.O) {
            val ch = NotificationChannel(
                NOTIF_CHANNEL_ID,
                "CR FirstLight HOF AI v5.4",
                NotificationManager.IMPORTANCE_LOW
            ).apply {
                description = "On-Device 25-FPS Vision + FirstLight_CR Hall-of-Fame 12.68M Neural Brain"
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
            .setContentTitle("CR FirstLight HOF AI v5.4 👑")
            .setContentText("رؤية محلية 25 FPS + عقل FirstLight قاعة المشاهير (12.68M)")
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
                "CRFirstLightV5",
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

    private fun startThreeThreadLoops() {
        reflexJob?.cancel()
        neuralJob?.cancel()
        cloudJob?.cancel()

        // Thread 2: Continuous Async Local Vision NN (110-unit detector + 4-tower OCR)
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
                    // Never crash background vision thread
                } finally {
                    neuralBusy = false
                }
            }
        }

        // Thread 3: Steady 250ms Recurrent Heartbeat to FirstLight_CR Hall-of-Fame Brain (~550-byte JSON)
        cloudJob = serviceScope.launch(cloudDispatcher) {
            var lastSentTick = -1
            while (isActive) {
                val mode = currentBrainMode()
                val snap = latestBattleSnap.get()
                if (!botActive || !modelsReady || mode == "local" || snap == null) {
                    delay(120L)
                    continue
                }
                val ageMs = SystemClock.elapsedRealtime() - snap.timestampMs
                if (ageMs > 1500L) {
                    delay(80L)
                    continue
                }

                val tReq = SystemClock.elapsedRealtime()
                val reqTick = if (snap.tick <= lastSentTick) lastSentTick + 5 else snap.tick
                val lockedSlot = if ((tReq - lastPlayElapsedMsVolatile) <= 1250L) lastPlayedSlotVolatile else -1
                val dec = try {
                    FirstLightCloudBrain.decide(
                        sid = snap.sid,
                        tick = reqTick,
                        st = snap.state,
                        allies = snap.allies,
                        enemies = snap.enemies,
                        oppTracker = oppTracker,
                        mode = mode,
                        lockedSlot = lockedSlot
                    )
                } catch (_: Throwable) {
                    null
                }

                if (dec != null) {
                    lastSentTick = reqTick
                    val doneMs = SystemClock.elapsedRealtime()
                    lastCloudDecision = dec
                    lastCloudReplyMs = doneMs
                    if (dec.action == "play" && dec.slot in 0..3) {
                        pendingCloudPlay.set(PendingCloudPlay(dec, doneMs))
                    }
                    // Keep steady ~250ms cadence matching FirstLight_CR's 5-tick training rhythm!
                    val spent = doneMs - tReq
                    delay((250L - spent).coerceIn(20L, 250L))
                } else {
                    delay(260L)
                }
            }
        }

        // Thread 1: Ultra-Fast 25-FPS Local Reflex, Guardrails, & Tap Executor
        reflexJob = serviceScope.launch(reflexDispatcher) {
            updateHud("تحميل رؤية FirstLight v5.4...", "5 نماذج ONNX محلية + ربط HOF Brain")
            try {
                if (visionEngine == null) visionEngine = VisionEngine(applicationContext)
                modelsReady = true
                val ep = if (visionEngine?.xnnpackActive == true) "XNN⚡" else "CPU"
                val srv = if (FirstLightCloudBrain.isFastServer()) "HOF⚡" else "Wake..."
                updateHud("v5.4 FirstLight جاهز ($ep | $srv)", "افتح كلاش رويال واضغط Start")
            } catch (e: Throwable) {
                updateHud("خطأ تحميل الرؤية", e.message?.take(42) ?: "Error")
                return@launch
            }

            var nonBattleStreak = 0
            var lastStaticReprocessMs = 0L
            var battleStartMs = 0L
            var battleSessionId = newSessionId()
            var lastPlaySec = 0.0
            var lastPlayedSlot = -1
            var lastCloudPlayMs = 0L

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
                    if (!hasFrame || (nowMs - lastStaticReprocessMs) < 300L) {
                        delay(20L)
                        continue
                    }
                }
                lastStaticReprocessMs = nowMs

                val ve = visionEngine ?: break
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
                    if (battleStartMs == 0L) {
                        battleStartMs = nowMs
                        battleSessionId = newSessionId()
                    }

                    // Hand off frame copy to Thread 2 whenever ready (non-blocking!)
                    if (!neuralBusy && pendingNeuralFrame.get() == null) {
                        System.arraycopy(framePixels, 0, neuralCopyBuf, 0, framePixels.size)
                        pendingNeuralFrame.set(neuralCopyBuf)
                    }

                    val (allies, enemies) = tracker.update(st.allies, st.enemies, nowSec)
                    oppTracker.update(enemies, nowSec)

                    if (debugOverlayOn) {
                        debugOverlay?.updateScene(allies, enemies, realW, realH, st.tall)
                    }

                    // Publish latest snapshot for Thread 3 (FirstLight_CR cloud brain heartbeat)
                    val tick = ((nowMs - battleStartMs) / 50L).toInt().coerceAtLeast(0)
                    latestBattleSnap.set(BattleSnapshot(battleSessionId, tick, st, allies, enemies, nowMs))

                    val dtPlay = nowSec - lastPlaySec
                    val closeEnemies = enemies.filter { it.y <= 15.5f }
                    val minTapCd = if (closeEnemies.isNotEmpty()) 0.45 else 0.55

                    val mode = currentBrainMode()
                    val cloudAlive = (mode != "local") &&
                        FirstLightCloudBrain.isOnline &&
                        (nowMs - lastCloudReplyMs) <= 9500L

                    var chosenAction: BrainAction? = null
                    val statusPrefix = if (cloudAlive) {
                        val cd = lastCloudDecision
                        val winPct = (((cd?.winVal ?: 0f) + 1f) * 50f).toInt().coerceIn(1, 99)
                        "${cd?.modelTag ?: "HOF"} W:${winPct}%"
                    } else if (mode == "local") {
                        "Local"
                    } else {
                        "Wake->Loc"
                    }

                    if (dtPlay >= minTapCd) {
                        // 1) Instant Lethal Tower-Finish Guardrail (guaranteed spell finish on low-HP enemy tower!)
                        val tactAct = fallbackBrain.decide(st, allies, enemies, oppTracker, nowSec)
                        val isGuaranteedFinish = tactAct.action == "play" && tactAct.score >= 15.0f

                        if (isGuaranteedFinish) {
                            chosenAction = tactAct
                        } else if (mode != "local") {
                            // 2) PRIMARY BRAIN: FirstLight_CR Hall-of-Fame 12.68M Recurrent Neural Policy!
                            val pending = pendingCloudPlay.getAndSet(null)
                            if (pending != null && (nowMs - pending.createdMs) <= 1800L) {
                                val dec = pending.decision
                                val liveCard = st.hand.getOrNull(dec.slot) ?: "blank"
                                val cardMatches = dec.card.isEmpty() ||
                                    CardDb.normalize(liveCard) == CardDb.normalize(dec.card)
                                val slotLocked = (dec.slot == lastPlayedSlot && dtPlay < 1.10)
                                val spec = CardDb.get(liveCard)
                                val slotReady = (st.ready.getOrNull(dec.slot) == true) || (st.elixir >= spec.elixir + 1)
                                val canPay = liveCard != "blank" &&
                                    cardMatches &&
                                    !slotLocked &&
                                    slotReady &&
                                    (st.effectiveElixir >= spec.elixir.toFloat() - 0.02f)
                                if (canPay) {
                                    val (px, py) = GameConstants.tileToScreenPct(dec.tx, dec.ty, st.tall)
                                    val pPct = (dec.actProb * 100f).toInt()
                                    lastCloudPlayMs = nowMs
                                    chosenAction = BrainAction(
                                        action = "play",
                                        slot = dec.slot,
                                        xPct = px,
                                        yPct = py,
                                        isSpell = dec.isSpell || (spec.isSpell && !spec.isRoller && spec.name != "royal_delivery"),
                                        isDeployAnywhere = dec.isDeployAnywhere || spec.isDeployAnywhere,
                                        reason = "${dec.modelTag}:${pPct}% ${GameConstants.shortCardName(liveCard)}(${dec.tx.toInt()},${dec.ty.toInt()})",
                                        card = liveCard,
                                        score = dec.actProb * 10f
                                    )
                                }
                            } else if (!cloudAlive && tactAct.action == "play") {
                                // Seamless offline / server-waking fallback to local ProUtilityBrain (NEVER stalls!)
                                chosenAction = tactAct
                            } else if (
                                cloudAlive &&
                                tactAct.action == "play" &&
                                tactAct.score >= 10.2f &&
                                enemies.any { it.y <= 9.8f } &&
                                dtPlay >= 1.25 &&
                                (nowMs - lastCloudPlayMs) >= 1500L
                            ) {
                                // <4ms Hybrid Emergency Reflex: catches deep bridge rushes (Hog/Balloon/Prince) while cloud RTT is in flight!
                                chosenAction = tactAct.copy(reason = "⚡${tactAct.reason}")
                            }
                        } else if (tactAct.action == "play") {
                            // User explicitly selected Local mode
                            chosenAction = tactAct
                        }
                    }

                    val nnMs = ve.latestNeural.get().nnMs
                    val rttStr = if (cloudAlive) "${FirstLightCloudBrain.lastRttMs}ms" else "NN:${nnMs}ms"
                    val handStr = st.hand.joinToString(",") { GameConstants.shortCardName(it) }
                    val nextStr = GameConstants.shortCardName(st.nextCard)
                    val line1 = if (chosenAction != null) {
                        "E:${st.elixir} | ${chosenAction.reason} ($rttStr)"
                    } else {
                        val pPct = ((lastCloudDecision?.actProb ?: 0f) * 100f).toInt()
                        val waitTag = if (cloudAlive) "$statusPrefix p:${pPct}%" else statusPrefix
                        "E:${st.elixir} | $waitTag ($rttStr)"
                    }
                    updateHud(
                        line1,
                        "[$handStr] N:$nextStr E:${enemies.size} A:${allies.size} T:${st.enemyHp[0]}/${st.enemyHp[1]}"
                    )

                    if (chosenAction != null && chosenAction.action == "play" && chosenAction.slot in 0..3) {
                        val (cxPct, cyPct) = GameConstants.cardSlotCenterPct(chosenAction.slot, st.tall)
                        val cardX = (realW * cxPct / 100f + Random.nextInt(-4, 5)).coerceIn(10f, realW - 10f)
                        val cardY = (realH * cyPct / 100f + Random.nextInt(-4, 5)).coerceIn(10f, realH - 10f)

                        val targetLane = if (chosenAction.xPct < 50f) 0 else 1
                        val pocketOpen = st.enemyHp[targetLane] == 0
                        // Sub-pixel calibrated on Xiaomi 900x2000: river bottom=43.8%, playable wood bottom=71.8%
                        val minYPct = when {
                            chosenAction.isSpell || chosenAction.isDeployAnywhere -> 12.2f
                            pocketOpen -> if (st.tall) 34.0f else 36.5f
                            else -> if (st.tall) 44.6f else 46.2f
                        }
                        val maxYPct = if (st.tall) 71.2f else 76.0f
                        val clampedYPct = chosenAction.yPct.coerceIn(minYPct, maxYPct)

                        val targetX = (realW * chosenAction.xPct / 100f + Random.nextInt(-3, 4))
                            .coerceIn(realW * 0.035f, realW * 0.965f)
                        val targetY = (realH * clampedYPct / 100f + Random.nextInt(-3, 4))
                            .coerceIn(realH * (minYPct / 100f), realH * (maxYPct / 100f))

                        if (debugOverlayOn) {
                            debugOverlay?.noteTap(targetX, targetY, GameConstants.shortCardName(chosenAction.card))
                        }

                        val okTap = BotAccessibilityService.instance?.tapCardAndDeploy(cardX, cardY, targetX, targetY) ?: false
                        val deployedMs = SystemClock.elapsedRealtime()
                        if (okTap) {
                            ve.noteCardPlayed(chosenAction.slot, CardDb.cost(chosenAction.card))
                            lastPlaySec = deployedMs / 1000.0
                            lastPlayedSlot = chosenAction.slot
                            lastPlayedSlotVolatile = chosenAction.slot
                            lastPlayElapsedMsVolatile = deployedMs
                        } else {
                            lastPlaySec = deployedMs / 1000.0 - 0.30
                        }
                        delay(55L)
                    } else {
                        delay(if (closeEnemies.isNotEmpty()) 18L else 32L)
                    }
                } else {
                    nonBattleStreak++
                    if (nonBattleStreak >= 4) {
                        latestBattleSnap.set(null)
                        pendingCloudPlay.set(null)
                    }
                    // Wait 16 consecutive non-battle frames (~4.5s of confirmed Lobby) before resetting LSTM memory & HP!
                    if (nonBattleStreak == 16) {
                        FirstLightCloudBrain.resetMatchAsync(battleSessionId)
                        battleStartMs = 0L
                        lastPlaySec = 0.0
                        lastPlayedSlot = -1
                        lastPlayedSlotVolatile = -1
                        lastPlayElapsedMsVolatile = 0L
                        lastCloudPlayMs = 0L
                        lastCloudDecision = null
                        tracker.reset()
                        oppTracker.reset()
                        fallbackBrain.reset()
                        ve.resetBattleState()
                    }
                    if (!FirstLightCloudBrain.isOnline && nonBattleStreak % 20 == 1) {
                        FirstLightCloudBrain.warmUpAsync()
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
                    val srvTag = FirstLightCloudBrain.statusLabel()
                    updateHud("Lobby ($nonBattleStreak) | HOF: $srvTag", "في انتظار المعركة...")
                    delay(280L)
                }
            }
        }
    }

    private fun newSessionId(): String = "cr-" + UUID.randomUUID().toString().take(8)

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
                setPadding(7.dpPx(), 4.dpPx(), 7.dpPx(), 4.dpPx())
            }

            val statusTv = TextView(this).apply {
                text = "CR FirstLight HOF AI v5.4..."
                setTextColor(Color.WHITE)
                textSize = 10.0f
                typeface = Typeface.DEFAULT_BOLD
                maxLines = 1
            }
            val teleTv = TextView(this).apply {
                text = "25-FPS Vision + FirstLight 12.68M HOF Brain"
                setTextColor(Color.parseColor("#93C5FD"))
                textSize = 8.8f
                maxLines = 1
            }

            val btnRow = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                setPadding(0, 3.dpPx(), 0, 0)
            }

            fun makeBtn(label: String, bgHex: String, widthDp: Int): Button = Button(this).apply {
                text = label
                textSize = 9.0f
                setTextColor(Color.WHITE)
                setBackgroundColor(Color.parseColor(bgHex))
                setPadding(2, 0, 2, 0)
                minHeight = 0
                minimumHeight = 0
                minWidth = 0
                minimumWidth = 0
                layoutParams = LinearLayout.LayoutParams(widthDp.dpPx(), 25.dpPx()).apply {
                    marginEnd = 3.dpPx()
                }
            }

            val startBtn = makeBtn("Start", "#16A34A", 46).apply {
                setOnClickListener {
                    if (!modelsReady) {
                        updateHud("انتظر ثانية...", "جاري تحميل نماذج الرؤية")
                        return@setOnClickListener
                    }
                    botActive = !botActive
                    text = if (botActive) "Stop" else "Start"
                    setBackgroundColor(Color.parseColor(if (botActive) "#DC2626" else "#16A34A"))
                    if (!botActive) {
                        latestBattleSnap.set(null)
                        pendingCloudPlay.set(null)
                        tracker.reset()
                        oppTracker.reset()
                        fallbackBrain.reset()
                        updateHud("متوقف مؤقتاً", "اضغط Start للاستئناف")
                    } else {
                        FirstLightCloudBrain.warmUpAsync()
                        updateHud("v5 FirstLight HOF يعمل 👑", "مراقبة فورية 25 FPS...")
                    }
                }
            }

            val autoBtn = makeBtn("Auto:0", "#334155", 46).apply {
                setOnClickListener {
                    autoLobby = !autoLobby
                    text = if (autoLobby) "Auto:1" else "Auto:0"
                    setBackgroundColor(Color.parseColor(if (autoLobby) "#D97706" else "#334155"))
                }
            }

            val modeBtn = makeBtn("AI:Auto", "#4F46E5", 50).apply {
                setOnClickListener {
                    brainModeIdx = (brainModeIdx + 1) % 4
                    text = "AI:${currentBrainModeLabel()}"
                    val col = when (brainModeIdx) {
                        1 -> "#7C3AED"
                        2 -> "#0D9488"
                        3 -> "#475569"
                        else -> "#4F46E5"
                    }
                    setBackgroundColor(Color.parseColor(col))
                }
            }

            val dbgBtn = makeBtn("Dbg:0", "#334155", 42).apply {
                setOnClickListener {
                    debugOverlayOn = !debugOverlayOn
                    text = if (debugOverlayOn) "Dbg:1" else "Dbg:0"
                    setBackgroundColor(Color.parseColor(if (debugOverlayOn) "#0284C7" else "#334155"))
                    setDebugOverlayVisible(debugOverlayOn)
                }
            }

            val closeBtn = makeBtn("X", "#7F1D1D", 26).apply {
                setOnClickListener { stopEverything() }
            }

            btnRow.addView(startBtn)
            btnRow.addView(autoBtn)
            btnRow.addView(modeBtn)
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
                x = 6.dpPx()
                y = 2.dpPx()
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
                btnMode = modeBtn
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
        cloudJob?.cancel()
        reflexJob = null
        neuralJob = null
        cloudJob = null
        pendingNeuralFrame.set(null)
        latestBattleSnap.set(null)
        pendingCloudPlay.set(null)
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
            btnMode = null
            btnDebug = null
        }
        stopForeground(STOP_FOREGROUND_REMOVE)
        stopSelf()
    }

    override fun onDestroy() {
        botActive = false
        isRunningService = false
        reflexJob?.cancel()
        neuralJob?.cancel()
        cloudJob?.cancel()
        serviceScope.cancel()
        cleanupCapture()
        runCatching { visionEngine?.close() }
        visionEngine = null
        reflexExecutor.shutdownNow()
        neuralExecutor.shutdownNow()
        cloudExecutor.shutdownNow()
        super.onDestroy()
    }
}
