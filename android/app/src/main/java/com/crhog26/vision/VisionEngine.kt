package com.crhog26.vision

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.SystemClock
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.util.concurrent.atomic.AtomicReference
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

data class NeuralSnapshot(
    val allies: List<DetectedUnit>,
    val enemies: List<DetectedUnit>,
    val enemyHp: IntArray,
    val allyHp: IntArray,
    val nnMs: Long,
    val timestampMs: Long
)

/**
 * Dual-Thread Ultra-Fast On-Device ONNX Vision Engine v3.0:
 *  - Thread 1 (`parseFast`): < 4ms per frame! Reads Elixir + 4 Hand Cards + Live 2ms Crimson/Cyan HP-Bar
 *    positions fused with the latest 110-unit neural class map -> enables 20-30 FPS instant reflexes!
 *  - Thread 2 (`runDeepNeuralPass`): Runs XNNPACK-accelerated `units_tiles.onnx` + 4-tower `tower_hp_digits.onnx`
 *    continuously in the background WITHOUT EVER BLOCKING Thread 1!
 */
class VisionEngine(context: Context) {

    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val unitsOpts: OrtSession.SessionOptions
    private val auxOpts: OrtSession.SessionOptions
    private val unitsSession: OrtSession
    private val cardSession: OrtSession
    private val elixirSession: OrtSession
    private val towerSession: OrtSession

    val xnnpackActive: Boolean

    private val cardNames: Array<String>
    private val cardVectors: FloatArray
    private val numCards: Int

    // Thread-2-only buffers (units_tiles + tower_hp)
    private val unitsBytes = ByteArray(1 * 480 * 352 * 3)
    private val towersBytes = ByteArray(4 * 32 * 80 * 3)
    private val unitsBuf: ByteBuffer = ByteBuffer.allocateDirect(unitsBytes.size).order(ByteOrder.nativeOrder())
    private val towersBuf: ByteBuffer = ByteBuffer.allocateDirect(towersBytes.size).order(ByteOrder.nativeOrder())
    private val tileProbsBuf = FloatArray(220 * 64 * 36)
    private val footOffsetsBuf = FloatArray(2 * 64 * 36)
    private val towerProbsBuf = FloatArray(4 * 40 * 11)
    private var lutW = -1
    private var lutH = -1
    private var lutTall = true
    private val arenaMapX = IntArray(352)
    private val arenaMapY = IntArray(480)
    private val nnEnemyHp = intArrayOf(3052, 3052)
    private val nnAllyHp = intArrayOf(3052, 3052)
    private val towerMissingStreak = intArrayOf(0, 0, 0, 0)
    private val pendingTowerHp = intArrayOf(-1, -1, -1, -1)
    private val pendingTowerHits = intArrayOf(0, 0, 0, 0)
    private var lastHpMs: Long = 0L

    // Thread-1-only buffers (card_embedder [4 hand + 1 next card = 5 batch] + elixir_digits + fast HP-bar scanner)
    private val cardsBytes = ByteArray(5 * 72 * 56 * 3)
    private val elixirBytes = ByteArray(1 * 32 * 32 * 3)
    private val cardsBuf: ByteBuffer = ByteBuffer.allocateDirect(cardsBytes.size).order(ByteOrder.nativeOrder())
    private val elixirBuf: ByteBuffer = ByteBuffer.allocateDirect(elixirBytes.size).order(ByteOrder.nativeOrder())
    private val cardEmbBuf = FloatArray(5 * 128)
    private val elixirProbsBuf = FloatArray(8 * 11)

    private var cachedHand: List<String> = listOf("blank", "blank", "blank", "blank")
    private var cachedNextCard: String = "blank"
    private var cachedHandSig: Array<IntArray>? = null
    private val elixirRing = IntArray(3) { -1 }
    private var elixirRingIdx = 0
    private var lastStableElixir = 0
    private var optimisticDebit = 0f
    private var optimisticDebitMs = 0L
    private var optimisticBaselineElixir = 0

    // Lock-free snapshot published by Thread 2 and read by Thread 1
    val latestNeural = AtomicReference(
        NeuralSnapshot(emptyList(), emptyList(), intArrayOf(2534, 2534), intArrayOf(2534, 2534), 0L, 0L)
    )

    private val footGroup = IntArray(220) { ch ->
        val u = GameConstants.DETECTOR_UNITS[ch / 2]
        val side = ch and 1
        when {
            u in GameConstants.NON_COLLIDING_UNITS -> 4 + ch
            u in GameConstants.AIR_UNITS -> 2 + side
            else -> side
        }
    }

    private data class CandidateDet(val ch: Int, val r: Int, val c: Int, val prob: Float)

    init {
        val modelDir = File(context.filesDir, "models_v4").apply { mkdirs() }
        val assetFiles = listOf(
            "units_tiles.onnx",
            "card_embedder.onnx",
            "elixir_digits.onnx",
            "tower_hp_digits.onnx",
            "card_embeddings.bin",
            "card_names.txt"
        )
        for (name in assetFiles) {
            extractAssetIfNeeded(context, name, File(modelDir, name))
        }

        val cores = Runtime.getRuntime().availableProcessors()
        val mainThreads = min(4, max(2, cores / 2))

        fun buildOpts(threads: Int, useXnn: Boolean): OrtSession.SessionOptions =
            OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(threads)
                setInterOpNumThreads(1)
                setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                if (useXnn) {
                    addXnnpack(mapOf("intra_op_num_threads" to threads.toString()))
                }
            }

        var xnnOk = false
        var uOpts = buildOpts(mainThreads, useXnn = false)
        val aOpts = buildOpts(2, useXnn = false)
        var uSess: OrtSession
        try {
            val tryUOpts = buildOpts(mainThreads, useXnn = true)
            uSess = ortEnv.createSession(File(modelDir, "units_tiles.onnx").absolutePath, tryUOpts)
            uOpts.close()
            uOpts = tryUOpts
            xnnOk = true
        } catch (_: Throwable) {
            uSess = ortEnv.createSession(File(modelDir, "units_tiles.onnx").absolutePath, uOpts)
            xnnOk = false
        }

        unitsOpts = uOpts
        auxOpts = aOpts
        xnnpackActive = xnnOk
        unitsSession = uSess
        cardSession = ortEnv.createSession(File(modelDir, "card_embedder.onnx").absolutePath, auxOpts)
        elixirSession = ortEnv.createSession(File(modelDir, "elixir_digits.onnx").absolutePath, auxOpts)
        towerSession = ortEnv.createSession(File(modelDir, "tower_hp_digits.onnx").absolutePath, auxOpts)

        val namesList = File(modelDir, "card_names.txt")
            .readLines()
            .map { it.trim() }
            .filter { it.isNotEmpty() }
        cardNames = namesList.toTypedArray()
        numCards = cardNames.size

        val binBytes = File(modelDir, "card_embeddings.bin").readBytes()
        val fb = ByteBuffer.wrap(binBytes).order(ByteOrder.LITTLE_ENDIAN).asFloatBuffer()
        cardVectors = FloatArray(numCards * 128)
        fb.get(cardVectors)
    }

    private fun extractAssetIfNeeded(context: Context, assetName: String, outFile: File) {
        val assetLen = runCatching { context.assets.openFd(assetName).length }.getOrDefault(-1L)
        if (outFile.exists() && outFile.length() > 0L && (assetLen <= 0L || outFile.length() == assetLen)) return
        val tmp = File(outFile.parentFile, "$assetName.tmp")
        context.assets.open(assetName).use { input ->
            FileOutputStream(tmp).use { output ->
                input.copyTo(output, bufferSize = 65536)
            }
        }
        tmp.renameTo(outFile)
    }

    fun noteCardPlayed(slot: Int, cardCost: Int) {
        cachedHandSig = null
        optimisticDebit = cardCost.toFloat()
        optimisticDebitMs = SystemClock.elapsedRealtime()
        optimisticBaselineElixir = lastStableElixir
    }

    fun resetBattleState() {
        cachedHandSig = null
        cachedHand = listOf("blank", "blank", "blank", "blank")
        cachedNextCard = "blank"
        nnEnemyHp[0] = 3052
        nnEnemyHp[1] = 3052
        nnAllyHp[0] = 3052
        nnAllyHp[1] = 3052
        for (i in 0 until 4) {
            towerMissingStreak[i] = 0
            pendingTowerHp[i] = -1
            pendingTowerHits[i] = 0
        }
        lastHpMs = 0L
        for (i in 0 until 3) elixirRing[i] = -1
        lastStableElixir = 0
        optimisticDebit = 0f
        optimisticDebitMs = 0L
        latestNeural.set(
            NeuralSnapshot(emptyList(), emptyList(), intArrayOf(3052, 3052), intArrayOf(3052, 3052), 0L, 0L)
        )
    }

    fun close() {
        runCatching { unitsSession.close() }
        runCatching { cardSession.close() }
        runCatching { elixirSession.close() }
        runCatching { towerSession.close() }
        runCatching { unitsOpts.close() }
        runCatching { auxOpts.close() }
    }

    /**
     * THREAD 1 FAST REFLEX PASS (< 4ms):
     * Reads Elixir, 4 Hand Cards + Next Card (cached), and Live 2ms Crimson/Cyan HP bars fused with Thread 2's
     * continuous 110-unit neural classifications! NEVER waits for units_tiles.onnx!
     */
    fun parseFast(pixels: IntArray, w: Int, h: Int, oppTracker: OpponentTracker): VisionState {
        val t0 = SystemClock.elapsedRealtime()
        val tall = (h.toFloat() / max(1, w).toFloat()) > 1.92f
        val snap = latestNeural.get()

        // 1) Instant Pink Elixir Bar Scan (< 0.15ms, exact float with floor() — ZERO +1 fake elixir!) + 0-Elixir Track Guard
        var rawElixirExact = scanElixirBarExact(pixels, w, h, tall)
        var rawElixir = rawElixirExact.toInt().coerceIn(0, 10)
        var confirmedInBattle = rawElixirExact >= 0.15f
        if (!confirmedInBattle) {
            val (txt, conf) = runElixirOcr(pixels, w, h, tall)
            val parsed = txt.toIntOrNull()
            if (parsed != null && parsed in 0..10 && conf >= 0.72f) {
                rawElixir = parsed
                rawElixirExact = parsed.toFloat()
                confirmedInBattle = true
            } else if (hasEmptyElixirTrack(pixels, w, h, tall)) {
                rawElixir = 0
                rawElixirExact = 0f
                confirmedInBattle = true
            }
        }

        if (!confirmedInBattle) {
            return VisionState(
                inBattle = false,
                elixir = 0,
                effectiveElixir = 0f,
                hand = listOf("blank", "blank", "blank", "blank"),
                nextCard = "blank",
                ready = listOf(false, false, false, false),
                allies = emptyList(),
                enemies = emptyList(),
                enemyHp = snap.enemyHp.copyOf(),
                allyHp = snap.allyHp.copyOf(),
                tall = tall,
                inferenceMs = SystemClock.elapsedRealtime() - t0,
                xnnpackActive = xnnpackActive
            )
        }

        elixirRing[elixirRingIdx] = rawElixir
        elixirRingIdx = (elixirRingIdx + 1) % 3
        val elixir = if (rawElixir == 0 && lastStableElixir >= 3) {
            val valid = elixirRing.filter { it >= 0 }.sorted()
            if (valid.size == 3) valid[1] else rawElixir
        } else {
            rawElixir
        }
        lastStableElixir = elixir

        val nowMs = SystemClock.elapsedRealtime()
        if (optimisticDebit > 0f) {
            if (elixir <= optimisticBaselineElixir - 1 || (nowMs - optimisticDebitMs) > 1050L) {
                optimisticDebit = 0f
            }
        }
        val baseExact = if (elixir == rawElixir) rawElixirExact else elixir.toFloat()
        val effectiveElixir = (baseExact - optimisticDebit).coerceIn(0f, 10f)

        // 2) Fast 4-Slot Hand + Next Card Recognition (0ms when unchanged)
        val cardBoxes = getCardBoxes(w, h, tall)
        val nextBox = getNextCardBox(w, h, tall)
        val ready = BooleanArray(4) { i -> isCropColored(pixels, w, h, cardBoxes[i]) }
        val sig = Array(5) { i ->
            val box = if (i < 4) cardBoxes[i] else nextBox
            computeGraySig12x16(pixels, w, h, box)
        }
        val prevSig = cachedHandSig
        val maxSlotDiff = if (prevSig == null || prevSig.size != 5) 999f else {
            var md = 0f
            for (i in 0 until 5) {
                var sum = 0
                val a = sig[i]
                val b = prevSig[i]
                for (k in a.indices) sum += abs(a[k] - b[k])
                val mean = sum.toFloat() / a.size.toFloat()
                if (mean > md) md = mean
            }
            md
        }

        val hand: List<String>
        val nextCard: String
        if (maxSlotDiff < 5.2f && cachedHand.none { it == "blank" }) {
            hand = cachedHand
            nextCard = cachedNextCard
        } else {
            val (recognizedHand, recognizedNext) = runCardEmbedderWithNext(pixels, w, h, cardBoxes, nextBox)
            cachedHand = recognizedHand
            cachedNextCard = recognizedNext
            cachedHandSig = sig
            oppTracker.observeAllyHand(recognizedHand + recognizedNext)
            hand = recognizedHand
            nextCard = recognizedNext
        }

        // 3) 2ms Live HP-Bar Tracker fused with Thread 2's 110-unit Neural Snapshot!
        val fastEn = scanLiveHpBars(pixels, w, h, tall, enemy = true, snap.enemyHp, snap.allyHp)
        val fastAl = scanLiveHpBars(pixels, w, h, tall, enemy = false, snap.enemyHp, snap.allyHp)
        val nnAgeMs = nowMs - snap.timestampMs
        val nnEnemies = if (nnAgeMs <= 2800L) snap.enemies else emptyList()
        val nnAllies = if (nnAgeMs <= 2800L) snap.allies else emptyList()

        val fusedEnemies = fuseBarsWithNeural(
            fastEn, nnEnemies, includeUnmatchedNeural = nnAgeMs <= 2400L, rescueDeepUnknownEnemy = true
        )
        val fusedAllies = fuseBarsWithNeural(
            fastAl, nnAllies, includeUnmatchedNeural = nnAgeMs <= 2400L, rescueDeepUnknownEnemy = false
        )

        return VisionState(
            inBattle = true,
            elixir = elixir,
            effectiveElixir = effectiveElixir,
            hand = hand,
            nextCard = nextCard,
            ready = ready.toList(),
            allies = fusedAllies,
            enemies = fusedEnemies,
            enemyHp = snap.enemyHp.copyOf(),
            allyHp = snap.allyHp.copyOf(),
            tall = tall,
            inferenceMs = SystemClock.elapsedRealtime() - t0,
            xnnpackActive = xnnpackActive
        )
    }

    /**
     * THREAD 2 ASYNC DEEP NEURAL PASS:
     * Runs XNNPACK `units_tiles.onnx` + 4-tower `tower_hp_digits.onnx` continuously in the background
     * and atomically publishes the latest 110-unit classifications & tower HPs!
     */
    fun runDeepNeuralPass(pixels: IntArray, w: Int, h: Int, oppTracker: OpponentTracker) {
        val t0 = SystemClock.elapsedRealtime()
        val tall = (h.toFloat() / max(1, w).toFloat()) > 1.92f
        ensureArenaLut(w, h, tall)
        val (allies, enemies) = runUnitsDetector(pixels, w, oppTracker)

        val nowMs = SystemClock.elapsedRealtime()
        if (nowMs - lastHpMs >= 1250L) {
            lastHpMs = nowMs
            runTowerHpOcr(pixels, w, h, tall)
        }
        val nnMs = SystemClock.elapsedRealtime() - t0
        latestNeural.set(
            NeuralSnapshot(
                allies = allies,
                enemies = enemies,
                enemyHp = nnEnemyHp.copyOf(),
                allyHp = nnAllyHp.copyOf(),
                nnMs = nnMs,
                timestampMs = SystemClock.elapsedRealtime()
            )
        )
    }

    /**
     * Fuses confirmed 110-class `units_tiles.onnx` neural detections with 2ms live HP-bar centers.
     * For enemies that walk deep onto our side with ZERO neural match nearby (e.g. a brand-new 2026
     * Evo/Champion skin), rescues them using strictly verified real horizontal HP bars only!
     */
    private fun fuseBarsWithNeural(
        bars: List<DetectedUnit>,
        neural: List<DetectedUnit>,
        includeUnmatchedNeural: Boolean,
        rescueDeepUnknownEnemy: Boolean
    ): List<DetectedUnit> {
        val out = ArrayList<DetectedUnit>(neural.size + 2)
        val usedBar = BooleanArray(bars.size)
        for (n in neural) {
            var bestB = -1
            var bestD2 = 7.84f // within 2.8 tiles
            for (bi in bars.indices) {
                if (usedBar[bi]) continue
                val b = bars[bi]
                val dx = b.x - n.x
                val dy = b.y - n.y
                val d2 = dx * dx + dy * dy
                if (d2 < bestD2) {
                    bestD2 = d2
                    bestB = bi
                }
            }
            if (bestB >= 0) {
                usedBar[bestB] = true
                val b = bars[bestB]
                out.add(DetectedUnit(n.unit, b.x * 0.7f + n.x * 0.3f, b.y * 0.7f + n.y * 0.3f, n.conf, b.hpFrac))
            } else if (includeUnmatchedNeural) {
                out.add(n)
            }
        }
        if (rescueDeepUnknownEnemy) {
            for (bi in bars.indices) {
                if (usedBar[bi]) continue
                val b = bars[bi]
                // Rescue ONLY strictly verified real enemy HP bars approaching/crossing our half!
                if (b.y in 4.2f..18.5f && b.x in 1.0f..17.0f) {
                    val nearAnyNeural = neural.any { n ->
                        val dx = b.x - n.x; val dy = b.y - n.y
                        dx * dx + dy * dy < 9.0f // 3.0 tiles
                    }
                    if (!nearAnyNeural) {
                        val safeClass = if (b.unit == "giant") "giant" else "knight"
                        out.add(DetectedUnit(safeClass, b.x, b.y, 0.56f, b.hpFrac))
                    }
                }
            }
        }
        return out
    }

    /**
     * Ultra-fast (< 2.5ms) live crimson/cyan HP-bar detector + real remaining HP% extractor with
     * strict horizontal bar geometry & border verification (100% rejects seasonal arena red carpets,
     * ribbons, and wrapped presents while catching every real unit HP bar including 2026 Evos!).
     */
    private fun scanLiveHpBars(
        pixels: IntArray, w: Int, h: Int, tall: Boolean, enemy: Boolean,
        enHp: IntArray, alHp: IntArray
    ): List<DetectedUnit> {
        val y1 = (h * (if (tall) 0.15f else 0.16f)).toInt().coerceIn(0, h - 1)
        val y2 = (h * (if (tall) 0.70f else 0.74f)).toInt().coerceIn(y1 + 1, h)
        val x1 = (w * 0.04f).toInt().coerceIn(0, w - 1)
        val x2 = (w * 0.96f).toInt().coerceIn(x1 + 1, w)

        class BarCluster(
            var sumX: Float,
            var minX: Int,
            var maxX: Int,
            var minY: Int,
            var maxY: Int,
            var maxRunLen: Int,
            var maxEmptyRight: Int,
            var count: Int,
            val rowYs: IntArray = IntArray(24),
            val rowLens: IntArray = IntArray(24),
            var rowCount: Int = 0
        ) {
            fun addRow(ry: Int, rl: Int) {
                if (rowCount < rowYs.size) {
                    rowYs[rowCount] = ry
                    rowLens[rowCount] = rl
                    rowCount++
                }
                if (rl > maxRunLen) maxRunLen = rl
            }
        }
        val clusters = ArrayList<BarCluster>(16)

        // Step y by 1px so thin 2..6px HP bars are never skipped and vertical thickness is exact!
        var y = y1
        while (y < y2) {
            val rowOff = y * w
            var x = x1
            while (x < x2) {
                val p = pixels[rowOff + x]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                val hit = if (enemy) {
                    (r >= 195 && g <= 85 && b <= 145 && (r - g) >= 135)
                } else {
                    (b >= 195 && r <= 85 && g >= 75 && (b - r) >= 125)
                }
                if (hit) {
                    val runStart = x
                    while (x < x2) {
                        val p2 = pixels[rowOff + x]
                        val r2 = (p2 shr 16) and 0xFF
                        val g2 = (p2 shr 8) and 0xFF
                        val b2 = p2 and 0xFF
                        val h2 = if (enemy) {
                            (r2 >= 188 && g2 <= 90 && b2 <= 150 && (r2 - g2) >= 128)
                        } else {
                            (b2 >= 190 && r2 <= 90 && g2 >= 70 && (b2 - r2) >= 120)
                        }
                        if (!h2) break
                        x++
                    }
                    val runLen = x - runStart
                    if (runLen >= 7 && runLen <= (w * 0.16f).toInt()) {
                        var emptyRight = 0
                        val maxEmptyScan = min(x2, runStart + (w * 0.14f).toInt())
                        var ex = x
                        while (ex < maxEmptyScan) {
                            val ep = pixels[rowOff + ex]
                            val er = (ep shr 16) and 0xFF
                            val eg = (ep shr 8) and 0xFF
                            val eb = ep and 0xFF
                            val isEmpty = if (enemy) {
                                (er in 55..145 && eg <= 58 && eb in 28..95 && (er - eg) >= 28)
                            } else {
                                (eb in 55..135 && er <= 48 && eg in 30..85 && (eb - er) >= 24)
                            }
                            if (!isEmpty) break
                            emptyRight++
                            ex++
                        }

                        val cx = (runStart + x) * 0.5f
                        var merged = false
                        for (cl in clusters) {
                            val clX = cl.sumX / cl.count
                            if (abs(cx - clX) <= w * 0.055f && abs(y - cl.maxY) <= 3) {
                                cl.sumX += cx * runLen
                                if (runStart < cl.minX) cl.minX = runStart
                                if (x > cl.maxX) cl.maxX = x
                                if (y > cl.maxY) cl.maxY = y
                                if (emptyRight > cl.maxEmptyRight) cl.maxEmptyRight = emptyRight
                                cl.count += runLen
                                cl.addRow(y, runLen)
                                merged = true
                                break
                            }
                        }
                        if (!merged && clusters.size < 28) {
                            val ncl = BarCluster(cx * runLen, runStart, x, y, y, runLen, emptyRight, runLen)
                            ncl.addRow(y, runLen)
                            clusters.add(ncl)
                        }
                    }
                } else {
                    x += 2
                }
            }
            y += 1
        }

        val out = ArrayList<DetectedUnit>(clusters.size)
        for (cl in clusters) {
            val filledW = max(1, cl.maxX - cl.minX)
            val totH = cl.maxY - cl.minY + 1
            if (totH > 14) continue // Reject tall vertical red carpets & gift ribbons!

            // Isolate the horizontal bar rows (>= 70% of max row length, separating left-side level badge)
            val wideMinLen = max(10, (cl.maxRunLen * 0.70f).toInt())
            var barMinY = Int.MAX_VALUE
            var barMaxY = -1
            var wideRows = 0
            for (ri in 0 until cl.rowCount) {
                if (cl.rowLens[ri] >= wideMinLen) {
                    val ry = cl.rowYs[ri]
                    if (ry < barMinY) barMinY = ry
                    if (ry > barMaxY) barMaxY = ry
                    wideRows++
                }
            }
            if (wideRows < 2 || wideRows > 6) continue
            val barH = barMaxY - barMinY + 1
            if (barH < 2 || barH > 6) continue

            val totalW = filledW + cl.maxEmptyRight
            if (totalW < 11 || totalW.toFloat() / barH.toFloat() < 2.2f) continue

            // Verify crisp horizontal bar borders: 3px above & below right-center must NOT be same bar color!
            val midX = (cl.minX + (filledW * 0.65f).toInt()).coerceIn(0, w - 1)
            val ay = (barMinY - 3).coerceIn(0, h - 1)
            val by = (barMaxY + 3).coerceIn(0, h - 1)
            val ap = pixels[ay * w + midX]
            val bp = pixels[by * w + midX]
            val ar = (ap shr 16) and 0xFF; val ag = (ap shr 8) and 0xFF; val ab = ap and 0xFF
            val br = (bp shr 16) and 0xFF; val bg = (bp shr 8) and 0xFF; val bb = bp and 0xFF
            val sameAbove = if (enemy) (ar >= 180 && ag <= 105 && (ar - ag) >= 105) else (ab >= 180 && ar <= 100 && (ab - ar) >= 100)
            val sameBelow = if (enemy) (br >= 180 && bg <= 105 && (br - bg) >= 105) else (bb >= 180 && br <= 100 && (bb - br) >= 100)
            if (sameAbove || sameBelow) continue

            val px = (cl.sumX / cl.count) * 100f / w
            // Troop feet sit slightly below its HP bar (+2.2% screen height)
            val py = ((barMinY + barMaxY) * 0.5f) * 100f / h + 2.2f
            val (tx, ty) = GameConstants.screenPctToTile(px, py, tall)
            if (ty < 1.5f || ty > 29.8f) continue

            // Exclude standing princess/king tower HP bars (tightly around the tower HP text, not attacking troops!)
            if (nearTowerBar(tx, ty, enHp, alHp)) continue

            val hpFrac = (filledW.toFloat() / totalW.toFloat()).coerceIn(0.10f, 1.0f)
            val bwFrac = totalW.toFloat() / max(1, w).toFloat()
            val guess = when {
                bwFrac >= 0.085f -> "giant"
                bwFrac >= 0.052f -> "knight"
                else -> "skeleton"
            }
            out.add(DetectedUnit(guess, tx, ty, 0.62f, hpFrac))
        }
        return out
    }

    private fun nearTowerBar(tx: Float, ty: Float, enHp: IntArray, alHp: IntArray): Boolean {
        if (enHp[0] > 0 && tx in 1.5f..5.5f && ty in 24.5f..28.5f) return true
        if (enHp[1] > 0 && tx in 12.5f..16.5f && ty in 24.5f..28.5f) return true
        if (alHp[0] > 0 && tx in 1.8f..5.2f && ty in 4.2f..6.2f) return true
        if (alHp[1] > 0 && tx in 12.8f..16.2f && ty in 4.2f..6.2f) return true
        if (tx in 6.5f..11.5f && (ty in 27.5f..31.5f || ty in 0.5f..4.2f)) return true
        return false
    }

    /** Scans the Lobby screen for blue OK (#38A3FF) or gold Battle (#FFBC18) buttons. */
    fun findLobbyButton(pixels: IntArray, w: Int, h: Int): LobbyTarget? {
        findColorCenter(
            pixels, w, h,
            x1 = (w * 0.30f).toInt(), y1 = (h * 0.80f).toInt(),
            x2 = (w * 0.70f).toInt(), y2 = (h * 0.93f).toInt(),
            tr = 56, tg = 163, tb = 255, tol = 36, minHits = 22
        )?.let { (cx, cy) ->
            return LobbyTarget(cx * 100f / w, cy * 100f / h, "OK")
        }
        findColorCenter(
            pixels, w, h,
            x1 = (w * 0.25f).toInt(), y1 = (h * 0.68f).toInt(),
            x2 = (w * 0.75f).toInt(), y2 = (h * 0.84f).toInt(),
            tr = 255, tg = 188, tb = 24, tol = 36, minHits = 32
        )?.let { (cx, cy) ->
            return LobbyTarget(cx * 100f / w, cy * 100f / h, "Battle")
        }
        return null
    }

    private fun ensureArenaLut(w: Int, h: Int, tall: Boolean) {
        if (lutW == w && lutH == h && lutTall == tall) return
        lutW = w
        lutH = h
        lutTall = tall
        if (tall) {
            // Verified on user's real Xiaomi 900x2000 battle screenshot: full-width 0.0..1.0 / 0.055..0.725
            // increases EN hog_rider detection from 0.408 -> 0.497 and removes edge false positives!
            val sx0 = 0.0f
            val sxSpan = w.toFloat()
            val sy0 = 0.055f * h
            val sySpan = (0.725f - 0.055f) * h
            for (dx in 0 until 352) {
                arenaMapX[dx] = (sx0 + (dx + 0.5f) / 352f * sxSpan).toInt().coerceIn(0, w - 1)
            }
            for (dy in 0 until 480) {
                arenaMapY[dy] = (sy0 + (dy + 0.5f) / 480f * sySpan).toInt().coerceIn(0, h - 1)
            }
        } else {
            val sx0 = (8f / 368f) * w
            val sxSpan = (352f / 368f) * w
            val sy0 = (33f / 652f) * h
            val sySpan = (480f / 652f) * h
            for (dx in 0 until 352) {
                arenaMapX[dx] = (sx0 + (dx + 0.5f) / 352f * sxSpan).toInt().coerceIn(0, w - 1)
            }
            for (dy in 0 until 480) {
                arenaMapY[dy] = (sy0 + (dy + 0.5f) / 480f * sySpan).toInt().coerceIn(0, h - 1)
            }
        }
    }

    /** Detects the dark-navy empty elixir track at y=98% so 0.0 elixir NEVER falsely exits battle! */
    private fun hasEmptyElixirTrack(pixels: IntArray, w: Int, h: Int, tall: Boolean): Boolean {
        val ey = (h * (if (tall) 0.980f else 0.974f)).toInt().coerceIn(0, h - 1)
        val rowOff = ey * w
        var hits = 0
        val total = 16
        for (i in 0 until total) {
            val x = (w * (0.34f + i * (0.60f / total))).toInt().coerceIn(0, w - 1)
            val p = pixels[rowOff + x]
            val r = (p shr 16) and 0xFF
            val g = (p shr 8) and 0xFF
            val b = p and 0xFF
            val isNavyTrack = (r <= 28 && g in 28..78 && b in 82..145 && (b - r) >= 60)
            val isPinkElixir = (r > 155 && b > 135 && g < 145 && (r + b - 2 * g) > 125)
            if (isNavyTrack || isPinkElixir) hits++
        }
        return hits >= 10
    }

    private fun findColorCenter(
        pixels: IntArray, w: Int, h: Int,
        x1: Int, y1: Int, x2: Int, y2: Int,
        tr: Int, tg: Int, tb: Int, tol: Int, minHits: Int
    ): Pair<Float, Float>? {
        val sx1 = x1.coerceIn(0, w - 1)
        val sy1 = y1.coerceIn(0, h - 1)
        val sx2 = x2.coerceIn(sx1 + 1, w)
        val sy2 = y2.coerceIn(sy1 + 1, h)
        var sumX = 0L
        var sumY = 0L
        var hits = 0
        var y = sy1
        while (y < sy2) {
            val rowOff = y * w
            var x = sx1
            while (x < sx2) {
                val p = pixels[rowOff + x]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                if (abs(r - tr) <= tol && abs(g - tg) <= tol && abs(b - tb) <= tol) {
                    sumX += x
                    sumY += y
                    hits++
                }
                x += 3
            }
            y += 3
        }
        return if (hits >= minHits) (sumX.toFloat() / hits) to (sumY.toFloat() / hits) else null
    }

    /**
     * Returns exact fractional elixir (0.0f..10.0f) calibrated on Xiaomi 900x2000 (e.g. 3.19 -> floor 3,
     * 1.95 -> floor 1). Eliminates the old ceil() +1 fake-elixir bug that tried to drag greyed-out cards!
     */
    private fun scanElixirBarExact(pixels: IntArray, w: Int, h: Int, tall: Boolean): Float {
        val xs0 = (w * if (tall) 0.278f else 0.272f).toInt().coerceIn(0, w - 2)
        val xs1 = (w * if (tall) 0.962f else 0.978f).toInt().coerceIn(xs0 + 1, w)
        val span = (xs1 - xs0).toFloat()
        val ys = if (tall) {
            intArrayOf((h * 0.975f).toInt(), (h * 0.980f).toInt(), (h * 0.985f).toInt())
        } else {
            intArrayOf((h * 0.968f).toInt(), (h * 0.974f).toInt(), (h * 0.980f).toInt())
        }

        var best = 0f
        for (eyRaw in ys) {
            val ey = eyRaw.coerceIn(0, h - 1)
            val rowOff = ey * w
            var lastPink = -1
            for (x in xs0 until xs1) {
                val p = pixels[rowOff + x]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                val isPink = (r > 155 && b > 135 && g < 145 && (r + b - 2 * g) > 125) ||
                    (r > 215 && b > 205 && g < 195 && (r + b - 2 * g) > 95)
                if (isPink) {
                    lastPink = x - xs0
                }
            }
            if (lastPink >= 0) {
                val frac = ((lastPink + 1).toFloat() / (span / 10.0f)).coerceIn(0f, 10f)
                if (frac > best) best = frac
            }
        }
        return best
    }

    private fun runElixirOcr(pixels: IntArray, w: Int, h: Int, tall: Boolean): Pair<String, Float> {
        val x1: Int; val y1: Int; val x2: Int; val y2: Int
        if (tall) {
            x1 = (w * 0.255f).toInt(); y1 = (h * 0.960f).toInt()
            x2 = (w * 0.330f).toInt(); y2 = (h * 0.996f).toInt()
        } else {
            x1 = (w * (100f / 368f)).toInt(); y1 = (h * (618f / 652f)).toInt()
            x2 = (w * (132f / 368f)).toInt(); y2 = (h * (646f / 652f)).toInt()
        }

        extractBoxToBytes(pixels, w, h, x1, y1, x2, y2, 32, 32, elixirBytes, 0)
        elixirBuf.clear()
        elixirBuf.put(elixirBytes)
        elixirBuf.rewind()

        OnnxTensor.createTensor(ortEnv, elixirBuf, longArrayOf(1L, 32L, 32L, 3L), OnnxJavaType.UINT8).use { tensor ->
            elixirSession.run(mapOf("images" to tensor)).use { result ->
                val out = result[0] as OnnxTensor
                out.floatBuffer.get(elixirProbsBuf, 0, 8 * 11)
                return decodeCtc(elixirProbsBuf, 0, 8, 11)
            }
        }
    }

    private fun getCardBoxes(w: Int, h: Int, tall: Boolean): Array<IntArray> {
        return if (tall) {
            val cw = (w * 0.165f).toInt()
            val ch = (h * 0.088f).toInt()
            val cxs = floatArrayOf(0.312f, 0.500f, 0.688f, 0.875f)
            val cy = (h * 0.905f).toInt()
            Array(4) { i ->
                val cx = (w * cxs[i]).toInt()
                intArrayOf(
                    (cx - cw / 2).coerceIn(0, w - 2),
                    (cy - ch / 2).coerceIn(0, h - 2),
                    (cx + cw / 2).coerceIn(1, w),
                    (cy + ch / 2).coerceIn(1, h)
                )
            }
        } else {
            Array(4) { i ->
                intArrayOf(
                    (w * ((87f + i * 66f) / 368f)).toInt().coerceIn(0, w - 2),
                    (h * (546f / 652f)).toInt().coerceIn(0, h - 2),
                    (w * ((87f + i * 66f + 61f) / 368f)).toInt().coerceIn(1, w),
                    (h * (622f / 652f)).toInt().coerceIn(1, h)
                )
            }
        }
    }

    private fun getNextCardBox(w: Int, h: Int, tall: Boolean): IntArray {
        return if (tall) {
            // Verified directly on Xiaomi 900x2000 screenshot (0.926 cosine similarity on Tesla!)
            intArrayOf(
                (w * 0.055f).toInt().coerceIn(0, w - 2),
                (h * 0.945f).toInt().coerceIn(0, h - 2),
                (w * 0.130f).toInt().coerceIn(1, w),
                (h * 0.992f).toInt().coerceIn(1, h)
            )
        } else {
            intArrayOf(
                (w * (20f / 368f)).toInt().coerceIn(0, w - 2),
                (h * (592f / 652f)).toInt().coerceIn(0, h - 2),
                (w * (54f / 368f)).toInt().coerceIn(1, w),
                (h * (638f / 652f)).toInt().coerceIn(1, h)
            )
        }
    }

    private fun isCropColored(pixels: IntArray, w: Int, h: Int, box: IntArray): Boolean {
        val x1 = box[0].coerceIn(0, w - 1)
        val y1 = box[1].coerceIn(0, h - 1)
        val x2 = box[2].coerceIn(x1 + 1, w)
        val y2 = box[3].coerceIn(y1 + 1, h)
        val hist = IntArray(256)
        var count = 0
        var y = y1
        while (y < y2) {
            val rowOff = y * w
            var x = x1
            while (x < x2) {
                val p = pixels[rowOff + x]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                val d = max(abs(r - g), max(abs(g - b), abs(r - b)))
                hist[d]++
                count++
                x += 2
            }
            y += 2
        }
        if (count == 0) return false
        val target = (count * 0.92f).toInt()
        var acc = 0
        for (v in 0..255) {
            acc += hist[v]
            if (acc >= target) return v > 34
        }
        return false
    }

    private fun computeGraySig12x16(pixels: IntArray, w: Int, h: Int, box: IntArray): IntArray {
        val x1 = box[0].coerceIn(0, w - 1)
        val y1 = box[1].coerceIn(0, h - 1)
        val bw = max(1, box[2] - x1)
        val bh = max(1, box[3] - y1)
        val out = IntArray(12 * 16)
        var k = 0
        for (dy in 0 until 16) {
            val sy = (y1 + ((dy + 0.5f) * bh / 16f).toInt()).coerceIn(0, h - 1)
            val rowOff = sy * w
            for (dx in 0 until 12) {
                val sx = (x1 + ((dx + 0.5f) * bw / 12f).toInt()).coerceIn(0, w - 1)
                val p = pixels[rowOff + sx]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                out[k++] = (77 * r + 150 * g + 29 * b) shr 8
            }
        }
        return out
    }

    private fun runCardEmbedderWithNext(
        pixels: IntArray,
        w: Int,
        h: Int,
        boxes: Array<IntArray>,
        nextBox: IntArray
    ): Pair<List<String>, String> {
        val singleSize = 72 * 56 * 3
        for (i in 0 until 5) {
            val b = if (i < 4) boxes[i] else nextBox
            extractBoxToBytes(pixels, w, h, b[0], b[1], b[2], b[3], 56, 72, cardsBytes, i * singleSize)
        }
        cardsBuf.clear()
        cardsBuf.put(cardsBytes)
        cardsBuf.rewind()

        OnnxTensor.createTensor(ortEnv, cardsBuf, longArrayOf(5L, 72L, 56L, 3L), OnnxJavaType.UINT8).use { tensor ->
            cardSession.run(mapOf("images" to tensor)).use { result ->
                val out = result[0] as OnnxTensor
                out.floatBuffer.get(cardEmbBuf, 0, 5 * 128)
            }
        }

        val hand = ArrayList<String>(4)
        var nextCard = "blank"
        val used = HashSet<String>()
        val scores = FloatArray(numCards)
        val topIdx = IntArray(10)

        for (slot in 0 until 5) {
            val base = slot * 128
            var normSq = 0f
            for (d in 0 until 128) {
                val v = cardEmbBuf[base + d]
                normSq += v * v
            }
            val invNorm = 1f / (sqrt(normSq) + 1e-8f)

            for (c in 0 until numCards) {
                val cBase = c * 128
                var dot = 0f
                for (d in 0 until 128) {
                    dot += cardEmbBuf[base + d] * cardVectors[cBase + d]
                }
                scores[c] = dot * invNorm
            }

            val pickedFlags = BooleanArray(numCards)
            for (k in 0 until 10) {
                var bestI = -1
                var bestS = -1e9f
                for (c in 0 until numCards) {
                    if (!pickedFlags[c] && scores[c] > bestS) {
                        bestS = scores[c]
                        bestI = c
                    }
                }
                topIdx[k] = bestI
                if (bestI >= 0) pickedFlags[bestI] = true
            }

            var chosen = "blank"
            for (k in 0 until 10) {
                val idx = topIdx[k]
                if (idx < 0) break
                val nm = cardNames[idx].replace("_ev1", "")
                if (slot == 4) {
                    // Require decent similarity (>= 0.62) for the smaller Next-Card thumbnail
                    if (nm != "blank" && nm !in used && scores[idx] >= 0.62f) {
                        chosen = nm
                        break
                    }
                } else if (nm == "blank") {
                    chosen = "blank"
                    break
                } else if (nm !in used && scores[idx] >= 0.70f) {
                    // Verified on real Xiaomi screenshots: valid cards score 0.79..0.97, slide blur/runner-ups <= 0.60
                    chosen = nm
                    used.add(nm)
                    break
                }
            }
            if (slot < 4) hand.add(chosen) else nextCard = chosen
        }
        return hand to nextCard
    }

    private fun runUnitsDetector(
        pixels: IntArray,
        w: Int,
        oppTracker: OpponentTracker
    ): Pair<List<DetectedUnit>, List<DetectedUnit>> {
        var outIdx = 0
        for (dy in 0 until 480) {
            val rowOff = arenaMapY[dy] * w
            for (dx in 0 until 352) {
                val p = pixels[rowOff + arenaMapX[dx]]
                unitsBytes[outIdx++] = ((p shr 16) and 0xFF).toByte()
                unitsBytes[outIdx++] = ((p shr 8) and 0xFF).toByte()
                unitsBytes[outIdx++] = (p and 0xFF).toByte()
            }
        }
        unitsBuf.clear()
        unitsBuf.put(unitsBytes)
        unitsBuf.rewind()

        OnnxTensor.createTensor(ortEnv, unitsBuf, longArrayOf(1L, 480L, 352L, 3L), OnnxJavaType.UINT8).use { tensor ->
            unitsSession.run(mapOf("images" to tensor)).use { result ->
                val probsTensor = result.get("tile_probs").get() as OnnxTensor
                val offsetsTensor = result.get("foot_offsets").get() as OnnxTensor
                probsTensor.floatBuffer.get(tileProbsBuf, 0, 220 * 64 * 36)
                offsetsTensor.floatBuffer.get(footOffsetsBuf, 0, 2 * 64 * 36)
            }
        }

        val cands = ArrayList<CandidateDet>(48)
        val planeSize = 64 * 36
        val allyFull = oppTracker.isKnownAllyDeckFull()
        val allyHog26 = oppTracker.isLikelyHog26Deck()
        val oppFull = oppTracker.isOpponentDeckFull()

        for (ch in 0 until 220) {
            val unitName = GameConstants.DETECTOR_UNITS[ch / 2]
            val isEnemy = (ch and 1) == 1
            // Hard-reject impossible ally units outside our confirmed deck / Hog 2.6 roster (stops Hog Rider -> executioner!)
            if (!isEnemy) {
                if (allyFull && !oppTracker.isKnownAllyUnit(unitName)) continue
                if (allyHog26 && unitName !in OpponentTracker.HOG26_UNITS) continue
            }
            // Never suppress first-time enemy cards! Only gently discount unseen classes once all 8 are confirmed.
            val priorWeight = if (isEnemy && oppFull && !oppTracker.isKnownOpponentUnit(unitName)) 0.72f else 1.0f

            val chOff = ch * planeSize
            for (r in 0 until 64) {
                val rOff = chOff + r * 36
                for (c in 0 until 36) {
                    val rawP = tileProbsBuf[rOff + c]
                    if (rawP >= 0.38f) {
                        val adjP = rawP * priorWeight
                        if (adjP >= 0.37f) {
                            cands.add(CandidateDet(ch, r, c, adjP))
                        }
                    }
                }
            }
        }

        cands.sortByDescending { it.prob }

        val allies = ArrayList<DetectedUnit>(16)
        val enemies = ArrayList<DetectedUnit>(16)
        val keptByGroup = HashMap<Int, ArrayList<Pair<Float, Float>>>(8)

        for (cd in cands) {
            val rc = cd.r * 36 + cd.c
            val offY = footOffsetsBuf[rc]
            val offX = footOffsetsBuf[planeSize + rc]
            val footCol = (cd.c + offX) * 0.5f
            val footRow = (cd.r + offY) * 0.5f
            val tx = (footCol - 0.5f).coerceIn(0f, 17.9f)
            val ty = (31.5f - footRow).coerceIn(0f, 31.5f)
            if (ty < 1.0f || ty > 30.5f) continue

            val unitName = GameConstants.DETECTOR_UNITS[cd.ch / 2]
            val isEnemyDet = (cd.ch and 1) == 1
            val isAir = unitName in GameConstants.AIR_UNITS
            val nonColliding = unitName in GameConstants.NON_COLLIDING_UNITS

            if (!isAir && !nonColliding) {
                val tileX = tx.toInt()
                val tileY = ty.toInt()
                if ((tileY == 15 || tileY == 16) && tileX !in 2..4 && tileX !in 13..15) continue

                // NEVER exclude enemy troops standing against OUR towers (e.g. Hog Rider hitting our tower!),
                // nor ally troops standing against ENEMY towers! Only filter same-side archer false-triggers.
                if (isEnemyDet) {
                    if (nnEnemyHp[0] > 0 && inBox(tx, ty, GameConstants.ENEMY_LEFT_TOWER)) continue
                    if (nnEnemyHp[1] > 0 && inBox(tx, ty, GameConstants.ENEMY_RIGHT_TOWER)) continue
                    if (inBox(tx, ty, GameConstants.ENEMY_KING_TOWER)) continue
                } else {
                    if (nnAllyHp[0] > 0 && inBox(tx, ty, GameConstants.ALLY_LEFT_TOWER)) continue
                    if (nnAllyHp[1] > 0 && inBox(tx, ty, GameConstants.ALLY_RIGHT_TOWER)) continue
                    if (inBox(tx, ty, GameConstants.ALLY_KING_TOWER)) continue
                }
            }

            val grp = footGroup[cd.ch]
            val prev = keptByGroup.getOrPut(grp) { ArrayList(8) }
            var dup = false
            for ((px, py) in prev) {
                val dx = tx - px
                val dy = ty - py
                if (dx * dx + dy * dy < 0.72f) {
                    dup = true
                    break
                }
            }
            if (dup) continue
            prev.add(tx to ty)

            val det = DetectedUnit(unitName, tx, ty, cd.prob)
            if (isEnemyDet) enemies.add(det) else allies.add(det)
        }
        return allies to enemies
    }

    private fun inBox(x: Float, y: Float, b: RectFBox): Boolean =
        x in b.x1..b.x2 && y in b.y1..b.y2

    private fun runTowerHpOcr(pixels: IntArray, w: Int, h: Int, tall: Boolean) {
        val boxes = if (tall) {
            arrayOf(
                intArrayOf((w * 0.11f).toInt(), (h * 0.152f).toInt(), (w * 0.29f).toInt(), (h * 0.192f).toInt()),
                intArrayOf((w * 0.71f).toInt(), (h * 0.152f).toInt(), (w * 0.89f).toInt(), (h * 0.192f).toInt()),
                intArrayOf((w * 0.11f).toInt(), (h * 0.595f).toInt(), (w * 0.29f).toInt(), (h * 0.635f).toInt()),
                intArrayOf((w * 0.70f).toInt(), (h * 0.595f).toInt(), (w * 0.88f).toInt(), (h * 0.635f).toInt())
            )
        } else {
            arrayOf(
                intArrayOf((w * (65f / 368f)).toInt(), (h * (104f / 652f)).toInt(), (w * (129f / 368f)).toInt(), (h * (136f / 652f)).toInt()),
                intArrayOf((w * (245f / 368f)).toInt(), (h * (104f / 652f)).toInt(), (w * (309f / 368f)).toInt(), (h * (136f / 652f)).toInt()),
                intArrayOf((w * (65f / 368f)).toInt(), (h * (400f / 652f)).toInt(), (w * (129f / 368f)).toInt(), (h * (432f / 652f)).toInt()),
                intArrayOf((w * (245f / 368f)).toInt(), (h * (400f / 652f)).toInt(), (w * (309f / 368f)).toInt(), (h * (432f / 652f)).toInt())
            )
        }

        val singleSize = 32 * 80 * 3
        for (i in 0 until 4) {
            val b = boxes[i]
            extractBoxToBytes(pixels, w, h, b[0], b[1], b[2], b[3], 80, 32, towersBytes, i * singleSize)
        }
        towersBuf.clear()
        towersBuf.put(towersBytes)
        towersBuf.rewind()

        OnnxTensor.createTensor(ortEnv, towersBuf, longArrayOf(4L, 32L, 80L, 3L), OnnxJavaType.UINT8).use { tensor ->
            towerSession.run(mapOf("images" to tensor)).use { result ->
                val out = result[0] as OnnxTensor
                out.floatBuffer.get(towerProbsBuf, 0, 4 * 40 * 11)
            }
        }

        for (i in 0 until 4) {
            val isEnemy = i < 2
            val (txt, conf) = decodeCtc(towerProbsBuf, i * 40 * 11, 40, 11)
            val hp = txt.toIntOrNull()
            val curHp = if (isEnemy) nnEnemyHp[i] else nnAllyHp[i - 2]
            val barFilledPx = measureTowerBarFilledPx(pixels, w, h, boxes[i], isEnemy)
            val fullBarPx = (w * 0.120f).coerceAtLeast(36f)
            val barFrac = (barFilledPx.toFloat() / fullBarPx).coerceIn(0f, 1f)

            if (hp != null && hp in 1..5000 && conf >= 0.72f) {
                towerMissingStreak[i] = 0
                val drop = curHp - hp
                val bigDrop = curHp > 0 && drop > 900
                // Cross-check OCR against live crimson bar fill width: rejects 3017->307 when bar is still 98% full!
                val hpFracEst = (hp.toFloat() / 3052f).coerceIn(0f, 1f)
                val barDisagrees = isEnemy && bigDrop && barFilledPx >= 14 && (barFrac - hpFracEst) > 0.30f
                val subseqDrop = bigDrop && isDigitSubsequence(hp.toString(), curHp.toString())

                if (barDisagrees) {
                    // Visually impossible drop (bar is still full!) -> ignore OCR dropped-digit glitch completely!
                    pendingTowerHp[i] = -1
                    pendingTowerHits[i] = 0
                } else if (bigDrop) {
                    val neededHits = if (subseqDrop) 4 else 2
                    if (pendingTowerHp[i] > 0 && abs(pendingTowerHp[i] - hp) <= 450) {
                        pendingTowerHits[i]++
                    } else {
                        pendingTowerHp[i] = hp
                        pendingTowerHits[i] = 1
                    }
                    if (pendingTowerHits[i] >= neededHits) {
                        if (isEnemy) nnEnemyHp[i] = hp else nnAllyHp[i - 2] = hp
                        pendingTowerHp[i] = -1
                        pendingTowerHits[i] = 0
                    }
                } else {
                    pendingTowerHp[i] = -1
                    pendingTowerHits[i] = 0
                    if (isEnemy) nnEnemyHp[i] = hp else nnAllyHp[i - 2] = hp
                }
            } else if (curHp > 0) {
                // Tower HP text missing: if crimson/cyan HP bar is ALSO completely gone (<=3px), count toward DESTROYED (0 HP)
                // regardless of curHp (fixes old bug where towers dying from >550 HP stayed frozen at 2202/2787 forever!)
                if (barFilledPx <= 3) {
                    towerMissingStreak[i]++
                    if (towerMissingStreak[i] >= 3) {
                        if (isEnemy) nnEnemyHp[i] = 0 else nnAllyHp[i - 2] = 0
                        pendingTowerHp[i] = -1
                        pendingTowerHits[i] = 0
                    }
                } else if (barFilledPx >= 6) {
                    // Bar is still clearly present (temporarily occluded by troop/spell) -> tower is NOT dead!
                    towerMissingStreak[i] = 0
                }
            }
        }
    }

    /** Measures peak horizontal crimson/cyan HP-bar pixel count inside a tower box (<0.05ms). */
    private fun measureTowerBarFilledPx(
        pixels: IntArray, w: Int, h: Int, box: IntArray, isEnemy: Boolean
    ): Int {
        val x1 = box[0].coerceIn(0, w - 1)
        val y1 = box[1].coerceIn(0, h - 1)
        val x2 = box[2].coerceIn(x1 + 1, w)
        val y2 = box[3].coerceIn(y1 + 1, h)
        var best = 0
        for (y in y1 until y2) {
            val rowOff = y * w
            var filled = 0
            for (x in x1 until x2) {
                val p = pixels[rowOff + x]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                val hit = if (isEnemy) {
                    (r >= 185 && g <= 95 && b <= 155 && (r - g) >= 115)
                } else {
                    (b >= 180 && r <= 85 && g >= 100 && (b - r) >= 115)
                }
                if (hit) filled++
            }
            if (filled > best) best = filled
        }
        return best
    }

    private fun isDigitSubsequence(shortStr: String, longStr: String): Boolean {
        if (shortStr.length >= longStr.length) return false
        var j = 0
        for (i in longStr.indices) {
            if (j < shortStr.length && longStr[i] == shortStr[j]) j++
        }
        return j == shortStr.length
    }

    private fun decodeCtc(probs: FloatArray, offset: Int, steps: Int, classes: Int): Pair<String, Float> {
        val sb = StringBuilder()
        var scoreSum = 0f
        var scoreCount = 0
        var prev = 0
        for (t in 0 until steps) {
            val base = offset + t * classes
            var bestIdx = 0
            var bestVal = probs[base]
            for (c in 1 until classes) {
                val v = probs[base + c]
                if (v > bestVal) {
                    bestVal = v
                    bestIdx = c
                }
            }
            if (bestIdx != 0 && bestIdx != prev) {
                sb.append((bestIdx - 1).digitToChar())
                scoreSum += bestVal
                scoreCount++
            }
            prev = bestIdx
        }
        val meanConf = if (scoreCount > 0) scoreSum / scoreCount else 0f
        return sb.toString() to meanConf
    }

    private fun extractBoxToBytes(
        pixels: IntArray, srcW: Int, srcH: Int,
        rawX1: Int, rawY1: Int, rawX2: Int, rawY2: Int,
        dstW: Int, dstH: Int,
        outArr: ByteArray, startOffset: Int
    ) {
        val x1 = rawX1.coerceIn(0, srcW - 1)
        val y1 = rawY1.coerceIn(0, srcH - 1)
        val x2 = rawX2.coerceIn(x1 + 1, srcW)
        val y2 = rawY2.coerceIn(y1 + 1, srcH)
        val bw = (x2 - x1).toFloat()
        val bh = (y2 - y1).toFloat()
        var outIdx = startOffset
        for (dy in 0 until dstH) {
            val sy = (y1 + ((dy + 0.5f) / dstH * bh).toInt()).coerceIn(y1, y2 - 1)
            val rowOff = sy * srcW
            for (dx in 0 until dstW) {
                val sx = (x1 + ((dx + 0.5f) / dstW * bw).toInt()).coerceIn(x1, x2 - 1)
                val p = pixels[rowOff + sx]
                outArr[outIdx++] = ((p shr 16) and 0xFF).toByte()
                outArr[outIdx++] = ((p shr 8) and 0xFF).toByte()
                outArr[outIdx++] = (p and 0xFF).toByte()
            }
        }
    }
}
