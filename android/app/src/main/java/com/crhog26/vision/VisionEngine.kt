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
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * On-device ONNX Runtime Computer Vision engine running all 5 PBatch23888/clashroyale models:
 *  - units_tiles.onnx     ([1, 480, 352, 3] uint8 -> 110 ally + 110 enemy units on 64x36 grid)
 *  - card_embedder.onnx   ([4, 72, 56, 3] uint8   -> 128-D embeddings matched against 183 cards)
 *  - elixir_digits.onnx   ([1, 32, 32, 3] uint8   -> CTC elixir digit OCR fallback)
 *  - tower_hp_digits.onnx ([2, 32, 80, 3] uint8   -> CTC enemy princess tower HP OCR)
 */
class VisionEngine(context: Context) {

    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val unitsSession: OrtSession
    private val cardSession: OrtSession
    private val elixirSession: OrtSession
    private val towerSession: OrtSession

    private val cardNames: Array<String>
    private val cardVectors: FloatArray // [numCards * 128], already L2-normalized
    private val numCards: Int

    // Reusable direct ByteBuffers (zero per-frame heap churn!)
    private val unitsBuf: ByteBuffer = ByteBuffer.allocateDirect(1 * 480 * 352 * 3).order(ByteOrder.nativeOrder())
    private val cardsBuf: ByteBuffer = ByteBuffer.allocateDirect(4 * 72 * 56 * 3).order(ByteOrder.nativeOrder())
    private val elixirBuf: ByteBuffer = ByteBuffer.allocateDirect(1 * 32 * 32 * 3).order(ByteOrder.nativeOrder())
    private val towersBuf: ByteBuffer = ByteBuffer.allocateDirect(2 * 32 * 80 * 3).order(ByteOrder.nativeOrder())

    // Reusable float arrays for zero-GC output reading
    private val tileProbsBuf = FloatArray(220 * 64 * 36)
    private val footOffsetsBuf = FloatArray(2 * 64 * 36)
    private val cardEmbBuf = FloatArray(4 * 128)
    private val elixirProbsBuf = FloatArray(8 * 11)
    private val towerProbsBuf = FloatArray(2 * 40 * 11)

    // Hand cache & tower HP cache
    private var cachedHand: List<String> = listOf("blank", "blank", "blank", "blank")
    private var cachedHandSig: Array<IntArray>? = null
    private val enemyHp = intArrayOf(2534, 2534)
    private var lastHpMs: Long = 0L

    private data class CandidateDet(val ch: Int, val r: Int, val c: Int, val prob: Float)

    init {
        val modelDir = File(context.filesDir, "models_v1").apply { mkdirs() }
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

        val threads = min(4, max(2, Runtime.getRuntime().availableProcessors() / 2))
        val opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(threads)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }

        unitsSession = ortEnv.createSession(File(modelDir, "units_tiles.onnx").absolutePath, opts)
        cardSession = ortEnv.createSession(File(modelDir, "card_embedder.onnx").absolutePath, opts)
        elixirSession = ortEnv.createSession(File(modelDir, "elixir_digits.onnx").absolutePath, opts)
        towerSession = ortEnv.createSession(File(modelDir, "tower_hp_digits.onnx").absolutePath, opts)
        opts.close()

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
        if (outFile.exists() && outFile.length() > 0L) return
        val tmp = File(outFile.parentFile, "$assetName.tmp")
        context.assets.open(assetName).use { input ->
            FileOutputStream(tmp).use { output ->
                input.copyTo(output, bufferSize = 65536)
            }
        }
        tmp.renameTo(outFile)
    }

    fun invalidateHand() {
        cachedHandSig = null
    }

    fun resetBattleState() {
        cachedHandSig = null
        cachedHand = listOf("blank", "blank", "blank", "blank")
        enemyHp[0] = 2534
        enemyHp[1] = 2534
        lastHpMs = 0L
    }

    fun close() {
        runCatching { unitsSession.close() }
        runCatching { cardSession.close() }
        runCatching { elixirSession.close() }
        runCatching { towerSession.close() }
    }

    /**
     * Full on-device inference pass on an ARGB_8888 frame pixel buffer.
     * Typically completes in ~70-130ms on ARM64 mobile CPUs.
     */
    fun parse(pixels: IntArray, w: Int, h: Int): VisionState {
        val t0 = SystemClock.elapsedRealtime()
        val tall = (h.toFloat() / max(1, w).toFloat()) > 1.92f

        // 1) Instant Pink Elixir Bar Scan (< 0.2ms)
        var elixir = scanElixirBar(pixels, w, h, tall)
        if (elixir == 0) {
            val (txt, conf) = runElixirOcr(pixels, w, h, tall)
            val parsed = txt.toIntOrNull()
            if (parsed != null && parsed in 0..10 && conf >= 0.85f) {
                elixir = parsed
            } else {
                resetBattleState()
                return VisionState(
                    inBattle = false,
                    elixir = 0,
                    hand = listOf("blank", "blank", "blank", "blank"),
                    ready = listOf(false, false, false, false),
                    allies = emptyList(),
                    enemies = emptyList(),
                    enemyHp = enemyHp.copyOf(),
                    tall = tall,
                    inferenceMs = SystemClock.elapsedRealtime() - t0
                )
            }
        }

        // 2) Exact 4-Slot Card Hand Recognition (cached when unchanged, ~15ms on card draw)
        val cardBoxes = getCardBoxes(w, h, tall)
        val ready = BooleanArray(4) { i -> isCropColored(pixels, w, h, cardBoxes[i]) }
        val sig = Array(4) { i -> computeGraySig12x16(pixels, w, h, cardBoxes[i]) }
        val prevSig = cachedHandSig
        val maxSlotDiff = if (prevSig == null) 999f else {
            var md = 0f
            for (i in 0 until 4) {
                var sum = 0
                val a = sig[i]
                val b = prevSig[i]
                for (k in a.indices) sum += abs(a[k] - b[k])
                val mean = sum.toFloat() / a.size.toFloat()
                if (mean > md) md = mean
            }
            md
        }

        val hand = if (maxSlotDiff < 5.5f && cachedHand.none { it == "blank" }) {
            cachedHand
        } else {
            val recognized = runCardEmbedder(pixels, w, h, cardBoxes)
            cachedHand = recognized
            cachedHandSig = sig
            recognized
        }

        // 3) Full 110-Unit Neural Detector (units_tiles.onnx) EVERY battle frame!
        val (allies, enemies) = runUnitsDetector(pixels, w, h, tall)

        // 4) Enemy Princess Tower HP OCR every 3.5 seconds (~12ms)
        val nowMs = SystemClock.elapsedRealtime()
        if (nowMs - lastHpMs >= 3500L) {
            lastHpMs = nowMs
            runTowerHpOcr(pixels, w, h, tall)
        }

        return VisionState(
            inBattle = true,
            elixir = elixir,
            hand = hand,
            ready = ready.toList(),
            allies = allies,
            enemies = enemies,
            enemyHp = enemyHp.copyOf(),
            tall = tall,
            inferenceMs = SystemClock.elapsedRealtime() - t0
        )
    }

    /** Scans the Lobby screen for blue OK (#38A3FF) or gold Battle (#FFBC18) buttons. */
    fun findLobbyButton(pixels: IntArray, w: Int, h: Int): LobbyTarget? {
        // Blue OK button at bottom-center (post-match screen)
        findColorCenter(
            pixels, w, h,
            x1 = (w * 0.30f).toInt(), y1 = (h * 0.80f).toInt(),
            x2 = (w * 0.70f).toInt(), y2 = (h * 0.93f).toInt(),
            tr = 56, tg = 163, tb = 255, tol = 36, minHits = 25
        )?.let { (cx, cy) ->
            return LobbyTarget(cx * 100f / w, cy * 100f / h, "OK")
        }

        // Gold Battle button on main lobby
        findColorCenter(
            pixels, w, h,
            x1 = (w * 0.25f).toInt(), y1 = (h * 0.68f).toInt(),
            x2 = (w * 0.75f).toInt(), y2 = (h * 0.84f).toInt(),
            tr = 255, tg = 188, tb = 24, tol = 36, minHits = 35
        )?.let { (cx, cy) ->
            return LobbyTarget(cx * 100f / w, cy * 100f / h, "Battle")
        }

        return null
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

    private fun scanElixirBar(pixels: IntArray, w: Int, h: Int, tall: Boolean): Int {
        val xs0 = (w * 0.305f).toInt().coerceIn(0, w - 2)
        val xs1 = (w * 0.955f).toInt().coerceIn(xs0 + 1, w)
        val span = (xs1 - xs0).toFloat()
        val ys = if (tall) {
            intArrayOf((h * 0.976f).toInt(), (h * 0.980f).toInt(), (h * 0.984f).toInt())
        } else {
            intArrayOf((h * 0.968f).toInt(), (h * 0.974f).toInt(), (h * 0.980f).toInt())
        }

        var best = 0
        for (eyRaw in ys) {
            val ey = eyRaw.coerceIn(0, h - 1)
            val rowOff = ey * w
            var lastPink = -1
            for (x in xs0 until xs1) {
                val p = pixels[rowOff + x]
                val r = (p shr 16) and 0xFF
                val g = (p shr 8) and 0xFF
                val b = p and 0xFF
                if (r > 155 && b > 135 && g < 145 && (r + b - 2 * g) > 125) {
                    lastPink = x - xs0
                }
            }
            if (lastPink >= 0) {
                val est = min(10, ceil((lastPink + 1).toDouble() / (span / 10.0)).toInt())
                if (est > best) best = est
            }
        }
        return best
    }

    private fun runElixirOcr(pixels: IntArray, w: Int, h: Int, tall: Boolean): Pair<String, Float> {
        val x1: Int; val y1: Int; val x2: Int; val y2: Int
        if (tall) {
            x1 = (w * 0.255f).toInt(); y1 = (h * 0.962f).toInt()
            x2 = (w * 0.325f).toInt(); y2 = (h * 0.996f).toInt()
        } else {
            x1 = (w * (100f / 368f)).toInt(); y1 = (h * (618f / 652f)).toInt()
            x2 = (w * (132f / 368f)).toInt(); y2 = (h * (646f / 652f)).toInt()
        }

        elixirBuf.clear()
        extractResizedRgb(pixels, w, h, x1, y1, x2, y2, 32, 32, elixirBuf)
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

    /** Exact match to Python colored(): 92nd percentile of max channel diff > 34. */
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

    private fun runCardEmbedder(pixels: IntArray, w: Int, h: Int, boxes: Array<IntArray>): List<String> {
        cardsBuf.clear()
        for (i in 0 until 4) {
            val b = boxes[i]
            extractResizedRgb(pixels, w, h, b[0], b[1], b[2], b[3], 56, 72, cardsBuf)
        }
        cardsBuf.rewind()

        OnnxTensor.createTensor(ortEnv, cardsBuf, longArrayOf(4L, 72L, 56L, 3L), OnnxJavaType.UINT8).use { tensor ->
            cardSession.run(mapOf("images" to tensor)).use { result ->
                val out = result[0] as OnnxTensor
                out.floatBuffer.get(cardEmbBuf, 0, 4 * 128)
            }
        }

        val hand = ArrayList<String>(4)
        val used = HashSet<String>()
        val scores = FloatArray(numCards)
        val topIdx = IntArray(10)

        for (slot in 0 until 4) {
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

            // Pick top-10 matches, select highest-similarity unused card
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
                if (nm == "blank" || nm !in used) {
                    chosen = nm
                    if (nm != "blank") used.add(nm)
                    break
                }
            }
            hand.add(chosen)
        }
        return hand
    }

    private fun runUnitsDetector(
        pixels: IntArray, w: Int, h: Int, tall: Boolean
    ): Pair<List<DetectedUnit>, List<DetectedUnit>> {
        val x1: Int; val y1: Int; val x2: Int; val y2: Int
        if (tall) {
            x1 = (w * 0.022f).toInt(); y1 = (h * 0.060f).toInt()
            x2 = (w * 0.978f).toInt(); y2 = (h * 0.745f).toInt()
        } else {
            x1 = (w * (8f / 368f)).toInt(); y1 = (h * (33f / 652f)).toInt()
            x2 = (w * (360f / 368f)).toInt(); y2 = (h * (513f / 652f)).toInt()
        }

        unitsBuf.clear()
        extractResizedRgb(pixels, w, h, x1, y1, x2, y2, 352, 480, unitsBuf)
        unitsBuf.rewind()

        OnnxTensor.createTensor(ortEnv, unitsBuf, longArrayOf(1L, 480L, 352L, 3L), OnnxJavaType.UINT8).use { tensor ->
            unitsSession.run(mapOf("images" to tensor)).use { result ->
                val probsTensor = result.get("tile_probs").get() as OnnxTensor
                val offsetsTensor = result.get("foot_offsets").get() as OnnxTensor
                probsTensor.floatBuffer.get(tileProbsBuf, 0, 220 * 64 * 36)
                offsetsTensor.floatBuffer.get(footOffsetsBuf, 0, 2 * 64 * 36)
            }
        }

        val cands = ArrayList<CandidateDet>(32)
        val planeSize = 64 * 36
        for (ch in 0 until 220) {
            val chOff = ch * planeSize
            for (r in 0 until 64) {
                val rOff = chOff + r * 36
                for (c in 0 until 36) {
                    val p = tileProbsBuf[rOff + c]
                    if (p >= 0.43f) {
                        cands.add(CandidateDet(ch, r, c, p))
                    }
                }
            }
        }

        cands.sortByDescending { it.prob }

        val allies = ArrayList<DetectedUnit>(16)
        val enemies = ArrayList<DetectedUnit>(16)
        val keptByCh = HashMap<Int, ArrayList<Pair<Float, Float>>>()

        for (cd in cands) {
            val rc = cd.r * 36 + cd.c
            val offY = footOffsetsBuf[rc]
            val offX = footOffsetsBuf[planeSize + rc]
            val tx = ((cd.c + offX) * 0.5f).coerceIn(0f, 17.9f)
            val ty = (31.5f - (cd.r + offY) * 0.5f).coerceIn(0f, 31.5f)
            if (ty < 1.3f || ty > 30.2f) continue

            val unitName = GameConstants.DETECTOR_UNITS[cd.ch / 2]
            if (unitName !in GameConstants.AIR_UNITS) {
                var inTower = false
                for (tb in GameConstants.TOWER_BOXES) {
                    if (tx in tb.x1..tb.x2 && ty in tb.y1..tb.y2) {
                        inTower = true
                        break
                    }
                }
                if (inTower) continue
            }

            val prev = keptByCh.getOrPut(cd.ch) { ArrayList(4) }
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
            if ((cd.ch and 1) == 1) enemies.add(det) else allies.add(det)
        }
        return allies to enemies
    }

    private fun runTowerHpOcr(pixels: IntArray, w: Int, h: Int, tall: Boolean) {
        val boxes = if (tall) {
            arrayOf(
                intArrayOf((w * 0.16f).toInt(), (h * 0.16f).toInt(), (w * 0.35f).toInt(), (h * 0.205f).toInt()),
                intArrayOf((w * 0.65f).toInt(), (h * 0.16f).toInt(), (w * 0.84f).toInt(), (h * 0.205f).toInt())
            )
        } else {
            arrayOf(
                intArrayOf((w * (65f / 368f)).toInt(), (h * (104f / 652f)).toInt(), (w * (129f / 368f)).toInt(), (h * (136f / 652f)).toInt()),
                intArrayOf((w * (245f / 368f)).toInt(), (h * (104f / 652f)).toInt(), (w * (309f / 368f)).toInt(), (h * (136f / 652f)).toInt())
            )
        }

        towersBuf.clear()
        for (i in 0 until 2) {
            val b = boxes[i]
            extractResizedRgb(pixels, w, h, b[0], b[1], b[2], b[3], 80, 32, towersBuf)
        }
        towersBuf.rewind()

        OnnxTensor.createTensor(ortEnv, towersBuf, longArrayOf(2L, 32L, 80L, 3L), OnnxJavaType.UINT8).use { tensor ->
            towerSession.run(mapOf("images" to tensor)).use { result ->
                val out = result[0] as OnnxTensor
                out.floatBuffer.get(towerProbsBuf, 0, 2 * 40 * 11)
            }
        }

        for (i in 0 until 2) {
            val (txt, conf) = decodeCtc(towerProbsBuf, i * 40 * 11, 40, 11)
            val hp = txt.toIntOrNull()
            if (hp != null && hp in 1..5000 && conf >= 0.72f) {
                enemyHp[i] = hp
            }
        }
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

    /**
     * Zero-allocation crop + resize directly from ARGB_8888 IntArray into a direct RGB ByteBuffer.
     * Uses 2x2 / area sampling when downscaling and bilinear interpolation when upscaling.
     */
    private fun extractResizedRgb(
        pixels: IntArray, srcW: Int, srcH: Int,
        rawX1: Int, rawY1: Int, rawX2: Int, rawY2: Int,
        dstW: Int, dstH: Int,
        outBuf: ByteBuffer
    ) {
        val x1 = rawX1.coerceIn(0, srcW - 1)
        val y1 = rawY1.coerceIn(0, srcH - 1)
        val x2 = rawX2.coerceIn(x1 + 1, srcW)
        val y2 = rawY2.coerceIn(y1 + 1, srcH)
        val bw = (x2 - x1).toFloat()
        val bh = (y2 - y1).toFloat()
        val scaleX = bw / dstW.toFloat()
        val scaleY = bh / dstH.toFloat()

        if (scaleX >= 1.5f || scaleY >= 1.5f) {
            // Fast area averaging for downscaling (anti-aliased like cv2.INTER_AREA)
            for (dy in 0 until dstH) {
                val sy0 = (y1 + (dy * scaleY).toInt()).coerceIn(y1, y2 - 1)
                val sy1 = (y1 + ((dy + 1) * scaleY).toInt()).coerceIn(sy0 + 1, y2)
                for (dx in 0 until dstW) {
                    val sx0 = (x1 + (dx * scaleX).toInt()).coerceIn(x1, x2 - 1)
                    val sx1 = (x1 + ((dx + 1) * scaleX).toInt()).coerceIn(sx0 + 1, x2)
                    var rSum = 0; var gSum = 0; var bSum = 0; var cnt = 0
                    var sy = sy0
                    while (sy < sy1) {
                        val rowOff = sy * srcW
                        var sx = sx0
                        while (sx < sx1) {
                            val p = pixels[rowOff + sx]
                            rSum += (p shr 16) and 0xFF
                            gSum += (p shr 8) and 0xFF
                            bSum += p and 0xFF
                            cnt++
                            sx++
                        }
                        sy++
                    }
                    outBuf.put((rSum / cnt).toByte())
                    outBuf.put((gSum / cnt).toByte())
                    outBuf.put((bSum / cnt).toByte())
                }
            }
        } else {
            // Bilinear interpolation for near-1:1 or upscaling
            for (dy in 0 until dstH) {
                val fy = (y1 + (dy + 0.5f) * scaleY - 0.5f).coerceIn(y1.toFloat(), (y2 - 1).toFloat())
                val iy0 = fy.toInt()
                val iy1 = min(iy0 + 1, y2 - 1)
                val wy = fy - iy0
                val rOff0 = iy0 * srcW
                val rOff1 = iy1 * srcW

                for (dx in 0 until dstW) {
                    val fx = (x1 + (dx + 0.5f) * scaleX - 0.5f).coerceIn(x1.toFloat(), (x2 - 1).toFloat())
                    val ix0 = fx.toInt()
                    val ix1 = min(ix0 + 1, x2 - 1)
                    val wx = fx - ix0

                    val p00 = pixels[rOff0 + ix0]
                    val p01 = pixels[rOff0 + ix1]
                    val p10 = pixels[rOff1 + ix0]
                    val p11 = pixels[rOff1 + ix1]

                    val w00 = (1f - wx) * (1f - wy)
                    val w01 = wx * (1f - wy)
                    val w10 = (1f - wx) * wy
                    val w11 = wx * wy

                    val r = (((p00 shr 16) and 0xFF) * w00 + ((p01 shr 16) and 0xFF) * w01 +
                            ((p10 shr 16) and 0xFF) * w10 + ((p11 shr 16) and 0xFF) * w11).toInt().coerceIn(0, 255)
                    val g = (((p00 shr 8) and 0xFF) * w00 + ((p01 shr 8) and 0xFF) * w01 +
                            ((p10 shr 8) and 0xFF) * w10 + ((p11 shr 8) and 0xFF) * w11).toInt().coerceIn(0, 255)
                    val b = ((p00 and 0xFF) * w00 + (p01 and 0xFF) * w01 +
                            (p10 and 0xFF) * w10 + (p11 and 0xFF) * w11).toInt().coerceIn(0, 255)

                    outBuf.put(r.toByte())
                    outBuf.put(g.toByte())
                    outBuf.put(b.toByte())
                }
            }
        }
    }
}
