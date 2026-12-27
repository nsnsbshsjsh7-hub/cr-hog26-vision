package com.crhog26.vision

import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.SystemClock
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.abs
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

data class PolicyDecision(
    val playProb: Float,
    val slot: Int,
    val card: String,
    val tx: Float,
    val ty: Float,
    val cardConf: Float,
    val inferMs: Long
)

/**
 * Runs our trained CRProPolicyNet ONNX Transformer (trained on FirstLight_CR IL_Replay pro matches
 * replayed through ClashAI's RoyaleSim engine + RL fine-tuning) in ~2-4ms on Android ARM64!
 */
class NeuralPolicyEngine(context: Context) {

    companion object {
        private const val MAX_UNITS = 32
        private const val N_SCALARS = 18
        private const val GRID_W = 18
        private const val GRID_H = 32
        private const val N_CELLS = GRID_W * GRID_H // 576
    }

    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val opts: OrtSession.SessionOptions
    private val session: OrtSession
    private val nameToId: Map<String, Int>

    // Reusable direct buffers (zero per-frame heap allocation!)
    private val unitIdsBuf: LongBuffer = ByteBuffer.allocateDirect(MAX_UNITS * 8).order(ByteOrder.nativeOrder()).asLongBuffer()
    private val unitFeatsBuf: FloatBuffer = ByteBuffer.allocateDirect(MAX_UNITS * 8 * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val handIdsBuf: LongBuffer = ByteBuffer.allocateDirect(4 * 8).order(ByteOrder.nativeOrder()).asLongBuffer()
    private val scalarsBuf: FloatBuffer = ByteBuffer.allocateDirect(N_SCALARS * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

    private val playOut = FloatArray(1)
    private val cardOut = FloatArray(4)
    private val cellOut = FloatArray(4 * N_CELLS)

    init {
        val dir = File(context.filesDir, "models_v3").apply { mkdirs() }
        extractAsset(context, "cr_pro_policy.onnx", File(dir, "cr_pro_policy.onnx"))
        extractAsset(context, "policy_vocab.txt", File(dir, "policy_vocab.txt"))

        val vocabLines = File(dir, "policy_vocab.txt")
            .readLines()
            .map { it.trim() }
            .filter { it.isNotEmpty() }
        val map = HashMap<String, Int>(vocabLines.size * 2)
        for (i in vocabLines.indices) {
            map[vocabLines[i]] = i
        }
        nameToId = map

        opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
        }
        session = ortEnv.createSession(File(dir, "cr_pro_policy.onnx").absolutePath, opts)
    }

    private fun extractAsset(context: Context, assetName: String, outFile: File) {
        if (outFile.exists() && outFile.length() > 0L) return
        val tmp = File(outFile.parentFile, "$assetName.tmp")
        context.assets.open(assetName).use { input ->
            FileOutputStream(tmp).use { output ->
                input.copyTo(output, bufferSize = 32768)
            }
        }
        tmp.renameTo(outFile)
    }

    fun close() {
        runCatching { session.close() }
        runCatching { opts.close() }
    }

    private fun vocabId(name: String): Int {
        if (name == "blank") return 0
        val norm = CardDb.normalize(name)
        return nameToId[norm] ?: 0
    }

    fun predict(
        st: VisionState,
        allies: List<TrackedUnit>,
        enemies: List<TrackedUnit>,
        opp: OpponentTracker,
        elapsedSec: Double,
        dtLastPlaySec: Double,
        blockedSlot: Int
    ): PolicyDecision? {
        val t0 = SystemClock.elapsedRealtime()

        // 1) Pack up to 32 units sorted by proximity to river |y - 16|
        val combined = ArrayList<Pair<Boolean, TrackedUnit>>(allies.size + enemies.size)
        for (u in enemies) combined.add(false to u)
        for (u in allies) combined.add(true to u)
        combined.sortBy { abs(it.second.y - 16.0f) }

        unitIdsBuf.clear()
        unitFeatsBuf.clear()
        val nUnits = min(MAX_UNITS, combined.size)
        for (i in 0 until MAX_UNITS) {
            if (i < nUnits) {
                val (isAlly, u) = combined[i]
                val cid = vocabId(u.unit)
                val spec = CardDb.get(u.unit)
                unitIdsBuf.put(cid.toLong())
                unitFeatsBuf.put(if (isAlly) 1f else 0f)
                unitFeatsBuf.put(if (isAlly) 0f else 1f)
                unitFeatsBuf.put((u.x / 18f).coerceIn(0f, 1f))
                unitFeatsBuf.put((u.y / 32f).coerceIn(0f, 1f))
                unitFeatsBuf.put((u.vx / 4f).coerceIn(-1f, 1f))
                unitFeatsBuf.put((u.vy / 4f).coerceIn(-1f, 1f))
                unitFeatsBuf.put(if (spec.isAir) 1f else 0f)
                unitFeatsBuf.put(spec.elixir / 10f)
            } else {
                unitIdsBuf.put(0L)
                for (k in 0 until 8) unitFeatsBuf.put(0f)
            }
        }
        unitIdsBuf.rewind()
        unitFeatsBuf.rewind()

        // 2) Pack 4 hand IDs & compute affordable mask
        handIdsBuf.clear()
        val handCids = IntArray(4)
        val afford = BooleanArray(4)
        val effEl = st.effectiveElixir
        for (i in 0 until 4) {
            val nm = st.hand[i]
            val cid = vocabId(nm)
            handCids[i] = cid
            handIdsBuf.put(cid.toLong())
            if (nm != "blank" && i != blockedSlot) {
                val cost = CardDb.cost(nm)
                afford[i] = (effEl + 0.15f >= cost) && (st.ready[i] || st.elixir >= cost + 1 || st.elixir >= 9)
            }
        }
        handIdsBuf.rewind()

        // 3) Pack 18 scalars (100% identical to train/build_pro_dataset.py!)
        scalarsBuf.clear()
        scalarsBuf.put((st.effectiveElixir / 10f).coerceIn(0f, 1f))
        scalarsBuf.put((opp.estimatedOppElixir / 10f).coerceIn(0f, 1f))
        scalarsBuf.put((elapsedSec.toFloat().coerceAtMost(300f)) / 180f)
        scalarsBuf.put(if (elapsedSec >= 120.0) 1f else 0f)
        scalarsBuf.put(if (elapsedSec >= 180.0) 1f else 0f)
        for (i in 0 until 4) scalarsBuf.put(if (afford[i]) 1f else 0f)
        for (i in 0 until 4) scalarsBuf.put(if (st.hand[i] != "blank") CardDb.cost(st.hand[i]) / 10f else 1f)
        scalarsBuf.put((st.allyHp[0] / 3052f).coerceIn(0f, 1.5f))
        scalarsBuf.put((st.allyHp[1] / 3052f).coerceIn(0f, 1.5f))
        scalarsBuf.put((st.enemyHp[0] / 3052f).coerceIn(0f, 1.5f))
        scalarsBuf.put((st.enemyHp[1] / 3052f).coerceIn(0f, 1.5f))
        scalarsBuf.put((dtLastPlaySec.toFloat().coerceIn(0f, 5f)) / 5f)
        scalarsBuf.rewind()

        // 4) Run ONNX inference (~2-4ms!)
        OnnxTensor.createTensor(ortEnv, unitIdsBuf, longArrayOf(1L, MAX_UNITS.toLong())).use { tUi ->
            OnnxTensor.createTensor(ortEnv, unitFeatsBuf, longArrayOf(1L, MAX_UNITS.toLong(), 8L)).use { tUf ->
                OnnxTensor.createTensor(ortEnv, handIdsBuf, longArrayOf(1L, 4L)).use { tHi ->
                    OnnxTensor.createTensor(ortEnv, scalarsBuf, longArrayOf(1L, N_SCALARS.toLong())).use { tSc ->
                        val inputs = mapOf(
                            "unit_ids" to tUi,
                            "unit_feats" to tUf,
                            "hand_ids" to tHi,
                            "scalars" to tSc
                        )
                        session.run(inputs).use { res ->
                            (res.get("play_logit").get() as OnnxTensor).floatBuffer.get(playOut, 0, 1)
                            (res.get("card_logits").get() as OnnxTensor).floatBuffer.get(cardOut, 0, 4)
                            (res.get("cell_logits").get() as OnnxTensor).floatBuffer.get(cellOut, 0, 4 * N_CELLS)
                        }
                    }
                }
            }
        }

        val playProb = (1.0 / (1.0 + exp(-playOut[0].toDouble()))).toFloat()

        // Pick best affordable card via pointer logits
        var bestSlot = -1
        var bestCardLogit = -1e9f
        for (i in 0 until 4) {
            if (afford[i] && cardOut[i] > bestCardLogit) {
                bestCardLogit = cardOut[i]
                bestSlot = i
            }
        }
        if (bestSlot < 0) return null

        // Softmax confidence over affordable cards
        var sumExp = 0.0
        for (i in 0 until 4) {
            if (afford[i]) sumExp += exp((cardOut[i] - bestCardLogit).toDouble())
        }
        val cardConf = (1.0 / max(1.0, sumExp)).toFloat()

        val cardName = st.hand[bestSlot]
        val spec = CardDb.get(cardName)

        // Pick best legal tile from card-conditioned cell_logits[bestSlot]
        val baseOff = bestSlot * N_CELLS
        val anywhere = (spec.isSpell && !spec.isRoller && spec.name != "royal_delivery") || spec.isDeployAnywhere
        val leftPocket = st.enemyHp[0] == 0
        val rightPocket = st.enemyHp[1] == 0

        var bestCell = -1
        var bestCellVal = -1e9f
        for (ty in 0 until GRID_H) {
            for (tx in 0 until GRID_W) {
                val legal = if (anywhere) {
                    ty in 2..29 && tx in 1..16
                } else {
                    val onOwnHalf = ty in 1..14 &&
                        !(ty in 1..4 && tx in 7..10) &&
                        !(ty in 5..7 && tx in 2..4) &&
                        !(ty in 5..7 && tx in 13..15)
                    val inPocket = (leftPocket && ty in 15..20 && tx in 0..8) ||
                        (rightPocket && ty in 15..20 && tx in 9..17)
                    onOwnHalf || inPocket
                }
                if (!legal) continue
                val idx = ty * GRID_W + tx
                val v = cellOut[baseOff + idx]
                if (v > bestCellVal) {
                    bestCellVal = v
                    bestCell = idx
                }
            }
        }
        if (bestCell < 0) return null

        val outTx = (bestCell % GRID_W) + 0.5f
        val outTy = (bestCell / GRID_W) + 0.5f
        val ms = SystemClock.elapsedRealtime() - t0
        return PolicyDecision(playProb, bestSlot, cardName, outTx, outTy, cardConf, ms)
    }
}
