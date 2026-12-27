package com.crhog26.vision

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.SystemClock
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.nio.LongBuffer
import kotlin.math.exp
import kotlin.math.max
import kotlin.math.min

data class RoyalePolicyDecision(
    val actProb: Float,
    val slot: Int,
    val card: String,
    val tx: Float,
    val ty: Float,
    val slotProb: Float,
    val tileProb: Float,
    val inferMs: Long
)

/**
 * Exact on-device RoyaleGym SpatialObsBuilder(card_identity=True) + RoyaleLearn FactoredPolicyHead
 * ONNX Runtime inference engine (~2ms on Android ARM64!).
 *
 * Trained via official RoyaleImitate (520 Ranked pro IL_Replay battles: 320 Hog 2.6 + 200 Meta)
 * + RoyaleLearn PPO Self-Play RL with reference_kl anchoring on RoyaleSim!
 */
class RoyalePolicyEngine(context: Context) {

    companion object {
        private const val CHANNELS = 20
        private const val GRID_H = 32
        private const val GRID_W = 18
        private const val PLANE = GRID_H * GRID_W // 576
        private const val N_ACTIONS = 1 + 4 * PLANE // 2305
        private const val CARD_ID_TOWER = 1L
        private const val CARD_ID_OFFSET = 2L
    }

    private data class CastSpell(val tx: Int, val ty: Int, val castSec: Double)

    private val ortEnv: OrtEnvironment = OrtEnvironment.getEnvironment()
    private val opts: OrtSession.SessionOptions
    private val session: OrtSession

    private val numCards: Int
    private val vecSize: Int
    private val snakeToIdx: Map<String, Int>
    private val waterMask: FloatArray
    private val noDeployMask: FloatArray
    private val troopBaseMask: BooleanArray
    private val buildingBaseMask: BooleanArray
    private val rollerBaseMask: BooleanArray

    // Exact vector offsets loaded from royale_layout.json
    private val offOwnElixir: Int
    private val offEnemyElixir: Int
    private val offOwnHandCards: Int
    private val offOwnHandCost: Int
    private val offOwnHandAfford: Int
    private val offOwnHandPending: Int
    private val offOwnPendingCost: Int
    private val offOwnNextCard: Int
    private val offOwnCycle68: Int
    private val offOwnDeck: Int
    private val offOwnLastCard: Int
    private val offOwnTicksSince: Int
    private val offOwnLeaked: Int
    private val offEnemySeen: Int
    private val offEnemyPossible: Int
    private val offEnemyPlays: Int
    private val offOwnTowerHp: Int
    private val offEnemyTowerHp: Int
    private val offCrowns: Int
    private val offKingActive: Int
    private val offClock: Int
    private val offElixirRate: Int
    private val offEnemyLastCard: Int

    // Reusable arrays & direct buffers (zero per-frame heap allocation!)
    private val spatialArr = FloatArray(CHANNELS * PLANE)
    private val maskPlanesArr = FloatArray(4 * PLANE)
    private val vectorArr: FloatArray
    private val maskU8Arr = ByteArray(N_ACTIONS)
    private val cardIdsArr = LongArray(2 * PLANE)

    private val spatialBuf: FloatBuffer =
        ByteBuffer.allocateDirect(spatialArr.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val maskPlanesBuf: FloatBuffer =
        ByteBuffer.allocateDirect(maskPlanesArr.size * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()
    private val vectorBuf: FloatBuffer
    private val maskU8Buf: ByteBuffer =
        ByteBuffer.allocateDirect(N_ACTIONS).order(ByteOrder.nativeOrder())
    private val cardIdsBuf: LongBuffer =
        ByteBuffer.allocateDirect(cardIdsArr.size * 8).order(ByteOrder.nativeOrder()).asLongBuffer()

    private val actProbOut = FloatArray(1)
    private val slotLogProbOut = FloatArray(4)
    private val tileLogProbOut = FloatArray(4 * PLANE)

    // Own match-state tracking (exact 8-card cycle queue + elixir leak + recent spells)
    private val ownDeckSeen = LinkedHashSet<Int>()
    private val ownCycleQueue = ArrayDeque<Int>()
    private var ownLastCardIdx: Int = -1
    private var ownElixirLeaked: Float = 0f
    private var lastTickSec: Double = 0.0
    private var lastPendingSlot: Int = -1
    private var lastPendingCost: Int = 0
    private var lastPendingSec: Double = 0.0
    private val activeSpells = ArrayList<CastSpell>(4)

    init {
        val dir = File(context.filesDir, "models_v4").apply { mkdirs() }
        val onnxFile = File(dir, "royale_pro_policy.onnx")
        val layoutFile = File(dir, "royale_layout.json")
        extractAsset(context, "royale_pro_policy.onnx", onnxFile)
        extractAsset(context, "royale_layout.json", layoutFile)

        val meta = JSONObject(layoutFile.readText(Charsets.UTF_8))
        numCards = meta.getInt("num_cards")
        vecSize = meta.getInt("vec_size")
        vectorArr = FloatArray(vecSize)
        vectorBuf = ByteBuffer.allocateDirect(vecSize * 4).order(ByteOrder.nativeOrder()).asFloatBuffer()

        val s2iObj = meta.getJSONObject("snake_to_idx")
        val map = HashMap<String, Int>(s2iObj.length() * 2)
        val keys = s2iObj.keys()
        while (keys.hasNext()) {
            val k = keys.next()
            map[k] = s2iObj.getInt(k)
        }
        snakeToIdx = map

        fun loadFloatMask(key: String): FloatArray {
            val arr = meta.getJSONArray(key)
            return FloatArray(PLANE) { i -> if (arr.getInt(i) != 0) 1f else 0f }
        }
        fun loadBoolMask(key: String): BooleanArray {
            val arr = meta.getJSONArray(key)
            return BooleanArray(PLANE) { i -> arr.getInt(i) != 0 }
        }
        waterMask = loadFloatMask("water_mask")
        noDeployMask = loadFloatMask("no_deploy_mask")
        troopBaseMask = loadBoolMask("troop_base_mask")
        buildingBaseMask = loadBoolMask("building_base_mask")
        rollerBaseMask = loadBoolMask("roller_base_mask")

        val vl = meta.getJSONObject("vector_layout")
        fun off(key: String): Int = vl.getJSONObject(key).getInt("offset")
        offOwnElixir = off("own_elixir")
        offEnemyElixir = off("enemy_elixir")
        offOwnHandCards = off("own_hand_cards")
        offOwnHandCost = off("own_hand_cost")
        offOwnHandAfford = off("own_hand_affordable")
        offOwnHandPending = off("own_hand_pending")
        offOwnPendingCost = off("own_pending_cost")
        offOwnNextCard = off("own_next_card")
        offOwnCycle68 = off("own_cycle_6_8")
        offOwnDeck = off("own_deck")
        offOwnLastCard = off("own_last_card")
        offOwnTicksSince = off("own_ticks_since_play")
        offOwnLeaked = off("own_elixir_leaked")
        offEnemySeen = off("enemy_cards_seen")
        offEnemyPossible = off("enemy_possible_hand")
        offEnemyPlays = off("enemy_plays")
        offOwnTowerHp = off("own_tower_hp")
        offEnemyTowerHp = off("enemy_tower_hp")
        offCrowns = off("crowns")
        offKingActive = off("king_active")
        offClock = off("clock")
        offElixirRate = off("elixir_rate")
        offEnemyLastCard = off("enemy_last_card")

        opts = OrtSession.SessionOptions().apply {
            setIntraOpNumThreads(2)
            setInterOpNumThreads(1)
            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
            runCatching { addXnnpack(mapOf("intra_op_num_threads" to "2")) }
        }
        session = ortEnv.createSession(onnxFile.absolutePath, opts)
    }

    private fun extractAsset(context: Context, assetName: String, outFile: File) {
        // Always check asset size match so updated APK assets never reuse stale files
        val assetLen = runCatching { context.assets.openFd(assetName).length }.getOrDefault(-1L)
        if (outFile.exists() && outFile.length() > 0L && (assetLen <= 0L || outFile.length() == assetLen)) {
            return
        }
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

    fun resetBattle() {
        ownDeckSeen.clear()
        ownCycleQueue.clear()
        ownLastCardIdx = -1
        ownElixirLeaked = 0f
        lastTickSec = 0.0
        lastPendingSlot = -1
        lastPendingCost = 0
        lastPendingSec = 0.0
        activeSpells.clear()
    }

    fun noteOwnPlay(slot: Int, cardName: String, tx: Float, ty: Float, nowSec: Double) {
        val idx = cardIdx(cardName)
        val spec = CardDb.get(cardName)
        lastPendingSlot = slot
        lastPendingCost = spec.elixir
        lastPendingSec = nowSec
        if (idx >= 0) {
            ownLastCardIdx = idx
            ownDeckSeen.add(idx)
            ownCycleQueue.remove(idx)
            ownCycleQueue.addLast(idx)
            while (ownCycleQueue.size > 4) ownCycleQueue.removeFirst()
        }
        if (spec.isSpell) {
            activeSpells.add(CastSpell(tx.toInt().coerceIn(0, 17), ty.toInt().coerceIn(0, 31), nowSec))
            if (activeSpells.size > 4) activeSpells.removeAt(0)
        }
    }

    private fun cardIdx(name: String): Int {
        if (name == "blank" || name.isEmpty()) return -1
        val norm = CardDb.normalize(name)
        return snakeToIdx[norm] ?: -1
    }

    fun predict(
        st: VisionState,
        allies: List<TrackedUnit>,
        enemies: List<TrackedUnit>,
        opp: OpponentTracker,
        elapsedSec: Double,
        dtLastPlaySec: Double,
        nowSec: Double,
        blockedSlot: Int
    ): RoyalePolicyDecision? {
        val t0 = SystemClock.elapsedRealtime()

        // Track elixir leak when sitting at 10
        if (lastTickSec > 0.0) {
            val dt = (nowSec - lastTickSec).coerceIn(0.0, 1.5).toFloat()
            if (st.elixir >= 10) {
                val regen = when {
                    elapsedSec >= 180.0 -> 1f / 0.93f
                    elapsedSec >= 120.0 -> 1f / 1.40f
                    else -> 1f / 2.80f
                }
                ownElixirLeaked = (ownElixirLeaked + dt * regen).coerceAtMost(20f)
            }
        }
        lastTickSec = nowSec

        // Update own known deck & prune expired spells
        val handIdx = IntArray(4) { i ->
            val id = cardIdx(st.hand[i])
            if (id >= 0) {
                ownDeckSeen.add(id)
                ownCycleQueue.remove(id)
            }
            id
        }
        activeSpells.removeAll { nowSec - it.castSec > 1.35 }

        // =========================================================================
        // 1. SPATIAL PLANES (20 x 32 x 18) + CARD_IDS (2 x 32 x 18)
        // =========================================================================
        spatialArr.fill(0f)
        cardIdsArr.fill(0L)

        // Static water (ch 12) & no_deploy (ch 13)
        System.arraycopy(waterMask, 0, spatialArr, 12 * PLANE, PLANE)
        System.arraycopy(noDeployMask, 0, spatialArr, 13 * PLANE, PLANE)

        // Towers (exact RoyaleSim tower cells!)
        val ownLeftAlive = st.allyHp[0] > 0
        val ownRightAlive = st.allyHp[1] > 0
        val enLeftAlive = st.enemyHp[0] > 0
        val enRightAlive = st.enemyHp[1] > 0

        fun markTower(own: Boolean, y: Int, x: Int, hp: Int) {
            if (hp <= 0) return
            val cell = y * GRID_W + x
            val base = if (own) 0 else 5
            spatialArr[(base + 3) * PLANE + cell] = 1f
            spatialArr[(base + 4) * PLANE + cell] = hp / 1000f
            cardIdsArr[(if (own) 0 else PLANE) + cell] = CARD_ID_TOWER
        }
        markTower(true, 3, 9, 4824)
        if (ownLeftAlive) markTower(true, 6, 3, st.allyHp[0])
        if (ownRightAlive) markTower(true, 6, 14, st.allyHp[1])
        markTower(false, 29, 9, 4824)
        if (enLeftAlive) markTower(false, 25, 3, st.enemyHp[0])
        if (enRightAlive) markTower(false, 25, 14, st.enemyHp[1])

        // Enemy troop zone (ch 14): enemy half + open pockets if our princess towers fell
        val ch14 = 14 * PLANE
        for (y in 17 until GRID_H) {
            val rowOff = y * GRID_W
            for (x in 0 until GRID_W) {
                val cell = rowOff + x
                if (noDeployMask[cell] == 0f) {
                    spatialArr[ch14 + cell] = 1f
                }
            }
        }
        if (!ownLeftAlive) {
            for (y in 12..14) for (x in 0..8) spatialArr[ch14 + y * GRID_W + x] = 1f
        }
        if (!ownRightAlive) {
            for (y in 12..14) for (x in 9..17) spatialArr[ch14 + y * GRID_W + x] = 1f
        }

        // Rasterize tracked allies & enemies
        fun rasterizeUnits(list: List<TrackedUnit>, own: Boolean) {
            val base = if (own) 0 else 5
            val depCh = if (own) 10 else 11
            val cidPlane = if (own) 0 else PLANE
            for (u in list) {
                val tx = u.x.toInt().coerceIn(0, GRID_W - 1)
                val ty = u.y.toInt().coerceIn(0, GRID_H - 1)
                val cell = ty * GRID_W + tx
                val spec = CardDb.get(u.unit)
                val ch = when {
                    spec.isBuilding -> base + 2
                    spec.isAir -> base + 1
                    else -> base
                }
                spatialArr[ch * PLANE + cell] += 1f
                spatialArr[(base + 4) * PLANE + cell] += (spec.hp.coerceAtLeast(150f) / 1000f)
                if (u.isNewSpawn) {
                    spatialArr[depCh * PLANE + cell] += 1f
                }
                if (cardIdsArr[cidPlane + cell] == 0L) {
                    val idx = cardIdx(u.unit)
                    if (idx >= 0) {
                        cardIdsArr[cidPlane + cell] = CARD_ID_OFFSET + idx.toLong()
                    }
                }
            }
        }
        rasterizeUnits(allies, own = true)
        rasterizeUnits(enemies, own = false)

        // Active own spells (ch 15 & ch 17)
        for (sp in activeSpells) {
            val cell = sp.ty * GRID_W + sp.tx
            spatialArr[15 * PLANE + cell] = 1f
            spatialArr[17 * PLANE + cell] = 1f
        }

        // Clip spatial planes to [0, 64] (exact SPATIAL_CLIP)
        for (i in spatialArr.indices) {
            if (spatialArr[i] > 64f) spatialArr[i] = 64f
        }

        // =========================================================================
        // 2. MASK PLANES (4 x 32 x 18) + ACTION MASK (2305)
        // =========================================================================
        maskPlanesArr.fill(0f)
        maskU8Arr.fill(0)
        maskU8Arr[0] = 1 // NOOP (wait) is always legal

        val afford = BooleanArray(4)
        val effEl = st.effectiveElixir
        val leftPocketOpen = !enLeftAlive
        val rightPocketOpen = !enRightAlive

        for (s in 0 until 4) {
            val nm = st.hand[s]
            if (nm == "blank" || s == blockedSlot) continue
            val spec = CardDb.get(nm)
            val canAfford = (effEl + 0.15f >= spec.elixir) &&
                (st.ready[s] || st.elixir >= spec.elixir + 1 || st.elixir >= 9)
            afford[s] = canAfford
            if (!canAfford) continue

            val planeOff = s * PLANE
            val actOff = 1 + planeOff
            val isGlobal = (spec.isSpell && !spec.isRoller && spec.name != "royal_delivery") || spec.isDeployAnywhere
            val isRoller = spec.isRoller || spec.name == "royal_delivery"

            if (isGlobal) {
                for (cell in 0 until PLANE) {
                    maskPlanesArr[planeOff + cell] = 1f
                    maskU8Arr[actOff + cell] = 1
                }
            } else {
                val baseMask = when {
                    isRoller -> rollerBaseMask
                    spec.isBuilding -> buildingBaseMask
                    else -> troopBaseMask
                }
                for (cell in 0 until PLANE) {
                    if (baseMask[cell]) {
                        maskPlanesArr[planeOff + cell] = 1f
                        maskU8Arr[actOff + cell] = 1
                    }
                }
                // Pocket deployment when enemy princess tower is destroyed
                if (leftPocketOpen) {
                    for (y in 15..20) {
                        for (x in 0..8) {
                            val cell = y * GRID_W + x
                            if (isRoller || (waterMask[cell] == 0f && noDeployMask[cell] == 0f)) {
                                maskPlanesArr[planeOff + cell] = 1f
                                maskU8Arr[actOff + cell] = 1
                            }
                        }
                    }
                }
                if (rightPocketOpen) {
                    for (y in 15..20) {
                        for (x in 9..17) {
                            val cell = y * GRID_W + x
                            if (isRoller || (waterMask[cell] == 0f && noDeployMask[cell] == 0f)) {
                                maskPlanesArr[planeOff + cell] = 1f
                                maskU8Arr[actOff + cell] = 1
                            }
                        }
                    }
                }
            }
        }

        if (afford.none { it }) return null

        // =========================================================================
        // 3. EXACT 1903-DIM FLAT VECTOR (Matching SpatialObsBuilder.vector_layout)
        // =========================================================================
        vectorArr.fill(0f)
        val stride = numCards + 1 // 144

        vectorArr[offOwnElixir] = (effEl / 10f).coerceIn(0f, 1f)
        vectorArr[offEnemyElixir] = (opp.estimatedOppElixir / 10f).coerceIn(0f, 1f)

        val pendingActive = (nowSec - lastPendingSec) < 0.85
        for (s in 0 until 4) {
            val idx = handIdx[s]
            val slotOneHotIdx = if (idx in 0 until numCards) idx else numCards
            vectorArr[offOwnHandCards + s * stride + slotOneHotIdx] = 1f
            vectorArr[offOwnHandCost + s] = if (st.hand[s] != "blank") CardDb.cost(st.hand[s]) / 10f else 0f
            vectorArr[offOwnHandAfford + s] = if (afford[s]) 1f else 0f
            vectorArr[offOwnHandPending + s] = if (pendingActive && s == lastPendingSlot) 1f else 0f
        }
        vectorArr[offOwnPendingCost] = if (pendingActive) (lastPendingCost / 10f).coerceIn(0f, 1f) else 0f

        // Own cycle queue: pos 5 (own_next_card) and pos 6..8 (own_cycle_6_8)
        val qList = ownCycleQueue.toList()
        val nextIdx = if (qList.isNotEmpty()) qList[0] else numCards
        vectorArr[offOwnNextCard + nextIdx] = 1f
        for (k in 0 until 3) {
            val cIdx = if (k + 1 < qList.size) qList[k + 1] else numCards
            vectorArr[offOwnCycle68 + k * stride + cIdx] = 1f
        }

        // Own deck multi-hot
        for (dIdx in ownDeckSeen) {
            if (dIdx in 0 until numCards) vectorArr[offOwnDeck + dIdx] = 1f
        }

        // Own last card + ticks since play + leaked
        val lastOwn = if (ownLastCardIdx in 0 until numCards) ownLastCardIdx else numCards
        vectorArr[offOwnLastCard + lastOwn] = 1f
        vectorArr[offOwnTicksSince] = ((dtLastPlaySec.toFloat() * 20f) / 600f).coerceIn(0f, 1f)
        vectorArr[offOwnLeaked] = (ownElixirLeaked / 20f).coerceIn(0f, 1f)

        // Enemy seen, possible hand, plays, last card
        for (ec in opp.seenOpponentCards()) {
            val ei = cardIdx(ec)
            if (ei in 0 until numCards) vectorArr[offEnemySeen + ei] = 1f
        }
        for (ec in opp.possibleOpponentHand()) {
            val ei = cardIdx(ec)
            if (ei in 0 until numCards) vectorArr[offEnemyPossible + ei] = 1f
        }
        vectorArr[offEnemyPlays] = (opp.opponentTotalPlays() / 40f).coerceIn(0f, 1f)
        val lastEnIdx = opp.lastOpponentCard()?.let { cardIdx(it) } ?: -1
        vectorArr[offEnemyLastCard + (if (lastEnIdx in 0 until numCards) lastEnIdx else numCards)] = 1f

        // Towers [king, left, right], crowns, king_active
        vectorArr[offOwnTowerHp] = 1f
        vectorArr[offOwnTowerHp + 1] = (st.allyHp[0] / 3052f).coerceIn(0f, 1f)
        vectorArr[offOwnTowerHp + 2] = (st.allyHp[1] / 3052f).coerceIn(0f, 1f)
        vectorArr[offEnemyTowerHp] = 1f
        vectorArr[offEnemyTowerHp + 1] = (st.enemyHp[0] / 3052f).coerceIn(0f, 1f)
        vectorArr[offEnemyTowerHp + 2] = (st.enemyHp[1] / 3052f).coerceIn(0f, 1f)

        val ownCrowns = (if (!enLeftAlive) 1 else 0) + (if (!enRightAlive) 1 else 0)
        val enCrowns = (if (!ownLeftAlive) 1 else 0) + (if (!ownRightAlive) 1 else 0)
        vectorArr[offCrowns] = ownCrowns / 3f
        vectorArr[offCrowns + 1] = enCrowns / 3f
        vectorArr[offKingActive] = if (enCrowns > 0) 1f else 0f
        vectorArr[offKingActive + 1] = if (ownCrowns > 0) 1f else 0f

        // Clock [regLeft/180, inOT, otLeft/120] & elixir rate [1x, 2x, 3x]
        val elSec = elapsedSec.toFloat().coerceAtLeast(0f)
        if (elSec < 180f) {
            vectorArr[offClock] = ((180f - elSec) / 180f).coerceIn(0f, 1f)
            vectorArr[offClock + 1] = 0f
            vectorArr[offClock + 2] = 0f
        } else {
            vectorArr[offClock] = 0f
            vectorArr[offClock + 1] = 1f
            vectorArr[offClock + 2] = ((300f - elSec) / 120f).coerceIn(0f, 1f)
        }
        when {
            elSec >= 240f -> vectorArr[offElixirRate + 2] = 1f
            elSec >= 120f -> vectorArr[offElixirRate + 1] = 1f
            else -> vectorArr[offElixirRate] = 1f
        }

        // =========================================================================
        // 4. RUN ONNX INFERENCE (~2ms on ARM64!)
        // =========================================================================
        spatialBuf.clear(); spatialBuf.put(spatialArr); spatialBuf.rewind()
        maskPlanesBuf.clear(); maskPlanesBuf.put(maskPlanesArr); maskPlanesBuf.rewind()
        vectorBuf.clear(); vectorBuf.put(vectorArr); vectorBuf.rewind()
        maskU8Buf.clear(); maskU8Buf.put(maskU8Arr); maskU8Buf.rewind()
        cardIdsBuf.clear(); cardIdsBuf.put(cardIdsArr); cardIdsBuf.rewind()

        OnnxTensor.createTensor(ortEnv, spatialBuf, longArrayOf(1L, CHANNELS.toLong(), GRID_H.toLong(), GRID_W.toLong())).use { tSp ->
            OnnxTensor.createTensor(ortEnv, maskPlanesBuf, longArrayOf(1L, 4L, GRID_H.toLong(), GRID_W.toLong())).use { tMp ->
                OnnxTensor.createTensor(ortEnv, vectorBuf, longArrayOf(1L, vecSize.toLong())).use { tVec ->
                    OnnxTensor.createTensor(ortEnv, maskU8Buf, longArrayOf(1L, N_ACTIONS.toLong()), OnnxJavaType.UINT8).use { tMask ->
                        OnnxTensor.createTensor(ortEnv, cardIdsBuf, longArrayOf(1L, 2L, GRID_H.toLong(), GRID_W.toLong())).use { tCid ->
                            val inputs = mapOf(
                                "spatial" to tSp,
                                "mask_planes" to tMp,
                                "vector" to tVec,
                                "mask_u8" to tMask,
                                "card_ids" to tCid
                            )
                            session.run(inputs).use { res ->
                                (res.get("act_prob").get() as OnnxTensor).floatBuffer.get(actProbOut, 0, 1)
                                (res.get("slot_log_probs").get() as OnnxTensor).floatBuffer.get(slotLogProbOut, 0, 4)
                                (res.get("tile_log_probs").get() as OnnxTensor).floatBuffer.get(tileLogProbOut, 0, 4 * PLANE)
                            }
                        }
                    }
                }
            }
        }

        val actProb = actProbOut[0].coerceIn(0f, 1f)

        // Pick best affordable slot from FactoredPolicyHead candidate log-probs
        var bestSlot = -1
        var bestSlotLp = -1e8f
        for (s in 0 until 4) {
            if (afford[s] && slotLogProbOut[s] > bestSlotLp) {
                bestSlotLp = slotLogProbOut[s]
                bestSlot = s
            }
        }
        if (bestSlot < 0) return null
        val slotProb = exp(bestSlotLp.toDouble()).toFloat().coerceIn(0f, 1f)

        // Pick highest-probability legal tile for bestSlot
        val baseOff = bestSlot * PLANE
        val actBase = 1 + baseOff
        var bestCell = -1
        var bestTileLp = -1e8f
        for (cell in 0 until PLANE) {
            if (maskU8Arr[actBase + cell].toInt() == 0) continue
            val lp = tileLogProbOut[baseOff + cell]
            if (lp > bestTileLp) {
                bestTileLp = lp
                bestCell = cell
            }
        }
        if (bestCell < 0) return null

        // Exact integer tile coordinates (tileToScreenPct adds +0.5f cell centering itself!)
        val bestX = bestCell % GRID_W
        val bestY = bestCell / GRID_W
        val tileProb = exp(bestTileLp.toDouble()).toFloat().coerceIn(0f, 1f)
        val ms = SystemClock.elapsedRealtime() - t0

        return RoyalePolicyDecision(
            actProb = actProb,
            slot = bestSlot,
            card = st.hand[bestSlot],
            tx = bestX.toFloat(),
            ty = bestY.toFloat(),
            slotProb = slotProb,
            tileProb = tileProb,
            inferMs = ms
        )
    }
}
