package com.crhog26.vision

import ai.onnxruntime.OnnxJavaType
import ai.onnxruntime.OnnxTensor
import ai.onnxruntime.OrtEnvironment
import ai.onnxruntime.OrtSession
import android.content.Context
import android.os.SystemClock
import com.chaquo.python.PyObject
import com.chaquo.python.Python
import com.chaquo.python.android.AndroidPlatform
import org.json.JSONArray
import org.json.JSONObject
import java.io.File
import java.io.FileOutputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import java.util.concurrent.Executors
import java.util.concurrent.atomic.AtomicBoolean

/**
 * 100% ON-DEVICE OFFLINE FirstLight_CR + FL-Royale Neural Brain Engine (v6.0):
 *  - Runs the official 12.68M-parameter FirstLight_CR V4 architecture (4-layer 8-head Relation Graph
 *    Transformer + 512-dim Recurrent LSTM + Spatial ResNet + FiLM Tile Decoder) DIRECTLY ON THE PHONE!
 *  - Uses FL-Royale's pure-NumPy `firstlight_numpy` + Chaquopy Python 3.12 (`mobile_brain.py`) for exact
 *    FAIR observation tensorization (~2ms) and native ARM64 ONNX Runtime 1.32.0 (`v4_hog26_s2_int8.onnx`
 *    + `v4_general_int8.onnx`) for ~25-45ms neural inference!
 *  - ZERO cloud server, ZERO Render sleep, ZERO internet latency, exact 250ms Hall-of-Fame cadence!
 */
object FirstLightOnDeviceBrain {

    private const val MODEL_HOF26_ASSET = "firstlight/v4_hog26_s2_int8.onnx"
    private const val MODEL_PROALL_ASSET = "firstlight/v4_general_int8.onnx"
    private const val SCHEMA_ASSET = "firstlight/abi_schema.json"
    private const val IO_ASSET = "firstlight/abi_io.json"

    private data class TensorSpec(
        val onnxName: String,
        val dtype: String,
        val shape: LongArray,
        val bytes: Int
    )

    private val initExec = Executors.newSingleThreadExecutor()
    private val initializing = AtomicBoolean(false)
    private val inferLock = Any()

    @Volatile
    var isReady: Boolean = false
        private set

    @Volatile
    var loadError: String = ""
        private set

    @Volatile
    var lastInferMs: Long = 0L
        private set

    @Volatile
    var activeModelTag: String = "HOF26"
        private set

    private var appCtx: Context? = null
    private var pyMod: PyObject? = null
    private var ortEnv: OrtEnvironment? = null
    private var ortOpts: OrtSession.SessionOptions? = null
    private var hof26Session: OrtSession? = null
    private var proAllSession: OrtSession? = null
    private var inputSpecs: Array<TensorSpec> = emptyArray()
    private var obsBuffers: Array<ByteBuffer> = emptyArray()
    private var outputNames: Array<String> = emptyArray()

    // Persistent 512-dim LSTM recurrent battle memory (maintained across every 250ms step!)
    private val hidden = FloatArray(512)
    private val cell = FloatArray(512)
    private val hiddenBuf: ByteBuffer = ByteBuffer.allocateDirect(512 * 4).order(ByteOrder.nativeOrder())
    private val cellBuf: ByteBuffer = ByteBuffer.allocateDirect(512 * 4).order(ByteOrder.nativeOrder())
    private val epBuf: ByteBuffer = ByteBuffer.allocateDirect(1).order(ByteOrder.nativeOrder())
    private var episodeStart = true

    fun statusLabel(): String = when {
        isReady -> "محلي 100% ⚡ (${lastInferMs}ms)"
        initializing.get() -> "تحميل عقل FirstLight..."
        loadError.isNotEmpty() -> "خطأ: ${loadError.take(24)}"
        else -> "في الانتظار"
    }

    fun initAsync(context: Context, onReady: ((Boolean) -> Unit)? = null) {
        val app = context.applicationContext
        appCtx = app
        if (isReady) {
            onReady?.invoke(true)
            return
        }
        if (!initializing.compareAndSet(false, true)) return
        initExec.execute {
            try {
                synchronized(inferLock) {
                    if (!isReady) {
                        val t0 = SystemClock.elapsedRealtime()
                        if (!Python.isStarted()) {
                            Python.start(AndroidPlatform(app))
                        }
                        val schemaText = app.assets.open(SCHEMA_ASSET).bufferedReader().use { it.readText() }
                        val ioText = app.assets.open(IO_ASSET).bufferedReader().use { it.readText() }
                        parseAbi(schemaText, ioText)

                        val mod = Python.getInstance().getModule("mobile_brain")
                        mod.callAttr("init_brain", schemaText, 0.28)
                        pyMod = mod

                        val env = OrtEnvironment.getEnvironment()
                        ortEnv = env
                        val opts = OrtSession.SessionOptions().apply {
                            setIntraOpNumThreads(2)
                            setInterOpNumThreads(1)
                            setOptimizationLevel(OrtSession.SessionOptions.OptLevel.ALL_OPT)
                        }
                        ortOpts = opts

                        // Preload Hall-of-Fame Hog 2.6 Specialist 2 (~30.9 MB INT8) at boot
                        val hofFile = extractAssetIfNeeded(app, MODEL_HOF26_ASSET, "v4_hog26_s2_int8.onnx")
                        hof26Session = env.createSession(hofFile.absolutePath, opts)
                        lastInferMs = SystemClock.elapsedRealtime() - t0
                        loadError = ""
                        isReady = true
                    }
                }
            } catch (t: Throwable) {
                loadError = "${t.javaClass.simpleName}: ${t.message ?: ""}"
                isReady = false
            } finally {
                initializing.set(false)
                onReady?.invoke(isReady)
            }
        }
    }

    fun resetMatch(sid: String) {
        if (!isReady) return
        synchronized(inferLock) {
            runCatching { pyMod?.callAttr("reset_session", sid) }
            hidden.fill(0f)
            cell.fill(0f)
            episodeStart = true
        }
    }

    /**
     * Runs ONE full 100% on-device FirstLight_CR recurrent step (~25-45ms on ARM64!):
     *   Python pure-NumPy tensorizer -> native ARM64 ORT 1.32.0 -> Python tempo gate & tile decoder.
     */
    fun decide(
        sid: String,
        tick: Int,
        st: VisionState,
        allies: List<TrackedUnit>,
        enemies: List<TrackedUnit>,
        oppTracker: OpponentTracker,
        mode: String,
        lockedSlot: Int = -1
    ): CloudDecision? {
        if (!isReady) return null
        val t0 = SystemClock.elapsedRealtime()
        return synchronized(inferLock) {
            try {
                val mod = pyMod ?: return null
                val env = ortEnv ?: return null
                val payloadJson = buildPayloadJson(sid, tick, st, allies, enemies, oppTracker, mode, lockedSlot)

                // 1) Pure-NumPy FirstLight_CR tensorization (~2-5ms)
                val prepTuple = mod.callAttr("prepare_step", payloadJson).asList()
                val modelKey = prepTuple[0].toString()
                val resetLstm = prepTuple[1].toBoolean()
                val rawTensors = prepTuple[2].asList()
                activeModelTag = modelKey

                if (resetLstm) {
                    hidden.fill(0f)
                    cell.fill(0f)
                    episodeStart = true
                }

                // 2) Select or lazy-load target ONNX session (HOF26 Specialist 2 vs General 122-card)
                val sess = getSessionForModel(modelKey) ?: return null

                // 3) Build 92 ORT inputs (89 obs + hidden + cell + episode_start) using direct buffers
                val feeds = LinkedHashMap<String, OnnxTensor>(92)
                try {
                    for (i in 0 until 89) {
                        val spec = inputSpecs[i]
                        val bytes = rawTensors[i].toJava(ByteArray::class.java)
                        val buf = obsBuffers[i]
                        buf.clear()
                        buf.put(bytes, 0, minOf(bytes.size, spec.bytes))
                        buf.rewind()
                        feeds[spec.onnxName] = OnnxTensor.createTensor(env, buf, spec.shape, javaType(spec.dtype))
                    }
                    hiddenBuf.clear()
                    hiddenBuf.asFloatBuffer().put(hidden)
                    hiddenBuf.rewind()
                    feeds[inputSpecs[89].onnxName] = OnnxTensor.createTensor(env, hiddenBuf, inputSpecs[89].shape, OnnxJavaType.FLOAT)

                    cellBuf.clear()
                    cellBuf.asFloatBuffer().put(cell)
                    cellBuf.rewind()
                    feeds[inputSpecs[90].onnxName] = OnnxTensor.createTensor(env, cellBuf, inputSpecs[90].shape, OnnxJavaType.FLOAT)

                    epBuf.clear()
                    epBuf.put(if (episodeStart) 1.toByte() else 0.toByte())
                    epBuf.rewind()
                    feeds[inputSpecs[91].onnxName] = OnnxTensor.createTensor(env, epBuf, inputSpecs[91].shape, OnnxJavaType.UINT8)

                    // 4) Native ARM64 C++ ONNX Runtime forward pass (~20-40ms!)
                    val tOrt0 = SystemClock.elapsedRealtime()
                    var pAct = 0f
                    var winVal = 0f
                    var cIdx0 = -1
                    var cUid0 = -1
                    var tCell0 = -1
                    var dBin0 = 0

                    sess.run(feeds).use { res ->
                        pAct = (res.get(outputNames[0]).get() as OnnxTensor).floatBuffer.get(0)
                        winVal = (res.get(outputNames[1]).get() as OnnxTensor).floatBuffer.get(0)
                        cIdx0 = (res.get(outputNames[2]).get() as OnnxTensor).longBuffer.get(0).toInt()
                        cUid0 = (res.get(outputNames[3]).get() as OnnxTensor).longBuffer.get(0).toInt()
                        tCell0 = (res.get(outputNames[4]).get() as OnnxTensor).longBuffer.get(0).toInt()
                        dBin0 = (res.get(outputNames[5]).get() as OnnxTensor).longBuffer.get(0).toInt()

                        val nextH = (res.get(outputNames[6]).get() as OnnxTensor).floatBuffer
                        val nextC = (res.get(outputNames[7]).get() as OnnxTensor).floatBuffer
                        nextH.get(hidden, 0, 512)
                        nextC.get(cell, 0, 512)
                        var finiteOk = pAct.isFinite() && winVal.isFinite()
                        if (finiteOk) {
                            for (k in 0 until 512) {
                                if (!hidden[k].isFinite() || !cell[k].isFinite()) {
                                    finiteOk = false
                                    break
                                }
                            }
                        }
                        if (finiteOk) {
                            episodeStart = false
                        } else {
                            hidden.fill(0f)
                            cell.fill(0f)
                            episodeStart = true
                            pAct = 0f
                            winVal = 0f
                        }
                    }
                    val ortMs = (SystemClock.elapsedRealtime() - tOrt0).toInt()

                    // 5) Patient Hall-of-Fame tempo gate, action recording, & exact tile decode (~0.5ms)
                    val decJson = mod.callAttr(
                        "finish_step_scalar",
                        sid,
                        pAct.toDouble(),
                        winVal.toDouble(),
                        cIdx0,
                        cUid0,
                        tCell0,
                        dBin0,
                        ortMs
                    ).toString()

                    val totalMs = SystemClock.elapsedRealtime() - t0
                    lastInferMs = totalMs
                    val js = JSONObject(decJson)
                    CloudDecision(
                        action = js.optString("a", "wait"),
                        slot = js.optInt("s", -1),
                        tx = js.optDouble("tx", 9.0).toFloat(),
                        ty = js.optDouble("ty", 10.0).toFloat(),
                        card = js.optString("card", ""),
                        isSpell = js.optInt("sp", 0) == 1,
                        isDeployAnywhere = js.optInt("any", 0) == 1,
                        actProb = js.optDouble("p", 0.0).toFloat(),
                        winVal = js.optDouble("v", 0.0).toFloat(),
                        modelTag = js.optString("m", modelKey),
                        serverMs = ortMs,
                        rttMs = totalMs
                    )
                } finally {
                    for (t in feeds.values) runCatching { t.close() }
                }
            } catch (t: Throwable) {
                loadError = "${t.javaClass.simpleName}: ${t.message ?: ""}"
                null
            }
        }
    }

    private fun getSessionForModel(modelKey: String): OrtSession? {
        if (modelKey == "HOF26") return hof26Session
        proAllSession?.let { return it }
        val app = appCtx ?: return hof26Session
        val env = ortEnv ?: return hof26Session
        val opts = ortOpts ?: return hof26Session
        val f = extractAssetIfNeeded(app, MODEL_PROALL_ASSET, "v4_general_int8.onnx")
        val sess = env.createSession(f.absolutePath, opts)
        proAllSession = sess
        return sess
    }

    private fun parseAbi(schemaText: String, ioText: String) {
        val schema = JSONObject(schemaText)
        val io = JSONObject(ioText)
        val sInputs = schema.getJSONArray("inputs")
        val ioInputs = io.getJSONArray("inputs")
        val ioOutputs = io.getJSONArray("outputs")
        inputSpecs = Array(sInputs.length()) { i ->
            val sp = sInputs.getJSONObject(i)
            val shArr = sp.getJSONArray("shape")
            val sh = LongArray(shArr.length()) { k -> shArr.getLong(k) }
            TensorSpec(
                onnxName = ioInputs.getString(i),
                dtype = sp.getString("dtype"),
                shape = sh,
                bytes = sp.getInt("bytes")
            )
        }
        obsBuffers = Array(minOf(89, inputSpecs.size)) { i ->
            ByteBuffer.allocateDirect(inputSpecs[i].bytes).order(ByteOrder.nativeOrder())
        }
        outputNames = Array(ioOutputs.length()) { i -> ioOutputs.getString(i) }
    }

    private fun javaType(dtype: String): OnnxJavaType = when (dtype) {
        "float32" -> OnnxJavaType.FLOAT
        "int64" -> OnnxJavaType.INT64
        "uint8" -> OnnxJavaType.UINT8
        else -> throw IllegalArgumentException("Unsupported dtype: $dtype")
    }

    private fun extractAssetIfNeeded(context: Context, assetPath: String, outName: String): File {
        val dir = File(context.noBackupFilesDir, "firstlight_v6").apply { mkdirs() }
        val outFile = File(dir, outName)
        val assetLen = runCatching { context.assets.openFd(assetPath).length }.getOrDefault(-1L)
        if (outFile.exists() && outFile.length() > 1_000_000L && (assetLen <= 0L || outFile.length() == assetLen)) {
            return outFile
        }
        val tmp = File(dir, "$outName.tmp")
        context.assets.open(assetPath).use { input ->
            FileOutputStream(tmp).use { output ->
                input.copyTo(output, bufferSize = 262144)
            }
        }
        tmp.renameTo(outFile)
        return outFile
    }

    private fun buildPayloadJson(
        sid: String,
        tick: Int,
        st: VisionState,
        allies: List<TrackedUnit>,
        enemies: List<TrackedUnit>,
        oppTracker: OpponentTracker,
        mode: String,
        lockedSlot: Int
    ): String {
        val root = JSONObject()
        root.put("sid", sid)
        root.put("tick", tick)
        root.put("el", (st.effectiveElixir * 100f).toInt() / 100.0)
        root.put("next", st.nextCard)
        root.put("mode", mode)

        val handArr = JSONArray()
        for (c in st.hand) handArr.put(c)
        root.put("hand", handArr)

        val rdyArr = JSONArray()
        for (i in st.ready.indices) {
            rdyArr.put(if (st.ready[i] && i != lockedSlot) 1 else 0)
        }
        root.put("rdy", rdyArr)

        val deckArr = JSONArray()
        for (c in oppTracker.seenAllyCards()) deckArr.put(c)
        root.put("deck", deckArr)

        val alArr = JSONArray()
        for (u in allies) {
            alArr.put(
                JSONArray()
                    .put(u.unit)
                    .put((u.x * 10f).toInt() / 10.0)
                    .put((u.y * 10f).toInt() / 10.0)
                    .put((u.vx * 10f).toInt() / 10.0)
                    .put((u.vy * 10f).toInt() / 10.0)
                    .put(u.id)
                    .put((u.hpFrac * 100f).toInt() / 100.0)
            )
        }
        root.put("al", alArr)

        val enArr = JSONArray()
        for (u in enemies) {
            enArr.put(
                JSONArray()
                    .put(u.unit)
                    .put((u.x * 10f).toInt() / 10.0)
                    .put((u.y * 10f).toInt() / 10.0)
                    .put((u.vx * 10f).toInt() / 10.0)
                    .put((u.vy * 10f).toInt() / 10.0)
                    .put(u.id)
                    .put((u.hpFrac * 100f).toInt() / 100.0)
            )
        }
        root.put("en", enArr)

        root.put("ehp", JSONArray().put(st.enemyHp[0]).put(st.enemyHp[1]))
        root.put("ahp", JSONArray().put(st.allyHp[0]).put(st.allyHp[1]))
        return root.toString()
    }
}
