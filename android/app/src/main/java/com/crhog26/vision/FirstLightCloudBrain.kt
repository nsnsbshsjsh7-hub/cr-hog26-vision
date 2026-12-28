package com.crhog26.vision

import android.os.SystemClock
import okhttp3.ConnectionPool
import okhttp3.MediaType.Companion.toMediaType
import okhttp3.OkHttpClient
import okhttp3.Request
import okhttp3.RequestBody.Companion.toRequestBody
import org.json.JSONArray
import org.json.JSONObject
import java.util.concurrent.Executors
import java.util.concurrent.TimeUnit
import java.util.concurrent.atomic.AtomicBoolean

data class CloudDecision(
    val action: String, // "play" or "wait"
    val slot: Int,
    val tx: Float,
    val ty: Float,
    val card: String,
    val isSpell: Boolean,
    val isDeployAnywhere: Boolean,
    val actProb: Float,
    val winVal: Float,
    val modelTag: String, // "HOF26" or "ProAll"
    val serverMs: Int,
    val rttMs: Long
)

/**
 * Persistent HTTP/2 Keep-Alive client for the 100% Free FirstLight_CR Hall-of-Fame Brain Server
 * (`https://cr-hog26-vision.onrender.com`).
 *
 * Sends ONLY a ~550-byte JSON board state (ZERO screenshots uploaded!) every 250ms so the server's
 * 12.68M-param Relation Graph Transformer + 512-dim LSTM keeps full recurrent battle memory.
 * Includes automatic background warm-up and circuit-breaker fallback to local ProUtilityBrain.
 */
object FirstLightCloudBrain {

    const val BASE_URL = "https://cr-hog26-vision.onrender.com"
    private val JSON_MEDIA = "application/json; charset=utf-8".toMediaType()
    private val bgExec = Executors.newSingleThreadExecutor()

    private val sharedPool = ConnectionPool(4, 5, TimeUnit.MINUTES)

    private val decideClient: OkHttpClient = OkHttpClient.Builder()
        .connectionPool(sharedPool)
        .connectTimeout(4000, TimeUnit.MILLISECONDS)
        .readTimeout(8000, TimeUnit.MILLISECONDS)
        .writeTimeout(3000, TimeUnit.MILLISECONDS)
        .callTimeout(9000, TimeUnit.MILLISECONDS)
        .retryOnConnectionFailure(true)
        .build()

    private val wakeClient: OkHttpClient = OkHttpClient.Builder()
        .connectionPool(sharedPool)
        .connectTimeout(15, TimeUnit.SECONDS)
        .readTimeout(55, TimeUnit.SECONDS)
        .callTimeout(60, TimeUnit.SECONDS)
        .build()

    @Volatile
    var isOnline: Boolean = false
        private set

    @Volatile
    var serverVersion: String = ""
        private set

    @Volatile
    var lastRttMs: Long = 0L
        private set

    @Volatile
    var lastError: String = ""
        private set

    private val waking = AtomicBoolean(false)
    private var consecutiveFailures = 0
    private var lastProbeMs = 0L

    fun isFastServer(): Boolean =
        isOnline && (serverVersion.startsWith("5.1") || serverVersion.startsWith("5.2") || serverVersion.startsWith("5.3") || serverVersion.startsWith("5.4") || serverVersion >= "5.1")

    fun statusLabel(): String = when {
        isFastServer() -> "سريع ⚡ ($serverVersion)"
        isOnline -> "قديم 5.0! حدّث Render"
        waking.get() -> "جاري الإيقاظ (~50ث)..."
        lastError.isNotEmpty() -> "احتياطي محلي"
        else -> "في الانتظار"
    }

    /** Pre-warms or auto-polls Render until ready:true so the user never starts on a sleeping server! */
    fun warmUpAsync(force: Boolean = false, onStatus: ((Boolean) -> Unit)? = null) {
        if (!force && isFastServer()) {
            onStatus?.invoke(true)
            return
        }
        if (!waking.compareAndSet(false, true)) return
        bgExec.execute {
            try {
                // Auto-poll up to 12 attempts (~75s) whenever Render is waking up ("loading")!
                for (attempt in 0 until 12) {
                    val t0 = SystemClock.elapsedRealtime()
                    val req = Request.Builder().url("$BASE_URL/health").get().build()
                    var keepPolling = false
                    wakeClient.newCall(req).execute().use { resp ->
                        val body = resp.body?.string().orEmpty()
                        if (resp.isSuccessful && body.contains("\"ok\"")) {
                            val js = runCatching { JSONObject(body) }.getOrNull()
                            val ver = js?.optString("version", "") ?: ""
                            val ready = js?.optBoolean("ready", false) ?: false
                            if (ver.startsWith("5") && ready) {
                                isOnline = true
                                serverVersion = ver
                                lastRttMs = SystemClock.elapsedRealtime() - t0
                                consecutiveFailures = 0
                                lastError = ""
                            } else if (ver == "loading" || (js?.optBoolean("loading", false) == true)) {
                                isOnline = false
                                lastError = "Loading HOF26..."
                                keepPolling = true
                            } else {
                                isOnline = false
                                lastError = "Server updating..."
                            }
                        } else {
                            isOnline = false
                            lastError = "HTTP ${resp.code}"
                            keepPolling = resp.code in listOf(502, 503, 504)
                        }
                    }
                    onStatus?.invoke(isOnline)
                    if (isOnline || !keepPolling) break
                    Thread.sleep(6000L)
                }
            } catch (e: Exception) {
                isOnline = false
                lastError = e.javaClass.simpleName
            } finally {
                lastProbeMs = SystemClock.elapsedRealtime()
                waking.set(false)
                onStatus?.invoke(isOnline)
            }
        }
    }

    /** Resets server-side 512-dim LSTM battle session when returning to Lobby. */
    fun resetMatchAsync(sid: String) {
        if (!isOnline) return
        bgExec.execute {
            runCatching {
                val payload = JSONObject().put("sid", sid).toString()
                val req = Request.Builder()
                    .url("$BASE_URL/reset")
                    .post(payload.toRequestBody(JSON_MEDIA))
                    .build()
                decideClient.newCall(req).execute().close()
            }
        }
    }

    /**
     * Synchronous ~600-byte JSON call meant to run exclusively on Thread 3 (Cloud Brain coroutine).
     * Never blocks Thread 1's 25-FPS local reflexes!
     */
    fun decide(
        sid: String,
        tick: Int,
        st: VisionState,
        allies: List<TrackedUnit>,
        enemies: List<TrackedUnit>,
        oppTracker: OpponentTracker,
        mode: String, // "auto", "hof26", "general"
        lockedSlot: Int = -1
    ): CloudDecision? {
        val nowMs = SystemClock.elapsedRealtime()
        if (!isOnline) {
            if (!waking.get() && (nowMs - lastProbeMs) >= 6500L) {
                warmUpAsync()
            }
            return null
        }

        val t0 = SystemClock.elapsedRealtime()
        return try {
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

            val req = Request.Builder()
                .url("$BASE_URL/decide")
                .post(root.toString().toRequestBody(JSON_MEDIA))
                .build()

            decideClient.newCall(req).execute().use { resp ->
                if (!resp.isSuccessful) {
                    noteFailure("HTTP ${resp.code}")
                    return null
                }
                val body = resp.body?.string().orEmpty()
                val js = JSONObject(body)
                val rtt = SystemClock.elapsedRealtime() - t0
                lastRttMs = rtt
                consecutiveFailures = 0
                lastError = ""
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
                    modelTag = js.optString("m", "HOF26"),
                    serverMs = js.optInt("ms", 0),
                    rttMs = rtt
                )
            }
        } catch (e: Exception) {
            noteFailure(e.javaClass.simpleName)
            null
        }
    }

    private fun noteFailure(err: String) {
        lastError = err
        consecutiveFailures++
        if (consecutiveFailures >= 4) {
            isOnline = false
            lastProbeMs = SystemClock.elapsedRealtime()
        }
    }
}
