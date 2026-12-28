package com.crhog26.vision

import android.content.Context
import android.graphics.Canvas
import android.graphics.Color
import android.graphics.Paint
import android.os.SystemClock
import android.view.View

/**
 * Lightweight optional click-through visual diagnostic overlay (toggled via `Dbg` on HUD).
 * Draws detected enemy/ally unit labels and the last chosen neural deployment target dot
 * so on-device vision accuracy & tap alignment can be visually verified in 1 second!
 */
class DebugOverlayView(context: Context) : View(context) {

    private data class Marker(val x: Float, val y: Float, val label: String, val enemy: Boolean)

    @Volatile
    private var markers: List<Marker> = emptyList()

    @Volatile
    private var lastTapX: Float = -1f

    @Volatile
    private var lastTapY: Float = -1f

    @Volatile
    private var lastTapLabel: String = ""

    @Volatile
    private var lastTapMs: Long = 0L

    private val enemyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(210, 239, 68, 68)
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }

    private val allyPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(190, 56, 189, 248)
        style = Paint.Style.STROKE
        strokeWidth = 3f
    }

    private val targetPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.argb(235, 34, 197, 94)
        style = Paint.Style.FILL
    }

    private val targetRingPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        style = Paint.Style.STROKE
        strokeWidth = 4f
    }

    private val textPaint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
        color = Color.WHITE
        textSize = 24f
        isFakeBoldText = true
        setShadowLayer(3f, 1f, 1f, Color.BLACK)
    }

    fun updateScene(
        allies: List<TrackedUnit>,
        enemies: List<TrackedUnit>,
        screenW: Int,
        screenH: Int,
        tall: Boolean
    ) {
        val list = ArrayList<Marker>(allies.size + enemies.size)
        for (e in enemies) {
            val (px, py) = GameConstants.tileToScreenPct(e.x, e.y, tall)
            val hpTag = if (e.hpFrac < 0.95f) " ${(e.hpFrac * 100f).toInt()}%" else ""
            list.add(Marker(screenW * px / 100f, screenH * py / 100f, GameConstants.shortCardName(e.unit) + hpTag, true))
        }
        for (a in allies) {
            val (px, py) = GameConstants.tileToScreenPct(a.x, a.y, tall)
            val hpTag = if (a.hpFrac < 0.95f) " ${(a.hpFrac * 100f).toInt()}%" else ""
            list.add(Marker(screenW * px / 100f, screenH * py / 100f, GameConstants.shortCardName(a.unit) + hpTag, false))
        }
        markers = list
        postInvalidate()
    }

    fun noteTap(x: Float, y: Float, label: String) {
        lastTapX = x
        lastTapY = y
        lastTapLabel = label
        lastTapMs = SystemClock.elapsedRealtime()
        postInvalidate()
    }

    override fun onDraw(canvas: Canvas) {
        super.onDraw(canvas)
        for (m in markers) {
            canvas.drawCircle(m.x, m.y, if (m.enemy) 22f else 18f, if (m.enemy) enemyPaint else allyPaint)
            canvas.drawText(m.label, m.x - 24f, m.y - 26f, textPaint)
        }
        val age = SystemClock.elapsedRealtime() - lastTapMs
        if (lastTapX > 0f && age in 0L..2200L) {
            canvas.drawCircle(lastTapX, lastTapY, 18f, targetPaint)
            canvas.drawCircle(lastTapX, lastTapY, 26f, targetRingPaint)
            canvas.drawText(lastTapLabel, lastTapX - 36f, lastTapY - 32f, textPaint)
        }
    }
}
