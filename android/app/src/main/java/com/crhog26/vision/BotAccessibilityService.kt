package com.crhog26.vision

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Path
import android.view.accessibility.AccessibilityEvent
import kotlinx.coroutines.delay

/**
 * AccessibilityService that dispatches clean tap gestures (card select -> arena deploy)
 * on behalf of [BotService]. Uses tap-then-tap (not drag) for maximum Clash Royale accuracy.
 */
class BotAccessibilityService : AccessibilityService() {

    companion object {
        @Volatile
        var instance: BotAccessibilityService? = null
            private set

        fun isConnected(): Boolean = instance != null
    }

    override fun onServiceConnected() {
        super.onServiceConnected()
        instance = this
    }

    override fun onAccessibilityEvent(event: AccessibilityEvent?) {
        // Vision is handled entirely by on-device ONNX Runtime; no window scraping needed.
    }

    override fun onInterrupt() {
        // Nothing to cancel.
    }

    override fun onDestroy() {
        if (instance === this) instance = null
        super.onDestroy()
    }

    fun tap(x: Float, y: Float, durationMs: Long = 65L): Boolean {
        return try {
            val path = Path().apply {
                moveTo(x, y)
                lineTo(x + 0.5f, y + 0.5f)
            }
            val stroke = GestureDescription.StrokeDescription(path, 0L, durationMs)
            val gesture = GestureDescription.Builder().addStroke(stroke).build()
            dispatchGesture(gesture, null, null)
        } catch (_: Exception) {
            false
        }
    }

    /**
     * Taps the card slot, waits 185ms for Clash Royale to highlight the card,
     * then taps the arena target tile.
     */
    suspend fun tapCardAndDeploy(
        cardX: Float,
        cardY: Float,
        targetX: Float,
        targetY: Float
    ): Boolean {
        val ok1 = tap(cardX, cardY, 65L)
        if (!ok1) return false
        delay(185L)
        return tap(targetX, targetY, 65L)
    }
}
