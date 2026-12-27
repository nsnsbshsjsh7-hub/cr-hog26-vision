package com.crhog26.vision

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Path
import android.view.accessibility.AccessibilityEvent
import kotlinx.coroutines.delay

/**
 * Ultra-responsive AccessibilityService dispatching crisp tap-then-tap card deployments
 * (35ms card press + 60ms settle + 35ms arena press = 130ms total — pro human reflex speed!).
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
        // Vision is handled entirely by on-device ONNX Runtime.
    }

    override fun onInterrupt() {}

    override fun onDestroy() {
        if (instance === this) instance = null
        super.onDestroy()
    }

    fun tap(x: Float, y: Float, durationMs: Long = 48L): Boolean {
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

    suspend fun tapCardAndDeploy(
        cardX: Float,
        cardY: Float,
        targetX: Float,
        targetY: Float
    ): Boolean {
        val ok1 = tap(cardX, cardY, 48L)
        if (!ok1) return false
        delay(138L) // 48ms press + 90ms reliable MIUI/Clash Royale card-selection settle
        return tap(targetX, targetY, 48L)
    }
}
