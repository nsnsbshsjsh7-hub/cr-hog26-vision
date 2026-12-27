package com.crhog26.vision

import android.accessibilityservice.AccessibilityService
import android.accessibilityservice.GestureDescription
import android.graphics.Path
import android.view.accessibility.AccessibilityEvent
import kotlinx.coroutines.delay

/**
 * High-speed AccessibilityService dispatching crisp tap-then-tap card deployments
 * (42ms card press + 78ms settle + 42ms arena press = 162ms total, 2x faster than v1.0).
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

    override fun onInterrupt() {
        // Nothing to cancel.
    }

    override fun onDestroy() {
        if (instance === this) instance = null
        super.onDestroy()
    }

    fun tap(x: Float, y: Float, durationMs: Long = 42L): Boolean {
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
        val ok1 = tap(cardX, cardY, 42L)
        if (!ok1) return false
        delay(120L) // 42ms gesture finish + 78ms UI card-select settle
        return tap(targetX, targetY, 42L)
    }
}
