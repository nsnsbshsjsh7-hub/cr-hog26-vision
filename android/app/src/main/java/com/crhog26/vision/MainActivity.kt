package com.crhog26.vision

import android.Manifest
import android.app.Activity
import android.content.Context
import android.content.Intent
import android.content.pm.PackageManager
import android.graphics.Color
import android.graphics.Typeface
import android.graphics.drawable.GradientDrawable
import android.media.projection.MediaProjectionManager
import android.net.Uri
import android.os.Build
import android.os.Bundle
import android.provider.Settings
import android.view.Gravity
import android.view.View
import android.widget.Button
import android.widget.LinearLayout
import android.widget.ScrollView
import android.widget.TextView
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import androidx.core.content.ContextCompat

/**
 * Clean setup & launcher activity for CR Hog 2.6 Vision (Offline ONNX).
 * Guides the user through Overlay, Accessibility (with Xiaomi restricted-settings note),
 * Notification permission, and Screen Capture launch.
 */
class MainActivity : AppCompatActivity() {

    private lateinit var badgeOverlay: TextView
    private lateinit var badgeAccess: TextView
    private lateinit var badgeNotif: TextView
    private lateinit var badgeServer: TextView
    private lateinit var badgeEngine: TextView
    private lateinit var btnStartBot: Button
    private lateinit var btnStopBot: Button

    private val captureLauncher = registerForActivityResult(
        ActivityResultContracts.StartActivityForResult()
    ) { result ->
        if (result.resultCode == Activity.RESULT_OK && result.data != null) {
            val svcIntent = Intent(this, BotService::class.java).apply {
                action = BotService.ACTION_START
                putExtra(BotService.EXTRA_RESULT_CODE, result.resultCode)
                putExtra(BotService.EXTRA_DATA, result.data)
            }
            ContextCompat.startForegroundService(this, svcIntent)
            Toast.makeText(this, "تم تشغيل FirstLight HOF v5.4! افتح كلاش رويال الآن", Toast.LENGTH_LONG).show()
            refreshStatuses()
            openClashRoyaleIfInstalled()
        } else {
            Toast.makeText(this, "تم إلغاء إذن تصوير الشاشة", Toast.LENGTH_SHORT).show()
        }
    }

    private val notifLauncher = registerForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) {
        refreshStatuses()
    }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContentView(buildUi())
        refreshStatuses()
        // Pre-warm the free FirstLight_CR Hall-of-Fame server immediately so it's hot before match 1!
        FirstLightCloudBrain.warmUpAsync {
            runOnUiThread { refreshStatuses() }
        }
    }

    override fun onResume() {
        super.onResume()
        refreshStatuses()
        if (!FirstLightCloudBrain.isFastServer()) {
            FirstLightCloudBrain.warmUpAsync(force = true) {
                runOnUiThread { refreshStatuses() }
            }
        }
    }

    private fun buildUi(): View {
        val dp = resources.displayMetrics.density
        fun Int.dp(): Int = (this * dp).toInt()

        fun cardBg(colorHex: String, strokeHex: String = "#1E293B"): GradientDrawable =
            GradientDrawable().apply {
                setColor(Color.parseColor(colorHex))
                setStroke(1.dp(), Color.parseColor(strokeHex))
                cornerRadius = 14f * dp
            }

        fun pillBg(colorHex: String): GradientDrawable =
            GradientDrawable().apply {
                setColor(Color.parseColor(colorHex))
                cornerRadius = 10f * dp
            }

        val scroll = ScrollView(this).apply {
            setBackgroundColor(Color.parseColor("#0B1220"))
            isFillViewport = true
        }

        val root = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            setPadding(18.dp(), 22.dp(), 18.dp(), 28.dp())
            layoutDirection = View.LAYOUT_DIRECTION_RTL
        }

        // Header
        val titleTv = TextView(this).apply {
            text = "CR FirstLight HOF AI v5.4 👑"
            setTextColor(Color.parseColor("#F8FAFC"))
            textSize = 23f
            typeface = Typeface.DEFAULT_BOLD
            gravity = Gravity.CENTER
        }
        val subTv = TextView(this).apply {
            text = "رؤية حاسوبية محلية 25 FPS (5 نماذج ONNX) + عقل FirstLight_CR قاعة المشاهير (12.68M معامل + ذاكرة LSTM 512 — يتقن Hog 2.6 وجميع الـ 122 بطاقة!)"
            setTextColor(Color.parseColor("#94A3B8"))
            textSize = 12.5f
            gravity = Gravity.CENTER
            setPadding(0, 6.dp(), 0, 14.dp())
        }
        root.addView(titleTv)
        root.addView(subTv)

        fun addStepCard(
            stepTitle: String,
            desc: String,
            btnLabel: String,
            onClick: () -> Unit
        ): TextView {
            val card = LinearLayout(this).apply {
                orientation = LinearLayout.VERTICAL
                background = cardBg("#111C33", "#233554")
                setPadding(14.dp(), 12.dp(), 14.dp(), 12.dp())
                layoutParams = LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT,
                    LinearLayout.LayoutParams.WRAP_CONTENT
                ).apply { bottomMargin = 12.dp() }
            }

            val topRow = LinearLayout(this).apply {
                orientation = LinearLayout.HORIZONTAL
                gravity = Gravity.CENTER_VERTICAL
            }
            val title = TextView(this).apply {
                text = stepTitle
                setTextColor(Color.WHITE)
                textSize = 15f
                typeface = Typeface.DEFAULT_BOLD
                layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
            }
            val badge = TextView(this).apply {
                text = "مطلوب"
                setTextColor(Color.WHITE)
                textSize = 11f
                typeface = Typeface.DEFAULT_BOLD
                setPadding(10.dp(), 4.dp(), 10.dp(), 4.dp())
                background = pillBg("#B45309")
            }
            topRow.addView(title)
            topRow.addView(badge)

            val descTv = TextView(this).apply {
                text = desc
                setTextColor(Color.parseColor("#CBD5E1"))
                textSize = 12.5f
                setPadding(0, 6.dp(), 0, 10.dp())
            }

            val btn = Button(this).apply {
                text = btnLabel
                setTextColor(Color.WHITE)
                textSize = 13f
                typeface = Typeface.DEFAULT_BOLD
                background = pillBg("#1D4ED8")
                setPadding(12.dp(), 8.dp(), 12.dp(), 8.dp())
                setOnClickListener { onClick() }
            }

            card.addView(topRow)
            card.addView(descTv)
            card.addView(btn)
            root.addView(card)
            return badge
        }

        badgeOverlay = addStepCard(
            "1) إذن الظهور فوق التطبيقات",
            "لعرض شريط التحكم والرادار العائم أعلى الشاشة فوق كلاش رويال.",
            "فتح إذن الظهور فوق التطبيقات"
        ) {
            val intent = Intent(
                Settings.ACTION_MANAGE_OVERLAY_PERMISSION,
                Uri.parse("package:$packageName")
            )
            startActivity(intent)
        }

        badgeAccess = addStepCard(
            "2) خدمة تسهيل الاستخدام (اللمس التلقائي)",
            "اختر التطبيقات المُنزّلة -> CR Hog 2.6 Vision Tapper -> تفعيل.\n" +
                "ملاحظة شاومي (أندرويد 13+): إذا كان الزر رمادياً، افتح معلومات التطبيق -> (⋮) بالأعلى -> السماح بالإعدادات المقيدة.",
            "فتح إعدادات تسهيل الاستخدام"
        ) {
            startActivity(Intent(Settings.ACTION_ACCESSIBILITY_SETTINGS))
        }

        badgeNotif = addStepCard(
            "3) إذن الإشعارات (لعمل الخدمة بالخلفية)",
            "ضروري على أندرويد 13/14/15 ليبقى محرك الرؤية يعمل بثبات أثناء اللعب.",
            "منح إذن الإشعارات"
        ) {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
                notifLauncher.launch(Manifest.permission.POST_NOTIFICATIONS)
            } else {
                refreshStatuses()
            }
        }

        badgeServer = addStepCard(
            "4) عقل FirstLight_CR قاعة المشاهير (مجاني 100%)",
            "يستيقظ الخادم السحابي المجاني تلقائياً خلال ثوانٍ ليمنح البوت ذكاء 12.68M معامل (HOF26 لـ Hog 2.6 + ProAll لجميع الـ 122 بطاقة) بدون إرسال أي صور — وفقط 600 بايت بيانات!",
            "فحص / إيقاظ خادم FirstLight الآن"
        ) {
            Toast.makeText(this, "جاري فحص خادم FirstLight...", Toast.LENGTH_SHORT).show()
            FirstLightCloudBrain.warmUpAsync(force = true) { ok ->
                runOnUiThread {
                    refreshStatuses()
                    val msg = when {
                        FirstLightCloudBrain.isFastServer() -> "خادم FirstLight السريع جاهز 100% ⚡👑"
                        ok -> "الخادم يعمل بنسخة قديمة 5.0 (بطيئة!) — اضغط Manual Deploy في Render!"
                        else -> "الخادم يستيقظ الآن (انتظر 30 ثانية واضغط فحص)"
                    }
                    Toast.makeText(this, msg, Toast.LENGTH_LONG).show()
                }
            }
            refreshStatuses()
        }

        // Launch Card
        val launchCard = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL
            background = cardBg("#0F243E", "#38BDF8")
            setPadding(14.dp(), 14.dp(), 14.dp(), 14.dp())
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { bottomMargin = 12.dp() }
        }

        val lTop = LinearLayout(this).apply {
            orientation = LinearLayout.HORIZONTAL
            gravity = Gravity.CENTER_VERTICAL
        }
        val lTitle = TextView(this).apply {
            text = "5) تشغيل محرك FirstLight HOF v5.4"
            setTextColor(Color.parseColor("#38BDF8"))
            textSize = 16f
            typeface = Typeface.DEFAULT_BOLD
            layoutParams = LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f)
        }
        badgeEngine = TextView(this).apply {
            text = "متوقف"
            setTextColor(Color.WHITE)
            textSize = 11f
            typeface = Typeface.DEFAULT_BOLD
            setPadding(10.dp(), 4.dp(), 10.dp(), 4.dp())
            background = pillBg("#475569")
        }
        lTop.addView(lTitle)
        lTop.addView(badgeEngine)

        val lDesc = TextView(this).apply {
            text = "اختر (الشاشة بالكامل / Entire screen) ثم افتح كلاش رويال واضغط Start من الشريط العائم. يكتشف البوت تشكيلتك تلقائياً (HOF26 لـ Hog 2.6 أو ProAll لأي تشكيلة أخرى!)."
            setTextColor(Color.parseColor("#E2E8F0"))
            textSize = 12.5f
            setPadding(0, 6.dp(), 0, 12.dp())
        }

        btnStartBot = Button(this).apply {
            text = "تشغيل البوت الآن (FirstLight HOF v5.4 + رؤية 25 FPS) 👑"
            setTextColor(Color.WHITE)
            textSize = 14.5f
            typeface = Typeface.DEFAULT_BOLD
            background = pillBg("#16A34A")
            setPadding(12.dp(), 12.dp(), 12.dp(), 12.dp())
            setOnClickListener { startCaptureFlow() }
        }

        btnStopBot = Button(this).apply {
            text = "إيقاف الخدمة العائمة"
            setTextColor(Color.WHITE)
            textSize = 13f
            background = pillBg("#991B1B")
            setPadding(12.dp(), 8.dp(), 12.dp(), 8.dp())
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = 8.dp() }
            setOnClickListener {
                startService(Intent(this@MainActivity, BotService::class.java).setAction(BotService.ACTION_STOP))
                btnStopBot.postDelayed({ refreshStatuses() }, 300L)
            }
        }

        val btnOpenCr = Button(this).apply {
            text = "فتح لعبة كلاش رويال"
            setTextColor(Color.parseColor("#0F172A"))
            textSize = 13.5f
            typeface = Typeface.DEFAULT_BOLD
            background = pillBg("#F59E0B")
            setPadding(12.dp(), 9.dp(), 12.dp(), 9.dp())
            layoutParams = LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT,
                LinearLayout.LayoutParams.WRAP_CONTENT
            ).apply { topMargin = 8.dp() }
            setOnClickListener { openClashRoyaleIfInstalled(showToastIfMissing = true) }
        }

        launchCard.addView(lTop)
        launchCard.addView(lDesc)
        launchCard.addView(btnStartBot)
        launchCard.addView(btnOpenCr)
        launchCard.addView(btnStopBot)
        root.addView(launchCard)

        // Footer note
        val noteTv = TextView(this).apply {
            text = "يدعم تشكيلة Hog 2.6 بنموذج قاعة المشاهير (HOF26) وجميع الـ 122 بطاقة وأي تشكيلة أخرى بنموذج ProAll تلقائياً.\nتنبيه: يُفضّل التجربة على حساب تجريبي أو معارك ودية."
            setTextColor(Color.parseColor("#64748B"))
            textSize = 11.5f
            gravity = Gravity.CENTER
            setPadding(4.dp(), 6.dp(), 4.dp(), 8.dp())
        }
        root.addView(noteTv)

        scroll.addView(root)
        return scroll
    }

    private fun startCaptureFlow() {
        if (!Settings.canDrawOverlays(this)) {
            Toast.makeText(this, "فعّل إذن الظهور فوق التطبيقات أولاً (الخطوة 1)", Toast.LENGTH_LONG).show()
            return
        }
        if (!BotAccessibilityService.isConnected()) {
            Toast.makeText(this, "فعّل خدمة تسهيل الاستخدام أولاً (الخطوة 2)", Toast.LENGTH_LONG).show()
            return
        }
        val mpm = getSystemService(Context.MEDIA_PROJECTION_SERVICE) as MediaProjectionManager
        captureLauncher.launch(mpm.createScreenCaptureIntent())
    }

    private fun openClashRoyaleIfInstalled(showToastIfMissing: Boolean = false) {
        val launch = packageManager.getLaunchIntentForPackage("com.supercell.clashroyale")
        if (launch != null) {
            launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
            startActivity(launch)
        } else if (showToastIfMissing) {
            Toast.makeText(this, "لم يتم العثور على كلاش رويال مثبّتة", Toast.LENGTH_SHORT).show()
        }
    }

    private fun setBadge(tv: TextView, ok: Boolean, okText: String = "مفعّل ✓", failText: String = "مطلوب") {
        val dp = resources.displayMetrics.density
        tv.text = if (ok) okText else failText
        tv.background = GradientDrawable().apply {
            setColor(Color.parseColor(if (ok) "#15803D" else "#B45309"))
            cornerRadius = 10f * dp
        }
    }

    private fun refreshStatuses() {
        val overlayOk = Settings.canDrawOverlays(this)
        val accessOk = BotAccessibilityService.isConnected()
        val notifOk = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.TIRAMISU) {
            ContextCompat.checkSelfPermission(this, Manifest.permission.POST_NOTIFICATIONS) ==
                PackageManager.PERMISSION_GRANTED
        } else {
            true
        }
        val srvOk = FirstLightCloudBrain.isFastServer()
        val running = BotService.isRunningService

        setBadge(badgeOverlay, overlayOk)
        setBadge(badgeAccess, accessOk)
        setBadge(badgeNotif, notifOk)
        setBadge(badgeServer, srvOk, okText = FirstLightCloudBrain.statusLabel(), failText = FirstLightCloudBrain.statusLabel())
        setBadge(badgeEngine, running, okText = "يعمل ✓", failText = "متوقف")
        btnStopBot.visibility = if (running) View.VISIBLE else View.GONE
    }
}
