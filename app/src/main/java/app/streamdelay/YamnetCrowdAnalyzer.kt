package app.streamdelay

import android.content.Context
import org.tensorflow.lite.Interpreter
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import java.io.FileInputStream
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/** Offline YAMNet inference focused on stadium/crowd events, not speech. */
class YamnetCrowdAnalyzer(context: Context) {
    companion object {
        private const val MODEL = "yamnet_classification.tflite"
        private const val LABELS = "yamnet_class_map.csv"
        private const val MODEL_RATE = 16000
        private const val FRAME = 15600 // 0.975 s, fixed-frame YAMNet classification model
        private const val HOP = 7680    // 0.48 s
    }

    private val interpreter: Interpreter
    private val eventIndices: IntArray

    init {
        val model = loadModel(context, MODEL)
        interpreter = Interpreter(model, Interpreter.Options().setNumThreads(2))
        val names = context.assets.open(LABELS).bufferedReader().useLines { lines ->
            lines.drop(1).mapNotNull { line ->
                val parts = line.split(',', limit = 3)
                if (parts.size < 3) null else parts[0].trim().toIntOrNull()?.let { it to parts[2].trim().trim('"') }
            }.toMap()
        }
        val targets = setOf("Whistling", "Applause", "Cheering", "Crowd", "Crowd noise", "Clapping", "Children shouting", "Chant")
        eventIndices = names.filterValues { it in targets }.keys.sorted().toIntArray()
        require(eventIndices.isNotEmpty()) { "YAMNet crowd event labels were not found" }
    }

    private fun loadModel(context: Context, name: String): MappedByteBuffer {
        val file = java.io.File(context.cacheDir, name)
        if (!file.exists() || file.length() == 0L) {
            context.assets.open(name).use { input -> file.outputStream().use { input.copyTo(it) } }
        }
        return FileInputStream(file).channel.use { channel -> channel.map(FileChannel.MapMode.READ_ONLY, 0, channel.size()) }
    }

    /** Returns one crowd-event score every 480 ms. */
    fun classify(samples: FloatArray, sourceRate: Int): FloatArray {
        if (samples.size < sourceRate) return FloatArray(0)
        val mono16k = resample(samples, sourceRate, MODEL_RATE)
        if (mono16k.size < FRAME) return FloatArray(0)
        val count = 1 + (mono16k.size - FRAME) / HOP
        val result = FloatArray(count)
        val output = Array(1) { FloatArray(521) }
        val inputShape = interpreter.getInputTensor(0).shape()
        val input: Any = if (inputShape.size == 2) Array(1) { FloatArray(FRAME) } else FloatArray(FRAME)
        for (f in 0 until count) {
            val frame = mono16k.copyOfRange(f * HOP, f * HOP + FRAME)
            if (input is Array<*>) {
                @Suppress("UNCHECKED_CAST")
                (input as Array<FloatArray>)[0] = frame
            } else {
                frame.copyInto(input as FloatArray)
            }
            interpreter.run(input, output)
            var best = 0f
            for (index in eventIndices) if (index in output[0].indices) best = max(best, output[0][index])
            result[f] = best
        }
        if ((result.maxOrNull() ?: 0f) < 0.015f) return FloatArray(0)
        return normalize(result)
    }

    fun close() = interpreter.close()

    private fun resample(input: FloatArray, from: Int, to: Int): FloatArray {
        if (from == to) return input
        val outSize = (input.size.toLong() * to / from).toInt()
        val out = FloatArray(outSize)
        val scale = from.toDouble() / to
        for (i in out.indices) {
            val p = i * scale
            val left = p.toInt().coerceIn(0, input.lastIndex)
            val right = min(input.lastIndex, left + 1)
            val frac = (p - left).toFloat()
            out[i] = input[left] * (1f - frac) + input[right] * frac
        }
        return out
    }

    private fun normalize(values: FloatArray): FloatArray {
        if (values.isEmpty()) return values
        val mean = values.average().toFloat()
        var variance = 0.0
        for (v in values) variance += (v - mean) * (v - mean)
        val sd = sqrt(variance / values.size).toFloat().coerceAtLeast(1e-6f)
        return FloatArray(values.size) { (values[it] - mean) / sd }
    }
}

/** Positive lag means the internet stream event occurs before the TV/microphone event. */
fun estimateYamnetDelay(stream: FloatArray, tv: FloatArray, maxLagSeconds: Int): DelayResult? {
    val n = min(stream.size, tv.size)
    if (n < 8) return null
    val limit = min((maxLagSeconds / 0.48).toInt(), n - 4).coerceAtLeast(1)
    var bestLag = 0
    var best = -2.0
    val scores = DoubleArray(limit * 2 + 1)
    for (lag in -limit..limit) {
        val start = max(0, -lag)
        val end = min(n, n - lag)
        val count = end - start
        if (count < 5) continue
        var sx = 0.0; var sy = 0.0; var sxx = 0.0; var syy = 0.0; var sxy = 0.0
        for (i in start until end) {
            val x = stream[i].toDouble(); val y = tv[i + lag].toDouble()
            sx += x; sy += y; sxx += x * x; syy += y * y; sxy += x * y
        }
        val vx = count * sxx - sx * sx
        val vy = count * syy - sy * sy
        val rho = if (vx <= 1e-9 || vy <= 1e-9) -1.0 else (count * sxy - sx * sy) / sqrt(vx * vy)
        scores[lag + limit] = rho
        if (rho > best) { best = rho; bestLag = lag }
    }
    if (best < 0.30) return null
    var second = -2.0
    for (i in scores.indices) if (abs(i - (bestLag + limit)) > 1) second = max(second, scores[i])
    val ratio = if (second > 0.01) best / second else 99.0
    if (ratio < 1.08) return null
    return DelayResult(bestLag * 0.48, best, ratio, 1.0, 1.0)
}
