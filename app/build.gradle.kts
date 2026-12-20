import java.net.URL
import java.net.URLConnection

plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.android")
}

android {
    namespace = "app.streamdelay"
    compileSdk = 34

    defaultConfig {
        applicationId = "app.streamdelay"
        minSdk = 24
        targetSdk = 34
        versionCode = 1
        versionName = "1.0"
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }
    kotlinOptions {
        jvmTarget = "17"
    }
}

dependencies {
    implementation("androidx.media3:media3-exoplayer:1.4.1")
    implementation("androidx.media3:media3-exoplayer-hls:1.4.1")
    implementation("org.tensorflow:tensorflow-lite:2.16.1")
}

// Fetch the official fixed-frame YAMNet TFLite model and AudioSet class map at build time.
// The resulting APK performs inference locally; no network is used while measuring.
val downloadYamnetAssets by tasks.registering {
    val assetsDir = layout.projectDirectory.dir("src/main/assets")
    outputs.files(
        assetsDir.file("yamnet_classification.tflite"),
        assetsDir.file("yamnet_class_map.csv")
    )
    doLast {
        val dir = assetsDir.asFile
        dir.mkdirs()
        fun fetch(url: String, target: java.io.File, minBytes: Long) {
            if (target.exists() && target.length() >= minBytes) return
            val connection: URLConnection = URL(url).openConnection()
            connection.setConnectTimeout(30000)
            connection.setReadTimeout(60000)
            connection.setRequestProperty("User-Agent", "StreamDelay-Android-Build")
            connection.getInputStream().use { input -> target.outputStream().use { output -> input.copyTo(output) } }
            check(target.length() >= minBytes) { "Downloaded asset is incomplete: ${target.name}" }
        }
        fetch(
            "https://tfhub.dev/google/lite-model/yamnet/classification/tflite/1?lite-format=tflite",
            dir.resolve("yamnet_classification.tflite"), 1_000_000L
        )
        fetch(
            "https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv",
            dir.resolve("yamnet_class_map.csv"), 10_000L
        )
    }
}

tasks.named("preBuild").configure { dependsOn(downloadYamnetAssets) }
