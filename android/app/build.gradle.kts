plugins {
    id("com.android.application")
    id("org.jetbrains.kotlin.plugin.compose")
}

android {
    namespace = "com.libretrans"
    compileSdk = 36
    buildToolsVersion = "36.0.0"
    ndkVersion = "26.1.10909125"

    defaultConfig {
        applicationId = "com.libretrans.interpreter"
        minSdk = 28
        targetSdk = 36
        versionCode = 11
        versionName = "0.9.0"

        ndk {
            abiFilters += listOf("arm64-v8a", "x86_64")
        }

        testInstrumentationRunner = "androidx.test.runner.AndroidJUnitRunner"
    }

    val releaseKeystorePath = System.getenv("LIBRETRANS_KEYSTORE_PATH")
        ?.takeIf { it.isNotBlank() }
        ?.let { file(it) }
        ?: rootProject.file("libretrans-local-release.jks")

    signingConfigs {
        create("release") {
            if (releaseKeystorePath.exists()) {
                storeFile = releaseKeystorePath
                storePassword = System.getenv("LIBRETRANS_KEYSTORE_PASSWORD")
                    ?.takeIf { it.isNotBlank() }
                    ?: "libretrans-local-release"
                keyAlias = System.getenv("LIBRETRANS_KEY_ALIAS")
                    ?.takeIf { it.isNotBlank() }
                    ?: "libretrans-release"
                keyPassword = System.getenv("LIBRETRANS_KEY_PASSWORD")
                    ?.takeIf { it.isNotBlank() }
                    ?: "libretrans-local-release"
                enableV1Signing = true
                enableV2Signing = true
                enableV3Signing = true
            }
        }
    }

    buildTypes {
        debug {
            applicationIdSuffix = ".debug"
            isDebuggable = true
        }
        release {
            ndk {
                abiFilters.clear()
                abiFilters += listOf("arm64-v8a")
            }
            val unsignedRelease = System.getenv("LIBRETRANS_UNSIGNED") == "1"
            if (!unsignedRelease && releaseKeystorePath.exists()) {
                signingConfig = signingConfigs.getByName("release")
            }
            isMinifyEnabled = true
            isShrinkResources = true
            proguardFiles(
                getDefaultProguardFile("proguard-android-optimize.txt"),
                "proguard-rules.pro"
            )
        }
    }

    androidResources {
        noCompress += listOf("onnx")
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    buildFeatures {
        compose = true
        buildConfig = true
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
            pickFirsts += listOf(
                "**/libc++_shared.so",
                "**/libfbjni.so",
                "**/libonnxruntime.so"
            )
        }
        resources {
            excludes += listOf(
                "/META-INF/{AL2.0,LGPL2.1}",
                "META-INF/LICENSE*",
                "META-INF/NOTICE*"
            )
        }
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
        unitTests.all { test ->
            val nativeHostDir = layout.buildDirectory.dir("native-host").get().asFile.absolutePath
            test.systemProperty("java.library.path", nativeHostDir)
            test.systemProperty("libretrans.repo.root", rootProject.projectDir.parentFile.absolutePath)
            System.getProperty("libretrans.sep.url")?.let {
                test.systemProperty("libretrans.sep.url", it)
            }
            System.getenv("LIBRETRANS_ORT_LIB")?.takeIf { it.isNotBlank() }?.let { ortPath ->
                if (file(ortPath).exists()) {
                    test.environment("LIBRETRANS_ORT_LIB", ortPath)
                }
            }
            test.testLogging {
                events("passed", "skipped", "failed")
                showStandardStreams = true
            }
        }
    }
}

dependencies {
    val composeBom = platform("androidx.compose:compose-bom:2025.12.00")
    implementation(composeBom)
    androidTestImplementation(composeBom)

    implementation("androidx.core:core-ktx:1.15.0")
    implementation("androidx.activity:activity-compose:1.10.0")
    implementation("androidx.lifecycle:lifecycle-runtime-ktx:2.8.7")
    implementation("androidx.lifecycle:lifecycle-runtime-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-viewmodel-compose:2.8.7")
    implementation("androidx.lifecycle:lifecycle-service:2.8.7")

    implementation("androidx.compose.ui:ui")
    implementation("androidx.compose.ui:ui-graphics")
    implementation("androidx.compose.ui:ui-tooling-preview")
    implementation("androidx.compose.animation:animation")
    implementation("androidx.compose.material3:material3")
    implementation("androidx.compose.material:material-icons-extended")

    implementation("androidx.datastore:datastore-preferences:1.1.2")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.10.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-core:1.10.1")

    implementation("com.squareup.okhttp3:okhttp:4.12.0")

    implementation("org.pytorch:executorch-android:1.5.1")
    implementation(files("libs/sherpa-onnx-1.13.8.aar"))

    debugImplementation("androidx.compose.ui:ui-tooling")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.10.1")
    testImplementation("org.json:json:20240303")
    androidTestImplementation("androidx.test.ext:junit:1.2.1")
    androidTestImplementation("androidx.test:runner:1.6.2")
}
