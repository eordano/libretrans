-keepattributes *Annotation*,Signature,InnerClasses,EnclosingMethod,Exceptions

-keepclasseswithmembernames,includedescriptorclasses class * {
    native <methods>;
}

-keep class com.libretrans.nativecore.** { *; }
-keep interface com.libretrans.nativecore.** { *; }
-keep class * implements com.libretrans.nativecore.NeuTtsStreamCallback { *; }

-keep class org.pytorch.** { *; }
-keep class com.facebook.jni.** { *; }
-keep class com.facebook.soloader.** { *; }
-keep class ai.onnxruntime.** { *; }
-keep class com.k2fsa.sherpa.onnx.** { *; }
