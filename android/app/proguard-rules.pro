# Kotlin Serialization (preserve @Serializable companion serializers for Release R8/ProGuard)
-keepattributes *Annotation*,InnerClasses
-dontnote kotlinx.serialization.SerializationKt
-keep,includedescriptorclasses class com.boxmeasure.ai.common.**$$serializer { *; }
-keepclassmembers class com.boxmeasure.ai.common.** {
    *** Companion;
}
-keepclasseswithmembers class com.boxmeasure.ai.common.** {
    kotlinx.serialization.KSerializer serializer(...);
}

# Room Database entities and generated implementations
-keep class * extends androidx.room.RoomDatabase
-keep class com.boxmeasure.ai.history.** { *; }

# ARCore
-keep class com.google.ar.core.** { *; }
-dontwarn com.google.ar.core.**

# LiteRT / TensorFlow Lite
-keep class org.tensorflow.lite.** { *; }
-keep class com.google.ai.edge.litert.** { *; }
-dontwarn org.tensorflow.lite.**
