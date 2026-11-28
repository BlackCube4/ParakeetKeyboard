-keep class org.futo.voiceinput.shared.ggml.WhisperGGML
# sherpa-onnx is called from native code by class and field names
-keep class com.k2fsa.sherpa.onnx.** { *; }
