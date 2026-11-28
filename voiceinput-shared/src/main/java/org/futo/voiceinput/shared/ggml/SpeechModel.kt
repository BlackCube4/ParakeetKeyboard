package org.futo.voiceinput.shared.ggml

/**
 * A loaded speech recognition model. Implemented by [WhisperGGML] and by
 * [org.futo.voiceinput.shared.parakeet.ParakeetSherpa], so the runner does not
 * need to know which engine it is talking to.
 */
interface SpeechModel {
    // empty languages = autodetect any language
    // 1 language = will force that language
    // 2 or more languages = autodetect between those languages
    @Throws(BailLanguageException::class, InferenceCancelledException::class)
    suspend fun infer(
        samples: FloatArray,
        prompt: String,
        languages: Array<String>,
        bailLanguages: Array<String>,
        decodingMode: DecodingMode,
        suppressNonSpeechTokens: Boolean,
        partialResultCallback: (String) -> Unit
    ): String

    fun cancel()

    suspend fun close()
}
