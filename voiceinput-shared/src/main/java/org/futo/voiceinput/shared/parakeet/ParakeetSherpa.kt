package org.futo.voiceinput.shared.parakeet

import com.k2fsa.sherpa.onnx.OfflineModelConfig
import com.k2fsa.sherpa.onnx.OfflineRecognizer
import com.k2fsa.sherpa.onnx.OfflineRecognizerConfig
import com.k2fsa.sherpa.onnx.OfflineTransducerModelConfig
import kotlinx.coroutines.DelicateCoroutinesApi
import kotlinx.coroutines.newSingleThreadContext
import kotlinx.coroutines.withContext
import org.futo.voiceinput.shared.ggml.DecodingMode
import org.futo.voiceinput.shared.ggml.InferenceCancelledException
import org.futo.voiceinput.shared.ggml.SpeechModel
import java.io.File
import java.io.InputStream
import java.util.zip.ZipInputStream

@OptIn(DelicateCoroutinesApi::class)
private val parakeetContext = newSingleThreadContext("parakeet-sherpa-inference")

/**
 * NVIDIA Parakeet (or any NeMo transducer, e.g. a fine-tune) through sherpa-onnx.
 *
 * Unlike Whisper there is no language to choose: the model transcribes what it
 * hears. FUTO's glossary (the personal dictionary) becomes hotwords, which bias
 * the beam search toward those words.
 */
class ParakeetSherpa(modelDir: File, beamSize: Int = BEAM_SIZE) : SpeechModel {
    private val recognizer: OfflineRecognizer
    private val bpe: SentencePieceBpe = SentencePieceBpe.load(File(modelDir, TOKENS))
    private var hotwordsFor: Pair<String, String>? = null

    @Volatile
    private var cancelled = false
    private var closed = false

    init {
        val config = OfflineRecognizerConfig(
            modelConfig = OfflineModelConfig(
                transducer = OfflineTransducerModelConfig(
                    encoder = findModelFile(modelDir, "encoder"),
                    decoder = findModelFile(modelDir, "decoder"),
                    joiner = findModelFile(modelDir, "joiner"),
                ),
                tokens = File(modelDir, TOKENS).absolutePath,
                modelType = "nemo_transducer",
                numThreads = Runtime.getRuntime().availableProcessors().coerceIn(1, 4),
            ),
            // Hotwords need beam search; the decoding method is fixed when the
            // recognizer is created, so it is used whether or not there are any.
            decodingMethod = "modified_beam_search",
            maxActivePaths = beamSize,
            hotwordsScore = HOTWORDS_SCORE,
        )
        recognizer = OfflineRecognizer(config = config)
    }

    override suspend fun infer(
        samples: FloatArray,
        prompt: String,
        languages: Array<String>,
        bailLanguages: Array<String>,
        decodingMode: DecodingMode,
        suppressNonSpeechTokens: Boolean,
        partialResultCallback: (String) -> Unit
    ): String = withContext(parakeetContext) {
        check(!closed) { "ParakeetSherpa has already been closed, cannot infer" }
        cancelled = false

        val hotwords = hotwordsFor(prompt)
        val stream = if (hotwords.isEmpty()) recognizer.createStream() else recognizer.createStream(hotwords)
        try {
            // Without it, beam search over a TDT model can return an empty
            // transcript (a run of blanks can skip ahead cheaper than speech).
            stream.setOption("length_reward", LENGTH_REWARD.toString())
            stream.acceptWaveform(samples, SAMPLE_RATE)
            if (cancelled) throw InferenceCancelledException()
            recognizer.decode(stream)
            if (cancelled) throw InferenceCancelledException()
            recognizer.getResult(stream).text.trim()
        } finally {
            stream.release()
        }
    }

    // FUTO passes the personal dictionary as "(Glossary: word, word)".
    private fun hotwordsFor(prompt: String): String {
        hotwordsFor?.let { if (it.first == prompt) return it.second }
        val words = prompt.trim().removePrefix("(Glossary:").removeSuffix(")")
        val hotwords = phrasesToHotwords(words, bpe).joinToString("/")
        hotwordsFor = prompt to hotwords
        return hotwords
    }

    override fun cancel() {
        cancelled = true
    }

    override suspend fun close() = withContext(parakeetContext) {
        if (!closed) {
            recognizer.release()
            closed = true
        }
    }

    companion object {
        private const val SAMPLE_RATE = 16000
        // Beam size: 4 keeps a phone responsive; 8 was a little more accurate on the server
        const val BEAM_SIZE = 4
        private const val HOTWORDS_SCORE = 2.0f
        private const val LENGTH_REWARD = 0.5f
        private const val TOKENS = "tokens.txt"

        // Written in place of the model file, pointing at the unpacked folder.
        private const val MARKER = "FUTO-PARAKEET-SHERPA"
        private const val DIR_SUFFIX = ".parakeet"

        private val MODEL_FILE = Regex("^(encoder|decoder|joiner).*\\.onnx$")

        private fun findModelFile(dir: File, prefix: String): String {
            val files = dir.listFiles { f -> f.name.startsWith(prefix) && f.name.endsWith(".onnx") }
                ?.sortedBy { it.name } ?: emptyList()
            // Prefer int8: it is what runs well on a phone CPU.
            val chosen = files.firstOrNull { it.name.contains("int8") } ?: files.firstOrNull()
                ?: throw IllegalStateException("No $prefix*.onnx in $dir")
            return chosen.absolutePath
        }

        /** The unpacked model folder if [file] is a Parakeet marker, else null. */
        fun modelDirectoryFor(file: File): File? {
            if (!file.isFile || file.length() > 4096) return null
            val lines = file.readLines()
            if (lines.firstOrNull() != MARKER) return null
            val dir = File(file.parentFile, lines.getOrNull(1) ?: return null)
            return if (File(dir, TOKENS).exists()) dir else null
        }

        /** The folder an imported model for [file] is unpacked into. */
        fun directoryFor(file: File): File = File(file.parentFile, file.name + DIR_SUFFIX)

        /**
         * Whether [input] is a zip of a sherpa-onnx transducer model. Only the
         * first entries are read (tokens.txt must come before the large .onnx
         * files), so this stays fast on the main thread.
         */
        fun isModelZip(input: InputStream): Boolean {
            ZipInputStream(input).use { zip ->
                repeat(4) {
                    val entry = zip.nextEntry ?: return false
                    val name = entry.name.substringAfterLast('/')
                    if (name == TOKENS) return true
                    if (name.endsWith(".onnx")) return false
                }
            }
            return false
        }

        /**
         * Unpacks a model zip next to [markerFile] and writes the marker. Only
         * the model files are extracted, by base name, so a crafted zip cannot
         * write anywhere else.
         */
        fun importZip(input: InputStream, markerFile: File) {
            val dir = directoryFor(markerFile)
            dir.deleteRecursively()
            dir.mkdirs()

            var hasTokens = false
            ZipInputStream(input.buffered()).use { zip ->
                while (true) {
                    val entry = zip.nextEntry ?: break
                    if (entry.isDirectory) continue
                    val name = entry.name.substringAfterLast('/')
                    if (name != TOKENS && !MODEL_FILE.matches(name)) continue
                    File(dir, name).outputStream().use { zip.copyTo(it, 1 shl 16) }
                    if (name == TOKENS) hasTokens = true
                }
            }

            check(hasTokens) { "The zip contains no tokens.txt" }
            findModelFile(dir, "encoder"); findModelFile(dir, "decoder"); findModelFile(dir, "joiner")

            markerFile.writeText("$MARKER\n${dir.name}\n")
        }

        /** Removes the unpacked folder belonging to [markerFile], if any. */
        fun deleteFor(markerFile: File) {
            directoryFor(markerFile).deleteRecursively()
        }
    }
}
