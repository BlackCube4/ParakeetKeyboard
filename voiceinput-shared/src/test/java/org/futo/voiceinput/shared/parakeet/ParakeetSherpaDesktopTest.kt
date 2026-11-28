package org.futo.voiceinput.shared.parakeet

import kotlinx.coroutines.runBlocking
import org.futo.voiceinput.shared.ggml.DecodingMode
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Rule
import org.junit.Test
import org.junit.rules.TemporaryFolder
import java.io.File
import java.io.RandomAccessFile
import java.nio.ByteBuffer
import java.nio.ByteOrder

/**
 * Runs the real engine on the desktop: the same Kotlin code and sherpa-onnx
 * version as on the phone, with sherpa-onnx's Linux JNI build. Skipped unless
 * SHERPA_JNI_DIR points at that build and the model zip is in ~/Downloads.
 */
class ParakeetSherpaDesktopTest {
    @get:Rule
    val tmp = TemporaryFolder()

    private val downloads = File(System.getProperty("user.home"), "Downloads")
    private val zip = File(downloads, "parakeet-primeline-de.zip")

    private fun readWav(file: File): FloatArray {
        val bytes = file.readBytes()
        val buffer = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN)
        var pos = 12
        while (pos + 8 <= bytes.size) {
            val id = String(bytes, pos, 4)
            val size = buffer.getInt(pos + 4)
            if (id == "data") {
                val samples = FloatArray(size / 2)
                for (i in samples.indices) samples[i] = buffer.getShort(pos + 8 + 2 * i) / 32767f
                return samples
            }
            pos += 8 + size
        }
        error("no data chunk in $file")
    }

    @Test
    fun importsZipAndTranscribes() = runBlocking {
        assumeTrue(System.getenv("SHERPA_JNI_DIR") != null && zip.exists())

        assertTrue(ParakeetSherpa.isModelZip(zip.inputStream()))
        val marker = File(tmp.root, "voiceinput_de.bin")
        zip.inputStream().use { ParakeetSherpa.importZip(it, marker) }
        val dir = ParakeetSherpa.modelDirectoryFor(marker)
        assertNotNull(dir)

        val model = ParakeetSherpa(dir!!)
        val glossary = "(Glossary: Rollo, Rollos, alle Rollos, Rollo rechts oben, 3D-Drucker, PC, Schlafenszeit, Witz)"
        val recordings = (0..8).map { i ->
            File(downloads, if (i == 0) "01_stt-stt.faster_whisper.wav" else "01_stt-stt.faster_whisper($i).wav")
        }.filter { it.exists() }
        assumeTrue(recordings.isNotEmpty())

        val results = recordings.map { wav ->
            val start = System.nanoTime()
            val text = model.infer(readWav(wav), glossary, arrayOf("de"), arrayOf(), DecodingMode.BeamSearch5, false) {}
            println("${wav.name}: ${(System.nanoTime() - start) / 1_000_000} ms: $text")
            text
        }
        // The glossary must change something: without it, rec0 is "Follow", not "Rollo"
        for (i in listOf(0, 2)) {
            val plain = model.infer(readWav(recordings[i]), "", arrayOf("de"), arrayOf(), DecodingMode.BeamSearch5, false) {}
            println("without glossary ${recordings[i].name}: $plain")
        }
        model.close()


        assertTrue(results.all { it.isNotBlank() })
        assertEquals("Mach alle Rollos hoch.", results[7])

        ParakeetSherpa.deleteFor(marker)
        assertTrue(!dir.exists())
    }
}
