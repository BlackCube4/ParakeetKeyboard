package org.futo.voiceinput.shared.parakeet

import org.junit.Assert.assertEquals
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.io.File

class SentencePieceBpeTest {
    // In a SentencePiece BPE model a piece's id is its merge rank: "▁Li" (6) is
    // merged before "cht" (9), which is what makes "Licht" "▁Li cht".
    private val bpe = SentencePieceBpe(
        listOf("<unk>", "▁", "L", "i", "c", "h", "▁Li", "ch", "t", "cht", "▁a", "u", "s",
            "▁au", "▁aus", "▁L", "ic", "ht", "2", "3", "<blk>").withIndex().associate { it.value to it.index }
    )

    @Test
    fun mergesByRank() {
        assertEquals(listOf("▁Li", "cht"), bpe.encode("Licht"))
        assertEquals(listOf("▁Li", "cht", "▁aus"), bpe.encode("Licht aus"))
    }

    @Test
    fun hotwordRules() {
        assertEquals(listOf("▁Li cht ▁aus", "▁Li cht"), phrasesToHotwords("Licht aus. Licht, Licht aus!", bpe))
        // single tokens and bare numbers are dropped, numbers inside phrases kept
        assertEquals(listOf("▁Li cht"), phrasesToHotwords("aus. Licht. 23.", bpe))
        assertEquals(listOf("▁Li cht ▁ 2 3 ▁aus"), phrasesToHotwords("Licht 23 aus", bpe))
        // cut at unknown characters, never start mid-word
        assertEquals(listOf("▁Li cht"), phrasesToHotwords("Licht° aus", bpe))
        assertEquals(emptyList<String>(), phrasesToHotwords("Lixcht", bpe))
    }

    // Same splits the wyoming-faster-whisper sherpa backend produces for the real
    // Parakeet vocabulary. Runs only where the model is at hand.
    @Test
    fun matchesServerOnRealVocabulary() {
        val tokens = File(System.getProperty("user.home"), "Downloads/sherpa-onnx-nemo-parakeet-primeline-int8/tokens.txt")
        assumeTrue(tokens.exists())
        val real = SentencePieceBpe.load(tokens)
        assertEquals(listOf("▁Sch", "lie", "ß", "e", "▁alle", "▁R", "oll", "os"), real.encode("Schließe alle Rollos"))
        assertEquals(listOf("▁", "3", "D", "-", "D", "ru", "cker"), real.encode("3D-Drucker"))
        assertEquals(listOf("▁St", "elle", "▁die", "▁He", "iz", "ung", "▁auf", "▁", "2", "3"), real.encode("Stelle die Heizung auf 23"))
        assertEquals(
            listOf("▁H al b wa ch ▁T ab let", "▁B am bu ▁Dru cker"),
            phrasesToHotwords("(Glossary: Halbwach Tablet, Bambu Drucker)".removePrefix("(Glossary:").removeSuffix(")"), real)
        )
    }
}
