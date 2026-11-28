package org.futo.voiceinput.shared.parakeet

import java.io.File
import java.text.Normalizer

/**
 * Splits text into the tokens a NeMo BPE model emits, from its tokens.txt alone.
 *
 * sherpa-onnx only matches a hotword whose tokens are exactly the ones the model
 * would emit, so hotwords are passed already split. SentencePiece BPE merges the
 * adjacent pair whose concatenation is the highest-ranked piece, and in these
 * models a piece's id is its rank. Same algorithm as the wyoming-faster-whisper
 * sherpa backend, where it was checked against the model's own output.
 */
class SentencePieceBpe(private val ranks: Map<String, Int>) {
    operator fun contains(token: String): Boolean = ranks.containsKey(token)

    fun encode(text: String): List<String> {
        val tokens = mutableListOf<String>()
        for (word in Normalizer.normalize(text, Normalizer.Form.NFKC).split(WHITESPACE)) {
            if (word.isEmpty()) continue

            val pieces = (WORD_START + word).codePoints().toArray()
                .map { String(Character.toChars(it)) }.toMutableList()

            while (pieces.size > 1) {
                var bestRank = Int.MAX_VALUE
                var bestIndex = -1
                for (i in 0 until pieces.size - 1) {
                    val rank = ranks[pieces[i] + pieces[i + 1]] ?: continue
                    if (rank < bestRank) {
                        bestRank = rank
                        bestIndex = i
                    }
                }
                if (bestIndex < 0) break

                pieces[bestIndex] = pieces[bestIndex] + pieces[bestIndex + 1]
                pieces.removeAt(bestIndex + 1)
            }

            tokens.addAll(pieces)
        }
        return tokens
    }

    companion object {
        const val WORD_START = "▁"
        private val WHITESPACE = Regex("\\s+")

        fun load(tokensFile: File): SentencePieceBpe {
            val ranks = HashMap<String, Int>()
            tokensFile.forEachLine { line ->
                val split = line.trimEnd().lastIndexOf(' ')
                if (split > 0) {
                    line.substring(split + 1).trim().toIntOrNull()?.let {
                        ranks[line.substring(0, split)] = it
                    }
                }
            }
            return SentencePieceBpe(ranks)
        }
    }
}

// "/" separates hotwords for sherpa-onnx and a word starting with ":" is read as
// a boosting score, so neither may survive inside a hotword.
private val PHRASE_SEPARATORS = Regex("[.,;:!?/()\\n]+")

/**
 * Turns words and phrases into sherpa-onnx hotwords, one space-separated token
 * list each. A phrase is cut at tokens the model cannot emit. What is left is
 * kept only if it starts at a word, contains a letter and is more than one token
 * long: a single token is a common word the model already knows, and boosting
 * bare numbers made the beam search loop on them.
 */
fun phrasesToHotwords(text: String, bpe: SentencePieceBpe): List<String> {
    val hotwords = LinkedHashSet<String>()
    for (phrase in text.split(PHRASE_SEPARATORS)) {
        val run = mutableListOf<String>()
        fun flush() {
            while (run.isNotEmpty() && run.last() == SentencePieceBpe.WORD_START) {
                run.removeAt(run.size - 1)
            }
            if (run.size > 1 && run[0].startsWith(SentencePieceBpe.WORD_START) &&
                run.any { token -> token.any { it.isLetter() } }) {
                hotwords.add(run.joinToString(" "))
            }
            run.clear()
        }
        for (token in bpe.encode(phrase)) {
            if (token in bpe) run.add(token) else flush()
        }
        flush()
    }
    return hotwords.toList()
}
