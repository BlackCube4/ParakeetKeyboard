package org.futo.voiceinput.shared.whisper

import android.content.Context
import org.futo.voiceinput.shared.ggml.SpeechModel
import org.futo.voiceinput.shared.types.ModelFileFile
import org.futo.voiceinput.shared.types.ModelLoader


class ModelManager(
    val context: Context
) {
    private val loadedModels: HashMap<Any, SpeechModel> = hashMapOf()

    suspend fun obtainModel(model: ModelLoader): SpeechModel {
        val key = model.key(context)
        if (!loadedModels.contains(key)) {
            // A changed setting (the Parakeet beam size) gives the same file a new
            // key; free the old copy first instead of holding the model twice.
            if (model is ModelFileFile) {
                val prefix = "File${model.file.absolutePath}#"
                loadedModels.keys.filter { it is String && it.startsWith(prefix) }.forEach { stale ->
                    loadedModels.remove(stale)?.let { it.cancel(); it.close() }
                }
            }
            loadedModels[key] = model.loadGGML(context)
        }

        return loadedModels[key]!!
    }

    fun cancelAll() {
        loadedModels.forEach {
            it.value.cancel()
        }
    }

    suspend fun cleanUp() {
        for (model in loadedModels.entries) {
            model.value.cancel()
            model.value.close()
        }

        loadedModels.clear()
    }
}
