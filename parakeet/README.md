# Parakeet voice input

Short version for Finn: install the APK ("Parakeet Keyboard"), then in the keyboard settings
Languages → German → Voice input model → import `parakeet-primeline-de.bin`
(the model zip, renamed to .bin so older builds' file picker shows it; builds
from 28.11. 16:00 on accept .zip too). Not "Transformer model": that is the
typing prediction model. Personal dictionary words
are boosted. Beam size: Settings → Voice input → "Parakeet beam size"
(1 to 12, default 4; larger is more accurate and slower). Going back: pick a Whisper model again, or uninstall this app; the
official FUTO Keyboard is untouched.

## Technical notes

- Engine: `voiceinput-shared/.../parakeet/ParakeetSherpa.kt`, a `SpeechModel` next to
  `WhisperGGML` (common interface `ggml/SpeechModel.kt`). sherpa-onnx 2.0.3,
  statically linked onnxruntime, `modified_beam_search`, beam from the setting
  `PARAKEET_BEAM_SIZE` (VoiceInputSettingKeys.kt, default 4, passed through
  `ModelFileFile.parakeetBeamSize`; the beam is part of the model key, and
  `ModelManager` frees the old copy of the same file when it changes),
  hotwords score 2.0, `length_reward` 0.5 (without it TDT beam search can return
  empty text). Languages are ignored; Parakeet never bails to another model.
- Import: `ImportResourceActivity.determineFileKind` recognises a zip whose first
  entries contain `tokens.txt` (only the first 4 entries are read, it runs on the
  main thread). `applySetting` unpacks the model files by base name into
  `voiceinput_<locale>.bin.parakeet/` and writes a marker into
  `voiceinput_<locale>.bin` (`FUTO-PARAKEET-SHERPA` + folder). `ModelFileFile`
  loads `ParakeetSherpa` when it finds the marker; deleting the model removes the folder.
- File picker (`modelmanager/Utils.kt` `openModelImporter`) and the import
  intent filter also accept zips; FUTO itself only allowed `application/octet-stream`.
- Transcribes only after recording stops (as FUTO's Whisper does). No live text.
- Hotwords: `SentencePieceBpe.kt` rebuilds SentencePiece BPE from `tokens.txt`
  (id = merge rank), same rules as the wyoming-faster-whisper sherpa backend:
  phrases split at punctuation, single tokens and letter-less tokens dropped.
- Tests: `./gradlew :voiceinput-shared:testDebugUnitTest`. `ParakeetSherpaDesktopTest`
  runs the real engine on the desktop when `SHERPA_JNI_DIR` points at the lib folder
  of `sherpa-onnx-v2.0.3-linux-x64-jni.tar.bz2` and the model zip is in ~/Downloads.
  28.11.2026, 9 real Echo recordings, laptop: ~0.7 s each at beam 4; beam 8 got
  "3D-Drucker" and "Witz" right too but took ~1.3 s.
- Not in git, fetched by `fetch-sherpa-onnx.sh`: `voiceinput-shared/libs/*.jar`,
  `voiceinput-shared/src/main/jniLibs/`. Nextcloud excludes those and the submodules.
- `git-lfs` is not installed: the `java/assets/futo-swipe` submodule was checked
  out with the LFS filter disabled and its 4 LFS files downloaded from Hugging Face
  (`futo-org/futo-swipe` at the submodule commit). `git status` shows them modified.
