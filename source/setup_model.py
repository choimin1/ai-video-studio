from faster_whisper import WhisperModel
import os
model=os.environ.get("VIDEO_WHISPER_MODEL","tiny")
print("Downloading Whisper model weights:",model)
WhisperModel(model,device="cpu",compute_type="int8")
print("Model ready. Subsequent processing is offline.")
