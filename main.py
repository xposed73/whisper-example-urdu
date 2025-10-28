import warnings
import whisper
import sounddevice as sd
import soundfile as sf
import numpy as np
import tempfile

warnings.filterwarnings("ignore", message="FP16 is not supported")

# Use "small" or "medium" for better Urdu accuracy
model = whisper.load_model("small")

samplerate = 16000
duration = 5  # seconds per recording

print("Urdu voice transcription active. Say 'exit' to stop.\n")

while True:
    print("Recording...")
    audio = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=1, dtype="float32")
    sd.wait()
    print("Done recording. Transcribing...")

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        sf.write(tmp.name, audio, samplerate, subtype="FLOAT")
        result = model.transcribe(
            tmp.name,
            language="ur",
            task="transcribe",
            no_speech_threshold=0.6,
            beam_size=5,
            temperature=0.0
        )
        text = result["text"].strip()

    if text:
        print("You said:", text)

    if "exit" in text.lower():
        print("Exiting transcription.")
        break
