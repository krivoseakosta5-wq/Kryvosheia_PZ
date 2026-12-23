"""Generate this lesson's demo speech clip, with a known ground-truth transcript.

Uses Piper TTS (this lesson's own tool) purely to synthesize a reproducible test
clip, so this lesson doesn't depend on a downloaded or copyrighted audio
file. Run once from this lesson's folder:

    python assets/generate_demo_audio.py

Requires the Piper voice `en_US-lessac-medium` downloaded first:

    python -m piper.download_voices --download-dir assets/piper_voices en_US-lessac-medium
"""

import subprocess
import sys
from pathlib import Path

REFERENCE_TEXT = (
    "Attention lets a transformer look at every word in a sentence at once. "
    "This is different from an older recurrent network, which reads text one "
    "word at a time. Modern speech recognition systems also rely on this "
    "same transformer architecture to convert spoken audio into written text."
)

ASSETS_DIR = Path(__file__).parent
REFERENCE_PATH = ASSETS_DIR / "reference.txt"
AUDIO_PATH = ASSETS_DIR / "demo_speech.wav"
VOICE_MODEL = ASSETS_DIR / "piper_voices" / "en_US-lessac-medium.onnx"
VOICE_CONFIG = ASSETS_DIR / "piper_voices" / "en_US-lessac-medium.onnx.json"


def main():
    REFERENCE_PATH.write_text(REFERENCE_TEXT)

    if not VOICE_MODEL.exists():
        sys.exit(
            "Voice model not found. Run:\n"
            f"  python -m piper.download_voices --download-dir "
            f"{VOICE_MODEL.parent} en_US-lessac-medium"
        )

    subprocess.run(
        [
            sys.executable, "-m", "piper",
            "-m", str(VOICE_MODEL),
            "-c", str(VOICE_CONFIG),
            "-i", str(REFERENCE_PATH),
            "-f", str(AUDIO_PATH),
        ],
        check=True,
    )
    print(f"Wrote {AUDIO_PATH} and {REFERENCE_PATH}")


if __name__ == "__main__":
    main()
