"""Speech-to-text with faster-whisper (Whisper on CTranslate2, int8 on CPU)."""
from .menu import MENU

# Telling Whisper the menu words up front helps it spell them right.
HOTWORDS = ", ".join(sorted(MENU))


class WhisperASR:
    def __init__(self, model_size="base.en", use_prompt=True, beam_size=1):
        from faster_whisper import WhisperModel

        self.model = WhisperModel(model_size, device="cpu", compute_type="int8")
        self.use_prompt = use_prompt
        self.beam_size = beam_size
        self.name = f"whisper-{model_size}" + ("+menu-prompt" if use_prompt else "")

    def __call__(self, audio):
        """audio: 16 kHz float32 numpy array. Returns the transcript."""
        segments, _ = self.model.transcribe(
            audio, language="en", beam_size=self.beam_size, vad_filter=False,
            initial_prompt=("Drive-thru order. Menu: " + HOTWORDS) if self.use_prompt else None,
            condition_on_previous_text=False,
        )
        return " ".join(s.text.strip() for s in segments).strip()
