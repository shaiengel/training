import os
import time
import warnings
from typing import Any, Callable, Dict, List, Tuple

import librosa
import numpy as np
import torch
from transformers import AutoModelForTDT, AutoProcessor

# Requires transformers>=5.18 (project pins 4.48.1), run with:
#   uv run --with "transformers>=5.18" python evaluate_model.py --engine engines/parakeet_tdt_engine.py ...

# Parakeet's generate() already derives max_length = max_symbols_per_step * encoder frames when unset,
# but transformers still warns about the "model-agnostic default". Harmless, so silence it.
warnings.filterwarnings("ignore", message="Using the model-agnostic default `max_length`")

SAMPLING_RATE = 16000
# The encoder uses full attention with a materialized (heads, T, T) position bias, so memory grows
# quadratically with length (~37GB per copy for 64 min in bf16). Audio longer than CHUNK_S is split
# at the quietest SMOOTH_S-long stretch within the last SEARCH_S seconds of each chunk (a pause between phrases).
# Override with env PARAKEET_CHUNK_S (seconds) to fit GPU memory:
#   4GB VRAM:  PARAKEET_CHUNK_S=300   (5 min; measured ~2.2GB peak, 8 min peaked at ~3.6GB)
#   32GB VRAM: PARAKEET_CHUNK_S=1200  (20 min, the default; ~3.6GB per (heads, T, T) bias copy)
CHUNK_S = float(os.environ.get("PARAKEET_CHUNK_S", 20 * 60.0))
SEARCH_S = 60.0
FRAME_S = 0.02
SMOOTH_S = 0.5
CHUNK_BATCH_SIZE = 1


def to_16k(entry: Dict[str, Any]) -> np.ndarray:
    audio = np.asarray(entry["audio"]["array"], dtype=np.float32)
    sr = entry["audio"]["sampling_rate"]
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if sr != SAMPLING_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLING_RATE)
    return audio


def split_on_silence(audio: np.ndarray) -> List[np.ndarray]:
    chunk_len = int(CHUNK_S * SAMPLING_RATE)
    search_len = int(SEARCH_S * SAMPLING_RATE)
    frame_len = int(FRAME_S * SAMPLING_RATE)

    chunks = []
    start = 0
    while len(audio) - start > chunk_len:
        window = audio[start + chunk_len - search_len : start + chunk_len]
        n_frames = len(window) // frame_len
        energy = (window[: n_frames * frame_len].reshape(n_frames, frame_len) ** 2).mean(axis=1)
        smooth_frames = int(SMOOTH_S / FRAME_S)
        energy = np.convolve(energy, np.ones(smooth_frames) / smooth_frames, mode="same")
        cut = start + chunk_len - search_len + int(np.argmin(energy)) * frame_len + frame_len // 2
        chunks.append(audio[start:cut])
        start = cut
    chunks.append(audio[start:])
    return chunks


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path") or "thewh1teagle/parakeet-tdt-0.6b-v3-he"
    device: str = kwargs.get("device", "auto")
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if "cuda" in device else torch.float32

    print(f"Loading parakeet-tdt model: {model_path} on {device} ({dtype})")
    processor = AutoProcessor.from_pretrained(model_path)
    model = AutoModelForTDT.from_pretrained(model_path, dtype=dtype).to(device).eval()

    def transcribe_chunks(chunks: List[np.ndarray]) -> List[str]:
        texts = []
        for i in range(0, len(chunks), CHUNK_BATCH_SIZE):
            batch = chunks[i : i + CHUNK_BATCH_SIZE]
            inputs = processor(batch, sampling_rate=SAMPLING_RATE, return_tensors="pt").to(device)
            inputs["input_features"] = inputs["input_features"].to(dtype)
            with torch.inference_mode():
                out = model.generate(**inputs)
            texts.extend(processor.batch_decode(out.sequences, skip_special_tokens=True))
        return texts

    def transcribe(entries) -> List[Tuple[str, float]]:
        if not isinstance(entries, list):
            entries = [entries]

        results = []
        for entry in entries:
            chunks = split_on_silence(to_16k(entry))
            try:
                start_time = time.time()
                texts = transcribe_chunks(chunks)
                transcription_time = time.time() - start_time
            except Exception as e:
                print(f"Exception in parakeet-tdt transcribe: {e}")
                raise e
            results.append((" ".join(t.strip() for t in texts if t.strip()), transcription_time))
        return results

    return transcribe
