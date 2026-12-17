import glob
import os
import time
from typing import Any, Callable, Dict, List, Tuple

import librosa
import numpy as np
import torch
from huggingface_hub import list_repo_files, hf_hub_download
from nemo.collections.asr.models import ASRModel

# Requires nemo_toolkit[asr] (not a project dependency), run with:
#   uv run --with "nemo_toolkit[asr]" python evaluate_model.py --engine engines/parakeet_nemo_engine.py ...
#
# Uses local attention so long audio (hours) is transcribed in a single pass, with no chunking.

SAMPLING_RATE = 16000
LOCAL_ATTENTION_CONTEXT = [256, 256]


def to_16k(entry: Dict[str, Any]) -> np.ndarray:
    audio = np.asarray(entry["audio"]["array"], dtype=np.float32)
    sr = entry["audio"]["sampling_rate"]
    if audio.ndim > 1:
        audio = audio.mean(axis=-1)
    if sr != SAMPLING_RATE:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=SAMPLING_RATE)
    return audio


def resolve_nemo_file(model_path: str) -> str:
    """Accepts a .nemo file, a local directory containing one, or a HF repo id."""
    if os.path.isfile(model_path):
        return model_path
    if os.path.isdir(model_path):
        nemo_files = glob.glob(os.path.join(model_path, "*.nemo"))
        if not nemo_files:
            raise FileNotFoundError(f"No .nemo file found in {model_path}")
        return nemo_files[0]
    nemo_files = [f for f in list_repo_files(model_path) if f.endswith(".nemo")]
    if not nemo_files:
        raise FileNotFoundError(f"No .nemo file found in HF repo {model_path}")
    return hf_hub_download(model_path, nemo_files[0])


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path") or "thewh1teagle/parakeet-tdt-0.6b-v3-he"
    device: str = kwargs.get("device", "auto")
    if device in (None, "auto"):
        device = "cuda" if torch.cuda.is_available() else "cpu"

    nemo_file = resolve_nemo_file(model_path)
    print(f"Loading parakeet-tdt NeMo model: {nemo_file} on {device}")
    model = ASRModel.restore_from(nemo_file, map_location=torch.device(device))
    model.change_attention_model("rel_pos_local_attn", LOCAL_ATTENTION_CONTEXT)
    model.change_subsampling_conv_chunking_factor(1)
    model.eval()

    autocast_dtype = torch.bfloat16 if "cuda" in device else None

    def transcribe(entries) -> List[Tuple[str, float]]:
        if not isinstance(entries, list):
            entries = [entries]

        results = []
        for entry in entries:
            audio = to_16k(entry)
            try:
                start_time = time.time()
                with torch.inference_mode(), torch.autocast(
                    device_type="cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None
                ):
                    output = model.transcribe([audio], batch_size=1, verbose=False)
                transcription_time = time.time() - start_time
            except Exception as e:
                print(f"Exception in parakeet-tdt NeMo transcribe: {e}")
                raise e
            hyp = output[0]
            text = hyp.text if hasattr(hyp, "text") else hyp
            results.append((text.strip(), transcription_time))
        return results

    return transcribe
