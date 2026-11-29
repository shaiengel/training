import io
import time
from typing import Any, Callable, Dict, Tuple

import faster_whisper
import soundfile


# faster-whisper fixes for text lost at window ends, ported from run_whisper.py.
# Background and measurements: docs/faster_whisper_missing_text_investigation.md


def limit_previous_tokens(model, max_tokens):
    """Cap the previous-text prompt that faster-whisper feeds to the decoder, like training does."""
    original_get_prompt = model.get_prompt

    def get_prompt(tokenizer, previous_tokens, *args, **kwargs):
        previous_tokens = previous_tokens[-max_tokens:] if previous_tokens else previous_tokens
        return original_get_prompt(tokenizer, previous_tokens, *args, **kwargs)

    model.get_prompt = get_prompt


def fix_window_seek(model):
    """Start the next window at the last decoded word even when the model ended the window with one timestamp.

    Upstream jumps a full 30s window in that case, so speech left undecoded at the window end is lost.
    Requires word_timestamps=True. The last window keeps the upstream behavior, since seeking back there only
    re-decodes the silent tail, where the model hallucinates.
    """
    original = model._split_segments_by_timestamps

    def split_segments(*args, **kwargs):
        current_segments, seek, single_timestamp_ending = original(*args, **kwargs)
        is_last_window = kwargs["segment_size"] < model.feature_extractor.nb_max_frames
        return current_segments, seek, single_timestamp_ending and is_last_window

    model._split_segments_by_timestamps = split_segments


def apply_faster_whisper_fixes(model, max_previous_tokens=220, fix_seek=True):
    if max_previous_tokens:
        limit_previous_tokens(model, max_previous_tokens)
    if fix_seek:
        fix_window_seek(model)


def transcribe(model, entry: Dict[str, Any]) -> Tuple[str, float]:
    if isinstance(entry, list):
        return [transcribe(model, e) for e in entry]

    wav_buffer = io.BytesIO()
    soundfile.write(wav_buffer, entry["audio"]["array"], entry["audio"]["sampling_rate"], format="WAV")
    wav_buffer.seek(0)

    try:
        start_time = time.time()
        texts = []
        segs, dummy = model.transcribe(
            wav_buffer,
            language="he",
            beam_size=5,
            # condition_on_previous_text=True,
            vad_filter=False,  # VAD drops 5-15s stretches of speech, see the investigation doc
            word_timestamps=True,  # required by fix_window_seek
            compression_ratio_threshold=2.8,  # default 2.4 is too low for Hebrew
        )
        for s in segs:
            texts.append(s.text)
        transcription_time = time.time() - start_time
        return " ".join(texts), transcription_time
    except Exception as e:
        print(f"Exception calling faster-whisper: {e}")
        raise e


def get_device_and_index(device: str) -> tuple[str, int | None]:
    if len(device.split(":")) == 2:
        device, device_index = device.split(":")
        device_index = int(device_index)
        return device, device_index

    return device, None


def create_app(**kwargs) -> Callable:
    model_path = kwargs.get("model_path")
    device: str = kwargs.get("device", "auto")
    device_index = None

    if len(device.split(",")) > 1:
        device_indexes = []
        base_device = None
        for device_instance in device.split(","):
            device, device_index = get_device_and_index(device_instance)
            base_device = base_device or device
            if base_device != device:
                raise ValueError("Multiple devices must be instances of the same base device (e.g cuda:0, cuda:1 etc.)")
            device_indexes.append(device_index)
        device = base_device
        device_index = device_indexes
    else:
        device, device_index = get_device_and_index(device)

    args = { 'device' : device }
    if device_index:
        args['device_index'] = device_index

    print(f'Loading faster-whisper model: {model_path} on {device} with index: {device_index or 0}')
    model = faster_whisper.WhisperModel(model_path, **args)
    apply_faster_whisper_fixes(
        model,
        max_previous_tokens=kwargs.get("max_previous_tokens", 220),
        fix_seek=kwargs.get("fix_seek", True),
    )

    def transcribe_fn(entry):
        return transcribe(model, entry)

    return transcribe_fn
