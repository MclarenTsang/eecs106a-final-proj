"""Optional recorded speech input for the Reach rehearsal."""
from pathlib import Path


def transcribe(recording, model_dir):
    """Transcribe a short audio file using an already installed local model."""
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise RuntimeError('install faster-whisper to use recorded audio input') from exc
    if not (Path(model_dir) / 'tokenizer.json').is_file():
        raise ValueError('the local model directory must contain tokenizer.json')
    model = WhisperModel(str(model_dir), device='cpu', compute_type='int8', local_files_only=True)
    segments, _ = model.transcribe(str(recording), language='en', beam_size=3, vad_filter=True,
                                   condition_on_previous_text=False)
    return ' '.join(segment.text.strip() for segment in segments).strip()
