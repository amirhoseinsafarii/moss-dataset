# Persian Diarization Studio (MVP)

A local Streamlit app for building synthetic Persian multi-speaker audio and draft annotations.

## Requirements
- Python 3.10–3.12 recommended
- FFmpeg is optional; current MVP reads WAV/FLAC/OGG through libsndfile. MP3/M4A support depends on the local soundfile/libsndfile build.

## Install on Ubuntu
```bash
cd persian_diarization_studio
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Workflow
1. Upload TTS clips.
2. Assign speaker IDs, gender, style and transcript.
3. In Conversation Builder, arrange clips and set start times.
   - Sequential clips: set each start after the previous clip ends.
   - Overlap: set a later clip's start before the previous clip ends.
4. Build the mix.
5. Review and edit segment boundaries, speaker IDs and text.
6. Export WAV + JSON + RTTM as a ZIP.

## Important limitations of this MVP
- Annotation timestamps initially come from the exact placement of source clips.
- If you manually edit timestamps in the annotation tab, this changes labels only; it does not cut or move the waveform.
- Overlap is created by placing clips at overlapping start times.
- This is a draft dataset tool, not a validated MOSS training pipeline. The JSON schema must be adapted to the exact training format in the checked-out MOSS repository before fine-tuning.
- Synthetic TTS evaluation must be supplemented with real, human-annotated Persian test recordings.
