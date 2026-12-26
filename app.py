import io, json, zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import soundfile as sf
import streamlit as st

from studio.audio import load_audio, mix_clips, audio_to_wav_bytes, normalize_audio
from studio.annotations import (
    build_annotations,
    to_rttm,
    to_moss_jsonl,
    to_moss_transcript
)
st.set_page_config(page_title="Persian Diarization Studio", page_icon="🎙️", layout="wide")
st.title("🎙️ Persian Diarization Studio")
st.caption("Local synthetic dataset builder · TTS ingestion · conversation mixing · annotation")


def make_dataset_zip(samples, jsonl_bytes):
    buf = io.BytesIO()

    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("train.jsonl", jsonl_bytes)

        for sample in samples:
            name = sample["name"]
            z.writestr(f"audio/{name}.wav", sample["wav"])
            z.writestr(
                f"annotations/{name}.json",
                sample["annotation"]
            )

    return buf.getvalue()

if "clips" not in st.session_state:
    st.session_state.clips = {}

if "last_result" not in st.session_state:
    st.session_state.last_result = None

if "dataset_samples" not in st.session_state:
    st.session_state.dataset_samples = []

with st.sidebar:
    st.header("تنظیمات پروژه")
    target_sr = st.selectbox("Sample rate خروجی", [16000, 22050, 44100], index=0)
    mono = st.checkbox("تبدیل به تک‌کاناله (Mono)", value=True)
    peak_norm = st.checkbox("نرمال‌سازی خروجی", value=True)
    st.divider()
    st.info("نسخه MVP: فایل‌های صوتی را وارد کنید، گوینده و زمان شروع هر قطعه را تعیین کنید و خروجی WAV + JSON + RTTM بگیرید.")

tab1, tab2, tab3, tab4 = st.tabs(["۱. کتابخانه صوت", "۲. ساخت مکالمه", "۳. ویرایش Annotation", "۴. خروجی دیتاست"])

with tab1:
    st.subheader("ورود فایل‌های TTS")
    uploads = st.file_uploader(
        "فایل‌های صوتی را انتخاب کنید",
        type=["wav", "flac", "ogg", "mp3", "m4a"],
        accept_multiple_files=True
    )
    if uploads:
        added = 0
        for up in uploads:
            if up.name not in st.session_state.clips:
                try:
                    audio, sr = load_audio(up.getvalue(), target_sr=target_sr, mono=mono)
                    st.session_state.clips[up.name] = {
                        "name": up.name, "audio": audio, "sr": target_sr,
                        "duration": len(audio) / target_sr,
                        "speaker": "S01", "gender": "unknown", "style": "neutral",
                        "text": "", "start": 0.0
                    }
                    added += 1
                except Exception as exc:
                    st.error(f"خطا در خواندن {up.name}: {exc}")
        if added:
            st.success(f"{added} فایل اضافه شد.")
    if st.session_state.clips:
        rows = []
        for c in st.session_state.clips.values():
            rows.append({
                "filename": c["name"], "duration_sec": round(c["duration"], 3),
                "speaker_id": c["speaker"], "gender": c["gender"],
                "style": c["style"], "text": c["text"]
            })
        edited = st.data_editor(
            pd.DataFrame(rows), use_container_width=True, hide_index=True,
            disabled=["filename", "duration_sec"],
            column_config={
                "speaker_id": st.column_config.TextColumn("Speaker ID"),
                "gender": st.column_config.SelectboxColumn("Gender", options=["unknown", "female", "male"]),
                "style": st.column_config.SelectboxColumn("Style", options=["neutral", "formal", "colloquial", "excited", "calm", "news", "questioning"]),
                "text": st.column_config.TextColumn("متن قطعه")
            },
            key="library_editor"
        )
        for _, row in edited.iterrows():
            c = st.session_state.clips[row["filename"]]
            c["speaker"] = str(row["speaker_id"]).strip() or "S01"
            c["gender"] = row["gender"]
            c["style"] = row["style"]
            c["text"] = str(row["text"])
        if st.button("پاک کردن همه فایل‌ها", type="secondary"):
            st.session_state.clips = {}
            st.session_state.last_result = None
            st.rerun()
    else:
        st.info("هنوز فایلی وارد نشده است.")

with tab2:
    st.subheader("چیدن قطعات و ساخت مکالمه")
    if not st.session_state.clips:
        st.warning("ابتدا در تب کتابخانه صوت، فایل‌های TTS را وارد کنید.")
    else:
        names = list(st.session_state.clips.keys())
        default_rows = []
        for i, name in enumerate(names):
            c = st.session_state.clips[name]
            default_rows.append({
                "order": i + 1, "filename": name, "speaker_id": c["speaker"],
                "start_sec": round(sum(st.session_state.clips[n]["duration"] for n in names[:i]) + 0.25 * i, 3),
                "text": c["text"]
            })
        schedule = st.data_editor(
            pd.DataFrame(default_rows), use_container_width=True, hide_index=True,
            num_rows="dynamic",
            column_config={
                "order": st.column_config.NumberColumn("ترتیب", min_value=1, step=1),
                "filename": st.column_config.SelectboxColumn("فایل", options=names, required=True),
                "speaker_id": st.column_config.TextColumn("Speaker ID"),
                "start_sec": st.column_config.NumberColumn("زمان شروع (ثانیه)", min_value=0.0, step=0.1, format="%.3f"),
                "text": st.column_config.TextColumn("متن")
            },
            key="schedule_editor"
        )
        convo_name = st.text_input("نام مکالمه", value="conversation_001")
        if st.button("ساخت مکالمه صوتی و Annotation", type="primary"):
            try:
                clips = []
                for _, row in schedule.iterrows():
                    filename = row["filename"]
                    if filename not in st.session_state.clips:
                        continue
                    src = st.session_state.clips[filename]
                    clips.append({
                        "audio": src["audio"], "start": float(row["start_sec"]),
                        "speaker": str(row["speaker_id"]).strip() or "S01",
                        "text": str(row["text"]), "source": filename,
                        "gender": src["gender"], "style": src["style"]
                    })
                if not clips:
                    st.error("حداقل یک قطعه معتبر لازم است.")
                else:
                    mixed, segments = mix_clips(clips, target_sr, peak_norm)
                    st.session_state.last_result = {
                        "name": convo_name.strip() or "conversation_001",
                        "audio": mixed, "sr": target_sr, "segments": segments
                    }
                    st.success("مکالمه ساخته شد. در تب بعدی Annotation را بررسی و اصلاح کنید.")
            except Exception as exc:
                st.exception(exc)

        if st.session_state.last_result:
            r = st.session_state.last_result
            st.audio(audio_to_wav_bytes(r["audio"], r["sr"]), format="audio/wav")
            st.metric("مدت مکالمه", f'{len(r["audio"]) / r["sr"]:.2f} ثانیه')

with tab3:
    st.subheader("بازبینی و اصلاح دستی Annotation")
    r = st.session_state.last_result
    if not r:
        st.info("ابتدا یک مکالمه بسازید.")
    else:
        st.audio(audio_to_wav_bytes(r["audio"], r["sr"]), format="audio/wav")
        df = pd.DataFrame(r["segments"])
        edited = st.data_editor(
            df, use_container_width=True, hide_index=True, num_rows="dynamic",
            column_config={
                "start": st.column_config.NumberColumn("شروع", min_value=0.0, step=0.01, format="%.3f"),
                "end": st.column_config.NumberColumn("پایان", min_value=0.0, step=0.01, format="%.3f"),
                "speaker": st.column_config.TextColumn("گوینده"),
                "text": st.column_config.TextColumn("متن"),
                "source": st.column_config.TextColumn("فایل مبدأ"),
                "gender": st.column_config.TextColumn("جنسیت"),
                "style": st.column_config.TextColumn("لحن")
            },
            key="annotation_editor"
        )
        if st.button("ثبت اصلاحات Annotation"):
            try:
                duration = len(r["audio"]) / r["sr"]
                fixed = []
                for _, row in edited.iterrows():
                    start, end = float(row["start"]), float(row["end"])
                    if start < 0 or end <= start or end > duration + 0.02:
                        raise ValueError(f"بازه زمانی نامعتبر: {start} تا {end}")
                    fixed.append({k: row[k] for k in ["start", "end", "speaker", "text", "source", "gender", "style"]})
                r["segments"] = fixed
                st.success("Annotation به‌روزرسانی شد.")
            except Exception as exc:
                st.error(str(exc))
        if r["segments"]:
            plot_df = pd.DataFrame(r["segments"])
            fig = px.timeline(plot_df, x_start="start", x_end="end", y="speaker", color="speaker",
                              hover_data=["text", "source"], title="Speaker timeline")
            fig.update_yaxes(autorange="reversed")
            fig.update_layout(xaxis_title="زمان (ثانیه)", yaxis_title="گوینده")
            st.plotly_chart(fig, use_container_width=True)

        st.divider()

        st.subheader("افزودن مکالمه به دیتاست")

        st.write(
            f"تعداد مکالمه‌های ذخیره‌شده: "
            f"{len(st.session_state.dataset_samples)}"
        )

        if st.button("افزودن این مکالمه به دیتاست", type="primary"):

            name = r["name"]

            existing = [
                s["name"]
                for s in st.session_state.dataset_samples
            ]

            if name in existing:
                st.error("این مکالمه قبلاً به دیتاست اضافه شده است.")
            else:
                wav_bytes = audio_to_wav_bytes(
                    r["audio"], r["sr"]
                )

                ann = build_annotations(
                    name,
                    r["sr"],
                    len(r["audio"]),
                    r["segments"]
                )

                annotation_bytes = json.dumps(
                    ann,
                    ensure_ascii=False,
                    indent=2
                ).encode("utf-8")

                st.session_state.dataset_samples.append({
                    "name": name,
                    "wav": wav_bytes,
                    "annotation": annotation_bytes,
                    "sr": r["sr"],
                    "segments": r["segments"].copy()
                })

                st.success(
                    f"مکالمه {name} به دیتاست اضافه شد."
                )

with tab4:
    st.subheader("خروجی دیتاست MOSS")

    samples = st.session_state.dataset_samples

    st.metric("تعداد مکالمه‌های دیتاست", len(samples))

    if not samples:
        st.info("هنوز مکالمه‌ای به دیتاست اضافه نشده است.")

    else:
        st.write("مکالمه‌های ذخیره‌شده:")

        st.dataframe(
            pd.DataFrame([
                {
                    "نام مکالمه": s["name"],
                    "مدت (ثانیه)": round(
                        len(s["wav"]) / 2 / s["sr"], 2
                    ),
                    "تعداد قطعات": len(s["segments"])
                }
                for s in samples
            ]),
            use_container_width=True,
            hide_index=True
        )

        # ساخت یک JSONL با یک رکورد برای هر مکالمه
        jsonl_records = []

        for sample in samples:
            audio_path = f'audio/{sample["name"]}.wav'

            record = to_moss_jsonl(
                sample["name"],
                audio_path,
                sample["segments"]
            )

            jsonl_records.append(record)

        jsonl_content = "\n".join(jsonl_records) + "\n"
        jsonl_bytes = jsonl_content.encode("utf-8")

        zip_bytes = make_dataset_zip(
            samples,
            jsonl_bytes
        )

        st.divider()

        c1, c2 = st.columns(2)

        c1.download_button(
            "دانلود train.jsonl",
            jsonl_bytes,
            "train.jsonl",
            "application/jsonl",
            use_container_width=True
        )

        c2.download_button(
            "دانلود کل دیتاست ZIP",
            zip_bytes,
            "persian_moss_dataset.zip",
            "application/zip",
            use_container_width=True
        )

        st.subheader("پیش‌نمایش JSONL")

        st.code(
            "\n".join(jsonl_records[:2]),
            language="json"
        )

        if st.button("پاک کردن تمام مکالمه‌های دیتاست"):
            st.session_state.dataset_samples = []
            st.success("دیتاست خالی شد.")
            st.rerun()