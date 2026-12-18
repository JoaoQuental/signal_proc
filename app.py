"""Streamlit interface for live spoken-calculator testing."""

import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.audio import chain_audio_segments, decode_wav, segment_audio
from src.calculator import evaluate_tokens, format_expression
from src.inference import (
    discover_model_artifacts,
    evaluate_labeled_split,
    load_model_artifact,
    predict_segments,
)


ROOT = Path(__file__).resolve().parent
st.set_page_config(page_title="Spoken Calculator Lab", layout="wide")


def _plot_waveform(signal, sample_rate, title, segments=()):
    step = max(1, len(signal) // 50000)
    times = np.arange(0, len(signal), step) / sample_rate
    figure, axis = plt.subplots(figsize=(11, 2.4))
    axis.plot(times, signal[::step], linewidth=0.7)
    for segment in segments:
        axis.axvspan(
            segment.start_sample / sample_rate,
            segment.end_sample / sample_rate,
            color="#38bdf8",
            alpha=0.18,
        )
    axis.set(title=title, xlabel="Time (s)", ylabel="Amplitude")
    axis.grid(alpha=0.2)
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)


def _plot_spectrum(signal, sample_rate, title):
    windowed = signal * np.hanning(len(signal))
    spectrum = np.abs(np.fft.rfft(windowed))
    frequencies = np.fft.rfftfreq(len(windowed), d=1 / sample_rate)
    magnitude_db = 20 * np.log10(np.maximum(spectrum, np.finfo(float).eps))
    figure, axis = plt.subplots(figsize=(11, 2.4))
    axis.plot(frequencies, magnitude_db, linewidth=0.8)
    axis.set(
        title=title,
        xlabel="Frequency (Hz)",
        ylabel="Magnitude (dB)",
        xlim=(0, min(8000, sample_rate / 2)),
    )
    axis.grid(alpha=0.2)
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)


def _model_label(path):
    labels = {
        "default_tier1_frame_frequency_cnn": "Default CNN (Frame frequency)",
        "tier1_mfcc_random_forest": "Random Forest (MFCC)",
        "tier1_mlp": "MLP (MFCC)",
        "tier1_cnn": "CNN (Log-Mel)",
        "tier1_frame_frequency_cnn": "CNN (Frame frequency)",
    }
    stem = Path(path).stem
    return labels.get(stem, stem.removeprefix("tier1_").replace("_", " ").title())


def _show_live_testing(artifact):
    st.header("Live audio test")
    st.caption(
        "Upload a WAV or record a complete utterance. Audio is analyzed after "
        "recording stops; this dashboard does not perform streaming transcription."
    )

    source = st.radio("Audio source", ["WAV upload", "Microphone"], horizontal=True)
    audio_file = None
    audio_files = []
    if source == "WAV upload":
        audio_files = st.file_uploader(
            "Choose WAV files to chain",
            type=["wav"],
            accept_multiple_files=True,
        )
    else:
        st.markdown("**Available words**")
        st.write(", ".join(artifact["labels"]))
        st.info(
            'You can form multiple digit numbers by saying its digits (or "point") sequentially'
        )
        audio_file = st.audio_input("Record a spoken expression", sample_rate=16000)

    with st.expander("Segmentation settings", expanded=False):
        threshold_db = st.slider(
            "Voice threshold relative to loudest frame (dB)",
            min_value=-60,
            max_value=-10,
            value=-40,
        )
        min_silence_ms = st.slider(
            "Minimum pause between words (ms)",
            min_value=50,
            max_value=800,
            value=300,
            step=10,
        )
        min_segment_ms = st.slider(
            "Minimum word duration (ms)",
            min_value=50,
            max_value=500,
            value=200,
            step=10,
        )
        padding_ms = st.slider(
            "Padding around detected words (ms)",
            min_value=0,
            max_value=250,
            value=150,
            step=10,
        )

    chained_signal = None
    if source == "WAV upload" and audio_files:
        pause_ms = max(500, min_silence_ms + 100)
        try:
            decoded_files = [
                decode_wav(uploaded_file.getvalue()) for uploaded_file in audio_files
            ]
            chained_signal = chain_audio_segments(
                decoded_files, sample_rate=16000, pause_ms=pause_ms
            )
            st.caption(
                "Chain order: "
                + " -> ".join(uploaded_file.name for uploaded_file in audio_files)
            )
            st.caption(f"Preview of the WAV chain with {pause_ms} ms between files:")
            st.audio(chained_signal, sample_rate=16000)
        except (OSError, ValueError, EOFError) as error:
            st.error(f"Could not prepare the WAV chain: {error}")

    analysis_disabled = (
        not audio_files or chained_signal is None
        if source == "WAV upload"
        else audio_file is None
    )
    if st.button(
        "Analyze recording",
        type="primary",
        disabled=analysis_disabled,
    ):
        started = time.perf_counter()
        try:
            signal = (
                chained_signal
                if source == "WAV upload"
                else decode_wav(audio_file.getvalue())
            )
            segments = segment_audio(
                signal,
                threshold_db=threshold_db,
                min_silence_ms=min_silence_ms,
                min_segment_ms=min_segment_ms,
                padding_ms=padding_ms,
            )
            if not segments:
                st.session_state.pop("live_analysis", None)
                st.error("No speech segments detected. Check the recording and segmentation settings.")
            else:
                predictions = predict_segments(segments, artifact)
                words = [prediction["word"] for prediction in predictions]
                try:
                    calculation = {"result": evaluate_tokens(words), "error": None}
                except ValueError as error:
                    calculation = {"result": None, "error": str(error)}
                st.session_state["live_analysis"] = {
                    "signal": signal,
                    "segments": segments,
                    "predictions": predictions,
                    "calculation": calculation,
                    "elapsed_ms": (time.perf_counter() - started) * 1000,
                }
        except (OSError, ValueError, EOFError) as error:
            st.session_state.pop("live_analysis", None)
            st.error(f"Could not analyze this recording: {error}")

    analysis = st.session_state.get("live_analysis")
    if analysis is None:
        return

    predictions = analysis["predictions"]
    words = [prediction["word"] for prediction in predictions]
    calculation = analysis["calculation"]
    columns = st.columns(3)
    columns[0].metric("Detected words", len(predictions))
    columns[1].metric(
        "Result",
        f"{calculation['result']:g}" if calculation["result"] is not None else "Unavailable",
    )
    columns[2].metric("Pipeline latency", f"{analysis['elapsed_ms']:.1f} ms")
    st.metric("Expression", " ".join(words))
    st.metric("Mathematical expression", format_expression(words))
    if calculation["error"]:
        st.warning(f"Could not evaluate expression: {calculation['error']}")

    st.subheader("Listen to the full recording")
    st.audio(analysis["signal"], sample_rate=16000)
    _plot_waveform(
        analysis["signal"], 16000, "Input waveform and detected word segments",
        analysis["segments"],
    )
    for index, (segment, prediction) in enumerate(
        zip(analysis["segments"], predictions), start=1
    ):
        start = segment.start_sample / 16000
        end = segment.end_sample / 16000
        st.markdown(
            f"**Word {index}: {prediction['word']}** "
            f"({prediction['confidence']:.1%} confidence)"
        )
        st.audio(prediction["samples"], sample_rate=16000)
        with st.expander(
            f"Word {index}: {prediction['word']} "
            f"({prediction['confidence']:.1%} confidence, {start:.2f}–{end:.2f} s)"
        ):
            st.progress(
                prediction["confidence"],
                text=f"Classifier confidence: {prediction['confidence']:.1%}",
            )
            left, right = st.columns(2)
            with left:
                _plot_waveform(
                    prediction["samples"], 16000, "Detected segment"
                )
            with right:
                _plot_waveform(
                    prediction["processed"], 16000, "Filtered and normalized signal"
                )
            _plot_spectrum(
                prediction["processed"], 16000, "Processed signal spectrum"
            )


def _show_evaluation(artifact):
    st.header("Labeled-data evaluation")
    st.caption(
        "Validation is the default for interactive checks. Use the held-out test "
        "split only for final evaluation after model choices are complete."
    )
    csv_path = st.text_input(
        "Metadata CSV",
        value=str(ROOT / "data" / "metadata" / "dataset_info.csv"),
    )
    data_dir = st.text_input(
        "Audio dataset directory",
        value=str(ROOT / "data" / "dataset"),
    )
    split = st.selectbox("Dataset split", ["validation", "test"])
    clips_per_class = st.slider(
        "Maximum clips per class", min_value=5, max_value=500, value=100, step=5
    )
    confirm_test = True
    if split == "test":
        confirm_test = st.checkbox(
            "I have finished model selection and want to run the final test evaluation."
        )

    if st.button(
        "Evaluate classifier",
        type="primary",
        disabled=(split == "test" and not confirm_test),
    ):
        try:
            metrics = evaluate_labeled_split(
                artifact,
                csv_path=csv_path,
                data_dir=data_dir,
                split=split,
                clips_per_class=clips_per_class,
            )
            st.session_state["evaluation"] = metrics
            st.session_state["evaluation_split"] = split
        except (AssertionError, OSError, ValueError) as error:
            st.session_state.pop("evaluation", None)
            st.error(f"Could not evaluate this dataset: {error}")

    metrics = st.session_state.get("evaluation")
    if metrics is None:
        return

    columns = st.columns(3)
    columns[0].metric("Accuracy", f"{metrics['accuracy']:.1%}")
    columns[1].metric("Macro-F1", f"{metrics['macro_f1']:.3f}")
    columns[2].metric("Evaluated clips", metrics["total_samples"])

    recall_table = pd.DataFrame(
        {
            "Word": metrics["labels"],
            "Recall": metrics["per_class_recall"],
            "Samples": [metrics["sample_counts"][label] for label in metrics["labels"]],
        }
    ).set_index("Word")
    st.subheader("Per-class recall and support")
    st.dataframe(recall_table.style.format({"Recall": "{:.1%}"}), use_container_width=True)

    st.subheader(f"Confusion matrix ({st.session_state['evaluation_split']} split)")
    matrix = metrics["confusion_matrix"]
    figure, axis = plt.subplots(figsize=(10, 8))
    image = axis.imshow(matrix, interpolation="nearest", cmap="Blues")
    figure.colorbar(image, ax=axis, label="Clips")
    axis.set(
        xticks=np.arange(len(metrics["labels"])),
        yticks=np.arange(len(metrics["labels"])),
        xticklabels=metrics["labels"],
        yticklabels=metrics["labels"],
        xlabel="Predicted word",
        ylabel="Actual word",
    )
    plt.setp(axis.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)
    plt.close(figure)


st.title("Spoken Calculator Lab")
st.write(
    "Inspect speech signals, test word recognition, and evaluate the trained "
    "classifier using the project's labeled dataset."
)

model_paths = discover_model_artifacts(ROOT / "models")
if not model_paths:
    st.error(
        f"No model artifacts found in {ROOT / 'models'}. "
        "Run the training notebook's model-export cell first."
    )
    st.stop()

selected_model_path = Path(
    st.sidebar.selectbox(
        "Recognition model",
        [str(path) for path in model_paths],
        index=0,
        format_func=_model_label,
    )
)
selected_model_key = str(selected_model_path)
if st.session_state.get("_active_model_path") != selected_model_key:
    st.session_state["_active_model_path"] = selected_model_key
    st.session_state.pop("live_analysis", None)
    st.session_state.pop("evaluation", None)
    st.session_state.pop("evaluation_split", None)

try:
    model_artifact = load_model_artifact(selected_model_path)
except (FileNotFoundError, OSError, ValueError) as error:
    st.error(str(error))
    st.stop()

page = st.sidebar.radio("Workspace", ["Live testing", "Labeled evaluation"])
if page == "Live testing":
    _show_live_testing(model_artifact)
else:
    _show_evaluation(model_artifact)
