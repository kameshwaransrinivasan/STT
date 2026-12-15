import time
import queue
from collections import deque
import threading
import subprocess
import json
from pathlib import Path
from datetime import datetime
import tkinter as tk
from tkinter import ttk

import numpy as np
import sounddevice as sd
import soundfile as sf

from scipy.signal import resample_poly
from kili.infer.onnx_run import OnnxASR

# NORMALIZER_INTEGRATION_V1
from spidy_normalizer import TextNormalizer


ROOT = Path(r"C:\SPIDY-STT")
MODEL_DIR = ROOT / "models" / "parakeet_kili" / "onnx"
LIVE_DIR = ROOT / "dataset" / "audio" / "live_tests"

DEEPFILTER_EXE = ROOT / "tools" / "deepfilternet" / "deep-filter.exe"
DEEPFILTER_MODEL = ROOT / "tools" / "deepfilternet" / "DeepFilterNet3_onnx.tar.gz"

CAPTURE_RATE = 48000
MODEL_RATE = 16000
BLOCK_SIZE = 4800

PREVIEW_INTERVAL = 2.0
PREVIEW_WINDOW_SECONDS = 12.0


audio_queue = queue.Queue()
inference_queue = queue.Queue()

stop_event = threading.Event()
shutdown_event = threading.Event()

model = None
device_id = None
device_name = ""

# Lightweight, rule-based normalizer; no additional ML model is loaded.
normalizer = TextNormalizer()

stream = None
capture_thread = None

capture_active = False
final_pending = False
session_noise_cancel = False
session_started = 0.0
closing_requested = False


# ------------------------- UI -------------------------

root = tk.Tk()
root.title("SPIDY Live STT - Parakeet Tamil Kili")
root.geometry("950x730")
root.minsize(760, 600)

status_var = tk.StringVar(value="Loading Parakeet model...")
device_var = tk.StringVar(value="Microphone: Detecting...")
timer_var = tk.StringVar(value="00:00")

noise_cancel_var = tk.BooleanVar(value=False)
noise_status_var = tk.StringVar(
    value="Noise Cancellation: OFF (RAW AUDIO)"
)

def update_noise_status():
    mode = "ON (DeepFilterNet3)" if noise_cancel_var.get() else "OFF (RAW AUDIO)"
    noise_status_var.set(f"Noise Cancellation: {mode}")

main = ttk.Frame(root, padding=15)
main.pack(fill="both", expand=True)

ttk.Label(
    main,
    text="SPIDY LIVE SPEECH-TO-TEXT",
    font=("Segoe UI", 19, "bold")
).pack(anchor="w", pady=(0, 10))

ttk.Label(
    main,
    textvariable=status_var,
    font=("Segoe UI", 10)
).pack(anchor="w")

ttk.Label(
    main,
    textvariable=device_var
).pack(anchor="w", pady=4)

noise_frame = ttk.LabelFrame(main, text="Noise Cancellation")
noise_frame.pack(fill="x", pady=7)

noise_toggle = ttk.Checkbutton(
    noise_frame,
    text="Enable Noise Cancellation",
    variable=noise_cancel_var,
    command=update_noise_status
)
noise_toggle.pack(side="left", padx=10, pady=5)

ttk.Label(
    noise_frame,
    textvariable=noise_status_var
).pack(side="left", padx=10)

ttk.Label(
    main,
    text="Note: Live preview uses raw audio. ON/OFF mode applies to the final transcript."
).pack(anchor="w")

ttk.Label(
    main,
    text="Recording duration (no automatic limit):"
).pack(anchor="w")

ttk.Label(
    main,
    textvariable=timer_var,
    font=("Segoe UI", 14, "bold")
).pack(anchor="w", pady=(0, 10))


button_frame = ttk.Frame(main)
button_frame.pack(anchor="w", pady=8)

# ------------------------- Preview -------------------------

ttk.Label(
    main,
    text="LIVE PREVIEW - RAW ASR | MOST RECENT 12 SECONDS",
    font=("Segoe UI", 11, "bold")
).pack(anchor="w", pady=(12, 5))

ttk.Label(
    main,
    text="Preview shows recent speech only. Final transcription covers the entire recording."
).pack(anchor="w")

preview_box = tk.Text(
    main,
    height=11,
    wrap="word",
    font=("Segoe UI", 13)
)

preview_box.pack(fill="both", expand=True, pady=5)

# ------------------------- Final output -------------------------

final_output_frame = ttk.Frame(main)
final_output_frame.pack(fill="both", expand=True, pady=5)

raw_output_frame = ttk.LabelFrame(
    final_output_frame,
    text="RAW TRANSCRIPT - ORIGINAL PARAKEET OUTPUT"
)
raw_output_frame.pack(side="left", fill="both", expand=True, padx=(0, 5))

raw_final_box = tk.Text(
    raw_output_frame,
    height=8,
    wrap="word",
    font=("Segoe UI", 12)
)
raw_final_box.pack(fill="both", expand=True, padx=5, pady=5)

normalized_output_frame = ttk.LabelFrame(
    final_output_frame,
    text="NORMALIZED TRANSCRIPT - SPIDY NORMALIZER"
)
normalized_output_frame.pack(side="left", fill="both", expand=True, padx=(5, 0))

normalized_box = tk.Text(
    normalized_output_frame,
    height=8,
    wrap="word",
    font=("Segoe UI", 12)
)
normalized_box.pack(fill="both", expand=True, padx=5, pady=5)


# ------------------------- Helper functions -------------------------

def update_status(message):
    root.after(0, lambda: status_var.set(message))


def find_realtek_wasapi():

    devices = sd.query_devices()
    hostapis = sd.query_hostapis()

    for index, device in enumerate(devices):

        api_name = hostapis[device["hostapi"]]["name"]

        if (
            "REALTEK" in device["name"].upper()
            and "WASAPI" in api_name.upper()
            and device["max_input_channels"] >= 1
        ):

            sd.check_input_settings(
                device=index,
                samplerate=CAPTURE_RATE,
                channels=1,
                dtype="int16"
            )

            return index, device["name"]

    raise RuntimeError("Realtek WASAPI microphone not found.")


def replace_pending_job(job):

    while True:
        try:
            inference_queue.get_nowait()
        except queue.Empty:
            break

    inference_queue.put_nowait(job)


def audio_callback(indata, frames, time_info, status):

    try:
        audio_queue.put_nowait(indata.copy())
    except queue.Full:
        pass


def enhance_audio_file(raw_audio_path):

    if not DEEPFILTER_EXE.is_file():
        raise FileNotFoundError(f"DeepFilter executable missing: {DEEPFILTER_EXE}")

    if not DEEPFILTER_MODEL.is_file():
        raise FileNotFoundError(f"DeepFilterNet3 model missing: {DEEPFILTER_MODEL}")

    raw_path = Path(raw_audio_path)

    output_dir = (
        LIVE_DIR / "noise_reduced" / raw_path.stem
    )

    output_dir.mkdir(parents=True, exist_ok=False)

    command = [
        str(DEEPFILTER_EXE),
        "--model", str(DEEPFILTER_MODEL),
        "--compensate-delay",
        "--output-dir", str(output_dir),
        str(raw_path)
    ]

    update_status("Noise Cancellation ON: processing audio...")

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if result.returncode != 0:
        raise RuntimeError(
            "DeepFilterNet3 failed: " + result.stderr[-2000:]
        )

    generated = list(output_dir.rglob("*.wav"))

    if len(generated) == 0:
        raise RuntimeError(
            "DeepFilterNet3 completed but no enhanced WAV was found."
        )

    if len(generated) > 1:
        matching = [
            f for f in generated
            if f.stem.lower().startswith(raw_path.stem.lower())
        ]

        if len(matching) != 1:
            raise RuntimeError(
                f"Ambiguous enhanced WAV output: {generated}"
            )

        generated = matching

    return generated[0]


# ------------------------- Model loading -------------------------

def initialize_model():

    global model, device_id, device_name

    try:

        device_id, device_name = find_realtek_wasapi()

        update_status("Loading Parakeet INT8 model...")

        model = OnnxASR(
            str(MODEL_DIR),
            threads=4,
            precision="int8"
        )

        # Warm up ONNX Runtime.
        model.transcribe(
            np.zeros(MODEL_RATE, dtype=np.float32)
        )

        device_var.set(
            f"Microphone: {device_name} | WASAPI | 48 kHz"
        )

        root.after(0, model_ready)

        threading.Thread(
            target=inference_worker,
            daemon=True
        ).start()

    except Exception as error:

        update_status(f"INITIALIZATION ERROR: {error}")


def model_ready():

    status_var.set("READY - Parakeet INT8 loaded")

    start_button.configure(state="normal")


# ------------------------- Audio capture -------------------------

def capture_worker():

    chunks = []

    preview_chunk_count = max(
        1,
        int(PREVIEW_WINDOW_SECONDS * CAPTURE_RATE / BLOCK_SIZE)
    )

    preview_chunks = deque(maxlen=preview_chunk_count)

    samples = 0
    last_preview = 0.0

    while not stop_event.is_set() or not audio_queue.empty():

        try:
            block = audio_queue.get(timeout=0.1)

        except queue.Empty:
            continue

        chunks.append(block)
        preview_chunks.append(block)
        samples += len(block)

        duration = samples / CAPTURE_RATE

        if duration - last_preview >= PREVIEW_INTERVAL:

            snapshot = np.concatenate(
                list(preview_chunks),
                axis=0
            ).reshape(-1).copy()

            replace_pending_job(
                ("preview", snapshot, duration, None)
            )

            last_preview = duration

    if not chunks:
        root.after(0, no_audio_received)
        return

    raw_audio = np.concatenate(
        chunks,
        axis=0
    ).reshape(-1)

    duration = len(raw_audio) / CAPTURE_RATE

    LIVE_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    audio_path = LIVE_DIR / (
        f"SPIDY_LIVE_{timestamp}.wav"
    )

    # Save original captured PCM audio without noise reduction.
    sf.write(
        str(audio_path),
        raw_audio,
        CAPTURE_RATE,
        subtype="PCM_16"
    )

    replace_pending_job(
        ("final", raw_audio, duration, str(audio_path))
    )


def start_recording():

    global stream
    global capture_thread
    global capture_active
    global final_pending
    global session_started
    global session_noise_cancel

    if model is None:
        return

    if capture_active or final_pending:
        return

    while not audio_queue.empty():
        try:
            audio_queue.get_nowait()
        except queue.Empty:
            break

    stop_event.clear()

    session_started = time.monotonic()

    capture_active = True
    final_pending = False

    session_noise_cancel = bool(noise_cancel_var.get())
    noise_toggle.configure(state="disabled")

    preview_box.delete("1.0", tk.END)
    raw_final_box.delete("1.0", tk.END)
    normalized_box.delete("1.0", tk.END)

    selected_mode = "ON" if session_noise_cancel else "OFF"
    status_var.set(f"LISTENING - Speak naturally | Noise Cancellation: {selected_mode}")

    start_button.configure(state="disabled")
    stop_button.configure(state="normal")

    capture_thread = threading.Thread(
        target=capture_worker,
        daemon=True
    )

    capture_thread.start()

    try:

        stream = sd.InputStream(
            device=device_id,
            samplerate=CAPTURE_RATE,
            channels=1,
            dtype="int16",
            blocksize=BLOCK_SIZE,
            callback=audio_callback
        )

        stream.start()

    except Exception as error:

        capture_active = False
        stop_event.set()

        status_var.set(f"MICROPHONE ERROR: {error}")

        stop_button.configure(state="disabled")
        start_button.configure(state="normal")


def stop_recording(automatic=False):

    global stream
    global capture_active
    global final_pending

    if not capture_active:
        return

    capture_active = False

    if stream is not None:

        try:
            stream.stop()
            stream.close()
        except Exception:
            pass

        stream = None

    stop_event.set()

    final_pending = True

    stop_button.configure(state="disabled")

    status_var.set("Recording stopped. Creating final transcript...")


def no_audio_received():

    global final_pending

    final_pending = False

    status_var.set("No audio was captured.")

    start_button.configure(state="normal")
    stop_button.configure(state="disabled")


# ------------------------- Inference -------------------------

def inference_worker():

    global final_pending

    while not shutdown_event.is_set():

        try:
            job = inference_queue.get(timeout=0.2)

        except queue.Empty:
            continue

        kind, raw_audio, duration, audio_path = job

        try:

            # Select raw or DeepFilterNet3-enhanced audio.
            if kind == "final" and session_noise_cancel:

                enhanced_path = enhance_audio_file(audio_path)

                source_audio, source_rate = sf.read(
                    str(enhanced_path),
                    dtype="float32"
                )

                if source_rate != CAPTURE_RATE:
                    raise RuntimeError(
                        f"Enhanced audio sample rate is {source_rate}; "
                        f"expected {CAPTURE_RATE} Hz."
                    )

                if source_audio.ndim == 2:
                    source_audio = source_audio.mean(axis=1)

                update_status("Noise-reduced audio ready. Running Parakeet...")

            else:

                # Preview and NC OFF use original raw microphone audio.
                source_audio = raw_audio.astype(np.float32) / 32768.0
                source_rate = CAPTURE_RATE

            # Resample 48 kHz -> 16 kHz for Parakeet.
            audio = resample_poly(
                source_audio,
                up=1,
                down=3
            )

            audio = np.ascontiguousarray(
                audio,
                dtype=np.float32
            )

            started = time.perf_counter()

            transcript = model.transcribe(audio)

            inference_time = time.perf_counter() - started

            if kind == "preview":

                root.after(
                    0,
                    lambda t=transcript, d=duration, s=inference_time:
                        show_preview(t, d, s)
                )

            else:

                # Preserve the exact Parakeet result before any normalization.
                text_path = Path(audio_path).with_suffix(".txt")
                text_path.write_text(transcript, encoding="utf-8")

                normalization_path = Path(audio_path).with_suffix(".normalized.txt")
                audit_path = Path(audio_path).with_suffix(".normalization.json")

                try:
                    normalization_result = normalizer.normalize(transcript)
                    normalized_text = normalization_result.normalized_text
                    requires_confirmation = normalization_result.requires_confirmation
                    correction_count = len(normalization_result.corrections)
                    normalizer_status = "OK"
                    audit_payload = normalization_result.to_dict()
                except Exception as normalizer_error:
                    # STT must remain usable even if the normalizer fails.
                    normalized_text = (
                        "[NORMALIZER ERROR] The original Parakeet transcript is preserved "
                        "in the RAW TRANSCRIPT panel and .txt sidecar.\n\n"
                        f"Details: {normalizer_error}"
                    )
                    requires_confirmation = True
                    correction_count = 0
                    normalizer_status = "ERROR"
                    audit_payload = {
                        "schema_version": "0.1.0",
                        "status": "normalizer_error",
                        "error": str(normalizer_error),
                        "raw_text": transcript,
                        "normalized_text": None,
                        "asr_confidence": None,
                    }
                    print("Normalizer error; raw transcript preserved:", normalizer_error)

                # Sidecar failures are reported but do not discard the UI result.
                try:
                    normalization_path.write_text(normalized_text, encoding="utf-8")
                    audit_path.write_text(
                        json.dumps(audit_payload, ensure_ascii=False, indent=2),
                        encoding="utf-8"
                    )
                except Exception as sidecar_error:
                    print("Normalizer sidecar save warning:", sidecar_error)

                root.after(
                    0,
                    lambda t=transcript, n=normalized_text,
                    r=requires_confirmation, c=correction_count,
                    ns=normalizer_status, d=duration,
                    s=inference_time, p=audio_path:
                        show_final(t, n, r, c, ns, d, s, p)
                )

        except Exception as error:

            error_message = str(error)

            root.after(
                0,
                lambda m=error_message, k=kind:
                    inference_error(m, k)
            )


def show_preview(transcript, duration, inference_time):

    preview_box.delete("1.0", tk.END)

    preview_box.insert(
        tk.END,
        transcript if transcript else "[Waiting for speech...]"
    )

    status_var.set(
        f"LISTENING | Session: {duration:.1f}s | "
        f"Preview inference: {inference_time:.2f}s"
    )


def show_final(
    transcript,
    normalized_text,
    requires_confirmation,
    correction_count,
    normalizer_status,
    duration,
    inference_time,
    audio_path,
):

    global final_pending

    raw_final_box.delete("1.0", tk.END)
    raw_final_box.insert(
        tk.END,
        transcript if transcript else "[No speech recognized]"
    )

    normalized_box.delete("1.0", tk.END)
    normalized_box.insert(
        tk.END,
        normalized_text if normalized_text else "[No normalized text]"
    )

    final_pending = False

    mode = "ON (DeepFilterNet3)" if session_noise_cancel else "OFF (RAW)"
    review_status = "REVIEW REQUIRED" if requires_confirmation else "NO REVIEW FLAG"

    status_var.set(
        f"FINAL READY | {duration:.1f}s audio | "
        f"{inference_time:.2f}s inference | NC: {mode} | "
        f"Normalizer: {normalizer_status} | {review_status} | "
        f"Corrections: {correction_count}"
    )

    root.title("SPIDY Live STT + Tanglish Normalizer - Completed")

    start_button.configure(state="normal")
    noise_toggle.configure(state="normal")

    audio_file = Path(audio_path)
    print("Original audio:", audio_path)
    print("Raw transcript:", audio_file.with_suffix(".txt"))
    print("Normalized transcript:", audio_file.with_suffix(".normalized.txt"))
    print("Normalization audit:", audio_file.with_suffix(".normalization.json"))


def inference_error(message, kind):

    global final_pending

    status_var.set(f"INFERENCE ERROR: {message}")

    if kind == "final":
        final_pending = False
        start_button.configure(state="normal")
        noise_toggle.configure(state="normal")


# ------------------------- Timer -------------------------

def refresh_timer():

    if capture_active:

        elapsed = time.monotonic() - session_started

        timer_var.set(f"{elapsed:.1f} seconds")

    root.after(200, refresh_timer)


# ------------------------- Buttons -------------------------

start_button = ttk.Button(
    button_frame,
    text="START LISTENING",
    command=start_recording,
    state="disabled"
)

start_button.pack(side="left", padx=(0, 10))

stop_button = ttk.Button(
    button_frame,
    text="STOP",
    command=stop_recording,
    state="disabled"
)

stop_button.pack(side="left")


def close_app():

    if capture_active or final_pending:

        status_var.set(
            "Stop recording and wait for final transcription before closing."
        )

        return

    shutdown_event.set()
    root.destroy()


root.protocol("WM_DELETE_WINDOW", close_app)


# ------------------------- Start application -------------------------

threading.Thread(
    target=initialize_model,
    daemon=True
).start()

root.after(200, refresh_timer)

root.mainloop()
