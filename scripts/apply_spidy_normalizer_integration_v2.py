from __future__ import annotations

import datetime as dt
import json
import shutil
import sys
from pathlib import Path

APP = Path(r"C:\SPIDY-STT\scripts\spidy_live_stt.py")
PACKAGE_INIT = Path(r"C:\SPIDY-STT\scripts\spidy_normalizer\__init__.py")


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def replace_once(source: str, old: str, new: str, label: str) -> str:
    count = source.count(old)
    if count != 1:
        fail(f"Expected exactly one match for '{label}', found {count}. No changes saved.")
    return source.replace(old, new, 1)


def replace_between(source: str, start_marker: str, end_marker: str, replacement: str, label: str) -> str:
    start_count = source.count(start_marker)
    end_count = source.count(end_marker)
    if start_count != 1 or end_count != 1:
        fail(
            f"Cannot safely locate '{label}' (start matches={start_count}, "
            f"end matches={end_count}). No changes saved."
        )
    start = source.index(start_marker)
    end = source.index(end_marker, start)
    if end <= start:
        fail(f"Invalid source boundaries for '{label}'. No changes saved.")
    return source[:start] + replacement + source[end:]


def main() -> None:
    if not APP.is_file():
        fail(f"Live STT application not found: {APP}")
    if not PACKAGE_INIT.is_file():
        fail(f"Normalizer package not found: {PACKAGE_INIT}")

    original_bytes = APP.read_bytes()
    original_newline = "\r\n" if b"\r\n" in original_bytes else "\n"
    try:
        source = original_bytes.decode("utf-8-sig")
        # Normalize line endings for exact, deterministic patch matching.
        source = source.replace("\r\n", "\n").replace("\r", "\n")
    except UnicodeDecodeError as exc:
        fail(f"Could not decode the app as UTF-8: {exc}")

    if "from spidy_normalizer import TextNormalizer" in source or "NORMALIZER_INTEGRATION_V1" in source:
        fail("Normalizer integration marker already exists. Refusing to apply a duplicate patch.")

    updated = source

    updated = replace_once(
        updated,
        "import subprocess\nfrom pathlib import Path\n",
        "import subprocess\nimport json\nfrom pathlib import Path\n",
        "json import",
    )

    updated = replace_once(
        updated,
        "from kili.infer.onnx_run import OnnxASR\n",
        "from kili.infer.onnx_run import OnnxASR\n\n# NORMALIZER_INTEGRATION_V1\nfrom spidy_normalizer import TextNormalizer\n",
        "normalizer import",
    )

    updated = replace_once(
        updated,
        'model = None\ndevice_id = None\ndevice_name = ""\n',
        'model = None\ndevice_id = None\ndevice_name = ""\n\n# Lightweight, rule-based normalizer; no additional ML model is loaded.\nnormalizer = TextNormalizer()\n',
        "normalizer initialization",
    )

    ui_replacement = '''# ------------------------- Final output -------------------------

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


'''
    updated = replace_between(
        updated,
        "# ------------------------- Final output -------------------------",
        "# ------------------------- Helper functions -------------------------",
        ui_replacement,
        "final output UI",
    )

    updated = replace_once(
        updated,
        'text="LIVE PREVIEW - MOST RECENT 12 SECONDS",',
        'text="LIVE PREVIEW - RAW ASR | MOST RECENT 12 SECONDS",',
        "raw preview label",
    )

    worker_replacement = '''            else:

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
                        "in the RAW TRANSCRIPT panel and .txt sidecar.\\n\\n"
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

'''
    updated = replace_between(
        updated,
        '            else:\n\n                text_path = Path(audio_path).with_suffix(".txt")',
        '        except Exception as error:',
        worker_replacement,
        "final inference normalization handoff",
    )

    show_final_replacement = '''def show_final(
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


'''
    updated = replace_between(
        updated,
        "def show_final(transcript, duration, inference_time, audio_path):",
        "def inference_error(message, kind):",
        show_final_replacement,
        "show_final function",
    )

    # Clear both new final-output panels when a fresh recording starts.
    # This replaces the single legacy final_box reset found in start_recording().
    updated = replace_once(
        updated,
        '    preview_box.delete("1.0", tk.END)\n    final_box.delete("1.0", tk.END)\n',
        '    preview_box.delete("1.0", tk.END)\n    raw_final_box.delete("1.0", tk.END)\n    normalized_box.delete("1.0", tk.END)\n',
        "recording-start output reset",
    )

    if any(
        line.lstrip().startswith(("final_box = tk.Text(", "final_box.delete(", "final_box.insert("))
        for line in updated.splitlines()
    ):
        fail("Unexpected legacy final_box widget reference remains after patch. No changes saved.")
    if updated.count("from spidy_normalizer import TextNormalizer") != 1:
        fail("Normalizer import post-check failed. No changes saved.")
    if "normalizer.normalize(transcript)" not in updated:
        fail("Normalizer call post-check failed. No changes saved.")

    # Compile the patched source in memory before touching the original file.
    try:
        compile(updated, str(APP), "exec")
    except SyntaxError as exc:
        fail(f"Patched application failed syntax validation: {exc}. No changes saved.")

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = APP.with_name(f"{APP.stem}.before_normalizer_{timestamp}{APP.suffix}")
    shutil.copy2(APP, backup)

    # Preserve UTF-8 (without adding a BOM) and write only after all checks pass.
    output_text = updated.replace("\n", original_newline)
    APP.write_bytes(output_text.encode("utf-8"))

    print("NORMALIZER INTEGRATION PATCH SUCCESS")
    print(f"Backup: {backup}")
    print(f"Updated app: {APP}")
    print("Raw Parakeet transcript: preserved in .txt")
    print("Normalized transcript: saved in .normalized.txt")
    print("Audit data: saved in .normalization.json")
    print("Live preview: remains raw ASR output")
    print("Preview processing: unchanged")
    print("Noise Cancellation: ON/OFF processing unchanged")
    print("Decision Core: NOT connected")
    print("Python syntax validation: PASSED")


if __name__ == "__main__":
    main()
