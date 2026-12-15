from __future__ import annotations

import datetime as dt
import importlib.util
import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(r"C:\SPIDY-STT\scripts\spidy_normalizer")

NEW_CONTEXT_RULES = [
    {
        "id": "ctx_open_crome_fused_command",
        "pattern": r"\bOpenCrome\b",
        "replacement": "Open Chrome",
        "reason": "Observed fused ASR output in the explicit 'open Chrome' command context.",
        "review_required": True,
    },
    {
        "id": "ctx_npda_rtx_hardware",
        "pattern": r"\bNPDA\s+RTX\b",
        "replacement": "NVIDIA RTX",
        "reason": "Observed ASR confusion for NVIDIA RTX in a laptop hardware context.",
        "review_required": True,
    },
    {
        "id": "ctx_rtx_thirty_fifty_gpu",
        "pattern": r"\bRTX\s+thirty\s+fifty\s+GPU\b",
        "replacement": "RTX 3050 GPU",
        "reason": "Spoken GPU model number normalized only when followed by GPU.",
        "review_required": True,
    },
    {
        "id": "ctx_gpu_and_agp_ram_hardware",
        "pattern": r"\bGPU\s+and\s+AGP\s+RAM\b",
        "replacement": "GPU and 8 GB RAM",
        "reason": "Observed ASR confusion in a laptop specification phrase; confirm against the spoken reference.",
        "review_required": True,
    },
]

NEW_TANGLISH_ALIAS = {
    "id": "alias_tumglish",
    "pattern": r"\btumglish\b",
    "replacement": "Tanglish",
    "reason": "Observed ASR spelling variation for Tanglish.",
    "review_required": True,
}


def fail(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(1)


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        fail(f"Could not read valid JSON from {path}: {exc}")


def write_json_atomic(path: Path, data: dict) -> None:
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    temp_path = path.with_suffix(path.suffix + ".tmp")
    temp_path.write_text(payload, encoding="utf-8")
    temp_path.replace(path)


def add_by_id(items: list[dict], additions: list[dict], label: str) -> int:
    existing = {item.get("id"): item for item in items}
    added = 0
    for rule in additions:
        rule_id = rule["id"]
        if rule_id in existing:
            if existing[rule_id] != rule:
                fail(f"Existing {label} rule '{rule_id}' differs from the v0.2 definition.")
            continue
        items.append(rule)
        added += 1
    return added


def load_normalizer_module(package_dir: Path):
    module_path = package_dir / "normalizer.py"
    spec = importlib.util.spec_from_file_location("spidy_normalizer_v02_check", module_path)
    if spec is None or spec.loader is None:
        fail("Could not load normalizer.py for self-test.")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.TextNormalizer


def main() -> None:
    if len(sys.argv) > 1:
        package_dir = Path(sys.argv[1]).resolve()
    else:
        package_dir = ROOT

    if not package_dir.is_dir():
        fail(f"Normalizer package directory not found: {package_dir}")

    required = [
        package_dir / "__init__.py",
        package_dir / "normalizer.py",
        package_dir / "config" / "custom_vocabulary.json",
        package_dir / "config" / "tanglish_dictionary.json",
        package_dir / "config" / "context_rules.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        fail("Missing required files:\n" + "\n".join(missing))

    config_paths = required[2:]
    source_path = required[1]
    originals = {path: path.read_bytes() for path in [*config_paths, source_path]}

    vocabulary = read_json(config_paths[0])
    tanglish = read_json(config_paths[1])
    context = read_json(config_paths[2])

    added_context = add_by_id(context.setdefault("phrase_rules", []), NEW_CONTEXT_RULES, "context")
    added_alias = add_by_id(tanglish.setdefault("safe_aliases", []), [NEW_TANGLISH_ALIAS], "Tanglish alias")

    vocabulary["version"] = "0.2.0"
    tanglish["version"] = "0.2.0"
    context["version"] = "0.2.0"

    source = source_path.read_text(encoding="utf-8-sig")
    source_updated = source.replace('schema_version="0.1.0"', 'schema_version="0.2.0"')
    if source_updated == source and 'schema_version="0.2.0"' not in source:
        fail("Could not locate the expected normalizer schema version marker; no files changed.")

    stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_dir = package_dir / f"backup_before_v0_2_{stamp}"
    backup_dir.mkdir(parents=True, exist_ok=False)

    try:
        for path, payload in originals.items():
            relative = path.relative_to(package_dir)
            backup = backup_dir / relative
            backup.parent.mkdir(parents=True, exist_ok=True)
            backup.write_bytes(payload)

        write_json_atomic(config_paths[0], vocabulary)
        write_json_atomic(config_paths[1], tanglish)
        write_json_atomic(config_paths[2], context)
        source_path.write_text(source_updated, encoding="utf-8")

        compile(source_updated, str(source_path), "exec")
        TextNormalizer = load_normalizer_module(package_dir)
        normalizer = TextNormalizer(config_dir=package_dir / "config")

        cases = [
            (
                "Hey Spidey OpenCrome. I am developing a personal AI assistant using Python.",
                "Hey SPIDY Open Chrome. I am developing a personal AI assistant using Python.",
            ),
            (
                "My laptop has NPDA RTX thirty fifty GPU and AGP RAM.",
                "My laptop has NVIDIA RTX 3050 GPU and 8 GB RAM.",
            ),
            (
                "I want Spidey to understand the tamil English and Tumglish commands correctly.",
                "I want SPIDY to understand the tamil English and Tanglish commands correctly.",
            ),
        ]
        for raw, expected in cases:
            result = normalizer.normalize(raw)
            if result.normalized_text != expected:
                raise AssertionError(
                    f"Self-test mismatch.\nRAW: {raw}\nGOT: {result.normalized_text}\nEXPECTED: {expected}"
                )
            if not result.requires_confirmation:
                raise AssertionError("Expected review flag for inferred ASR corrections was not set.")

        print("SPIDY Tanglish Normalizer v0.2.0 upgrade SUCCESS")
        print(f"Package: {package_dir}")
        print(f"Backup: {backup_dir}")
        print(f"New context rules added: {added_context}")
        print(f"New Tanglish aliases added: {added_alias}")
        print("Schema version: 0.2.0")
        print("Self-tests: 3/3 passed")
        print("ASR-derived correction rules: review_required=True")
        print("Raw transcript: unchanged by normalizer")
        print("Additional ML models/dependencies: none")
    except Exception as exc:
        # Restore every file from original bytes if any step fails.
        for path, payload in originals.items():
            path.write_bytes(payload)
        fail(f"Upgrade validation failed; original files restored. Details: {exc}")


if __name__ == "__main__":
    main()
