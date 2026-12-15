from __future__ import annotations

import importlib
import json
import re
import shutil
import sys
from datetime import datetime
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent
PACKAGE_DIR = SCRIPT_DIR / "spidy_normalizer"
CONFIG_DIR = PACKAGE_DIR / "config"
NORMALIZER_FILE = PACKAGE_DIR / "normalizer.py"


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        data = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}")
    return data


def upsert_by_id(items: list[dict[str, Any]], new_item: dict[str, Any]) -> None:
    for index, current in enumerate(items):
        if current.get("id") == new_item["id"]:
            items[index] = new_item
            return
    items.append(new_item)


def main() -> int:
    required = [
        PACKAGE_DIR / "__init__.py",
        NORMALIZER_FILE,
        CONFIG_DIR / "custom_vocabulary.json",
        CONFIG_DIR / "tanglish_dictionary.json",
        CONFIG_DIR / "context_rules.json",
    ]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        print("ERROR: Required Normalizer files are missing:")
        for item in missing:
            print(f" - {item}")
        return 2

    try:
        vocabulary_path = CONFIG_DIR / "custom_vocabulary.json"
        tanglish_path = CONFIG_DIR / "tanglish_dictionary.json"
        rules_path = CONFIG_DIR / "context_rules.json"

        vocabulary = read_json(vocabulary_path)
        tanglish = read_json(tanglish_path)
        rules = read_json(rules_path)
        normalizer_source = NORMALIZER_FILE.read_text(encoding="utf-8")

        # Ensure the patch is compatible with the known v0.2 implementation.
        version_literal = 'schema_version="0.2.0",'
        if version_literal not in normalizer_source and 'schema_version=str(self.rules.get("version", "0.2.1")),' not in normalizer_source:
            raise RuntimeError(
                "normalizer.py does not contain the expected v0.2 schema-version line; "
                "no files were changed."
            )

        tanglish_aliases = tanglish.setdefault("safe_aliases", [])
        upsert_by_id(tanglish_aliases, {
            "id": "alias_tumblish",
            "pattern": r"\btumblish\b",
            "replacement": "Tanglish",
            "reason": "Observed live-test ASR spelling variation for Tanglish.",
            "review_required": True,
        })
        tanglish["version"] = "0.2.1"

        phrase_rules = rules.setdefault("phrase_rules", [])
        additions = [
            {
                "id": "ctx_nvdr_npda_rtx_hardware",
                "pattern": r"\b(?:NVDR|NPDA)\s+RTX\b",
                "replacement": "NVIDIA RTX",
                "reason": "Observed live-test ASR variants for NVIDIA RTX in a hardware context.",
                "review_required": True,
            },
            {
                "id": "ctx_rtx_thirty_fifty_model",
                "pattern": r"\bRTX\s+thirty\s+fifty\b",
                "replacement": "RTX 3050",
                "reason": "Spoken model-number phrase following RTX; verify against the spoken reference.",
                "review_required": True,
            },
            {
                "id": "ctx_nvidia_rtx3050_agp_ram",
                "pattern": r"\bNVIDIA\s+RTX\s+3050\s+and\s+AGP\s+RAM\b",
                "replacement": "NVIDIA RTX 3050 and 8 GB RAM",
                "reason": "Observed laptop-specification phrase; proposed RAM value must be checked against the spoken reference.",
                "review_required": True,
            },
            {
                "id": "ctx_personal_air_assistant",
                "pattern": r"\bpersonal\s+air\s+assistant\b",
                "replacement": "personal AI assistant",
                "reason": "Observed ASR confusion in the specific phrase 'personal AI assistant'.",
                "review_required": True,
            },
        ]
        for item in additions:
            upsert_by_id(phrase_rules, item)
        rules["version"] = "0.2.1"
        rules.setdefault("confidence", {})["note"] = (
            "Threshold is a policy placeholder. No confidence is supplied unless the ASR "
            "integration exposes a meaningful calibrated score."
        )
        vocabulary["version"] = "0.2.1"

        # Compile all newly introduced regex patterns before any write.
        re.compile(r"\btumblish\b", flags=re.IGNORECASE)
        for item in additions:
            re.compile(item["pattern"], flags=re.IGNORECASE)

        updated_source = normalizer_source
        if version_literal in updated_source:
            updated_source = updated_source.replace(
                version_literal,
                'schema_version=str(self.rules.get("version", "0.2.1")),',
                1,
            )

        # Back up all files that this patch will touch.
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_dir = PACKAGE_DIR / f"backup_before_v0_2_1_{stamp}"
        backup_dir.mkdir(parents=True, exist_ok=False)
        for path in (NORMALIZER_FILE, vocabulary_path, tanglish_path, rules_path):
            relative = path.relative_to(PACKAGE_DIR)
            destination = backup_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination)

        staged = {
            vocabulary_path: json.dumps(vocabulary, ensure_ascii=False, indent=2) + "\n",
            tanglish_path: json.dumps(tanglish, ensure_ascii=False, indent=2) + "\n",
            rules_path: json.dumps(rules, ensure_ascii=False, indent=2) + "\n",
            NORMALIZER_FILE: updated_source,
        }

        try:
            for path, content in staged.items():
                temp_path = path.with_suffix(path.suffix + ".v021.tmp")
                temp_path.write_text(content, encoding="utf-8", newline="\n")
                temp_path.replace(path)

            # Import the updated package and validate actual normalizer behavior.
            sys.path.insert(0, str(PACKAGE_DIR.parent))
            import spidy_normalizer
            importlib.reload(spidy_normalizer.normalizer)
            importlib.reload(spidy_normalizer)
            TextNormalizer = spidy_normalizer.TextNormalizer
            normalizer = TextNormalizer()

            checks = [
                (
                    "hardware phrase",
                    "NVDR RTX thirty fifty and AGP RAM",
                    "NVIDIA RTX 3050 and 8 GB RAM",
                    True,
                ),
                (
                    "alternate hardware spelling",
                    "NPDA RTX thirty fifty GPU",
                    "NVIDIA RTX 3050 GPU",
                    True,
                ),
                (
                    "Tanglish alias",
                    "I speak Tumblish",
                    "I speak Tanglish",
                    True,
                ),
                (
                    "AI assistant phrase",
                    "personal air assistant",
                    "personal AI assistant",
                    True,
                ),
                (
                    "ambiguous spy is preserved",
                    "I saw a spy yesterday",
                    "I saw a spy yesterday",
                    False,
                ),
                (
                    "isolated AGP RAM is preserved",
                    "The AGP RAM slot",
                    "The AGP RAM slot",
                    False,
                ),
            ]
            for label, raw, expected, must_review in checks:
                result = normalizer.normalize(raw)
                if result.raw_text != raw:
                    raise AssertionError(f"{label}: raw transcript was changed")
                if result.normalized_text != expected:
                    raise AssertionError(
                        f"{label}: expected {expected!r}, got {result.normalized_text!r}"
                    )
                if result.requires_confirmation != must_review:
                    raise AssertionError(
                        f"{label}: expected requires_confirmation={must_review}, "
                        f"got {result.requires_confirmation}"
                    )

        except Exception:
            # Roll back every modified file from the backup.
            for original in (NORMALIZER_FILE, vocabulary_path, tanglish_path, rules_path):
                relative = original.relative_to(PACKAGE_DIR)
                backup_file = backup_dir / relative
                if backup_file.is_file():
                    shutil.copy2(backup_file, original)
            raise

        print("SPIDY Tanglish Normalizer v0.2.1 upgrade SUCCESS")
        print(f"Package: {PACKAGE_DIR}")
        print(f"Backup: {backup_dir}")
        print("New context rules: 4")
        print("New Tanglish aliases: 1")
        print("Version metadata: 0.2.1")
        print("Behavior checks: 6/6 passed")
        print("ASR-derived corrections: review_required=True")
        print("Raw transcript: preserved")
        print("Additional ML models/dependencies: none")
        return 0

    except Exception as exc:
        print(f"ERROR: Normalizer v0.2.1 upgrade failed: {exc}")
        print("Do not launch SPIDY until the issue is reviewed.")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
