from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PACKAGE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG_DIR = PACKAGE_DIR / "config"


@dataclass
class Correction:
    original: str
    replacement: str
    rule_id: str
    rule_type: str
    reason: str
    review_required: bool = False


@dataclass
class NormalizationResult:
    schema_version: str
    raw_text: str
    cleaned_text: str
    normalized_text: str
    corrections: list[Correction]
    asr_confidence: float | None
    confidence_status: str
    requires_confirmation: bool
    warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["corrections"] = [asdict(item) for item in self.corrections]
        return data


class TextNormalizer:
    """Conservative, rule-based normalizer for SPIDY Tamil/Tanglish ASR text.

    It never overwrites the raw transcript. Unknown words are left unchanged.
    It does not translate Tanglish into Tamil script or invent ASR confidence.
    """

    def __init__(self, config_dir: str | Path | None = None):
        self.config_dir = Path(config_dir) if config_dir else DEFAULT_CONFIG_DIR
        self.vocabulary = self._load_json("custom_vocabulary.json")
        self.tanglish = self._load_json("tanglish_dictionary.json")
        self.rules = self._load_json("context_rules.json")

    def _load_json(self, filename: str) -> dict[str, Any]:
        path = self.config_dir / filename
        with path.open("r", encoding="utf-8") as handle:
            return json.load(handle)

    @staticmethod
    def _clean(text: str) -> str:
        # Keep original text separately; this cleaned copy only trims redundant
        # whitespace and spaces before common punctuation.
        text = unicodedata.normalize("NFC", text)
        text = re.sub(r"[\t\r\n]+", " ", text)
        text = re.sub(r" {2,}", " ", text).strip()
        text = re.sub(r"\s+([,.;!?])", r"\1", text)
        return text

    @staticmethod
    def _replace_case_insensitive(text: str, pattern: str, replacement: str) -> tuple[str, list[str]]:
        changes: list[str] = []

        def repl(match: re.Match[str]) -> str:
            changes.append(match.group(0))
            return match.expand(replacement)

        updated = re.sub(pattern, repl, text, flags=re.IGNORECASE)
        return updated, changes

    def normalize(
        self,
        raw_text: str,
        *,
        asr_confidence: float | None = None,
        context: str | None = None,
    ) -> NormalizationResult:
        if not isinstance(raw_text, str):
            raise TypeError("raw_text must be a string")
        if asr_confidence is not None and not 0.0 <= asr_confidence <= 1.0:
            raise ValueError("asr_confidence must be between 0.0 and 1.0")

        cleaned = self._clean(raw_text)
        normalized = cleaned
        corrections: list[Correction] = []
        warnings: list[str] = []

        # Canonical technical terms and project vocabulary. Only whole-token
        # matches are changed; no semantic guessing is performed here.
        for item in self.vocabulary.get("canonical_terms", []):
            pattern = item["pattern"]
            normalized, matches = self._replace_case_insensitive(
                normalized, pattern, item["replacement"]
            )
            for match in matches:
                if match != item["replacement"]:
                    corrections.append(Correction(
                        original=match,
                        replacement=item["replacement"],
                        rule_id=item["id"],
                        rule_type="custom_vocabulary",
                        reason=item.get("reason", "Canonical vocabulary formatting"),
                    ))

        # Tanglish / ASR aliases are explicit domain aliases, not a generic
        # transliteration engine. Every mapping has an audit record.
        for item in self.tanglish.get("safe_aliases", []):
            normalized, matches = self._replace_case_insensitive(
                normalized, item["pattern"], item["replacement"]
            )
            for match in matches:
                if match != item["replacement"]:
                    corrections.append(Correction(
                        original=match,
                        replacement=item["replacement"],
                        rule_id=item["id"],
                        rule_type="tanglish_alias",
                        reason=item.get("reason", "Configured Tanglish alias"),
                        review_required=item.get("review_required", False),
                    ))

        # Contextual corrections are deliberately narrow and exact. They are
        # applied only when the configured phrase pattern is present.
        for item in self.rules.get("phrase_rules", []):
            pattern = item["pattern"]
            normalized, matches = self._replace_case_insensitive(
                normalized, pattern, item["replacement"]
            )
            for match in matches:
                if match != item["replacement"]:
                    corrections.append(Correction(
                        original=match,
                        replacement=item["replacement"],
                        rule_id=item["id"],
                        rule_type="context_aware_correction",
                        reason=item.get("reason", "Configured phrase-level correction"),
                        review_required=item.get("review_required", True),
                    ))

        # Confidence is never fabricated. Parakeet's current integration may
        # not expose a calibrated token/utterance confidence score.
        if asr_confidence is None:
            confidence_status = "not_provided_by_asr"
        else:
            confidence_status = "provided_by_caller"
            threshold = float(self.rules.get("confidence", {}).get("confirmation_threshold", 0.65))
            if asr_confidence < threshold:
                warnings.append(
                    f"ASR confidence {asr_confidence:.3f} is below confirmation threshold {threshold:.3f}."
                )

        requires_confirmation = any(item.review_required for item in corrections)
        if asr_confidence is not None:
            threshold = float(self.rules.get("confidence", {}).get("confirmation_threshold", 0.65))
            requires_confirmation = requires_confirmation or asr_confidence < threshold

        return NormalizationResult(
            schema_version=str(self.rules.get("version", "0.2.1")),
            raw_text=raw_text,
            cleaned_text=cleaned,
            normalized_text=normalized,
            corrections=corrections,
            asr_confidence=asr_confidence,
            confidence_status=confidence_status,
            requires_confirmation=requires_confirmation,
            warnings=warnings,
        )
