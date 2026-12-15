# SPIDY STT Benchmark Dataset v1.1

## Purpose
Offline Tamil, Tanglish and English STT benchmarking.

## Reference fields

1. reference_transcript_native:
   Tamil words should use Tamil script.
   English words should remain in Latin script.

2. reference_transcript_romanized:
   Tamil words should use Romanized Tanglish.
   English words should remain unchanged.

## Verification stages

DRAFT_NOT_AUDIO_VERIFIED
RECORDED
ANNOTATED
VERIFIED

A prepared prompt is not automatically ground truth.

Verify the actual recording before marking its transcript VERIFIED.

## Dataset restrictions

- Benchmark-only dataset.
- No training use.
- No fine-tuning without explicit user approval.
- Preserve original audio recordings.
- Never overwrite original recordings during preprocessing.
- Keep raw STT evaluation separate from Tanglish normalisation evaluation.
