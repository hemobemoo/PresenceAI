# Model card (draft): T1 verbatim Whisper

**Draft (PR-5, ADR 0030).** Not uploaded to Hugging Face. The ship decision and the T1-r2 numbers
are added after the r2 run; nothing below is estimated.

## What it is

- **Model:** a LoRA fine-tune of `openai/whisper-small` (the app's revision). The adapter is merged
  into the base weights and converted to CTranslate2 int8 for faster-whisper, with the app's own
  converter (ADR 0029 §3).
- **Purpose:** a *verbatim* English transcript for PresenceAI's speech feedback. It keeps the
  fillers ("um", "uh"), repetitions and partial words that base Whisper tends to drop, so the
  app's filler counts rest on what was said.
- **Not for:** clean transcripts (it keeps disfluencies on purpose), Arabic (English only), or
  any judgement about a person. PresenceAI reports only observable behaviour (AGENTS.md).
- **Repository:** private, `Heemo-Beemo/presenceai-whisper-small-verbatim`. Each run is a commit,
  tagged `t1-r1` and `t1-r2`. The app pins the shipped model by commit SHA and file hashes
  (`configs/models.yaml: t1_verbatim`).

## Training data and licences

| Component | Licence | Use |
|---|---|---|
| Whisper `small` (OpenAI) | MIT | Base model |
| DisfluencySpeech (revision `b7da294`) | Apache-2.0 | Training (r1, r2); validation split for the dev pick; test split reported |
| AMI Meeting Corpus (IHM headsets, manual annotations v1.6.2) | CC BY 4.0 | Training (r2: 10.0 h from meetings outside the E3 sessions, no shared speakers); AMI dev sessions for the pick; AMI test sessions for E3 |

Attribution: "AMI Meeting Corpus, University of Edinburgh / AMI Consortium, CC BY 4.0,
https://groups.inf.ed.ac.uk/ami/."

PodcastFillers (Adobe Research License, noncommercial research) and LibriSpeech test-clean
(CC BY 4.0) were used **only for evaluation**, never for training.

## Training

- **Settings:** LoRA rank 64, alpha 64 on `q_proj` and `v_proj`; AdamW 8-bit; learning rate 1e-4,
  linear; 50 warm-up steps; 16 clips per step; fp16; 3 epochs; seed 20261128. These are r1's
  values, and r2 keeps them (ADR 0030 §1).
- **Pick:** one candidate per epoch, picked **on dev only**. The score is the mean filler F1 on
  DisfluencySpeech validation and AMI dev; ties go to the lower mean WER.
- **Ship gate:** the picked model ships only if it passes ADR 0026 §4 (ADR 0030 §4).

## Evaluation (E3, ADR 0028)

The pass rule (ADR 0026 §4) is checked on the two deciding sets, AMI test and PodcastFillers
test.

| Set | Base | Base + prompt | T1-r1 | T1-r2 |
|---|---|---|---|---|
| AMI test filler F1 | 0.079 | 0.815 | 0.839 | *after the run* |
| PodcastFillers filler F1 (whole episode) | 0.031 | 0.038 | 0.838 | *after the run* |
| PodcastFillers filler F1, every window (report-only) | | 0.791 | 0.851 | *after the run* |
| LibriSpeech test-clean WER | 3.89 | 4.06 | 4.14 | *after the run* |

- **T1-r1 passes, 8 of 8** (ADR 0029 §13–14).
- **AMI:** a gain over base + prompt is **not shown**. The paired interval of the difference is
  −0.016 to 0.060.
- **PodcastFillers, every window:** T1-r1 beats the prompt, like for like. The paired interval is
  0.026 to 0.098.

## Limits

- **Speakers:** English only, and few speakers. DisfluencySpeech has one speaker; the AMI meetings
  have many non-native English speakers, in a meeting setting.
- **Repetitions:** the signal is weak. The AMI training meetings have no disfluency layer
  (ADR 0026 §3).
- **Precision:** the PodcastFillers precision is a lower bound. Its labels mark only Uh and Um.
- **Not trained on the owner's recordings:** B1 stays on the laptop, as an evaluation set only.
- **Latency:** T1 has the same architecture and size as base whisper-small. One laptop timing
  check is planned (ADR 0030 §7).
