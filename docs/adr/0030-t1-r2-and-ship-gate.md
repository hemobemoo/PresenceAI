# 0030 — T1-r2, the pick across runs, and the ship gate (PR-5)

- Status: **proposed** (owner's answers Q1–Q5 of 2026-11-30 written in; waits for the owner's
  acceptance).
- Date: 2026-11-30
- Decider: project owner
- Plan reference: FINAL_06 §3; ADR 0026 §3–4 (T1 data, runs, pass rule); ADR 0027 (AMI manifest,
  pins); ADR 0028 (E3 protocol, per-window amendment); ADR 0029 (T1-r1, accepted)
- Config keys affected: `configs/training.yaml: t1.r2, t1.final, t1.publish.tags` (new);
  `configs/models.yaml: t1_verbatim` (after the run)

## Context

T1-r1 (whisper-small, DisfluencySpeech only) passed ADR 0026 §4, 8 of 8 (ADR 0029 §13). On AMI test
it matched base + `initial_prompt` (a gain is not shown); on PodcastFillers it beat the prompt
repeated in every window (§14). ADR 0026 §4 plans **T1-r2**: whisper-small on DisfluencySpeech **+
AMI** training meetings. PR-5 runs r2, picks the model the app will use, and wires it.

## Decision

### 1. T1-r2: only the data changes (owner Q1)

`configs/training.yaml: t1.r2` is a **new named run** with **r1's training values unchanged** (LoRA
r 64, α 64, `q_proj`/`v_proj`, lr 1e-4 linear, warm-up 50, 8 × 2, fp16, 3 epochs, seed
20261128), so r2 against r1 shows what the AMI data adds.

- **Data:**
  - **DisfluencySpeech train:** the same 4,500 rows as r1.
  - **AMI:** the pinned **T1 manifest** (ADR 0027 §6: 4,445 segments, 10.0 h of speech after the
    crosstalk filter, from meetings outside the ten disfluency-layer sessions, no shared
    speakers). It is rebuilt on Colab by the PR-2 builder from the pinned annotation zip. **A
    manifest whose SHA-256 is not `fd51f661…` stops the run** (`manifest_changed`).
  - **AMI audio:** the 140 pinned training headsets (`configs/pins/ami_headsets.json`), taken from
    the Drive cache when it holds them, otherwise from the official site, each checked against
    its pin.
  - **Caching:** a downloaded headset is added to the cache only if the Drive keeps 1 GiB free
    after it. The headsets total about 8 GB, on top of the roughly 12 GB the cache already holds.
    A full Drive or a failed write skips caching and the run goes on (tested).
  - **After training:** the headsets are not needed again. A reset after the `train` stage does
    not rebuild them.
- **Clips:** each segment is cut from its headset at 16 kHz and stored as FLAC. Its text is the
  manifest's T1 text (ADR 0027 §1). A label longer than 448 tokens is dropped and counted, as in r1.
- **Mixing:** the two sets are concatenated, and the trainer's sampler shuffles them with the run
  seed. There is no weighting, so AMI is about half of the clips.
- **Known limit (ADR 0026 §3):** AMI gives only a weak repetition signal, since the training
  meetings have no disfluency layer.

### 2. Pick within r2: the ADR 0029 §5 rule

The rule, run inside r2:

- **Sets:** DisfluencySpeech validation and AMI dev.
- **Score:** the mean filler F1 of the two sets.
- **Ties:** candidates within 0.005 tie; the lower mean WER wins, then the earlier epoch.

On the laptop, r2's AMI dev items must be **byte-identical** to r1's (the same segments). Test sets
are decoded only after the pick is written.

### 3. Pick across runs (owner Q5)

- **Pool:** **only each run's own pick**: r1's (epoch 3) and r2's.
- **Rule:** the same as §2, on the same dev numbers each run wrote at its own pick. A full tie
  (score and WER) goes to the earlier run.
- **No extra run:** every pooled candidate already has its E3 and pass-rule numbers.

### 4. Ship gate (owner, 2026-11-30; fixed before any r2 number exists)

- **The dev pick (§3) ships only if it passes ADR 0026 §4.**
- If it fails, **the other run's pick ships if it passes**.
- If neither passes, **the app stays on base whisper-small**.
- The thesis states that the pass rule was used as a **ship gate**.
- `colab_t1.py final` applies this on the laptop and writes `experiments/results/t1/final.json`
  (the pool, the dev scores, each candidate's pass-rule result, and the model that ships).

### 5. Scoring r2: every run reported

- **E3 on r2's pick:** the ADR 0028 protocol, condition `t1`, by the same code as r1.
- **Pass rule and intervals:** ADR 0026 §4, applied by `compare`. Paired 95 % intervals against
  base, against base + `initial_prompt`, and against **r1** (reported).
- **Per-window row (ADR 0028 §12, report-only):** **T1-r2 per window** on run pw1's own chunk plan.
  The plan is embedded in the build and checked byte for byte, so the row stands beside pw1's
  base + prompt and T1-r1 rows like for like. The base + prompt row is not decoded again.

### 6. Publish (owner Q2)

- **Where:** the same private repo, `Heemo-Beemo/presenceai-whisper-small-verbatim`, the **same
  folder paths** (`ct2-int8/`, `lora/`), as a **new commit**.
- **Tags:** the run tags its commit **`t1-r2`**, and tags r1's commit `838c0cd…` **`t1-r1`** if
  that tag is missing. An existing tag that points elsewhere stops the run.
- **Record:** the commit SHA and the SHA-256 of every uploaded file go in `run_info.json`.
- **Pinning:** `configs/models.yaml` pins the shipped model by **commit SHA and file hashes**, not
  by tag.
- **Token:** a write token in Colab Secrets (`HF_TOKEN`), used by name and never printed. The
  owner revokes it at the end of P4.

### 7. After the pick: wiring, card, latency

- **Wiring:** `configs/models.yaml: t1_verbatim` gets the repo, the commit and the file hashes
  of the shipped model (or none, if the gate keeps base). `scripts/download_models.py` fetches
  it from the private repo with the token named `HF_TOKEN` and checks every hash.
- **The app does not switch to T1 in PR-5.** That wiring is a separate change.
- **Model card draft:** `docs/cards/T1_MODEL_CARD.md`. Not uploaded to Hugging Face.
  - **Base model:** Whisper (MIT).
  - **Training data:** DisfluencySpeech (Apache-2.0) and AMI (CC BY 4.0), with the DATA_SOURCES
    §4 attribution: "AMI Meeting Corpus, University of Edinburgh / AMI Consortium, CC BY 4.0,
    https://groups.inf.ed.ac.uk/ami/."
- **Latency check (owner Q4):** one laptop run, with a warning first.
  - **Audio:** 5 of the owner's B1 recordings (`data/b1/audio/`), read locally only.
  - **Measured:** **timing only.** Base whisper-small against the shipped T1, both int8 on CPU,
    on the same clips. No scoring, and nothing leaves the laptop.

### 8. T1-r3 (turbo) is not run (owner Q3)

FINAL_06 still lists `whisper-large-v3-turbo` as a base model. It is **future work**:

- **The app:** it runs whisper-small int8 on the laptop CPU, and turbo is a different latency
  class.
- **The GPU:** the free T4 time is spent on r2.

### 9. Run `20261130-r2` (2026-12-01): stopped at the first AMI training headset

- **Done:** the builder check and the model check. The AMI manifest was rebuilt and **matched its
  pin** (`ami_train_manifest.json`).
- **Stop:** the AMI server answered **503** to Colab's GPU machine on the first headset,
  `ES2003d.Headset-0`, for the whole retry schedule (about 48 min). Status `error`; no headset
  reached Colab or the Drive cache.
- **The server was up for other machines:**
  - minutes later it answered other machines at once (HTTP 200, header requests only);
  - a probe from the same Colab session got 503 in 5 of 6 requests.
- **Not used: the `edinburghcstr/ami` Hugging Face mirror.** Same licence, but its audio is cut
  into its own utterance segments, not the pinned headset files. The manifest segments could not
  all be rebuilt from it, and the pins could not be checked. It would be different training data,
  so a new run and a new ADR.
- **Fix:** `colab_t1.py build-fetch` builds a notebook for a **CPU runtime**, which uses no GPU
  quota.
  - **What it fetches:** the 140 pinned training headsets, one at a time from the official site,
    each checked against its pin, into the Drive cache (110 GB free).
  - **Retries:** a refused file is retried 3 times (30, 60, 120 s), then left for the next pass,
    every 5 min.
  - **No rebuild of r2:** the T1-r2 run takes pinned headsets from the cache first, so its build
    stays the same.
- **Download run `20261201-f1` (CPU, 2026-12-01): status `ok`.**
  - **All 140 headsets are cached**, each matching its pin, with none missing.
  - It took 2 passes in 47 min, and the server refused 1 request.
  - The CPU machine was not throttled the way the GPU machine was.
  - Records: `experiments/results/t1/amifetch_20261201-f1/`, and the stopped r2 attempt's files
    in `r2_20261130-r2_attempt1/`.
  - The r2 run then resumes in the same GPU session, with the same build.
- **Resume bug, found on that resume:**
  - **What went wrong:** the data stage was skipped because the DisfluencySpeech files from the
    stopped attempt existed, though the AMI clips did not. Training then stopped on the missing
    AMI file. Nothing had been trained.
  - **Workaround, same build:** delete `ds/validation.parquet` on the Colab machine, so the stage
    runs again.
  - **Fixed in the code:** the stage now runs unless every file the next stages need exists.
    Later builds have the fix.
- **Clip bug, found on the second resume:** the AMI clip write gave "FLAC" as the subtype, not
  the format, so soundfile could not write to memory. The run stopped before the first clip;
  nothing had been trained.
  - **Fix:** `audioclip.py`, with a test on synthetic audio. It writes 16-bit FLAC, and the clip
    reads back exactly. A segment that ends up to 0.5 s past its file is cut at the file's end,
    the same rule the data run checked (ADR 0027). Anything else out of range stops the run.
  - **A new build means a new run:** the script's hash changed, so the run is renamed
    **`20261201-r2`**, in a new Drive folder. Only the builder check and the model check (about
    10 min) are redone; the headsets come from the cache.
  - **Same runtime:** the owner uploads the new script into the open GPU session; no new runtime
    is needed. Nothing was trained under the old name, so no result is replaced: the values are
    unchanged and no test number exists.

## Consequences

- PR-5 ends with r2's numbers (pass or fail), the cross-run pick, the gate's decision, and the
  pins of the shipped model.
- If the gate keeps base, that is a finding. The pass rule is not changed to let a model through.
- **This decision is wrong if** a candidate is picked with any test data, if r2's AMI dev items
  differ from r1's, if the manifest differs from `fd51f661…`, or if a model ships without passing
  ADR 0026 §4.
