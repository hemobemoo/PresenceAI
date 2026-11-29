"""PodcastFillers per-window conditions, report-only (ADR 0028 §12 as amended 2026-11-29; ADR 0029
§8, §14). A module of the built Colab scripts (t1_run.py, pw_run.py); runs on Colab only.

One chunk plan per episode (Silero VAD with the app's settings, chunks.plan_chunks), written to
items/pf_chunks.json before any decoding and used for **every** condition, so the rows compare
like for like. Pause parts the plan does not decode are reported per episode: count, seconds and
the annotated Uh/Um events that overlap them.
"""

from __future__ import annotations

import time

# A decoded chunk this short means the plan is wrong (run r1: 8 ms chunks broke faster-whisper's
# word alignment, which needs at least one 10 ms log-mel frame). With the app's VAD no chunk is
# under 0.25 s; stop before decoding rather than inside faster-whisper.
MIN_DECODE_S = 0.1


def vad_regions(audio, app_vad):
    from faster_whisper import vad as fw_vad

    opts = fw_vad.VadOptions(
        threshold=app_vad["threshold"],
        min_speech_duration_ms=app_vad["min_speech_duration_ms"],
        min_silence_duration_ms=app_vad["min_silence_duration_ms"],
        speech_pad_ms=app_vad["speech_pad_ms"],
    )
    stamps = fw_vad.get_speech_timestamps(audio, opts, sampling_rate=16000)
    return [(s["start"] / 16000, s["end"] / 16000) for s in stamps]


def plan_episodes(e3, chunks, app_vad, pw):
    """The chunk plan of every test episode (made once; a rerun reads it back)."""
    events = e3.read_json("items/podcastfillers_test_events.json")
    plans = e3.read_json("items/pf_chunks.json") or {}
    for ep in sorted(events):
        if ep in plans:
            continue
        audio = e3.decode_audio(e3.WORK / "pf_wav" / f"{ep}.wav")
        regs = vad_regions(audio, app_vad)
        duration = len(audio) / 16000
        plan = chunks.plan_chunks(regs, duration, pw["max_chunk_s"], pw["min_unclaimed_pause_s"])
        short = [c for c in plan.chunks if c[1] - c[0] < MIN_DECODE_S]
        if short:
            raise ValueError(f"{ep}: {len(short)} chunks under {MIN_DECODE_S} s, e.g. {short[0]}")
        plans[ep] = {
            "duration_s": round(duration, 3),
            "regions": len(regs),
            "chunks": [list(c) for c in plan.chunks],
            "skipped": [list(c) for c in plan.skipped],
        }
        e3.write_json("items/pf_chunks.json", plans)
        e3.log(f"per window {ep}: {len(plan.chunks)} chunks, {len(plan.skipped)} skipped parts")
    return plans


def skipped_report(chunks, plans, events):
    """Per episode and in total: skipped pause parts, their seconds, Uh/Um events overlapping."""
    per = {}
    for ep in sorted(plans):
        sk = [tuple(c) for c in plans[ep]["skipped"]]
        per[ep] = {
            "parts": len(sk),
            "seconds": round(sum(e - s for s, e in sk), 3),
            "uh_um_events_overlapping": chunks.events_in(sk, [tuple(x) for x in events[ep]]),
            "uh_um_events": len(events[ep]),
        }
    keys = ("parts", "seconds", "uh_um_events_overlapping", "uh_um_events")
    total = {k: round(sum(v[k] for v in per.values()), 3) for k in keys}
    return {"per_episode": per, "total": total}


def run(e3, chunks, models, app_vad, pw):
    """models: {condition: (WhisperModel, how)}, `how` as e3.transcribe's cond (the prompt only
    for base_initial_prompt). Resumable per episode and condition."""
    plans = plan_episodes(e3, chunks, app_vad, pw)
    events = e3.read_json("items/podcastfillers_test_events.json")
    for ep in sorted(events):
        audio = None
        for cond, (model, how) in models.items():
            rel = f"hyps/{cond}.jsonl"
            if any(r["id"] == ep for r in e3.read_jsonl(rel)):
                continue
            if audio is None:
                audio = e3.decode_audio(e3.WORK / "pf_wav" / f"{ep}.wav")
            t0, words = time.time(), []
            for s, e in plans[ep]["chunks"]:
                _, w = e3.transcribe(model, audio[int(s * 16000) : int(e * 16000)], how)
                words += [(t, round(a + s, 3), round(b + s, 3)) for t, a, b in w]
            e3.append_jsonl(
                rel,
                {
                    "dataset": "podcastfillers",
                    "id": ep,
                    "text": " ".join(t for t, _, _ in words),
                    "words": words,
                },
            )
            e3.log(
                f"per window {cond} {ep}: {len(plans[ep]['chunks'])} chunks, "
                f"{time.time() - t0:.0f} s"
            )
    sc, pf, b = e3.sc, e3.E3["podcastfillers"], e3.E3["bootstrap"]
    out = {}
    for cond in models:
        units = {}
        for h in e3.read_jsonl(f"hyps/{cond}.jsonl"):
            hypev = sc.hyp_filler_events(h["words"], pf["hypothesis_family"])
            refev = [sc.Event(s, e) for s, e in events[h["id"]]]
            units[h["id"]] = sc.time_match(hypev, refev, pf["match_tolerance_s"])
        if sorted(units) != sorted(events):
            raise ValueError(f"{cond}: {len(units)} of {len(events)} episodes decoded")
        out[cond] = {
            "podcastfillers_test": {
                **e3.summarise(units, b, "episode", deciding=False),
                "precision_is_lower_bound": True,
                "report_only": True,
            }
        }
        e3.write_json(f"units/{cond}.json", {"podcastfillers_test": e3.counts_table(units)})
    out["skipped_pause_parts"] = skipped_report(chunks, plans, events)
    out["plan"] = {k: pw[k] for k in sorted(pw)}
    e3.write_json("per_window_metrics.json", out)
    return out
