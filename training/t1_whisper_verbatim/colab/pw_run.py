"""T1-r1 per-window conditions only, on Google Colab, T4 (ADR 0028 §12 as amended 2026-11-29;
ADR 0029 §14). Built by colab_t1.py build-pw; do not run locally.

No training, no pick, no upload, no E3 test set other than PodcastFillers; the E3 numbers of run
20261128-r1 stay as they are. Stages (each resumable; results to P4_OUT on the owner's Drive):
0. model    - the app's whisper-small, checked and converted exactly as in E3 (ADR 0028 §1).
1. t1_model - the PUBLISHED T1-r1 (private HF repo, the run's commit), every file checked
              against the SHA-256 recorded at upload (run_info.json: published).
2. pf_data  - PodcastFillers annotations (Zenodo CSV, md5 checked) and the 20 test WAVs from the
              owner's Drive cache only, each checked against its pin.
3. per_window - one chunk plan per episode, both conditions decoded on it (perwindow.py).
HF_TOKEN (Colab Secret) is used by name and never printed; it only reads here.
"""

import base64
import hashlib
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

CONFIG = json.loads(r"""__CONFIG_JSON__""")
BUILD = json.loads(r"""__BUILD_JSON__""")
MODULES = json.loads(r"""__MODULES_JSON__""")

LIB = Path(os.environ.get("P4_WORK", "/content/e3work")) / "lib"  # as e3_run.WORK
LIB.mkdir(parents=True, exist_ok=True)
for name, b64 in MODULES.items():
    (LIB / name).write_bytes(base64.b64decode(b64))
sys.path.insert(0, str(LIB))

import chunks  # noqa: E402
import e3_run as e3  # noqa: E402  (the built E3 script: same protocol, same code)
import perwindow  # noqa: E402

fetch, OUT, WORK = e3.fetch, e3.OUT, e3.WORK
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
E3, PUBLISHED = CONFIG["e3"], CONFIG["published"]
log, write_json, read_json = e3.log, e3.write_json, e3.read_json


def progress():
    p = read_json("progress.json") or {"script_sha256": SCRIPT_SHA, "done": []}
    if p["script_sha256"] != SCRIPT_SHA:
        raise RuntimeError(f"{OUT} holds results of another build; use a new folder")
    write_json("progress.json", p)
    return p


def mark(p, stage):
    if stage not in p["done"]:
        p["done"].append(stage)
        write_json("progress.json", p)
    log(f"stage done: {stage}")


def stage_t1_model():
    """The published T1-r1 CT2 files at the recorded commit, each checked against its hash."""
    from huggingface_hub import hf_hub_download

    tok = e3.hf_token()
    if not tok:
        raise RuntimeError("Colab Secret HF_TOKEN is missing (read access to the private repo)")
    dst = WORK / "t1_ct2"
    folder = CONFIG["ct2_folder"]
    checks = []
    for rel, want in sorted(PUBLISHED["files"].items()):
        if not rel.startswith(folder + "/"):
            continue
        path = Path(
            hf_hub_download(
                PUBLISHED["repo"],
                rel,
                revision=PUBLISHED["commit"],
                token=tok,
                local_dir=str(WORK / "t1_dl"),
            )
        )
        got = e3.fetch_sha(path)
        checks.append({"path": rel, "ok": got == want["sha256"], "sha256": got})
        if got != want["sha256"]:
            raise ValueError(f"{rel} differs from the hash recorded at upload")
        target = dst / rel.split("/", 1)[1]
        target.parent.mkdir(parents=True, exist_ok=True)
        path.replace(target)
    if not (dst / "model.bin").exists():
        raise ValueError(f"no {folder}/model.bin in the published record")
    write_json(
        "t1_model_check.json",
        {"repo": PUBLISHED["repo"], "commit": PUBLISHED["commit"], "files": checks},
    )
    return dst


def stage_pf_data():
    """Annotations from Zenodo (md5), test WAVs from the Drive cache only (pinned)."""
    pf = e3.PD["podcastfillers"]
    csv_path = WORK / "pf" / "PodcastFillers.csv"
    a = pf["annotations_csv"]
    fetch.download(pf["files_api"].format(key=a["key"]), csv_path)
    if hashlib.md5(csv_path.read_bytes()).hexdigest() != a["md5"]:  # noqa: S324 (Zenodo's md5)
        raise ValueError("PodcastFillers.csv differs from Zenodo's md5")
    got = e3.pf_events(csv_path)
    if got is None:
        raise ValueError("PodcastFillers columns unknown")
    test_eps, events = got
    write_json(
        "items/podcastfillers_test_events.json",
        {ep: sorted(events.get(ep, [])) for ep in sorted(test_eps)},
    )
    pins = pf.get("sha256") or {}
    if e3.cache("podcastfillers_test_wav") is None:
        raise RuntimeError("Drive cache not mounted (P4_CACHE); the WAVs come from it")
    for ep in sorted(test_eps):
        dest = WORK / "pf_wav" / f"{ep}.wav"
        pin = pins.get(f"{ep}.wav")
        if not pin:
            raise ValueError(f"PodcastFillers {ep}.wav has no pin")
        if dest.exists() and e3.fetch_sha(dest) == pin:
            continue
        if not fetch.cache_get(e3.cache("podcastfillers_test_wav"), f"{ep}.wav", pin, dest):
            raise ValueError(f"PodcastFillers {ep}.wav is not in the Drive cache (or differs)")
    log(f"PodcastFillers: {len(test_eps)} test episodes from the Drive cache, pins checked")


def load(ct2):
    from faster_whisper import WhisperModel

    return WhisperModel(str(ct2), device="cuda", compute_type=E3["decoding"]["compute_type"])


def main():
    t0 = time.time()
    fetch.require_cloud()
    OUT.mkdir(parents=True, exist_ok=True)
    p = progress()
    info = {
        "run_id": BUILD["run_id"],
        "build": BUILD,
        "status": "error",
        "script_sha256": SCRIPT_SHA,
        "python": sys.version,
        "platform": platform.platform(),
        "resumed_stages": list(p["done"]),
        "run": "t1_r1_per_window",
        "t1_published": {"repo": PUBLISHED["repo"], "commit": PUBLISHED["commit"]},
    }
    log(f"results folder: {OUT}; already done: {p['done'] or 'nothing'}")
    try:
        if not (WORK / "model" / "model.bin").exists() and not e3.stage_model():
            info["status"] = "model_differs_from_app"
            return info
        mark(p, "model")
        t1 = WORK / "t1_ct2"
        if not (t1 / "model.bin").exists():
            stage_t1_model()
        mark(p, "t1_model")
        stage_pf_data()  # local disk is wiped between sessions; the cache copy is quick
        mark(p, "pf_data")
        import ctranslate2
        import faster_whisper

        info["versions"] = {
            "faster_whisper": faster_whisper.__version__,
            "ctranslate2": ctranslate2.__version__,
        }
        models = {
            "base_initial_prompt_per_window": (load(WORK / "model"), "base_initial_prompt"),
            "t1_per_window": (load(t1), "t1"),
        }
        if list(models) != E3["per_window"]["conditions"]:
            raise ValueError("conditions differ from configs/evaluation.yaml e3.per_window")
        perwindow.run(e3, chunks, models, CONFIG["app_vad"], E3["per_window"])
        mark(p, "per_window")
        info["status"] = "ok"
    except Exception:
        info["error"] = traceback.format_exc()
    finally:
        info["elapsed_s"] = round(time.time() - t0, 1)
    return info


if __name__ == "__main__":
    info = main()
    info["sha256"] = {
        q.relative_to(OUT).as_posix(): {"bytes": q.stat().st_size, "sha256": e3.fetch_sha(q)}
        for q in sorted(OUT.rglob("*"))
        if q.is_file() and q.name != "run_info.json" and not q.name.endswith(".part")
    }
    (OUT / "run_info.json").write_text(
        json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print("T1-R1 PER-WINDOW DONE: status=" + info["status"])
    sys.exit(0 if info["status"] == "ok" else 1)
