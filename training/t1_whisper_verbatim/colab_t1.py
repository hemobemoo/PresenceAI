"""Named T1 runs (r1: ADR 0029, PR-4; r2: ADR 0030, PR-5): build the Colab notebook, ingest its
zip, compare with base, and pick the model that ships.

    uv run python training/t1_whisper_verbatim/colab_t1.py build   --run r2 --run-id <id>
    uv run python training/t1_whisper_verbatim/colab_t1.py ingest  --run r2 --run-id <id>
    uv run python training/t1_whisper_verbatim/colab_t1.py compare --run r2 --run-id <id>
    uv run python training/t1_whisper_verbatim/colab_t1.py final   --run-id <r2 id>

build writes data/t1/colab/t1_run.py (config, build info and modules injected: the built E3
script itself, so T1 is scored by the same code as base, plus t1train, t1merge, chunks, t1pick,
perwindow, prepare_data) and data/t1/colab/T1<RUN>_<id>.ipynb. Needs a **T4 GPU** and the Colab
Secret `HF_TOKEN` (write token for the private T1 repo only). Results go to
MyDrive/presenceai_p4/t1<run>_<id>/; checkpoints and converted candidates to its work/ folder,
never into the zip.

ingest: hypotheses and item lists (corpus text, research-only annotation times) go to the
git-ignored data/t1/<id>/; everything else to experiments/results/t1/<run>_<id>/.

final (ADR 0030 §3-4): each run's own dev pick, the same pick rule across runs, then the ship gate
(ADR 0026 §4); writes experiments/results/t1/final.json.

compare runs no model: it applies ADR 0026 §4 to the T1 metrics and run b5's (ADR 0028 §11),
recomputes base's per-unit counts from b5's local hypotheses (they must give b5's totals) and
reports paired bootstrap intervals of the differences.

build-pw / ingest-pw / compare-pw --run-id <id>: the per-window PodcastFillers conditions alone,
on the published T1-r1 (ADR 0028 §12 as amended 2026-11-29, ADR 0029 §14), report-only.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
from pathlib import Path
from typing import Any

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import colab_e3  # noqa: E402
import colab_ingest as ci  # noqa: E402
import e3score as sc  # noqa: E402
import t1pick  # noqa: E402

REPO = ci.REPO
TEMPLATE = HERE / "colab" / "t1_run.py"
BUILD_DIR = REPO / "data" / "t1" / "colab"
RESULTS = REPO / "experiments" / "results" / "t1"
DATA = REPO / "data" / "t1"
TRAINING = REPO / "configs" / "training.yaml"
DEFAULT = REPO / "configs" / "default.yaml"
FILLERS = REPO / "src" / "presenceai" / "lang" / "en" / "fillers.yaml"
B5 = "20261128-b5"  # the base run (ADR 0028 §11)
B5_RESULTS = REPO / "experiments" / "results" / "e3" / f"base_{B5}"
B5_DATA = REPO / "data" / "e3" / B5
MODULES = {
    "t1train.py": HERE / "colab" / "t1train.py",
    "chunks.py": HERE / "chunks.py",
    "t1pick.py": HERE / "t1pick.py",
    "t1merge.py": HERE / "t1merge.py",
    "perwindow.py": HERE / "colab" / "perwindow.py",
    "prepare_data.py": HERE / "prepare_data.py",
    "audioclip.py": HERE / "audioclip.py",
}
TIMEOUT_S = 11 * 3600
RUNS = ("r1", "r2")
R1_RUN = "20261128-r1"  # T1-r1's Colab run (ADR 0029 §13)
# T1-r2's per-window row uses run pw1's own chunk plan (ADR 0030 §5), embedded in the build.
PW1_PLAN = DATA / "pw_20261129-pw1" / "items" / "pf_chunks.json"
# Per-window conditions only, on the published T1-r1 (ADR 0028 §12 as amended 2026-11-29,
# ADR 0029 §14): no training, no pick, no upload; the E3 numbers of run r1 stay as they are.
PW_TEMPLATE = HERE / "colab" / "pw_run.py"
PW_SOURCE_RUN = "20261128-r1"
PW_MODULES = {"chunks.py": HERE / "chunks.py", "perwindow.py": HERE / "colab" / "perwindow.py"}
PW_TIMEOUT_S = 6 * 3600
SETUP = (
    "# Unsloth for the training process (configs/training.yaml t1.training_env), first.\n"
    "!pip install -q __TRAINING_PACKAGES__\n" + colab_e3.SETUP
)


def load_config() -> dict[str, Any]:
    e3cfg = colab_e3.load_config()
    tr = yaml.safe_load(TRAINING.read_text(encoding="utf-8"))
    vad = yaml.safe_load(DEFAULT.read_text(encoding="utf-8"))["speech"]["vad"]
    return {"e3_module": e3cfg, "run": {"training": tr, "e3": e3cfg["e3"], "app_vad": vad}}


def script(
    cfg: dict[str, Any],
    build_info: dict[str, Any],
    template: Path = TEMPLATE,
    modules: dict[str, Path] = MODULES,
) -> str:
    e3_body = colab_e3.script(cfg["e3_module"], build_info)
    mods = {"e3_run.py": base64.b64encode(e3_body.encode("utf-8")).decode("ascii")}
    mods |= {n: base64.b64encode(p.read_bytes()).decode("ascii") for n, p in modules.items()}
    text = template.read_text(encoding="utf-8")
    for key in ("__CONFIG_JSON__", "__BUILD_JSON__", "__MODULES_JSON__"):
        if key not in text:
            raise ValueError(f"template has no {key} placeholder")
    return (
        text.replace("__CONFIG_JSON__", json.dumps(cfg["run"], ensure_ascii=True))
        .replace("__BUILD_JSON__", json.dumps(build_info, ensure_ascii=True))
        .replace("__MODULES_JSON__", json.dumps(mods))
    )


def run_config(run: str) -> dict[str, Any]:
    cfg = load_config()
    if run not in RUNS or run not in cfg["run"]["training"]["t1"]:
        raise ValueError(f"unknown run {run!r}")
    cfg["run"]["run_name"] = run
    if run != "r1":  # ADR 0030 §5: the T1 row on run pw1's chunk plan, exactly
        cfg["run"]["pf_chunks"] = json.loads(PW1_PLAN.read_text(encoding="utf-8"))
    return cfg


def build(run_id: str, out: Path = BUILD_DIR, platform: str = "colab", run: str = "r1") -> Path:
    """The same script for both platforms (same SHA-256); only the notebook around it differs."""
    cfg = run_config(run)
    body = script(cfg, {"run_id": run_id, **ci.repo_commit()})
    tr = cfg["run"]["training"]["t1"]
    repo = tr["publish"]["repo"]
    setup = SETUP.replace("__TRAINING_PACKAGES__", " ".join(tr["training_env"]["packages"]))
    stem, adr = f"t1{run}", {"r1": "ADR 0029", "r2": "ADR 0030"}[run]
    if platform == "kaggle":
        return ci.write_build(
            out,
            "t1_run.py",
            body,
            f"T1{run.upper()}K_{run_id}.ipynb",
            kaggle(run_id, repo, body, setup, run),
        )
    if platform != "colab":
        raise ValueError(f"unknown platform {platform!r}")
    data = "DisfluencySpeech" if run == "r1" else "DisfluencySpeech + the pinned AMI manifest"
    nb = ci.notebook(
        title=f"PresenceAI T1-{run} run `{run_id}` ({adr})",
        steps=(
            "1. Runtime > Change runtime type > **T4 GPU**.\n"
            f"2. Secrets (key icon): `HF_TOKEN` = your fine-grained **write** token for `{repo}` "
            "only, with *Notebook access* on.\n"
            "3. Runtime > Run all; allow Google Drive when asked.\n"
            f"4. Results go to `MyDrive/presenceai_p4/{stem}_{run_id}/{stem}/` as each stage "
            "finishes; checkpoints and converted models to `.../work/` (not in the zip). **If "
            "Colab disconnects, reconnect and Run all again**: finished stages, epochs and items "
            "are skipped.\n"
            f"5. Save `{stem}_{run_id}.zip` into `data/colab_results/` when the browser asks, or "
            "take it from the Drive folder.\n"
            "6. Only after the zip is on the laptop: set `DELETE_RUNTIME = True` in the last cell "
            "and run it by hand.\n\n"
            f"Order: builder check, model check, {data}, training (3 epochs), pick on "
            "DisfluencySpeech "
            "val + AMI dev, upload to your private repo, CPU load check, then the E3 test sets "
            "and the per-window PodcastFillers conditions (report-only)."
        ),
        script_name="t1_run.py",
        body=body,
        out_dir=stem,
        zip_stem=f"{stem}_{run_id}",
        timeout_s=TIMEOUT_S,
        gpu="T4",
        drive_folder=f"presenceai_p4/{stem}_{run_id}",
        out_env="P4_OUT",
        secrets=("HF_TOKEN",),
        setup=setup,
        cache_folder="presenceai_data",
    )
    return ci.write_build(out, "t1_run.py", body, f"T1{run.upper()}_{run_id}.ipynb", nb)


FETCH_TEMPLATE = HERE / "colab" / "ami_fetch.py"
FETCH_TIMEOUT_S = 11 * 3600
AMI_TRAIN_PINS = REPO / "configs" / "pins" / "ami_headsets.json"


def build_fetch(run_id: str, out: Path = BUILD_DIR) -> Path:
    """The 140 pinned AMI training headsets into the Drive cache, on a CPU runtime (ADR 0030 §1):
    the AMI server refused Colab's GPU machine in run 20261130-r2. No GPU, no token."""
    ev = yaml.safe_load((REPO / "configs" / "evaluation.yaml").read_text(encoding="utf-8"))
    pins = json.loads(AMI_TRAIN_PINS.read_text(encoding="utf-8"))["sha256"]
    cfg = {
        "url": ev["public_data"]["ami_headset"]["url"],
        "pins": pins,
        "time_limit_s": FETCH_TIMEOUT_S,
    }
    mod = (REPO / "scripts" / "fetch_public_data.py").read_bytes()
    body = (
        FETCH_TEMPLATE.read_text(encoding="utf-8")
        .replace("__CONFIG_JSON__", json.dumps(cfg, ensure_ascii=True))
        .replace("__BUILD_JSON__", json.dumps({"run_id": run_id, **ci.repo_commit()}))
        .replace(
            "__MODULES_JSON__",
            json.dumps({"fetch_public_data.py": base64.b64encode(mod).decode("ascii")}),
        )
    )
    nb = ci.notebook(
        title=f"PresenceAI: AMI training headsets into the Drive cache, `{run_id}` (ADR 0030 §1)",
        steps=(
            "1. Open this in a **new browser tab**, as its own notebook. Runtime > Change runtime "
            "type > **CPU** (no GPU: this uses none of your GPU quota).\n"
            "2. Runtime > Run all; allow Google Drive when asked. No secret is needed.\n"
            f"3. It fetches the {len(pins)} pinned training headsets (about 8 GB) from the "
            "official AMI site, checks each against its pin and keeps it in "
            "`MyDrive/presenceai_data/ami_headsets/`. A file the server refuses is tried "
            "again on the next pass (every few minutes), so let it run; you can close the tab "
            "while it runs.\n"
            "4. When it prints `AMI FETCH DONE: status=ok`, re-run the T1-r2 notebook's run "
            "cell: it takes the headsets from the cache.\n"
            "5. If it stops early, Run all again: cached files are skipped.\n"
        ),
        script_name="ami_fetch.py",
        body=body,
        out_dir="amifetch",
        zip_stem=f"amifetch_{run_id}",
        timeout_s=FETCH_TIMEOUT_S,
        gpu=None,
        drive_folder=f"presenceai_p4/amifetch_{run_id}",
        out_env="P4_OUT",
        cache_folder="presenceai_data",
    )
    return ci.write_build(out, "ami_fetch.py", body, f"AMIFETCH_{run_id}.ipynb", nb)


def pw_config() -> dict[str, Any]:
    cfg = load_config()
    info = json.loads((RESULTS / f"r1_{PW_SOURCE_RUN}" / "run_info.json").read_text("utf-8"))
    pub = info["published"]  # the record written at upload (ADR 0029 §9)
    tr = cfg["run"]["training"]["t1"]["publish"]
    if pub["repo"] != tr["repo"]:
        raise ValueError("published repo differs from configs/training.yaml t1.publish")
    run = {
        "e3": cfg["run"]["e3"],
        "app_vad": cfg["run"]["app_vad"],
        "published": pub,
        "ct2_folder": tr["folders"]["ct2"],
        "source_run": PW_SOURCE_RUN,
    }
    return {"e3_module": cfg["e3_module"], "run": run}


def build_pw(run_id: str, out: Path = BUILD_DIR) -> Path:
    """Per-window conditions only, on the published T1-r1 (Colab T4, Drive cache)."""
    cfg = pw_config()
    body = script(cfg, {"run_id": run_id, **ci.repo_commit()}, PW_TEMPLATE, PW_MODULES)
    pub = cfg["run"]["published"]
    nb = ci.notebook(
        title=f"PresenceAI T1-r1 per-window conditions, run `{run_id}` (ADR 0029 §14)",
        steps=(
            "1. Runtime > Change runtime type > **T4 GPU**.\n"
            f"2. Secrets (key icon): `HF_TOKEN` (your token for `{pub['repo']}`; it only reads "
            "here), with *Notebook access* on.\n"
            "3. Runtime > Run all; allow Google Drive when asked.\n"
            f"4. Results go to `MyDrive/presenceai_p4/t1r1pw_{run_id}/t1r1pw/` as each episode "
            "finishes. **If Colab disconnects, reconnect and Run all again**: finished episodes "
            "are skipped.\n"
            f"5. Save `t1r1pw_{run_id}.zip` into `data/colab_results/` when the browser asks, or "
            "take it from the Drive folder.\n"
            "6. Only after the zip is on the laptop: set `DELETE_RUNTIME = True` in the last cell "
            "and run it by hand.\n\n"
            f"Order: base model check, the published T1-r1 (commit `{pub['commit'][:12]}`, hashes "
            "checked), PodcastFillers test WAVs from the Drive cache, then one chunk plan per "
            "episode and both conditions on it. No training, no upload."
        ),
        script_name="pw_run.py",
        body=body,
        out_dir="t1r1pw",
        zip_stem=f"t1r1pw_{run_id}",
        timeout_s=PW_TIMEOUT_S,
        gpu="T4",
        drive_folder=f"presenceai_p4/t1r1pw_{run_id}",
        out_env="P4_OUT",
        secrets=("HF_TOKEN",),
        setup=colab_e3.SETUP,
        cache_folder="presenceai_data",
    )
    return ci.write_build(out, "pw_run.py", body, f"T1R1PW_{run_id}.ipynb", nb)


def kaggle(run_id: str, repo: str, body: str, setup: str, run: str = "r1") -> dict[str, Any]:
    """Kaggle Notebooks, the fallback (ADR 0026 §1), used for T1-r1 (owner 2026-11-28, ADR 0029
    §11): a committed run, everything kept in /kaggle/working (the notebook's output)."""
    return ci.kaggle_notebook(
        title=f"PresenceAI T1-{run} run `{run_id}` on Kaggle (ADR 0029 §11)",
        steps=(
            "1. Kaggle > Create > Notebook > File > **Import Notebook**: this file.\n"
            "2. Settings (right panel): Accelerator **GPU T4 x2** (one is used); **Internet on**.\n"
            f"3. Add-ons > Secrets: `HF_TOKEN` = your fine-grained **write** token for `{repo}` "
            "only; tick it for this notebook.\n"
            "4. **Save Version > Save & Run All (Commit)**. It runs in the background (Kaggle's "
            "limit is 12 h; the script stops itself at 11 h); you can close the browser.\n"
            f"5. When it is done: open the version > **Output** > download `t1{run}_{run_id}.zip` "
            "into `data/colab_results/`.\n"
            "6. **If it stopped before the end:** Add input > Your Work > this notebook (its "
            "output), then Save & Run All again. The dataset cache and the finished stages, "
            "epochs and items are reused.\n\n"
            "The output keeps the results, the checkpoints (`work/`) and a private cache of the "
            "pinned public files (`presenceai_data/`); delete old versions' output when T1 is "
            "done (data/README.md, delete list)."
        ),
        script_name="t1_run.py",
        body=body,
        out_dir=f"t1{run}",
        zip_stem=f"t1{run}_{run_id}",
        timeout_s=TIMEOUT_S,
        secrets=("HF_TOKEN",),
        setup=setup,
    )


def ingest(run_id: str, zip_path: Path | None = None, run: str = "r1") -> dict[str, Any]:
    res, data = RESULTS / f"{run}_{run_id}", DATA / run_id
    return ci.ingest(
        zip_path or ci.INBOX / f"t1{run}_{run_id}.zip",
        f"t1{run}",
        [("hyps/*", data), ("items/*", data), ("*", res)],
        scratch=DATA / f"_ingest_{run_id}",
        info_dest=res,
    )


# ---------------------------------------------------------------- compare (laptop, no model)


def _jsonl(p: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def base_units(hyps_dir: Path, items_dir: Path, cond: str) -> dict[str, dict[str, sc.Counts]]:
    """AMI test (deciding, by meeting) and PodcastFillers (by episode) counts from b5's
    hypotheses, scored exactly as e3_run.score does."""
    ev = yaml.safe_load((REPO / "configs" / "evaluation.yaml").read_text(encoding="utf-8"))
    e3, back = ev["e3"], ev["t1"]["ami"]["backchannels"]
    hes = yaml.safe_load(FILLERS.read_text(encoding="utf-8"))["hesitations"]
    ami = {s["id"]: s for s in json.loads((items_dir / "ami_test.json").read_text("utf-8"))}
    pf_ev = json.loads((items_dir / "podcastfillers_test_events.json").read_text("utf-8"))
    pf = e3["podcastfillers"]
    out: dict[str, dict[str, sc.Counts]] = {"ami_test": {}, "podcastfillers_test": {}}
    for h in _jsonl(hyps_dir / f"{cond}.jsonl"):
        if h["dataset"] == "ami":
            s = ami[h["id"]]
            if s["deciding"]:
                c = sc.filler_counts(s["text"], h["text"], hes, back)
                m = out["ami_test"]
                m[s["meeting"]] = m.get(s["meeting"], sc.Counts()) + c
        elif h["dataset"] == "podcastfillers":
            hypev = sc.hyp_filler_events(h["words"], pf["hypothesis_family"])
            refev = [sc.Event(a, b) for a, b in pf_ev[h["id"]]]
            out["podcastfillers_test"][h["id"]] = sc.time_match(
                hypev, refev, pf["match_tolerance_s"]
            )
    return out


def _counts(table: dict[str, list[int]]) -> dict[str, sc.Counts]:
    return {k: sc.Counts(*v) for k, v in table.items()}


def compare(run_id: str, run: str = "r1") -> dict[str, Any]:
    res, data = RESULTS / f"{run}_{run_id}", DATA / run_id
    ev = yaml.safe_load((REPO / "configs" / "evaluation.yaml").read_text(encoding="utf-8"))
    b = ev["e3"]["bootstrap"]
    t1m = json.loads((res / "e3_metrics.json").read_text("utf-8"))["t1"]
    b5m = json.loads((B5_RESULTS / "e3_metrics.json").read_text("utf-8"))
    for name in ("ami_test.json", "podcastfillers_test_events.json"):  # like for like
        if (data / "items" / name).read_bytes() != (B5_DATA / "items" / name).read_bytes():
            raise ValueError(f"items/{name} differs from run b5's: not like for like")
    t1u = json.loads((res / "units" / "t1.json").read_text("utf-8"))
    paired: dict[str, Any] = {}
    for cond in ("base", "base_initial_prompt"):
        bu = base_units(B5_DATA / "hyps", B5_DATA / "items", cond)
        for s in t1pick.DECIDING:
            tot = sum(bu[s].values(), start=sc.Counts())
            want = b5m[cond][s]
            if (tot.tp, tot.fp, tot.fn) != (want["tp"], want["fp"], want["fn"]):
                raise ValueError(f"{cond} {s}: recomputed counts differ from run b5's totals")
            tu = _counts(t1u[s])
            paired[f"t1_minus_{cond}_{s}"] = {
                "f1_ci95": list(
                    sc.paired_bootstrap(tu, bu[s], sc.f1_of, b["resamples"], b["seed"])
                ),
                "precision_ci95": list(
                    sc.paired_bootstrap(tu, bu[s], sc.precision_of, b["resamples"], b["seed"])
                ),
            }
    if run != "r1":  # ADR 0030 §5: against T1-r1 too, reported
        r1u = json.loads((RESULTS / f"r1_{R1_RUN}" / "units" / "t1.json").read_text("utf-8"))
        for s in t1pick.DECIDING:
            tu, ru = _counts(t1u[s]), _counts(r1u[s])
            paired[f"t1_minus_t1_r1_{s}"] = {
                "f1_ci95": list(sc.paired_bootstrap(tu, ru, sc.f1_of, b["resamples"], b["seed"])),
                "precision_ci95": list(
                    sc.paired_bootstrap(tu, ru, sc.precision_of, b["resamples"], b["seed"])
                ),
            }
    rule = t1pick.pass_rule(t1m, b5m["base"], b5m["base_initial_prompt"])
    pw_path = res / "per_window_metrics.json"
    out = {
        "run": f"t1_{run}_{run_id}",
        "base_run": f"e3_base_{B5}",
        "pass_rule": rule,
        "paired_bootstrap_95": paired,
        "per_window_report_only": (
            compare_per_window(run_id, run)
            if run != "r1" and pw_path.exists()
            else json.loads(pw_path.read_text("utf-8"))
            if pw_path.exists()
            else None
        ),
        "note": "ADR 0026 §4 on point estimates; paired intervals beside them (ADR 0029 §10)",
    }
    (res / "pass_rule.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", "utf-8")
    return out


def ingest_pw(run_id: str, zip_path: Path | None = None) -> dict[str, Any]:
    res, data = RESULTS / f"r1pw_{run_id}", DATA / f"pw_{run_id}"
    return ci.ingest(
        zip_path or ci.INBOX / f"t1r1pw_{run_id}.zip",
        "t1r1pw",
        [("hyps/*", data), ("items/*", data), ("*", res)],
        scratch=DATA / f"_ingest_pw_{run_id}",
        info_dest=res,
    )


def _units(path: Path) -> dict[str, sc.Counts]:
    return _counts(json.loads(path.read_text("utf-8"))["podcastfillers_test"])


def compare_pw(run_id: str) -> dict[str, Any]:
    """Report-only (ADR 0028 §12): the two per-window rows on the same chunk plan, beside base,
    base + prompt (first window only) and T1 on whole episodes; paired intervals by episode."""
    res, data = RESULTS / f"r1pw_{run_id}", DATA / f"pw_{run_id}"
    src = RESULTS / f"r1_{PW_SOURCE_RUN}"
    ev = yaml.safe_load((REPO / "configs" / "evaluation.yaml").read_text(encoding="utf-8"))
    b = ev["e3"]["bootstrap"]
    name = "podcastfillers_test_events.json"
    if (data / "items" / name).read_bytes() != (B5_DATA / "items" / name).read_bytes():
        raise ValueError(f"items/{name} differs from run b5's: not like for like")
    pw = json.loads((res / "per_window_metrics.json").read_text("utf-8"))
    t1pw = _units(res / "units" / "t1_per_window.json")
    prpw = _units(res / "units" / "base_initial_prompt_per_window.json")
    t1_whole = _units(src / "units" / "t1.json")
    b5m = json.loads((B5_RESULTS / "e3_metrics.json").read_text("utf-8"))
    t1m = json.loads((src / "e3_metrics.json").read_text("utf-8"))

    def row(m: dict[str, Any]) -> dict[str, Any]:
        return {k: m[k] for k in ("f1", "precision", "recall", "f1_ci95")}

    def paired(a: dict[str, sc.Counts], z: dict[str, sc.Counts]) -> dict[str, Any]:
        return {
            "f1_ci95": list(sc.paired_bootstrap(a, z, sc.f1_of, b["resamples"], b["seed"])),
            "precision_ci95": list(
                sc.paired_bootstrap(a, z, sc.precision_of, b["resamples"], b["seed"])
            ),
        }

    out = {
        "run": f"t1_r1_per_window_{run_id}",
        "report_only": True,
        "podcastfillers_test": {
            "base": row(b5m["base"]["podcastfillers_test"]),
            "base_initial_prompt_first_window_only": row(
                b5m["base_initial_prompt"]["podcastfillers_test"]
            ),
            "t1_whole_episode": row(t1m["t1"]["podcastfillers_test"]),
            **{c: row(pw[c]["podcastfillers_test"]) for c in ev["e3"]["per_window"]["conditions"]},
        },
        "paired_bootstrap_95": {
            "t1_per_window_minus_base_initial_prompt_per_window": paired(t1pw, prpw),
            "t1_per_window_minus_t1_whole_episode": paired(t1pw, t1_whole),
        },
        "skipped_pause_parts": pw["skipped_pause_parts"],
        "note": "report-only; not in the T1 pass rule (ADR 0026 §4 unchanged)",
    }
    (res / "per_window_report.json").write_text(
        json.dumps(out, indent=2, sort_keys=True) + "\n", "utf-8"
    )
    return out


PW1 = "20261129-pw1"  # the per-window run whose plan and rows T1-r2 stands beside


def compare_per_window(run_id: str, run: str) -> dict[str, Any]:
    """ADR 0030 §5: this run's T1 row on run pw1's plan, beside pw1's rows; paired by episode."""
    res, data = RESULTS / f"{run}_{run_id}", DATA / run_id
    pw1_res, pw1_data = RESULTS / f"r1pw_{PW1}", DATA / f"pw_{PW1}"
    ev = yaml.safe_load((REPO / "configs" / "evaluation.yaml").read_text(encoding="utf-8"))
    b = ev["e3"]["bootstrap"]
    plan = json.loads((data / "items" / "pf_chunks.json").read_text("utf-8"))
    if plan != json.loads((pw1_data / "items" / "pf_chunks.json").read_text("utf-8")):
        raise ValueError("this run's chunk plan differs from run pw1's: not like for like")
    pw = json.loads((res / "per_window_metrics.json").read_text("utf-8"))
    pw1 = json.loads((pw1_res / "per_window_metrics.json").read_text("utf-8"))
    mine = _units(res / "units" / "t1_per_window.json")

    def paired(other: dict[str, sc.Counts]) -> dict[str, Any]:
        return {
            "f1_ci95": list(sc.paired_bootstrap(mine, other, sc.f1_of, b["resamples"], b["seed"])),
            "precision_ci95": list(
                sc.paired_bootstrap(mine, other, sc.precision_of, b["resamples"], b["seed"])
            ),
        }

    keys = ("f1", "precision", "recall", "f1_ci95")
    return {
        "report_only": True,
        "plan": f"run {PW1}, identical",
        "podcastfillers_test": {
            "base_initial_prompt_per_window": {
                k: pw1["base_initial_prompt_per_window"]["podcastfillers_test"][k] for k in keys
            },
            "t1_r1_per_window": {k: pw1["t1_per_window"]["podcastfillers_test"][k] for k in keys},
            f"t1_{run}_per_window": {
                k: pw["t1_per_window"]["podcastfillers_test"][k] for k in keys
            },
        },
        "paired_bootstrap_95": {
            f"t1_{run}_minus_base_initial_prompt_per_window": paired(
                _units(pw1_res / "units" / "base_initial_prompt_per_window.json")
            ),
            f"t1_{run}_minus_t1_r1_per_window": paired(
                _units(pw1_res / "units" / "t1_per_window.json")
            ),
        },
    }


def final(run_id: str) -> dict[str, Any]:
    """ADR 0030 §3-4 on the laptop: pick across runs on dev (each run's own pick), then the ship
    gate (ADR 0026 §4). Writes experiments/results/t1/final.json. Runs no model."""
    tr = yaml.safe_load(TRAINING.read_text(encoding="utf-8"))["t1"]
    runs = {"r1": RESULTS / f"r1_{R1_RUN}", "r2": RESULTS / f"r2_{run_id}"}
    dev = {"r1": DATA / R1_RUN, "r2": DATA / run_id}
    a, z = (dev[r] / "items" / "ami_dev.json" for r in ("r1", "r2"))
    if a.read_bytes() != z.read_bytes():
        raise ValueError("AMI dev items differ between r1 and r2: not the same dev set")
    cands, passed, records = [], {}, {}
    for run, res in runs.items():
        pk = json.loads((res / "pick.json").read_text("utf-8"))
        c = next(x for x in pk["candidates"] if x["epoch"] == pk["picked_epoch"])
        cands.append({"run": run, "epoch": c["epoch"], "f1": c["f1"], "wer": c["wer"]})
        rule = json.loads((res / "pass_rule.json").read_text("utf-8"))["pass_rule"]
        passed[run] = bool(rule["passed"])
        pub = json.loads((res / "run_info.json").read_text("utf-8"))["published"]
        records[run] = {"repo": pub["repo"], "commit": pub["commit"], "files": pub["files"]}
    picked = t1pick.pick_across_runs(cands, tr["pick"]["tie_within"])
    ships = t1pick.ship_gate(picked["picked_run"], list(runs), passed)
    out = {
        "rule": {"pool": tr["final"]["pool"], "pick": tr["pick"], "ship_gate": "ADR 0030 §4"},
        "candidates": cands,
        "dev_pick": picked,
        "passed_adr_0026_s4": passed,
        "ships": ships or "base_whisper_small",
        "shipped_model": records[ships] if ships else None,
        "note": "picked on dev only; shipped only if it passes ADR 0026 §4 (ship gate)",
    }
    (RESULTS / "final.json").write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", "utf-8")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument(
        "action",
        choices=[
            "build",
            "ingest",
            "compare",
            "final",
            "build-pw",
            "ingest-pw",
            "compare-pw",
            "build-fetch",
        ],
    )
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--run", choices=RUNS, default="r1", help="build, ingest, compare")
    ap.add_argument("--zip", type=Path, help="default: data/colab_results/t1<run>_<id>.zip")
    ap.add_argument("--platform", choices=["colab", "kaggle"], default="colab", help="build only")
    args = ap.parse_args(argv)
    if args.action == "build":
        print(f"built {build(args.run_id, platform=args.platform, run=args.run)}")
    elif args.action == "build-fetch":
        print(f"built {build_fetch(args.run_id)}")
    elif args.action == "final":
        print(json.dumps(final(args.run_id), indent=2))
    elif args.action == "build-pw":
        print(f"built {build_pw(args.run_id)}")
    elif args.action == "ingest-pw":
        print(json.dumps(ingest_pw(args.run_id, args.zip), indent=2))
    elif args.action == "compare-pw":
        print(json.dumps(compare_pw(args.run_id), indent=2))
    elif args.action == "ingest":
        print(json.dumps(ingest(args.run_id, args.zip, args.run), indent=2))
    else:
        print(json.dumps(compare(args.run_id, args.run), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
