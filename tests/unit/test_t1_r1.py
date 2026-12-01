"""T1-r1 (PR-4, ADR 0029): chunk planner, dev pick, pass rule, paired bootstrap, build, ingest,
compare. No model, GPU, network or corpus data: fakes only."""

from __future__ import annotations

import ast
import base64
import importlib.util
import itertools
import json
import shutil
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
import yaml

REPO = Path(__file__).resolve().parents[2]
T1 = REPO / "training" / "t1_whisper_verbatim"
sys.path.insert(0, str(T1))
sys.path.insert(0, str(REPO / "training"))


def _load(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    mod: ModuleType = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


chunks: Any = _load("chunks", T1 / "chunks.py")
t1pick: Any = _load("t1pick", T1 / "t1pick.py")
sc: Any = _load("e3score", T1 / "e3score.py")
ct1: Any = _load("colab_t1", T1 / "colab_t1.py")

TR = yaml.safe_load((REPO / "configs" / "training.yaml").read_text(encoding="utf-8"))["t1"]
EV = yaml.safe_load((REPO / "configs" / "evaluation.yaml").read_text(encoding="utf-8"))


# --- ADR 0029 §1-2, §5, §9: the owner's values ----------------------------------------------


def test_r1_settings_are_the_owners_q1_values():
    r1 = TR["r1"]
    assert r1["lora"] == {
        "r": 64,
        "alpha": 64,
        "dropout": 0.0,
        "target_modules": ["q_proj", "v_proj"],
        "bias": "none",
    }
    o = r1["optimiser"]
    assert (o["learning_rate"], o["lr_scheduler"], o["warmup_steps"]) == (1e-4, "linear", 50)
    assert r1["batch"] == {"per_device": 8, "gradient_accumulation": 2}
    assert (r1["precision"], r1["epochs"], r1["seed"]) == ("fp16", 3, 20261128)
    assert r1["data"] == ["disfluencyspeech_train"]  # r1: DisfluencySpeech only


def test_pick_rule_and_publish_repo_are_the_owners_q2_q3():
    p = TR["pick"]
    assert p["sets"] == ["disfluencyspeech_validation", "ami_dev"]  # dev only, never test
    assert (p["score"], p["tie_within"], p["tie_break"]) == (
        "mean_filler_f1",
        0.005,
        "lower_mean_wer",
    )
    assert TR["publish"]["repo"] == "Heemo-Beemo/presenceai-whisper-small-verbatim"
    assert TR["publish"]["token_env"] == "HF_TOKEN"  # noqa: S105 (a variable name)


def test_adr_0029_is_accepted_and_names_the_rules():
    text = (REPO / "docs" / "adr" / "0029-t1-r1.md").read_text(encoding="utf-8")
    assert "Status: **accepted** (owner, 2026-11-30" in text
    assert "never by re-running r1 after its test numbers are seen" in text
    assert "the line is not moved" in text


# --- chunk planner (ADR 0028 §12 as amended 2026-11-29, ADR 0029 §8) ----------------------


def _check_cover(plan, duration, max_s=30.0, min_s=1.0):
    parts = sorted(plan.chunks + plan.skipped)
    assert parts[0][0] == pytest.approx(0.0) and parts[-1][1] == pytest.approx(duration)
    for (_, e), (s, _) in itertools.pairwise(parts):
        assert s == pytest.approx(e)  # contiguous: only the reported skipped parts are not decoded
    assert all(e - s <= max_s + 1e-9 and e > s for s, e in plan.chunks)
    assert all(e - s < min_s for s, e in plan.skipped)


def test_chunks_join_regions_up_to_30_s_and_cut_in_the_middle_of_the_pause():
    regs = [(1.0, 10.0), (12.0, 20.0), (40.0, 50.0)]
    plan = chunks.plan_chunks(regs, 60.0)
    _check_cover(plan, 60.0)
    assert len(plan.chunks) == 2 and plan.skipped == []
    assert plan.chunks[0][1] == pytest.approx(30.0)  # middle of the 20-40 s pause
    assert plan.chunks[0][0] <= 1.0 and plan.chunks[1][0] <= 40.0


def test_a_long_pause_nobody_can_take_is_decoded_in_equal_parts():
    regs = [(0.0, 25.0), (100.0, 125.0)]
    plan = chunks.plan_chunks(regs, 125.0)
    _check_cover(plan, 125.0)
    assert plan.chunks[0] == (0.0, 30.0)  # 5 s of slack, all to the right (none needed on the left)
    middle = [c for c in plan.chunks if c[0] >= 30.0 and c[1] <= 95.0]
    assert len(middle) == 3 and {round(e - s, 6) for s, e in middle} == {21.666667}


def test_a_region_over_30_s_is_cut_into_equal_parts():
    plan = chunks.plan_chunks([(0.0, 70.0)], 70.0)
    _check_cover(plan, 70.0)
    assert [(round(s, 6), round(e, 6)) for s, e in plan.chunks] == [
        (0.0, 23.333333),
        (23.333333, 46.666667),
        (46.666667, 70.0),
    ]


def test_leftover_speech_makes_no_sliver():
    """The run-r1 case: a region a few ms over 30 s gave an 8 ms chunk (cut every 30 s)."""
    plan = chunks.plan_chunks([(52.856, 82.88)], 112.0)
    _check_cover(plan, 112.0)
    assert min(e - s for s, e in plan.chunks) > 14.0 and plan.skipped == []


def test_leftover_pause_goes_to_the_side_that_has_room():
    """The run-r1 case: B is full (30 s of speech), so A takes the whole pause, not half of it."""
    regs = [(0.0, 27.5), (27.74, 57.74)]
    plan = chunks.plan_chunks(regs, 57.74)
    _check_cover(plan, 57.74)
    assert plan.chunks == [(0.0, 27.74), (27.74, 57.74)] and plan.skipped == []


def test_an_unclaimed_pause_part_under_1_s_is_skipped_and_reported():
    regs = [(0.0, 30.0), (30.24, 60.24)]  # both sides full
    plan = chunks.plan_chunks(regs, 60.24)
    _check_cover(plan, 60.24)
    assert plan.chunks == [(0.0, 30.0), (30.24, 60.24)]
    assert plan.skipped == [(30.0, 30.24)]
    assert chunks.events_in(plan.skipped, [(30.1, 30.4), (29.0, 29.9), (31.0, 31.5)]) == 1


def test_an_unclaimed_pause_part_of_1_s_or_more_is_decoded():
    regs = [(0.0, 30.0), (31.5, 61.5)]
    plan = chunks.plan_chunks(regs, 61.5)
    _check_cover(plan, 61.5)
    assert plan.chunks == [(0.0, 30.0), (30.0, 31.5), (31.5, 61.5)] and plan.skipped == []


def test_no_speech_still_covers_the_recording():
    plan = chunks.plan_chunks([], 65.0)
    _check_cover(plan, 65.0)
    assert len(plan.chunks) == 3 and plan.skipped == []
    assert chunks.plan_chunks([], 0.0) == ([], [])
    assert chunks.plan_chunks([], 0.5) == ([], [(0.0, 0.5)])


def test_every_region_lies_inside_one_chunk():
    regs = [(0.5, 3.0), (3.2, 9.0), (9.1, 29.0), (31.0, 33.0), (33.5, 61.0), (70.0, 71.0)]
    plan = chunks.plan_chunks(regs, 80.0)
    _check_cover(plan, 80.0)
    for s, e in regs:
        if e - s <= 30.0:
            assert any(a <= s and e <= b + 1e-9 for a, b in plan.chunks), (s, e)


def test_minimum_chunk_length_on_random_vad_output():
    """With the app's VAD (speech >= 0.25 s, pauses >= 0.1 s) no decoded chunk is shorter than
    0.25 s, so none is near the 10 ms that broke faster-whisper; skipped parts hold no speech."""
    import random

    rng = random.Random(20261129)  # noqa: S311 (test data, not security)
    for _ in range(400):
        t, regs = rng.uniform(0.0, 3.0), []
        for _ in range(rng.randint(0, 60)):
            s = t + rng.choice([rng.uniform(0.1, 0.4), rng.uniform(0.1, 3.0), rng.uniform(5, 40)])
            e = s + rng.choice(
                [rng.uniform(0.25, 2.0), rng.uniform(2.0, 29.0), rng.uniform(29, 75)]
            )
            regs.append((s, e))
            t = e
        duration = t + rng.uniform(0.0, 5.0)
        plan = chunks.plan_chunks(regs, duration)
        if duration <= 0:
            continue
        _check_cover(plan, duration)
        assert all(e - s >= 0.25 - 1e-9 for s, e in plan.chunks)
        assert not any(s < b and e > a for a, b in plan.skipped for s, e in regs)
        for s, e in regs:
            if e - s <= 30.0:
                assert any(a <= s + 1e-9 and e <= b + 1e-9 for a, b in plan.chunks), (s, e)


# --- dev pick (ADR 0029 §5) -----------------------------------------------------------------


def _cand(epoch, f_ds, f_ami, w_ds, w_ami):
    return {
        "epoch": epoch,
        "f1": {"disfluencyspeech_validation": f_ds, "ami_dev": f_ami},
        "wer": {"disfluencyspeech_validation": w_ds, "ami_dev": w_ami},
    }


def test_pick_takes_the_highest_mean_f1():
    r = t1pick.pick([_cand(1, 0.6, 0.6, 9, 9), _cand(2, 0.9, 0.5, 9, 9)], 0.005)
    assert r["picked_epoch"] == 2 and r["tied_epochs"] == [2]


def test_pick_tie_goes_to_lower_mean_wer_over_both_sets_then_earlier_epoch():
    # means 0.700 and 0.704: a tie; epoch 2 has the lower mean WER (DS-val alone would say 1)
    cands = [_cand(1, 0.7, 0.7, 5.0, 20.0), _cand(2, 0.708, 0.7, 6.0, 15.0)]
    assert t1pick.pick(cands, 0.005)["picked_epoch"] == 2
    same = [_cand(1, 0.7, 0.7, 10, 10), _cand(3, 0.7, 0.7, 10, 10)]
    assert t1pick.pick(same, 0.005)["picked_epoch"] == 1
    far = [_cand(1, 0.7, 0.7, 1, 1), _cand(2, 0.71, 0.71, 50, 50)]  # 0.01 apart: no tie
    assert t1pick.pick(far, 0.005)["picked_epoch"] == 2


def test_pick_refuses_a_missing_value():
    with pytest.raises(ValueError):
        t1pick.pick([_cand(1, None, 0.5, 1, 1)], 0.005)


# --- pass rule (ADR 0026 §4) and paired bootstrap -------------------------------------------


def _m(ami_f1, ami_p, pf_f1, pf_p, rep, wer):
    return {
        "ami_test": {"f1": ami_f1, "precision": ami_p, "repetitions_kept": {"recall": rep}},
        "podcastfillers_test": {"f1": pf_f1, "precision": pf_p},
        "librispeech_test_clean": {"wer": wer},
    }


B5_BASE = _m(0.079, 0.84, 0.031, 0.78, 0.171, 3.89)
B5_PROMPT = _m(0.815, 0.91, 0.038, 0.81, 0.468, 4.06)


def test_pass_rule_passes_only_if_every_condition_holds():
    good = _m(0.85, 0.90, 0.20, 0.80, 0.50, 4.2)
    assert t1pick.pass_rule(good, B5_BASE, B5_PROMPT)["passed"]
    at_line = _m(0.815, 0.90, 0.20, 0.80, 0.50, 4.2)  # equal to base + prompt is not "above"
    r = t1pick.pass_rule(at_line, B5_BASE, B5_PROMPT)
    assert not r["passed"]
    failed = [c["name"] for c in r["conditions"] if not c["met"]]
    assert failed == ["f1_above_base_initial_prompt_ami_test"]
    worse_wer = _m(0.85, 0.90, 0.20, 0.80, 0.50, 4.9)
    assert not t1pick.pass_rule(worse_wer, B5_BASE, B5_PROMPT)["passed"]
    low_p = _m(0.85, 0.81, 0.20, 0.80, 0.50, 4.2)  # 0.84 - 0.02 = 0.82 > 0.81
    assert not t1pick.pass_rule(low_p, B5_BASE, B5_PROMPT)["passed"]


def test_paired_bootstrap_resamples_the_same_units():
    a = {"m1": sc.Counts(5, 1, 1), "m2": sc.Counts(3, 0, 2)}
    assert sc.paired_bootstrap(a, a, sc.f1_of, 200, 1) == (0.0, 0.0)
    b = {"m1": sc.Counts(1, 1, 5), "m2": sc.Counts(0, 0, 5)}
    lo, hi = sc.paired_bootstrap(a, b, sc.f1_of, 200, 1)
    assert lo is not None and hi is not None and 0 < lo <= hi
    with pytest.raises(ValueError):
        sc.paired_bootstrap(a, {"m1": sc.Counts()}, sc.f1_of, 10, 1)


# --- build, ingest, compare -----------------------------------------------------------------


def _between(body: str, start: str) -> str:
    return body.split(start, 1)[1].split('""")', 1)[0]


def test_build_embeds_the_e3_script_and_orders_the_stages(tmp_path):
    nb = json.loads(ct1.build("t", tmp_path).read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    body = (tmp_path / "t1_run.py").read_text(encoding="utf-8")
    ast.parse(body)
    src = "".join(cells)
    assert "'T4' in gpu" in src and "MyDrive/presenceai_p4/t1r1_t/t1r1" in src
    setup = next(c for c in cells if "pip install" in c)
    assert "unsloth==2026.11.12 unsloth_zoo==2026.11.12" in setup
    assert setup.index("unsloth==") < setup.index("faster-whisper==")
    assert "userdata.get('HF_TOKEN')" in src and "DELETE_RUNTIME = False" in cells[-1]
    mods = json.loads(_between(body, 'MODULES = json.loads(r"""'))
    assert set(mods) == {
        "e3_run.py",
        "t1train.py",
        "t1merge.py",
        "chunks.py",
        "t1pick.py",
        "perwindow.py",
        "prepare_data.py",
        "audioclip.py",
    }
    e3body = base64.b64decode(mods["e3_run.py"]).decode("utf-8")
    ast.parse(e3body)
    assert "def convert(src, dst)" in e3body and 'f"units/{cond}.json"' in e3body
    cfg = json.loads(_between(body, 'CONFIG = json.loads(r"""'))
    assert cfg["training"]["t1"] == TR and cfg["e3"]["per_window"] == EV["e3"]["per_window"]
    vad = yaml.safe_load((REPO / "configs" / "default.yaml").read_text(encoding="utf-8"))
    assert cfg["app_vad"] == vad["speech"]["vad"]  # the app's Silero settings (ADR 0028 §12)
    run = body.split("def main():", 1)[1]  # the calls, in the order main makes them
    order = [
        run.index(s)
        for s in (
            "e3.stage_ds_check()",
            "e3.stage_model(keep_source=True)",
            "stage_train()",
            "stage_dev_data()",
            "stage_pick()",
            "stage_publish(epoch)",
            "stage_load_check(epoch)",
            "e3.stage_data()",  # test data only after the pick is written
            'e3.stage_asr("t1"',
            "stage_per_window(t1_model)",
        )
    ]
    assert order == sorted(order)
    assert ".private:" in body  # nothing is uploaded to a public repo
    assert "print(tok" not in body and "log(tok" not in body


def test_ingest_keeps_text_out_of_git(tmp_path, monkeypatch):
    ci = sys.modules["colab_ingest"]
    root = tmp_path / "build" / "t1r1"
    files = {
        "hyps/t1.jsonl": b"{}",
        "hyps/pick_epoch_1.jsonl": b"{}",
        "items/ami_dev.json": b"[]",
        "e3_metrics.json": b"{}",
        "units/t1.json": b"{}",
        "pick.json": b"{}",
    }
    for rel, data in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(data)
    (root / "run_info.json").write_text(
        json.dumps({"status": "ok", "sha256": ci.run_info_table(root)})
    )
    z = tmp_path / "t1r1_t.zip"
    shutil.make_archive(str(z.with_suffix("")), "zip", tmp_path / "build", "t1r1")
    monkeypatch.setattr(ct1, "RESULTS", tmp_path / "res")
    monkeypatch.setattr(ct1, "DATA", tmp_path / "data")
    assert ct1.ingest("t", z)["status"] == "ok"
    assert (tmp_path / "data" / "t" / "hyps" / "pick_epoch_1.jsonl").is_file()
    assert (tmp_path / "data" / "t" / "items" / "ami_dev.json").is_file()
    assert (tmp_path / "res" / "r1_t" / "units" / "t1.json").is_file()


def _write_run(tmp_path, monkeypatch, t1_items_same=True):
    """A tiny b5 and T1 run on disk (fake numbers, two meetings, one episode)."""
    b5r, b5d = tmp_path / "b5res", tmp_path / "b5data"
    res, data = tmp_path / "res" / "r1_t", tmp_path / "data" / "t"
    ami = [
        {"id": "a", "meeting": "M1", "deciding": True, "text": "um yes", "repetitions": []},
        {"id": "b", "meeting": "M2", "deciding": True, "text": "uh no", "repetitions": []},
    ]
    events = {"E": [[1.0, 1.2]]}
    for d in (b5d / "items", data / "items"):
        d.mkdir(parents=True)
        (d / "ami_test.json").write_text(json.dumps(ami))
        (d / "podcastfillers_test_events.json").write_text(json.dumps(events))
    if not t1_items_same:
        (data / "items" / "ami_test.json").write_text(json.dumps(ami[:1]))
    (b5d / "hyps").mkdir()
    rows = {
        "base": [("a", "yes"), ("b", "no")],
        "base_initial_prompt": [("a", "um yes"), ("b", "uh no")],
    }
    for cond, hs in rows.items():
        lines = [json.dumps({"dataset": "ami", "id": i, "text": t, "words": []}) for i, t in hs]
        lines.append(json.dumps({"dataset": "podcastfillers", "id": "E", "text": "", "words": []}))
        (b5d / "hyps" / f"{cond}.jsonl").write_text("\n".join(lines) + "\n")
    b5r.mkdir()
    met = {
        "base": {**_m(0.0, 0.0, 0.0, 0.0, 0.2, 4.0)},
        "base_initial_prompt": {**_m(1.0, 1.0, 0.0, 0.0, 0.3, 4.1)},
    }
    met["base"]["ami_test"] |= {"tp": 0, "fp": 0, "fn": 2}
    met["base"]["podcastfillers_test"] |= {"tp": 0, "fp": 0, "fn": 1}
    met["base_initial_prompt"]["ami_test"] |= {"tp": 2, "fp": 0, "fn": 0}
    met["base_initial_prompt"]["podcastfillers_test"] |= {"tp": 0, "fp": 0, "fn": 1}
    (b5r / "e3_metrics.json").write_text(json.dumps(met))
    (res / "units").mkdir(parents=True)
    (res / "e3_metrics.json").write_text(json.dumps({"t1": _m(1.0, 1.0, 1.0, 1.0, 0.4, 4.2)}))
    units = {
        "ami_test": {"M1": [1, 0, 0], "M2": [1, 0, 0]},
        "podcastfillers_test": {"E": [1, 0, 0]},
    }
    (res / "units" / "t1.json").write_text(json.dumps(units))
    for name, val in (
        ("B5_RESULTS", b5r),
        ("B5_DATA", b5d),
        ("RESULTS", tmp_path / "res"),
        ("DATA", tmp_path / "data"),
    ):
        monkeypatch.setattr(ct1, name, val)
    return res


def test_compare_recomputes_base_and_applies_the_pass_rule(tmp_path, monkeypatch):
    res = _write_run(tmp_path, monkeypatch)
    out = ct1.compare("t")
    names = {c["name"]: c["met"] for c in out["pass_rule"]["conditions"]}
    assert names["f1_above_base_initial_prompt_ami_test"] is False  # 1.0 is not above 1.0
    assert out["pass_rule"]["passed"] is False
    assert "t1_minus_base_ami_test" in out["paired_bootstrap_95"]
    assert (res / "pass_rule.json").is_file()


def test_compare_refuses_items_that_differ_from_b5(tmp_path, monkeypatch):
    _write_run(tmp_path, monkeypatch, t1_items_same=False)
    with pytest.raises(ValueError, match="like for like"):
        ct1.compare("t")


# --- merge (ADR 0029 §3) --------------------------------------------------------------------

t1merge: Any = _load("t1merge", T1 / "t1merge.py")


def test_merge_adds_scaled_lora_to_the_targets_and_keeps_every_other_tensor():
    import numpy as np

    rng = np.random.default_rng(0)
    q = "model.encoder.layers.0.self_attn.q_proj"
    base = {
        f"{q}.weight": rng.standard_normal((4, 3)).astype(np.float32),
        f"{q}.bias": np.zeros(4, np.float32),
        "model.encoder.layers.0.self_attn.k_proj.weight": np.ones((4, 3), np.float32),
    }
    a, b = (
        rng.standard_normal((2, 3)).astype(np.float32),
        rng.standard_normal((4, 2)).astype(np.float32),
    )
    adapter = {f"base_model.model.{q}.lora_A.weight": a, f"base_model.model.{q}.lora_B.weight": b}
    targets = ["q_proj", "v_proj"]
    cfg = {"r": 2, "lora_alpha": 4, "target_modules": ["v_proj", "q_proj"]}
    scaling = t1merge.check_config(cfg, 2, 4, targets)
    merged, changed = t1merge.merge(base, adapter, scaling, ["q_proj", "v_proj"])
    assert scaling == 2.0 and changed == [f"{q}.weight"]
    assert set(merged) == set(base)  # the base's names, so the app's converter sees the app's model
    np.testing.assert_allclose(merged[f"{q}.weight"], base[f"{q}.weight"] + 2.0 * b @ a, rtol=1e-6)
    assert merged[f"{q}.bias"] is base[f"{q}.bias"]
    assert all(v.dtype == np.float32 for v in merged.values())


def test_merge_refuses_anything_but_the_runs_plain_lora():
    import numpy as np

    with pytest.raises(ValueError, match="r/alpha"):
        t1merge.check_config({"r": 8, "lora_alpha": 64}, 64, 64, ["q_proj", "v_proj"])
    with pytest.raises(ValueError, match="use_dora"):
        t1merge.check_config({"r": 64, "lora_alpha": 64, "use_dora": True}, 64, 64, ["q_proj"])
    k = "model.decoder.layers.0.fc1"
    base = {f"{k}.weight": np.zeros((2, 2), np.float32)}
    ad = {
        f"{k}.lora_A.weight": np.zeros((1, 2), np.float32),
        f"{k}.lora_B.weight": np.zeros((2, 1), np.float32),
    }
    with pytest.raises(ValueError, match="not a target module"):
        t1merge.merge(base, ad, 1.0, ["q_proj", "v_proj"])
    with pytest.raises(ValueError, match="no LoRA weights"):
        t1merge.merge(base, {}, 1.0, ["q_proj"])


# --- Kaggle (owner 2026-11-28, ADR 0029 §11) ------------------------------------------------


def test_kaggle_build_runs_the_same_script_and_keeps_everything_in_the_output(tmp_path):
    import hashlib

    ci = sys.modules["colab_ingest"]
    nb = json.loads(ct1.build("t", tmp_path / "k", platform="kaggle").read_text(encoding="utf-8"))
    ct1.build("t", tmp_path / "c")
    kbody = (tmp_path / "k" / "t1_run.py").read_bytes()
    assert kbody == (tmp_path / "c" / "t1_run.py").read_bytes()  # same script, same SHA-256
    sha = hashlib.sha256(kbody).hexdigest()
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    src = "".join(cells)
    assert "google.colab" not in src and "drive.mount" not in src
    assert "UserSecretsClient().get_secret('HF_TOKEN')" in src
    assert cells[0].index("CUDA_VISIBLE_DEVICES'] = '0'") >= 0  # one GPU, set first
    assert "P4_OUT'] = '/kaggle/working/t1r1'" in cells[0]
    assert "P4_WORKD'] = '/kaggle/working/work'" in cells[0]  # outside the zipped folder
    assert "P4_CACHE'] = '/kaggle/working/presenceai_data'" in cells[0]
    assert f"== {sha!r}" in cells[1]  # resume only results of this same build
    assert "'/kaggle/input/**/presenceai_data'" in cells[1]
    assert f"!timeout {ct1.TIMEOUT_S} python /kaggle/working/t1_run.py" in src
    assert "make_archive('/kaggle/working/t1r1_t', 'zip', '/kaggle/working', 't1r1')" in cells[-1]
    assert ci.KAGGLE_WORKING == "/kaggle/working"
    with pytest.raises(ValueError):
        ct1.build("t", tmp_path / "x", platform="laptop")


def test_cloud_guard_accepts_colab_or_kaggle_only(monkeypatch):
    fetch = _load("fetch_public_data", REPO / "scripts" / "fetch_public_data.py")
    with pytest.raises(fetch.NotOnColabError):
        fetch.require_cloud({})
    with pytest.raises(fetch.NotOnColabError):  # the variable alone is not enough
        fetch.require_cloud({"KAGGLE_KERNEL_RUN_TYPE": "Batch"}) if not Path(
            "/kaggle/working"
        ).is_dir() else fetch.require_cloud({})
    monkeypatch.setattr(fetch.Path, "is_dir", lambda self: True)
    fetch.require_cloud({"KAGGLE_KERNEL_RUN_TYPE": "Batch"})
    fetch.require_cloud({"COLAB_RELEASE_TAG": "x"})


# --- per-window-only run (ADR 0028 §12 as amended 2026-11-29, ADR 0029 §14) -----------------


def test_pw_build_reads_the_published_t1_and_never_trains_or_uploads(tmp_path):
    nb = json.loads(ct1.build_pw("t", tmp_path).read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    body = (tmp_path / "pw_run.py").read_text(encoding="utf-8")
    ast.parse(body)
    src = "".join(cells)
    assert "'T4' in gpu" in src and "MyDrive/presenceai_p4/t1r1pw_t/t1r1pw" in src
    assert "presenceai_data" in src and "userdata.get('HF_TOKEN')" in src
    assert "unsloth" not in src  # no training environment
    mods = json.loads(_between(body, 'MODULES = json.loads(r"""'))
    assert set(mods) == {"e3_run.py", "chunks.py", "perwindow.py"}
    cfg = json.loads(_between(body, 'CONFIG = json.loads(r"""'))
    info = json.loads(
        (ct1.RESULTS / "r1_20261128-r1" / "run_info.json").read_text(encoding="utf-8")
    )
    assert cfg["published"] == info["published"]  # commit and hashes recorded at upload
    assert cfg["published"]["commit"].startswith("838c0cd")
    assert cfg["e3"]["per_window"] == EV["e3"]["per_window"] and cfg["ct2_folder"] == "ct2-int8"
    for banned in ("upload_folder", "stage_train", "stage_pick", "e3.stage_data()", "print(tok"):
        assert banned not in body, banned
    run = body.split("def main():", 1)[1]
    order = [
        run.index(s)
        for s in ("e3.stage_model()", "stage_t1_model()", "stage_pf_data()", "perwindow.run(")
    ]
    assert order == sorted(order)
    assert 'raise ValueError(f"{rel} differs from the hash recorded at upload")' in body


class _FakeE3:
    """The e3_run names perwindow.run uses, on a dict instead of Drive."""

    def __init__(self, events):
        self.files: dict[str, Any] = {"items/podcastfillers_test_events.json": events}
        self.WORK = Path("/nowhere")
        self.sc = sc
        self.E3 = EV["e3"]
        self.decoded: list[tuple[str, float]] = []

    def read_json(self, rel):
        return json.loads(json.dumps(self.files[rel])) if rel in self.files else None

    def write_json(self, rel, data):
        self.files[rel] = json.loads(json.dumps(data))

    def read_jsonl(self, rel):
        return list(self.files.get(rel, []))

    def append_jsonl(self, rel, row):
        self.files.setdefault(rel, []).append(json.loads(json.dumps(row)))

    def decode_audio(self, path):
        import numpy as np

        return np.zeros(int(62.0 * 16000), dtype="float32")

    def transcribe(self, model, audio, how):
        self.decoded.append((how, round(len(audio) / 16000, 2)))
        return "um", [("um", 0.1, 0.3)]

    def log(self, *a):
        pass

    def summarise(self, units, b, unit, deciding):
        tot = sum(units.values(), start=sc.Counts())
        return {**sc.prf(tot), "units": len(units), "bootstrap_unit": unit, "deciding": deciding}

    def counts_table(self, units):
        return {k: [c.tp, c.fp, c.fn] for k, c in sorted(units.items())}


def test_perwindow_uses_one_plan_for_both_conditions_and_reports_skipped_parts(monkeypatch):
    pw: Any = _load("perwindow", T1 / "colab" / "perwindow.py")
    regs = [(0.0, 30.0), (30.24, 60.24)]  # both full: 0.24 s unclaimed, then a 1.76 s tail
    monkeypatch.setattr(pw, "vad_regions", lambda audio, vad: regs)
    events = {"ep1": [[30.1, 30.3], [0.1, 0.3], [45.0, 45.2]]}
    e3 = _FakeE3(events)
    models = {
        "base_initial_prompt_per_window": ("b", "base_initial_prompt"),
        "t1_per_window": ("t", "t1"),
    }
    out = pw.run(e3, chunks, models, {}, EV["e3"]["per_window"])
    plan = e3.files["items/pf_chunks.json"]["ep1"]
    assert plan["skipped"] == [[30.0, 30.24]]
    lens = [round(e - s, 2) for s, e in plan["chunks"]]
    assert lens == [30.0, 30.0, 1.76]
    for how in ("base_initial_prompt", "t1"):  # the same chunks for both rows
        assert [x for h, x in e3.decoded if h == how] == lens
    rep = out["skipped_pause_parts"]
    assert rep["per_episode"]["ep1"] == {
        "parts": 1,
        "seconds": 0.24,
        "uh_um_events_overlapping": 1,
        "uh_um_events": 3,
    }
    assert set(out) >= {"base_initial_prompt_per_window", "t1_per_window", "plan"}
    n = len(e3.decoded)
    pw.run(e3, chunks, models, {}, EV["e3"]["per_window"])  # a rerun decodes nothing again
    assert len(e3.decoded) == n


def test_perwindow_stops_before_decoding_a_sub_frame_chunk(monkeypatch):
    pw: Any = _load("perwindow", T1 / "colab" / "perwindow.py")
    monkeypatch.setattr(pw, "vad_regions", lambda audio, vad: [(0.0, 10.0)])
    monkeypatch.setattr(
        chunks, "plan_chunks", lambda *a: chunks.ChunkPlan([(0.0, 0.008), (0.008, 62.0)], [])
    )
    e3 = _FakeE3({"ep1": []})
    with pytest.raises(ValueError, match=r"under 0.1 s"):
        pw.run(e3, chunks, {"t1_per_window": ("t", "t1")}, {}, EV["e3"]["per_window"])
    assert e3.decoded == []


# --- T1-r2, pick across runs, ship gate (ADR 0030) -------------------------------------------


def test_r2_is_r1_with_ami_added_and_nothing_else():
    r1, r2 = TR["r1"], TR["r2"]
    assert r2["data"] == ["disfluencyspeech_train", "ami_train_manifest"]
    assert {k: v for k, v in r2.items() if k != "data"} == {
        k: v for k, v in r1.items() if k != "data"
    }  # owner Q1: only the data changes
    assert TR["final"]["pool"] == "run_picks" and TR["final"]["ship_gate"] == "adr_0026_s4"
    assert TR["publish"]["tags"] == {"r1": "t1-r1", "r2": "t1-r2"}
    assert TR["publish"]["published"]["r1"].startswith("838c0cd")


def test_adr_0030_is_proposed_and_fixes_the_ship_gate():
    text = (REPO / "docs" / "adr" / "0030-t1-r2-and-ship-gate.md").read_text(encoding="utf-8")
    assert "Status: **proposed**" in text
    assert "**The dev pick (§3) ships only if it passes ADR 0026 §4.**" in text
    assert "**the app stays on base whisper-small**" in text
    assert "**ship gate**" in text and "future work" in text  # r3 turbo (owner Q3)
    assert "only each run's own pick" in text  # owner Q5


def _dev(run, f_ds, f_ami, w_ds, w_ami):
    return {
        "run": run,
        "f1": {"disfluencyspeech_validation": f_ds, "ami_dev": f_ami},
        "wer": {"disfluencyspeech_validation": w_ds, "ami_dev": w_ami},
    }


def test_pick_across_runs_uses_the_same_rule_and_a_full_tie_goes_to_the_earlier_run():
    best = t1pick.pick_across_runs([_dev("r1", 0.98, 0.87, 3, 15), _dev("r2", 0.98, 0.90, 3, 15)],
                                   0.005)  # fmt: skip
    assert best["picked_run"] == "r2"
    tie = [_dev("r1", 0.98, 0.870, 3, 15), _dev("r2", 0.98, 0.874, 2, 10)]  # within 0.005
    assert t1pick.pick_across_runs(tie, 0.005)["picked_run"] == "r2"  # lower mean WER
    same = [_dev("r1", 0.9, 0.9, 5, 5), _dev("r2", 0.9, 0.9, 5, 5)]
    assert t1pick.pick_across_runs(same, 0.005)["picked_run"] == "r1"


def test_ship_gate_ships_only_a_model_that_passes():
    runs = ["r1", "r2"]
    assert t1pick.ship_gate("r2", runs, {"r1": True, "r2": True}) == "r2"
    assert t1pick.ship_gate("r2", runs, {"r1": True, "r2": False}) == "r1"  # the other run's pick
    assert t1pick.ship_gate("r1", runs, {"r1": False, "r2": True}) == "r2"
    assert t1pick.ship_gate("r2", runs, {"r1": False, "r2": False}) is None  # stays on base


def test_r2_build_trains_on_the_pinned_manifest_and_embeds_pw1s_plan(tmp_path, monkeypatch):
    plan = {"ep1": {"chunks": [[0.0, 12.5]], "skipped": [], "regions": 1, "duration_s": 12.5}}
    (tmp_path / "plan.json").write_text(json.dumps(plan), encoding="utf-8")
    monkeypatch.setattr(ct1, "PW1_PLAN", tmp_path / "plan.json")
    nb_path = ct1.build("t", tmp_path / "b", run="r2")
    assert nb_path.name == "T1R2_t.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    src = "".join("".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code")
    assert "MyDrive/presenceai_p4/t1r2_t/t1r2" in src and "presenceai_data" in src
    body = (tmp_path / "b" / "t1_run.py").read_text(encoding="utf-8")
    ast.parse(body)
    cfg = json.loads(_between(body, 'CONFIG = json.loads(r"""'))
    assert cfg["run_name"] == "r2" and cfg["pf_chunks"] == plan
    for needed in (
        "prepare_data.build(e3.ami_root(), e3.CONFIG, out)",
        'pinned = e3.T1["ami"]["manifest_sha256"]',
        "raise ManifestChangedError",
        'info["status"] = "manifest_changed"',
        'raise ValueError(f"AMI training headset {name} has no pin")',
        "tag_commits(api, info.oid)",
        'models = {"t1_per_window": (t1_model, "t1")}',
        "need += [Path(f) for f in train_files()]",  # the AMI clips too, before training
    ):
        assert needed in body, needed
    with pytest.raises(ValueError):
        ct1.build("t", tmp_path / "x", run="r3")  # not run (owner Q3)


def _final_fixture(tmp_path, monkeypatch, passed, dev_same=True):
    monkeypatch.setattr(ct1, "RESULTS", tmp_path / "res")
    monkeypatch.setattr(ct1, "DATA", tmp_path / "data")
    scores = {"r1": (0.983, 0.873), "r2": (0.985, 0.890)}
    for run, rid in (("r1", ct1.R1_RUN), ("r2", "t")):
        res = tmp_path / "res" / f"{run}_{rid}"
        res.mkdir(parents=True)
        f_ds, f_ami = scores[run]
        cand = {
            "epoch": 2,
            **{k: v for k, v in _dev(run, f_ds, f_ami, 3, 14).items() if k != "run"},
        }
        (res / "pick.json").write_text(json.dumps({"picked_epoch": 2, "candidates": [cand]}))
        (res / "pass_rule.json").write_text(json.dumps({"pass_rule": {"passed": passed[run]}}))
        pub = {"repo": "r", "commit": run * 20, "files": {"ct2-int8/model.bin": {"sha256": "x"}}}
        (res / "run_info.json").write_text(json.dumps({"published": pub}))
        items = tmp_path / "data" / rid / "items"
        items.mkdir(parents=True)
        same = dev_same or run == "r1"
        (items / "ami_dev.json").write_text("[1]" if same else "[2]")


def test_final_picks_on_dev_then_applies_the_ship_gate(tmp_path, monkeypatch):
    _final_fixture(tmp_path, monkeypatch, {"r1": True, "r2": True})
    out = ct1.final("t")
    assert out["dev_pick"]["picked_run"] == "r2" and out["ships"] == "r2"
    assert out["shipped_model"]["commit"] == "r2" * 20
    assert json.loads((tmp_path / "res" / "final.json").read_text())["ships"] == "r2"


def test_final_falls_back_to_the_passing_run_or_to_base(tmp_path, monkeypatch):
    _final_fixture(tmp_path, monkeypatch, {"r1": True, "r2": False})
    assert ct1.final("t")["ships"] == "r1"
    shutil.rmtree(tmp_path / "res")
    shutil.rmtree(tmp_path / "data")
    _final_fixture(tmp_path, monkeypatch, {"r1": False, "r2": False})
    out = ct1.final("t")
    assert out["ships"] == "base_whisper_small" and out["shipped_model"] is None


def test_final_refuses_different_dev_items(tmp_path, monkeypatch):
    _final_fixture(tmp_path, monkeypatch, {"r1": True, "r2": True}, dev_same=False)
    with pytest.raises(ValueError, match="AMI dev items differ"):
        ct1.final("t")


def test_fetch_build_caches_only_the_pinned_training_headsets_on_a_cpu_runtime(tmp_path):
    nb = json.loads(ct1.build_fetch("t", tmp_path).read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    src = "".join(cells)
    assert "nvidia-smi" not in src and "pip install" not in src and "HF_TOKEN" not in src
    assert nb["metadata"].get("accelerator") is None  # CPU: no GPU quota
    assert "MyDrive/presenceai_data" in src and "MyDrive/presenceai_p4/amifetch_t" in src
    body = (tmp_path / "ami_fetch.py").read_text(encoding="utf-8")
    ast.parse(body)
    cfg = json.loads(_between(body, 'CONFIG = json.loads(r"""'))
    pins = json.loads((REPO / "configs" / "pins" / "ami_headsets.json").read_text("utf-8"))
    assert cfg["pins"] == pins["sha256"] and len(cfg["pins"]) == 140
    assert cfg["url"].startswith("https://groups.inf.ed.ac.uk/ami/")  # official site only
    assert "fetch.require_colab()" in body and 'cached_ok(name, CONFIG["pins"][name])' in body
    mods = json.loads(_between(body, 'MODULES = json.loads(r"""'))
    assert set(mods) == {"fetch_public_data.py"}


def test_ami_clips_are_written_as_flac_and_read_back_exactly():
    """Run 20261130-r2 stopped on the clip write (format given as the subtype)."""
    import io

    import numpy as np
    import soundfile as sf

    audioclip: Any = _load("audioclip", T1 / "audioclip.py")
    t = np.arange(3 * 16000) / 16000
    x = (0.3 * np.sin(2 * np.pi * 220 * t)).astype("float32")
    clip = audioclip.cut(x, 0.5, 2.25)
    data = audioclip.flac_bytes(clip)
    assert data[:4] == b"fLaC"
    y, sr = sf.read(io.BytesIO(data), dtype="float32")
    assert sr == 16000 and len(y) == len(clip) == 28000
    assert np.max(np.abs(y - clip)) < 1e-4  # 16-bit: lossless up to quantisation
    assert len(audioclip.cut(x, 2.5, 3.4)) == 8000  # ends 0.4 s past the file: cut at its end
    with pytest.raises(ValueError):
        audioclip.cut(x, 2.9, 3.6)  # more than 0.5 s past the end of the headset
    with pytest.raises(ValueError):
        audioclip.cut(x, 1.0, 1.0)  # empty
