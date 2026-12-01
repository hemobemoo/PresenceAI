"""AMI training headsets into the owner's Drive cache, on a Colab **CPU** runtime (ADR 0030 §1).
Built by colab_t1.py build-fetch; do not run locally.

Why: in run 20261130-r2 the AMI server answered 503 to Colab's GPU machine for 48 min on the first
file, while it answered other machines at once. This runtime needs no GPU (no GPU quota used)
and can retry for hours. The T1-r2 run takes every pinned headset from the cache before it asks
AMI, so once all 140 are cached its data stage takes minutes.

- Only the 140 pinned training headsets (configs/pins/ami_headsets.json), from the official
  Edinburgh site; each is checked against its pin, stored in MyDrive/presenceai_data/ami_headsets/
  (ADR 0028 §9) and deleted from this machine.
- One file at a time. A refused file is retried a few times (30, 60, 120 s) and then left for the
  next pass, so one throttled file does not hold up the others. Passes repeat, 5 min apart,
  until every file is cached or the time limit is near.
- Resumable: a file already in the cache that matches its pin is skipped.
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

LIB = Path("/content/amifetch/lib")
LIB.mkdir(parents=True, exist_ok=True)
for name, b64 in MODULES.items():
    (LIB / name).write_bytes(base64.b64decode(b64))
sys.path.insert(0, str(LIB))

import fetch_public_data as fetch  # noqa: E402

OUT = Path(os.environ.get("P4_OUT", "/content/amifetch/out"))
CACHE = Path(os.environ["P4_CACHE"]) / "ami_headsets" if os.environ.get("P4_CACHE") else None
TMP = Path("/content/amifetch/tmp")
SCRIPT_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
PASS_PAUSE_S = 300
STOP_BEFORE_S = CONFIG["time_limit_s"] - 1800  # leave time for the zip cell


def log(*a):
    print(*a, flush=True)


def cached_ok(name, pin):
    p = CACHE / name
    return p.is_file() and fetch.sha256_of(p) == pin


def one_pass(todo, t0, rec):
    left = []
    for name in todo:
        if time.time() - t0 > STOP_BEFORE_S:
            return left + todo[todo.index(name) :]
        meeting, channel = name.split(".Headset-")[0], name.split(".Headset-")[1].split(".")[0]
        url = CONFIG["url"].format(meeting=meeting, channel=channel)
        dest = TMP / name
        try:
            r = fetch.download(url, dest, CONFIG["pins"][name], cache_dir=CACHE)
            dest.unlink(missing_ok=True)
            if not cached_ok(name, CONFIG["pins"][name]):
                raise RuntimeError("downloaded and verified, but the cache did not keep it")
            rec["cached"].append(name)
            log(f"cached {name} ({r['bytes']} bytes, {r['retries']} retries)")
        except Exception as e:  # left for the next pass; the message holds no secret
            dest.unlink(missing_ok=True)
            rec["refusals"] += 1
            left.append(name)
            log(f"not yet {name}: {type(e).__name__}: {e}")
    return left


def main():
    t0 = time.time()
    fetch.require_colab()
    if CACHE is None:
        raise RuntimeError("Drive cache not mounted (P4_CACHE)")
    CACHE.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    fetch.RETRY_WAITS_S = (30, 60, 120)  # per file; the passes do the long waiting
    pins = CONFIG["pins"]
    rec = {"cached": [], "refusals": 0, "passes": 0}
    todo = [n for n in sorted(pins) if not cached_ok(n, pins[n])]
    already = len(pins) - len(todo)
    log(f"{len(pins)} headsets: {already} already cached, {len(todo)} to fetch")
    while todo and time.time() - t0 < STOP_BEFORE_S:
        if rec["passes"]:
            log(f"pass {rec['passes']} left {len(todo)}; next pass in {PASS_PAUSE_S} s")
            time.sleep(PASS_PAUSE_S)
        rec["passes"] += 1
        todo = one_pass(todo, t0, rec)
    return {
        "run_id": BUILD["run_id"],
        "build": BUILD,
        "script_sha256": SCRIPT_SHA,
        "python": sys.version,
        "platform": platform.platform(),
        "status": "ok" if not todo else "incomplete",
        "headsets": len(pins),
        "already_cached": already,
        "cached_now": len(rec["cached"]),
        "missing": todo,
        "refusals": rec["refusals"],
        "passes": rec["passes"],
        "elapsed_s": round(time.time() - t0, 1),
    }


if __name__ == "__main__":
    try:
        info = main()
    except Exception:
        info = {"run_id": BUILD["run_id"], "status": "error", "error": traceback.format_exc()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run_info.json").write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", "utf-8")
    print("AMI FETCH DONE: status=" + info["status"], f"missing={len(info.get('missing', []))}")
    sys.exit(0 if info["status"] == "ok" else 1)
