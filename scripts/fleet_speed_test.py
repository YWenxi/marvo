#!/usr/bin/env python3
"""Small-scale fleet speedup measurement: eval + collection.

Runs after the async solver test frees the GPUs. Two parts, each comparing
the current single-server topology against fleet mode (N independent sglang
servers behind an sglang router — multiplies the per-process mm preprocessing
gate that knees strict multi-turn workloads at ~32 client workers):

  eval:       48-question V* subset, pyvision-only, temp 1.0 n=1,
              A) single dp8 @ 32 workers (the current knee) vs
              B) fleet 4xdp2 @ 64 workers
  collection: 24 images, filter_k 4, pyvision strict,
              A) single dp6 solver @ 24 filter workers vs
              B) fleet 3xdp2 solver @ 48 filter workers

Prints per-arm wall times and the extrapolated full-scale ETAs.
Model: PyVision-Video-7B-SFT-oldlayout for BOTH sides (content irrelevant —
this measures throughput, not quality).

    PYTHONPATH=/root/slime-rzero python3 scripts/fleet_speed_test.py
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

REPO = Path("/root/slime-rzero")
sys.path.insert(0, str(REPO))

from examples.marvo.config import EvalBenchmark  # noqa: E402
from examples.marvo.data.collect import CollectJob, collect  # noqa: E402
from examples.marvo.pipeline.eval_phase import EvalJob, run_eval  # noqa: E402
from examples.marvo.pipeline.serve import ServedModel, cleanup_stale  # noqa: E402

MODEL = "/root/slime-rzero/pretrained_models/PyVision-Video-7B-SFT-oldlayout"
VSTAR_Q = "/root/slime-rzero/datasets/vstar_bench/test_questions.jsonl"
VSTAR_ROOT = "/root/slime-rzero/datasets/vstar_bench"
IMAGES = "/root/slime-rzero/datasets/rzero_train_v0/images.jsonl"
IMAGE_ROOT = "/root/slime-rzero/datasets/rzero_train_v0"
OUT = Path("/root/slime-rzero/checkpoints/fleet_speed_test")
SUBSET = Path("/tmp/vstar_48.jsonl")

SERVE_FLAGS = {
    "mem-fraction-static": 0.75,
    "max-running-requests": 128,
    "chunked-prefill-size": 4096,
    "cuda-graph-max-bs": 64,
}

SOLVER_PORT = 30001
CHAL_PORT = 30002


def banner(msg):
    print(f"\n{'='*20} {msg} {'='*20}", flush=True)


def make_subset():
    if not SUBSET.is_file():
        with open(VSTAR_Q) as f, SUBSET.open("w") as o:
            for line in list(f)[:48]:
                o.write(line)


def eval_arm(tag: str, fleet, workers: int, gpu_list: str = "0,1,2,3,4,5,6,7") -> float:
    banner(f"eval arm {tag}: fleet={fleet} workers={workers}")
    cleanup_stale()
    flags = dict(SERVE_FLAGS)
    if fleet > 1:
        flags["fleet"] = fleet
    server = ServedModel(
        gpu_list=gpu_list, model_path=MODEL, port=SOLVER_PORT,
        serve_flags=flags, pid_file="/tmp/fleet_test_eval.pid",
        log_file=OUT / "logs" / f"eval_{tag}.log",
    )
    t0 = time.time()
    with server:
        job = EvalJob(
            solver_model="qwen2_5_vl", api_url=server.api_url,
            benchmark=EvalBenchmark(name=f"vstar48_{tag}", questions=str(SUBSET),
                                    image_root=VSTAR_ROOT),
            out_dir=str(OUT / "eval" / tag), round_tag=tag,
            n_samples=1, temperature=1.0, repetition_penalty=1.0,
            max_tokens=10240, max_tool_turns=15, modes="pyvision",
            num_workers=workers, save_trace=False, pyvision_strict=True,
        )
        t1 = time.time()
        run_eval(job)
        t2 = time.time()
    print(f"[{tag}] spin-up {t1-t0:.0f}s, eval {t2-t1:.0f}s "
          f"({(t2-t1)/48:.1f}s/question @ {workers} workers)", flush=True)
    return t2 - t1


def collect_arm(tag: str, fleet, filter_workers: int, author_workers: int = 8,
                chal_fleet: int = 1, limit: int = 24,
                solv_gpus: str = "0,1,2,3,4,5", chal_gpus: str = "6,7") -> float:
    banner(f"collect arm {tag}: fleet={fleet} filter_workers={filter_workers}")
    cleanup_stale()
    flags = dict(SERVE_FLAGS)
    if fleet > 1:
        flags["fleet"] = fleet
    solv = ServedModel(
        gpu_list=solv_gpus, model_path=MODEL, port=SOLVER_PORT,
        serve_flags=flags, pid_file="/tmp/fleet_test_csolv.pid",
        log_file=OUT / "logs" / f"collect_{tag}_solver.log",
    )
    chal_flags = dict(SERVE_FLAGS)
    if chal_fleet > 1:
        chal_flags["fleet"] = chal_fleet
    chal = ServedModel(
        gpu_list=chal_gpus, model_path=MODEL, port=CHAL_PORT,
        serve_flags=chal_flags, pid_file="/tmp/fleet_test_cchal.pid",
        log_file=OUT / "logs" / f"collect_{tag}_challenger.log",
    )
    t0 = time.time()
    with solv, chal:
        job = CollectJob(
            images_jsonl=IMAGES,
            output=str(OUT / "collect" / f"{tag}.parquet"),
            challenger_model="qwen2_5_vl", solver_model="qwen2_5_vl",
            agent="mcq_challenger",
            agent_params={"variant": "tool_pyvision_free", "max_turns": 15,
                          "strict_reference": True, "pyvision_max_code_turns": 15},
            challenger_api_url=f"http://127.0.0.1:{CHAL_PORT}/v1",
            solver_api_url=f"http://127.0.0.1:{SOLVER_PORT}/v1",
            image_root=IMAGE_ROOT, max_image_edge=1024,
            limit=limit,
            challenger_max_turns=15, challenger_temperature=1.0,
            challenger_max_tokens=8192, challenger_repetition_penalty=1.0,
            filter_k=4, difficulty_low=0.25, difficulty_high=0.75,
            solver_temperature=1.0, solver_repetition_penalty=1.0,
            solver_max_tokens=10240, solver_max_tool_turns=15,
            solver_concurrency=filter_workers,
            mcqs_per_image=4, concurrency=author_workers, max_mcqs=96,
            solver_train_mode="pyvision", pyvision_strict=True,
        )
        t1 = time.time()
        collect(job)
        t2 = time.time()
    dt = t2 - t1
    print(f"[{tag}] spin-up {t1-t0:.0f}s, collect-{limit} {dt:.0f}s "
          f"({dt/limit:.1f}s/image)", flush=True)
    return dt


def main() -> None:
    make_subset()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    import os
    results = {}
    if os.environ.get("REWARD_SOLVE_ARM") == "1":
        # Challenger-phase reward-solve topology: served Solver on 4 GPUs.
        # A) current: single dp4, concurrency 16 (the dp4 knee) vs
        # B) fleet 4xdp1 (4 mm gates), concurrency 32.
        results["reward_single16"] = eval_arm("rew_single16", fleet=1, workers=16,
                                              gpu_list="0,1,2,3")
        results["reward_fleet32"] = eval_arm("rew_fleet32", fleet=4, workers=32,
                                             gpu_list="0,1,2,3")
        a, b = results["reward_single16"], results["reward_fleet32"]
        print(f"reward-solve path (48q strict @1, 4 GPUs): single-dp4@16w {a:.0f}s "
              f"vs fleet-4xdp1@32w {b:.0f}s  speedup {a/b:.2f}x")
        (OUT / "results.json").write_text(json.dumps(results, indent=2))
        return
    if os.environ.get("SKIP_EVAL") != "1":
        results["eval_single_32w"] = eval_arm("single32", fleet=1, workers=32)
        results["eval_fleet_64w"] = eval_arm("fleet64", fleet=4, workers=64)
    else:
        results["eval_single_32w"] = 126.0  # measured this session, arm done
        results["eval_fleet_64w"] = 90.0
    if os.environ.get("SKIP_COLLECT_SINGLE") != "1":
        results["collect_single_24w"] = collect_arm("single24", fleet=1, filter_workers=24)
    else:
        results["collect_single_24w"] = 477.0  # measured this session
    import os as _os
    if _os.environ.get("ONLY_AUTHOR_ARM") == "1":
        # Final-topology authoring-knee probe: solver fleet 6 + challenger
        # fleet 2, concurrency 32, 48 images (24 < 32 couldn't fill it).
        # Authoring knee probe above 48 on the 4/4 fleet topology.
        # Subset sized to fill the pool (limit >= workers).
        for w in (64, 96):
            d = collect_arm(f"author{w}", fleet=4, filter_workers=24,
                            author_workers=w, chal_fleet=4, limit=w,
                            solv_gpus="0,1,2,3", chal_gpus="4,5,6,7")
            results[f"collect_author{w}"] = d
            print(f"collect author{w} 4/4 fleets: {d:.0f}s ({d/w:.1f}s/image) "
                  f"vs @48 7.2s/img", flush=True)
        results["collect_split44"] = 344.0  # measured this session
        results["collect_author32_fleets"] = 443.0
        (OUT / "results.json").write_text(json.dumps(results, indent=2))
        return

    banner("RESULTS")
    e1, e2 = results["eval_single_32w"], results["eval_fleet_64w"]
    c1, c2 = results["collect_single_24w"], results["collect_fleet_48w"]
    print(f"eval (48q pyvision @1):    single/32w {e1:.0f}s   fleet/64w {e2:.0f}s   speedup {e1/e2:.2f}x")
    print(f"  -> full V*+TIR eval@1 ETA: single ~{e1/48*387/60:.0f} min, fleet ~{e2/48*387/60:.0f} min")
    print(f"collect (24 imgs, k=4):    single/24w {c1:.0f}s   fleet/48w {c2:.0f}s   speedup {c1/c2:.2f}x")
    print(f"  -> 1280-image round ETA: single ~{c1/24*1280/3600:.1f}h, fleet ~{c2/24*1280/3600:.1f}h")
    (OUT / "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
