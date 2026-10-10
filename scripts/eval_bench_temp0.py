"""Ad-hoc temp-0 eval of the 3r-bigpool solver checkpoints on extra benchmarks.

Same serving + EvalJob knobs as scripts/eval_vstar_temp0.py (strict_reference,
15 tool turns, 64 workers, rp 1.0, n=1, both modes, fleet from the run YAML),
generalized to arbitrary benchmarks:

    PYTHONPATH=/root/slime-rzero python3 scripts/eval_bench_temp0.py \
        realworldqa,tir_bench 1,2,3

Outputs: data/eval_t0/<bench>/round_N + data/eval_t0/summary_<bench>.csv.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from examples.marvo.config import EvalBenchmark, load_config
from examples.marvo.models.base import get_model
from examples.marvo.pipeline.eval_phase import EvalJob, run_eval
from examples.marvo.pipeline.serve import ServedModel, cleanup_stale

CONFIG = "examples/marvo/configs/pyvision/rzero_pyvision_qwen2_5_7b_sft_strict_5r_pyvisionpool.yaml"
SOLVER_PORT = 30001

BENCH_PATHS = {
    "vstar": (
        "/root/slime-rzero/datasets/vstar_bench/test_questions.jsonl",
        "/root/slime-rzero/datasets/vstar_bench",
    ),
    "tir_bench": (
        "/root/slime-rzero/datasets/TIR-Bench/eval_questions_24pc.jsonl",
        "/root/slime-rzero/datasets/TIR-Bench",
    ),
    "realworldqa": (
        "/root/slime-rzero/datasets/realworldqa_eval/questions.jsonl",
        "/root/slime-rzero/datasets/realworldqa_eval",
    ),
}


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", stream=sys.stdout,
    )
    benches = (sys.argv[1].split(",") if len(sys.argv) > 1 else ["vstar"])
    rounds = [int(x) for x in sys.argv[2].split(",")] if len(sys.argv) > 2 else [1, 2, 3]
    cfg = load_config(CONFIG)
    plugin = get_model(cfg.models.solver.plugin)
    ev = cfg.eval
    ckpt_root = Path(cfg.run.ckpt_root)
    gpus = ",".join(str(i) for i in range(ev.serve_gpus or 8))

    for r in rounds:
        solver_hf = str(ckpt_root / "hf" / "solver" / f"round_{r}")
        cleanup_stale()
        server = ServedModel(
            gpu_list=gpus,
            model_path=solver_hf,
            port=SOLVER_PORT,
            serve_flags={**plugin.default_serve, **cfg.models.solver.serve},
            pid_file="/tmp/rz2_eval_t0.pid",
            log_file=ckpt_root / "logs" / f"eval_t0_extra_round_{r}.log",
        )
        with server:
            for name in benches:
                questions, image_root = BENCH_PATHS[name]
                agg = run_eval(EvalJob(
                    solver_model=plugin,
                    api_url=server.api_url,
                    benchmark=EvalBenchmark(name=name, questions=questions, image_root=image_root),
                    out_dir=str(ckpt_root / "data" / "eval_t0" / name / f"round_{r}"),
                    round_tag=f"{r}_t0",
                    n_samples=1,
                    temperature=0.0,
                    repetition_penalty=1.0,
                    max_tokens=ev.max_tokens,
                    max_tool_turns=ev.max_tool_turns,
                    modes=ev.modes,
                    num_workers=ev.num_workers,
                    summary_csv=str(ckpt_root / "data" / "eval_t0" / f"summary_{name}.csv"),
                    save_trace=ev.save_trace,
                    pyvision_strict=ev.strict_reference,
                ))
                o = agg["overall"]
                print(
                    f"[eval_t0:{name}] round={r} acc_pyvision={o['acc_tool_at_n']:.4f} "
                    f"acc_direct={o['acc_direct_at_n']:.4f} acc_margin={o['acc_margin_at_n']:+.4f}",
                    flush=True,
                )


if __name__ == "__main__":
    main()
