"""Ad-hoc temp-0 V* eval of the 3r-bigpool solver checkpoints (rounds 1-3).

Mirrors the orchestrator's eval path exactly (same ServedModel fleet flags,
same EvalJob knobs from the run YAML: strict_reference, max_tool_turns 15,
num_workers 64, rp 1.0, n_samples 1, both modes) with ONE change:
temperature 1.0 -> 0.0 (greedy). Writes to data/eval_t0/vstar/round_N with a
separate summary CSV so the run's own eval outputs stay untouched.

    PYTHONPATH=/root/slime-rzero python3 scripts/eval_vstar_temp0.py [round ...]
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from examples.marvo.config import load_config
from examples.marvo.models.base import get_model
from examples.marvo.pipeline.eval_phase import EvalJob, run_eval
from examples.marvo.pipeline.serve import ServedModel, cleanup_stale

CONFIG = "examples/marvo/configs/pyvision/rzero_pyvision_qwen2_5_7b_sft_strict_3r_bigpool.yaml"
SOLVER_PORT = 30001


def main() -> None:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", stream=sys.stdout,
    )
    rounds = [int(a) for a in sys.argv[1:]] or [1, 2, 3]
    cfg = load_config(CONFIG)
    plugin = get_model(cfg.models.solver.plugin)
    ev = cfg.eval
    bench = next(b for b in ev.benchmarks if b.name == "vstar")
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
            log_file=ckpt_root / "logs" / f"eval_t0_vstar_round_{r}.log",
        )
        with server:
            agg = run_eval(EvalJob(
                solver_model=plugin,
                api_url=server.api_url,
                benchmark=bench,
                out_dir=str(ckpt_root / "data" / "eval_t0" / "vstar" / f"round_{r}"),
                round_tag=f"{r}_t0",
                n_samples=1,
                temperature=0.0,
                repetition_penalty=1.0,
                max_tokens=ev.max_tokens,
                max_tool_turns=ev.max_tool_turns,
                modes=ev.modes,
                num_workers=ev.num_workers,
                summary_csv=str(ckpt_root / "data" / "eval_t0" / "summary_vstar.csv"),
                save_trace=ev.save_trace,
                pyvision_strict=ev.strict_reference,
            ))
        o = agg["overall"]
        print(
            f"[eval_t0:vstar] round={r} acc_pyvision={o['acc_tool_at_n']:.4f} "
            f"acc_direct={o['acc_direct_at_n']:.4f} acc_margin={o['acc_margin_at_n']:+.4f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
