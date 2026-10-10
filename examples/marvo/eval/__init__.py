"""Standalone benchmark evals for a served Solver model.

The training pipeline's eval phase (``pipeline/eval_phase.py``) only handles
MCQ benchmarks in the internal jsonl format (letter extraction, tool-vs-direct
margins). This package benchmarks ONE served model against the public datasets
under ``datasets/dataset_for_eval`` — MCQ, open-ended, and math questions —
with per-benchmark answer extraction/scoring ported from the official repos in
``references/`` (rule-based; no LLM judge):

  * ``questions.py``   — the unified EvalQuestion record + image helpers
  * ``benchmarks.py``  — dataset adapters (mathvista/mathverse/mathvision/
                         hrbench/chartqa/realworldqa/vstar) with split filters
  * ``extract.py``     — answer extraction + equivalence (MATH-V math port,
                         MathVista precision rules, ChartQA relaxed accuracy)
  * ``scoring.py``     — per-question scoring + aggregate metrics
  * ``config.py``      — the eval-run YAML (model, sampling, benchmark list)
  * ``runner.py``      — async eval pass over a served model (SolverClient)
  * ``run.py``         — CLI: serve a model (fleet) and benchmark it

    PYTHONPATH=/root/slime-rzero python3 -m examples.marvo.eval.run \
        examples/marvo/configs/eval/pyvision_image_7b_sft.yaml
"""
