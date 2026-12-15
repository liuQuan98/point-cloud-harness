"""Benchmarks from the original public downloads: ten ScanNet question-answering, captioning and referring
benchmarks run through the harness agent, scored with each benchmark's own public metric. Evaluator code (reads
answers); core modules never import it.

Running:

- :mod:`~pcharness.eval.bench.loaders`: one loader per benchmark reading the original release files (paths from
  ``configs/data.yaml``) into ground-truth rows; ``python -m pcharness.eval.bench.loaders --write-gt OUT``.
- :mod:`~pcharness.eval.bench.fixes`: the shipped corrections (RelSpatialQA template fix, 3D-POPE label check).
- :mod:`~pcharness.eval.bench.scenes`: neutral scene references and per-vertex ScanNet instance ids.
- :mod:`~pcharness.eval.bench.tasks`: agent-safe :class:`~pcharness.eval.bench.tasks.BenchTask` records (task
  text, given object, observer pose) and the payload check.
- :mod:`~pcharness.eval.bench.sample`: seeded stratified samples and named subsets (``subsets/*.json``).
- :mod:`~pcharness.eval.bench.answer`, :mod:`~pcharness.eval.bench.episode`: answer extraction and the episode
  options of benchmark mode.
- :mod:`~pcharness.eval.bench.run`: the resumable benchmark runner (``python -m pcharness.eval.bench.run --help``),
  over :mod:`~pcharness.eval.bench.episode_loop` (resume, call gate, patient mode, watchdog),
  :mod:`~pcharness.eval.bench.expio` (experiment directory) and :mod:`~pcharness.eval.bench.baselines` (the tool
  configurations).

Grading:

- :mod:`~pcharness.eval.bench.metrics`: the metric of each benchmark's public evaluation code.
- :mod:`~pcharness.eval.bench.preds`, :mod:`~pcharness.eval.bench.grade`, :mod:`~pcharness.eval.bench.report`,
  :mod:`~pcharness.eval.bench.judge`: predictions, the grader CLI
  (``python -m pcharness.eval.bench.grade --help``), the report and the MSQA judge client.
- :mod:`~pcharness.eval.bench.gt`: ScanNet object ground truth per vertex (grounding boxes, the GUI's object view).
- :mod:`~pcharness.eval.bench.gui_truth`: ground truth and per-item verdicts for the GUI (run as a process).
"""
