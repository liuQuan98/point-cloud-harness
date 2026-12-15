"""The optional evaluator: benchmark loaders, the benchmark runner and the grader (:mod:`pcharness.eval.bench`).

Only this package opens benchmark annotations and ground truth, and nothing outside it imports it (enforced by the
repo's ``tests/test_import_rules.py`` and ``tests/test_eval_removable.py``). The package is removable: its tests live
in ``tests/`` and its offline script (``mask3d_precompute.py``) in ``scripts/``, both inside this package; deleting the
whole folder leaves the CLI and the GUI working (the GUI then hides its ground-truth toggle).
"""
