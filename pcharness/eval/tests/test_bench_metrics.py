"""Benchmark metrics against the public evaluation scripts, on hand-made fixtures.

Expected values were produced by running the public functions themselves (SQA3D / LEO / Real-3DQA ``clean_answer``
and ``answer_match``, ScanReQA ``egc_eval``, Chat-Scene ``helper``, POPE ``evaluate.py``, Multi3DRefer
``evaluate_one_query`` with its torch IoU) on these inputs. Caption metrics are compared with pycocoevalcap when it
and Java are installed (skipped otherwise).
"""

import numpy as np
import pytest

from pcharness.eval.bench.metrics import boxes, coco, text
from pcharness.eval.bench.metrics.bootstrap import Resampler, base_scene, ci

# (pred, refs, cleaned pred, (EM, EM-R) of Real-3DQA/ScanReQA's loop, (EM, EM-R) here)
QA_FIXTURES = [
    ("Brown.", ["brown", "dark brown"], "brown", (1, 1), (1, 1)),
    ("Dark brown chair", ["brown"], "dark brown chair", (0, 1), (0, 1)),
    ("2", ["two"], "two", (1, 1), (1, 1)),
    ("The TV", ["tv"], "TV", (1, 1), (1, 1)),
    ("to the left of the door", ["left"], "to left of door", (0, 1), (0, 1)),
    ("", ["left"], "", (0, 1), (0, 0)),                     # public loops credit an empty answer; we do not
    ("chair", ["brown chair", "chair"], "chair", (0, 1), (1, 1)),   # ScanQA's "answer in ref_answers"
    ("At your 3 O'clock", ["3 o'clock"], "at your three o'clock", (0, 1), (0, 1)),
    ("Couch", ["sofa"], "couch", (0, 0), (0, 0)),
    ("A wooden  table.", ["the table"], "wooden table", (0, 1), (0, 1)),
    ("None", ["0"], "zero", (1, 1), (1, 1)),
    ("rigth side", ["right"], "right side", (0, 1), (0, 1)),
]


@pytest.mark.parametrize("pred,refs,cleaned,public,ours", QA_FIXTURES)
def test_clean_and_match(pred, refs, cleaned, public, ours):
    assert text.clean_answer(pred) == cleaned
    assert text.clean_answer_scanreqa(pred) == cleaned
    assert text.em_pair(pred, refs) == ours
    if pred and len(refs) == 1:            # single reference, non-empty: identical to the public loops
        assert ours == public


POPE_FIXTURES = [("Yes, there is.", "yes"), ("No.", "no"), ("There is not a chair", "no"), ("Nope", "yes"),
                 ("No, there isn't. Yes", "no"), ("", "yes"), ("I don't know", "yes"), ("no", "no"),
                 ("Yes. No.", "yes"), ("Yes", "yes"), ("No,", "no"), ("no chairs", "no")]


@pytest.mark.parametrize("answer,parsed", POPE_FIXTURES)
def test_pope_parse(answer, parsed):
    assert text.pope_parse(answer) == parsed


def test_abs_choice():
    assert text.abs_choice_correct("C", "C") and text.abs_choice_correct("c", "C")
    assert not text.abs_choice_correct("C.", "C") and not text.abs_choice_correct("Option C", "C")


def _b(lo, hi):
    return np.array([lo, hi], dtype=float)


G1, G2, G3 = _b([0, 0, 0], [1, 1, 1]), _b([2, 0, 0], [3, 1, 1]), _b([0, 2, 0], [1, 3, 2])
F1_FIXTURES = {   # Multi3DRefer evaluate_one_query outputs: [F1@0.25, F1@0.5]
    "exact_two": ([G1, G2], [G1, G2], [1.0, 1.0]),
    "one_of_two": ([G1], [G1, G2], [2 / 3, 2 / 3]),
    "extra_pred": ([G1, G2, G3], [G1], [0.5, 0.5]),
    "shifted": ([_b([0.3, 0, 0], [1.3, 1, 1]), _b([2.6, 0, 0], [3.6, 1, 1])], [G1, G2], [1.0, 0.5]),
    "swapped_order": ([G2, _b([0, 0, 0], [1, 1, 0.6])], [G1, G2], [1.0, 1.0]),
    "none_pred": ([], [G1], [0.0, 0.0]),
    "half_overlap": ([_b([0, 0, 0], [1, 1, 2])], [G1], [1.0, 1.0]),     # IoU exactly 0.5 in float32
    "zero_gt_none": ([], [], [1.0, 1.0]),
    "zero_gt_some": ([G1], [], [0.0, 0.0]),
}


@pytest.mark.parametrize("name", sorted(F1_FIXTURES))
def test_multi3drefer_f1(name):
    p, g, want = F1_FIXTURES[name]
    assert boxes.f1_at(p, g) == pytest.approx(want, abs=1e-9)


def test_iou_and_acc():
    assert boxes.aabb_iou(G1, _b([0.5, 0, 0], [1.5, 1, 1])) == pytest.approx(0.3333333134651184, abs=1e-7)
    assert boxes.aabb_iou(G1, _b([0.5, 0, 0], [1.5, 1, 1]), float32=False) == pytest.approx(1 / 3)
    assert boxes.aabb_iou(G1, None) == 0.0 and boxes.aabb_iou(G1, G3) == 0.0
    assert boxes.acc_at(0.3) == [1, 0] and boxes.acc_at(0.5) == [1, 1] and boxes.acc_at(0.2) == [0, 0]
    xyz = np.array([[0, 0, 0], [1, 2, 3], [5, 5, 5], [4, 4, 4]], float)
    inst = np.array([7, 7, 2, -1])
    np.testing.assert_allclose(boxes.object_box(xyz, inst, 7), [[0, 0, 0], [1, 2, 3]])
    assert boxes.object_box(xyz, inst, 9) is None
    bx, bad = boxes.points_box(xyz, [2, 3, 10, -1])
    np.testing.assert_allclose(bx, [[4, 4, 4], [5, 5, 5]])
    assert bad == 2


def test_bootstrap_ratio_and_determinism():
    clusters = [base_scene(s) for s in ["scene0001_00", "scene0001_01", "scene0002_00", "scene0003_00"] * 5]
    assert clusters[1] == "scene0001"
    stats = np.column_stack([np.arange(20) % 2, np.ones(20)])
    pt, b1 = Resampler(clusters, 500, 0).boot(stats, "ratio")
    _, b2 = Resampler(clusters, 500, 0).boot(stats, "ratio")
    assert pt == pytest.approx(0.5)
    np.testing.assert_array_equal(b1, b2)
    lo, hi = ci(b1)
    assert 0 <= lo <= pt <= hi <= 1
    assert ci(np.array([np.nan])) is None


def test_pope_aggregators():
    from pcharness.eval.bench.metrics.bootstrap import AGG
    S = np.array([48, 25, 24, 3], float)          # TP FP TN FN
    assert AGG["pope_acc"](S) == pytest.approx(0.72)
    assert AGG["pope_precision"](S) == pytest.approx(48 / 73)
    assert AGG["pope_recall"](S) == pytest.approx(48 / 51)
    p, r = 48 / 73, 48 / 51
    assert AGG["pope_f1"](S) == pytest.approx(2 * p * r / (p + r))
    assert AGG["pope_yes"](S) == pytest.approx(0.73)
    assert np.isnan(AGG["pope_precision"](np.array([0, 0, 5, 5], float)))


# ---------------------------------------------------------------------------------------------- caption metrics
needs_coco = pytest.mark.skipif(not coco.coco_available()[0], reason="pycocoevalcap or Java not available")

REFS = [["dark brown", "brown"], ["kitchen cabinets", "cabinets"], ["at head of long rectangular table",
                                                                     "around table"],
        ["tv", "black tv"], ["on right wall", "wall"], ["sos a black chair next to the desk eos",
                                                       "sos the chair is black eos"]]
HYPS = ["brown", "the cabinets under the sink", "at the head of the table", "a television", "", "sos a black "
        "office chair by the desk eos"]


def _pycoco_available():
    try:
        import pycocoevalcap.bleu.bleu  # noqa: F401
        return True
    except ImportError:
        return False


@pytest.mark.skipif(not _pycoco_available(), reason="pycocoevalcap not installed")
def test_bleu_cider_rouge_equal_pycocoevalcap():
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge

    gts = {i: r for i, r in enumerate(REFS)}
    res = {i: [h] for i, h in enumerate(HYPS)}
    want_b, _ = Bleu(4).compute_score(gts, res, verbose=0)
    S = np.array([coco.bleu_stats(h, r) for h, r in zip(HYPS, REFS)]).sum(0)
    got_b = [float(coco.agg_bleu(S, n)) for n in (1, 2, 3, 4)]
    assert got_b == pytest.approx(want_b, rel=1e-12, abs=1e-15)
    want_c, _ = Cider().compute_score(gts, res)
    assert coco.cider(REFS, HYPS) == pytest.approx(want_c, rel=1e-10)
    want_r, _ = Rouge().compute_score(gts, res)
    assert np.mean(coco.rouge_l_scores(REFS, HYPS)) == pytest.approx(want_r, rel=1e-12)
    # CIDEr on weights: duplicating every item twice is the same multiset ratio but N doubles -> recomputed IDF
    st = coco.CiderStats(coco.CiderRefs(REFS), HYPS)
    assert st(np.ones((1, len(HYPS))))[0] == pytest.approx(want_c, rel=1e-10)
    dup = {i: r for i, r in enumerate(REFS + REFS)}
    want_dup, _ = Cider().compute_score(dup, {i: [h] for i, h in enumerate(HYPS + HYPS)})
    assert st(np.full((1, len(HYPS)), 2.0))[0] == pytest.approx(want_dup, rel=1e-10)


@needs_coco
def test_ptb_tokenize(run_dir):
    tok = coco.ptb_tokenize({"a": ["The chair, near the TV.", "It's a sofa!"], "b": ["sos 2 chairs eos"]},
                            tmp_dir=run_dir)
    assert tok == {"a": ["the chair near the tv", "it 's a sofa"], "b": ["sos 2 chairs eos"]}
    assert list(run_dir.iterdir()) == []          # the temporary file is removed


@needs_coco
def test_meteor_runs():
    m = coco.meteor_score([["a black chair"], ["a table"]], ["a black chair", "the sofa"])
    assert 0.0 < m < 1.0
