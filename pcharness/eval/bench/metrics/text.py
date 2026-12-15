"""Answer normalisation and matching rules of the public 3D question-answering evaluation scripts.

Sources (all public):

- ``clean_answer``: SQA3D ``LLM/eval_sqa3d_llm.py`` (github.com/SilongYong/SQA3D). The same function, line for
  line, is used by LEO (github.com/embodied-generalist/embodied-generalist, ``data/data_utils.py``), Real-3DQA
  (github.com/xianzhengma/Real-3DQA, ``evaluate_debiased_exact_match.py``), MSQA (github.com/MSR3D/MSR3D,
  ``evaluator/utils.py``), Chat-Scene (github.com/ZzZZCHS/Chat-Scene, ``utils/helper.py``) and ScanReQA
  (github.com/EmbodiedCity/ScanReQA.code, ``evaluate/egc_eval.py``, which first applies ``.lower().strip(".")``).
- ``answer_match``: exact match (EM) and refined exact match (EM-R: either string, with whitespace removed, contains
  the other), from LEO ``evaluator/scanqa_eval.py`` as fixed in Chat-Scene ``utils/helper.py``: an exact match with
  any reference counts as EM (ScanQA's own ``scripts/score.py`` rule ``answer in ref_answers``), and an empty
  prediction never matches. On a non-empty prediction with a single reference (SQA3D, Real-3DQA, ScanReQA, MSQA) the
  result equals LEO's, Real-3DQA's, ScanReQA's and MSQA's loop exactly. Those scripts give an empty prediction EM-R
  credit (``"" in gt`` is true); here it is wrong, and the grader reports how many predictions were empty.
- ``pope_parse``: POPE ``evaluate.py`` (github.com/RUCAIBox/POPE), which 3D-POPE follows: keep the first sentence,
  drop commas, answer "no" if the words contain ``No``, ``not`` or ``no``, else "yes" (so an empty answer is "yes").
- ``abs_choice_correct``: ScanReQA ``evaluate/em_acc_recall.py`` ``_eval_abs_spatial_acc``: the lower-cased
  prediction must equal the lower-cased answer letter.
"""

from __future__ import annotations

import re
from typing import Sequence

_NUMBER_WORDS = [("0", "zero"), ("none", "zero"), ("1", "one"), ("2", "two"), ("3", "three"), ("4", "four"),
                 ("5", "five"), ("6", "six"), ("7", "seven"), ("8", "eight"), ("9", "nine"), ("10", "ten"),
                 ("11", "eleven"), ("12", "twelve"), ("13", "thirteen"), ("14", "fourteen"), ("15", "fifteen"),
                 ("16", "sixteen"), ("17", "seventeen"), ("18", "eighteen"), ("19", "nineteen"), ("20", "twenty"),
                 ("23", "twenty-three")]


def clean_answer(data: str) -> str:
    """SQA3D's answer normalisation (see the module docstring), step for step."""
    data = data.lower()
    data = re.sub('[ ]+$', '', data)
    data = re.sub('^[ ]+', '', data)
    data = re.sub(' {2,}', ' ', data)

    data = re.sub(r'\.[ ]{2,}', '. ', data)
    data = re.sub(r'[^a-zA-Z0-9,\'\s\-:]+', '', data)
    data = re.sub('ç', 'c', data)
    data = re.sub('’', '\'', data)
    data = re.sub(r'\bletf\b', 'left', data)
    data = re.sub(r'\blet\b', 'left', data)
    data = re.sub(r'\btehre\b', 'there', data)
    data = re.sub(r'\brigth\b', 'right', data)
    data = re.sub(r'\brght\b', 'right', data)
    data = re.sub(r'\bbehine\b', 'behind', data)
    data = re.sub(r'\btv\b', 'TV', data)
    data = re.sub(r'\bchai\b', 'chair', data)
    data = re.sub(r'\bwasing\b', 'washing', data)
    data = re.sub(r'\bwaslked\b', 'walked', data)
    data = re.sub(r'\boclock\b', 'o\'clock', data)
    data = re.sub(r'\bo\'[ ]+clock\b', 'o\'clock', data)

    for word, repl in _NUMBER_WORDS:            # digit to word, in the scripts' order
        data = re.sub(r'\b' + word + r'\b', repl, data)

    data = re.sub(r'\b([a-zA-Z]+)([0-9])\b', r'\g<1>', data)     # no1, mat2, ...
    data = re.sub(r'\ba\b ([a-zA-Z]+)', r'\g<1>', data)
    data = re.sub(r'\ban\b ([a-zA-Z]+)', r'\g<1>', data)
    data = re.sub(r'\bthe\b ([a-zA-Z]+)', r'\g<1>', data)
    data = re.sub(r'\bbackwards\b', 'backward', data)
    return data


def clean_answer_scanreqa(text: str) -> str:
    """ScanReQA's variant: ``clean_answer(text.lower().strip("."))``."""
    return clean_answer(text.lower().strip("."))


def answer_match(pred: str, gts: Sequence[str]) -> tuple[int, int]:
    """``(EM, EM-R)`` of a cleaned prediction against cleaned references (see the module docstring)."""
    if len(pred) == 0:
        return 0, 0
    if pred in gts:
        return 1, 1
    p = "".join(pred.split())
    for gt in gts:
        g = "".join(gt.split())
        if p in g or g in p:
            return 0, 1
    return 0, 0


def em_pair(pred: str, gts: Sequence[str], clean=clean_answer) -> tuple[int, int]:
    """``answer_match`` after cleaning both sides with ``clean``."""
    return answer_match(clean(pred), [clean(g) for g in gts])


def pope_parse(text: str) -> str:
    """POPE's yes/no reading of a free-form answer: ``"yes"`` or ``"no"``."""
    if text.find('.') != -1:
        text = text.split('.')[0]
    text = text.replace(',', '')
    words = text.split(' ')
    if 'No' in words or 'not' in words or 'no' in words:
        return 'no'
    return 'yes'


def abs_choice_correct(pred: str, letter: str) -> bool:
    """ScanReQA AbsSpatialQA accuracy rule for one item."""
    return pred.lower() == letter.lower()


__all__ = ["abs_choice_correct", "answer_match", "clean_answer", "clean_answer_scanreqa", "em_pair", "pope_parse"]
