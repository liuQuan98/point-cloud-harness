"""Caption metrics of the COCO caption evaluation toolkit (``pycocoevalcap`` 1.2) as the 3D benchmarks use them.

ScanQA (``scripts/score.py``, github.com/ATR-DBI/ScanQA) and the Scan2Cap protocol of Chat-Scene
(``utils/eval.py``, github.com/ZzZZCHS/Chat-Scene) tokenise references and predictions with pycocoevalcap's
``PTBTokenizer`` and score them with ``Bleu(4)``, ``Meteor()``, ``Rouge()`` and ``Cider()``. This module:

- :func:`ptb_tokenize`: the same Stanford CoreNLP 3.4.1 command and punctuation filter as ``PTBTokenizer``, with the
  temporary input file in a directory of the caller's choice (``PTBTokenizer`` writes it into its own package
  folder). Needs Java and the pycocoevalcap package (for the jar).
- :func:`bleu_stats` / :func:`agg_bleu`: per-sentence BLEU sufficient statistics from pycocoevalcap's
  ``BleuScorer`` (``closest`` reference length) and the corpus BLEU-n they sum to, so that a cluster bootstrap can
  recompute the corpus score on every resample. ``agg_bleu`` on all sentences equals ``Bleu(4).compute_score``.
- :class:`CiderRefs` / :class:`CiderStats`: pycocoevalcap's corpus CIDEr (``Cider()``, n = 4, sigma = 6), vectorised
  so it can be recomputed on any weighted multiset of the items (IDF recomputed per resample). With unit weights it
  equals ``Cider().compute_score``.
- :func:`rouge_l_scores`: pycocoevalcap ``Rouge().calc_score`` per item (the corpus value is their mean).
- :func:`meteor_score`: pycocoevalcap ``Meteor().compute_score`` (Java); corpus value only.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import shutil
import subprocess
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Callable

import numpy as np

PUNCTUATIONS = ["''", "'", "``", "`", "-LRB-", "-RRB-", "-LCB-", "-RCB-",
                ".", "?", "!", ",", ":", "-", "--", "...", ";"]
"""pycocoevalcap ``ptbtokenizer.PUNCTUATIONS``: tokens dropped after tokenisation."""
TINY, SMALL = 1e-15, 1e-9                     # pycocoevalcap BleuScorer constants


def coco_dir() -> Path | None:
    """The installed ``pycocoevalcap`` package folder, or None."""
    try:
        spec = importlib.util.find_spec("pycocoevalcap.tokenizer")
    except (ImportError, ValueError):
        return None
    if spec is None or not spec.submodule_search_locations:
        return None
    return Path(list(spec.submodule_search_locations)[0]).parent


def coco_available() -> tuple[bool, str]:
    """Whether the caption metrics can run: pycocoevalcap importable and ``java`` on the PATH."""
    d = coco_dir()
    if d is None:
        return False, "pycocoevalcap is not installed (pip install pycocoevalcap==1.2)"
    if not (d / "tokenizer" / "stanford-corenlp-3.4.1.jar").is_file():
        return False, f"the Stanford CoreNLP jar is missing under {d / 'tokenizer'}"
    if shutil.which("java") is None:
        return False, "java is not on the PATH (the PTB tokenizer and METEOR need a Java runtime)"
    return True, ""


def ptb_tokenize(captions: dict[str, list[str]], tmp_dir: str | os.PathLike | None = None) -> dict[str, list[str]]:
    """``PTBTokenizer().tokenize`` on plain strings: ``{key: [caption, ...]} -> {key: [tokenised, ...]}``.

    Lower-cases, splits with the Stanford PTB tokenizer (``-preserveLines -lowerCase``) and drops
    :data:`PUNCTUATIONS`. ``tmp_dir``: where the temporary input file goes (default: the system temp folder)."""
    ok, why = coco_available()
    if not ok:
        raise RuntimeError(why)
    jar = coco_dir() / "tokenizer" / "stanford-corenlp-3.4.1.jar"
    keys = [k for k, v in captions.items() for _ in range(len(v))]
    sentences = "\n".join(c.replace("\n", " ") for v in captions.values() for c in v)
    if tmp_dir is not None:
        Path(tmp_dir).mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=tmp_dir, prefix="ptb_", suffix=".txt")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(sentences.encode())
        cmd = ["java", "-cp", str(jar), "edu.stanford.nlp.process.PTBTokenizer", "-preserveLines", "-lowerCase",
               name]
        out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, check=True).stdout.decode()
    finally:
        os.remove(name)
    lines = out.split("\n")
    result: dict[str, list[str]] = {}
    for k, line in zip(keys, lines):
        result.setdefault(k, []).append(" ".join(w for w in line.rstrip().split(" ") if w not in PUNCTUATIONS))
    for k in captions:                     # a key whose captions were all dropped by the tokenizer stays present
        result.setdefault(k, [])
    return result


# ---------------------------------------------------------------------------------------------- BLEU
def bleu_stats(hyp: str, refs: list[str]) -> list[float]:
    """``[testlen, reflen, correct1..4, guess1..4]`` of one tokenised hypothesis against its tokenised references,
    exactly the per-sentence counts pycocoevalcap's ``BleuScorer`` sums (``closest`` reference length)."""
    from pycocoevalcap.bleu.bleu_scorer import BleuScorer

    bs = BleuScorer(n=4)
    bs += (hyp, refs)
    c = bs.ctest[0]
    reflen = bs._single_reflen(c["reflen"], "closest", c["testlen"])
    return [float(c["testlen"]), float(reflen)] + [float(x) for x in c["correct"]] + [float(x) for x in c["guess"]]


def agg_bleu(S: np.ndarray, n: int) -> np.ndarray:
    """Corpus BLEU-``n`` from summed :func:`bleu_stats` (last axis), as ``BleuScorer.compute_score``."""
    testlen, reflen = S[..., 0], S[..., 1]
    b = np.ones(S.shape[:-1])
    for k in range(n):
        b = b * (S[..., 2 + k] + TINY) / (S[..., 6 + k] + SMALL)
    b = b ** (1.0 / n)
    ratio = (testlen + TINY) / (reflen + SMALL)
    return np.where(ratio < 1, b * np.exp(1 - 1 / np.minimum(ratio, 1 - 1e-12)), b)


# ---------------------------------------------------------------------------------------------- CIDEr
def _ngrams(words: list[str], n: int = 4) -> dict[tuple[str, ...], int]:
    """pycocoevalcap ``cider_scorer.precook``: n-gram counts, n = 1..4."""
    out: dict[tuple[str, ...], int] = defaultdict(int)
    for k in range(1, n + 1):
        for i in range(len(words) - k + 1):
            out[tuple(words[i:i + k])] += 1
    return out


class CiderRefs:
    """The reference side of pycocoevalcap's CIDEr for a list of items, prepared once so that the corpus CIDEr can be
    recomputed on any weighted multiset of the items without re-tokenising.

    CIDEr's IDF depends on the scored set: ``idf(g) = log(N) - log(max(1, df(g)))`` with ``N`` the number of scored
    items and ``df(g)`` the number of scored items whose references contain ``g``. With item weights ``w`` (how often
    an item is drawn) ``N = sum(w)`` and ``df = w @ D``; every per-item cosine term is a ratio of sums of
    ``tf * tf' * idf(g)^2``, so a block of resamples is a few sparse-dense products. With ``w = 1`` the value equals
    pycocoevalcap's ``Cider().compute_score``, including its details: the Gaussian length penalty uses the token count
    minus one (the bigram count) and a hypothesis n-gram absent from every scored reference has ``df = 0``.
    ``ref_toks``: per item, its tokenised reference strings."""

    def __init__(self, ref_toks: list[list[str]]) -> None:
        from scipy import sparse

        self.n_items = len(ref_toks)
        self.vocab: dict[tuple[str, ...], int] = {}
        d_rows: list[int] = []
        d_cols: list[int] = []
        self.ref_tf: list[dict[int, int]] = []
        self.ref_item: list[int] = []
        self.ref_len: list[int] = []
        for i, refs_i in enumerate(ref_toks):
            seen: set[int] = set()
            for r in refs_i:
                words = r.split()
                tf = {self.vocab.setdefault(g, len(self.vocab)): c for g, c in _ngrams(words).items()}
                self.ref_tf.append(tf)
                self.ref_item.append(i)
                self.ref_len.append(max(len(words) - 1, 0))
                seen |= set(tf)
            d_rows += [i] * len(seen)
            d_cols += sorted(seen)
        self.V = len(self.vocab)
        self.order = np.zeros(self.V, int)
        for g, j in self.vocab.items():
            self.order[j] = len(g) - 1
        self.D = sparse.csr_matrix((np.ones(len(d_rows)), (d_rows, d_cols)), shape=(self.n_items, self.V))
        self.n_refs = len(self.ref_tf)
        self.Rn2 = [self._mat([{j: c * c for j, c in tf.items() if self.order[j] == n} for tf in self.ref_tf],
                              self.n_refs) for n in range(4)]
        n_per_item = np.bincount(np.asarray(self.ref_item, int), minlength=self.n_items).astype(float)
        # per item: 10 / (4 orders * number of references) times the sum over its references and orders
        self.A = sparse.csr_matrix((10.0 / (4.0 * n_per_item[self.ref_item]), (self.ref_item, np.arange(self.n_refs))),
                                   shape=(self.n_items, self.n_refs))

    def _mat(self, rows: list[dict[int, float]], n: int):
        from scipy import sparse

        r = [k for k, d in enumerate(rows) for _ in d]
        c = [j for d in rows for j in d]
        v = [x for d in rows for x in d.values()]
        return sparse.csr_matrix((np.asarray(v, float), (r, c)), shape=(n, self.V))


class CiderStats:
    """One system's tokenised hypotheses against :class:`CiderRefs`: ``self(W)`` is the corpus CIDEr of every row of
    the item weight matrix ``W`` (``[n_resamples, n_items]``). Results are memoised per weight block."""

    def __init__(self, refs_: CiderRefs, hyp_toks: list[str]) -> None:
        R = self.R = refs_
        self._cache: dict[bytes, np.ndarray] = {}
        h_tf: list[dict[int, int]] = []
        self.oov2 = np.zeros((R.n_items, 4))
        self.hyp_len = np.zeros(R.n_items)
        for i, h in enumerate(hyp_toks):
            words = h.split()
            self.hyp_len[i] = max(len(words) - 1, 0)
            tf: dict[int, int] = {}
            for g, c in _ngrams(words).items():
                j = R.vocab.get(g)
                if j is None:       # in no reference of these items: df = 0 in every resample, idf = log(N)
                    self.oov2[i, len(g) - 1] += c * c
                else:
                    tf[j] = c
            h_tf.append(tf)
        self.Hn2 = [R._mat([{j: c * c for j, c in tf.items() if R.order[j] == n} for tf in h_tf], R.n_items)
                    for n in range(4)]
        self.Mn = [R._mat([{j: min(c, h_tf[R.ref_item[r]].get(j, 0)) * c for j, c in tf.items()
                            if R.order[j] == n and j in h_tf[R.ref_item[r]]} for r, tf in enumerate(R.ref_tf)],
                          R.n_refs) for n in range(4)]
        delta = self.hyp_len[R.ref_item] - np.asarray(R.ref_len, float)
        self.gauss = np.e ** (-(delta ** 2) / (2 * 6.0 ** 2))

    def __call__(self, W: np.ndarray) -> np.ndarray:
        key = hashlib.blake2b(np.ascontiguousarray(W).tobytes(), digest_size=16).digest()
        if key in self._cache:
            return self._cache[key]
        R = self.R
        N = W.sum(1)
        logN = np.log(np.maximum(N, 1e-300))
        df = np.asarray(R.D.T @ W.T).T                                    # [B, V]
        idf2 = (logN[:, None] - np.log(np.maximum(1.0, df))) ** 2
        val = np.zeros((R.n_refs, W.shape[0]))
        for n in range(4):
            cols = idf2 * (R.order == n)[None, :]
            hn = np.asarray(self.Hn2[n] @ cols.T) + self.oov2[:, n:n + 1] * (logN ** 2)[None, :]   # [items, B]
            rn = np.asarray(R.Rn2[n] @ cols.T)                                                      # [refs, B]
            num = np.asarray(self.Mn[n] @ cols.T)
            den = np.sqrt(hn[R.ref_item]) * np.sqrt(rn)
            val += np.divide(num, den, out=np.zeros_like(num), where=(hn[R.ref_item] != 0) & (rn != 0))
        s = np.asarray(R.A @ (val * self.gauss[:, None]))                 # per item, [items, B]
        out = (W * s.T).sum(1) / np.maximum(N, 1e-300)
        if len(self._cache) > 256:
            self._cache.clear()
        self._cache[key] = out
        return out


def cider(ref_toks: list[list[str]], hyp_toks: list[str]) -> float:
    """Corpus CIDEr of tokenised hypotheses (one per item) against tokenised references."""
    if not hyp_toks:
        return 0.0
    return float(CiderStats(CiderRefs(ref_toks), hyp_toks)(np.ones((1, len(hyp_toks))))[0])


# ---------------------------------------------------------------------------------------------- ROUGE-L, METEOR
def rouge_l_scores(ref_toks: list[list[str]], hyp_toks: list[str]) -> list[float]:
    """pycocoevalcap ``Rouge().calc_score([hyp], refs)`` per item (beta = 1.2)."""
    from pycocoevalcap.rouge.rouge import Rouge

    r = Rouge()
    return [float(r.calc_score([h], refs)) for h, refs in zip(hyp_toks, ref_toks)]


def meteor_score(ref_toks: list[list[str]], hyp_toks: list[str]) -> float:
    """pycocoevalcap ``Meteor().compute_score`` (METEOR 1.5, Java): the corpus score from METEOR's aggregate
    statistics, not a mean of sentence scores, so no per-item statistics are returned."""
    from pycocoevalcap.meteor.meteor import Meteor

    gts = {str(i): refs for i, refs in enumerate(ref_toks)}
    res = {str(i): [h] for i, h in enumerate(hyp_toks)}
    m = Meteor()
    try:
        score, _ = m.compute_score(gts, res)
    finally:
        _close_meteor(m)
    return float(score)


def _close_meteor(m) -> None:
    p = getattr(m, "meteor_p", None)
    if p is None:
        return
    try:
        with m.lock:
            p.stdin.close()
            p.kill()
            p.wait()
    except Exception:        # noqa: BLE001 - best effort; pycocoevalcap's own __del__ does the same
        pass


Scorer = Callable[[np.ndarray], np.ndarray]

__all__ = ["CiderRefs", "CiderStats", "PUNCTUATIONS", "agg_bleu", "bleu_stats", "cider", "coco_available",
           "coco_dir", "meteor_score", "ptb_tokenize", "rouge_l_scores"]
