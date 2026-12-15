"""Conversation state and the image-retention policy.

Message layout (OpenAI chat roles)::

    system     the protocol projection, sections A-H (pcharness.agent.prompt)
    user       TASK block, then o:0 (scene card + initial view image), then any further initial views (o:1 ...)
    assistant  the model's raw reply, verbatim (also when it was invalid)
    user       [harness notes] + observation JSON text + "[image k: r:n variant]" + image, for 0-2 images
    assistant  ...

An observation block is the compact observation JSON (``Observation.to_json``) followed by its images in index
order, each preceded by a one-line tag. Human input reaches the model only inside observations (``human_input``).

**Context-growth strategy.** Text is kept verbatim for the whole episode: every observation carries the full compact
ledger (handles, counts, boxes, memos), which is the durable memory, and an episode is at most ``max_requests``
(default 10) turns, so text grows linearly by roughly 0.5-1.5k tokens per turn. Images are the large, perishable
part: with :attr:`ImageRetention.keep_last` = K, only the images of the last K observations (e.g. K=3: at most 6 images,
about 364 prompt tokens each at 640x478) are sent as ``ImagePart``; every older image is replaced, in place, by the
text ``[image r:n evicted: <one-line caption from the render record>]``. A 10-turn episode therefore stays below
about 4k (system) + 15k (text) + 2.2k (images) prompt tokens per request. Images are never resized; the budget
counts an image once per run, so re-sending a retained image costs no image budget.
``ImageRetention(keep_last=None)`` keeps every image (the default everywhere); the only
limit then is the provider guard: a request never carries more than :data:`PROVIDER_MAX_IMAGES_PER_REQUEST` (64)
images, the oldest being evicted to fit (counted in ``Conversation.guard_evicted``; ``run.json``
``images_evicted_provider_guard``).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pcharness.llm import ImagePart, Message, TextPart


#: Most images one request may carry (the provider-tested limit). Above it the oldest images are evicted to fit: a
#: technical guard only, not a harness budget.
PROVIDER_MAX_IMAGES_PER_REQUEST = 64


@dataclass(frozen=True)
class ImageRetention:
    """Keep the images of the last ``keep_last`` observations at full size; older ones become one-line captions.
    ``keep_last=None`` keeps every image (no eviction; the benchmark default).
    ``detail`` overrides the route's image detail per image (None: route default). ``max_per_request``: the provider
    guard; when one request would carry more images, the oldest are evicted to fit."""

    keep_last: int | None = None   # no eviction unless asked for
    detail: str | None = None
    max_per_request: int = PROVIDER_MAX_IMAGES_PER_REQUEST

    def __post_init__(self) -> None:
        if self.keep_last is not None and self.keep_last < 0:
            raise ValueError("keep_last must be >= 0 or None")
        if self.max_per_request < 1:
            raise ValueError("max_per_request must be >= 1")


def _fmt(v: Any) -> str:
    return "[" + ",".join(f"{float(x):.2f}" for x in v) + "]"


def caption(record: Any, variant: str) -> str:
    """One line describing a render from its ``RenderRecord`` (camera, crop/cutaway, marks, highlights)."""
    cam = record.camera
    bits = [variant, f"{cam.projection}", f"eye {_fmt(cam.eye)} -> target {_fmt(cam.target)}",
            f"scene_rev {record.scene_rev}"]
    if record.marks:
        ks = sorted(int(k) for k in record.marks)
        bits.append(f"marks {ks[0]}-{ks[-1]} of {record.proposal_set}" if record.proposal_set else f"{len(ks)} marks")
    if record.highlight:
        bits.append("highlight " + ",".join(str(h) for h in record.highlight))
    if record.crop is not None:
        bits.append("crop on")
    if record.cutaway is not None and getattr(record.cutaway, "mode", "none") != "none":
        bits.append("cutaway")
    return ", ".join(bits)


@dataclass
class ImageItem:
    """One image of one observation: render, variant, file and caption. ``data`` is read lazily and cached."""

    render_id: str
    variant: str
    path: Path
    caption: str
    _data: bytes | None = field(default=None, repr=False)
    #: Text sent before the image instead of ``<render_id> <variant>`` (the composite first view).
    tag: str | None = None

    @property
    def data(self) -> bytes:
        """Encoded PNG bytes exactly as rendered (never resized)."""
        if self._data is None:
            self._data = self.path.read_bytes()
        return self._data

    @property
    def sha256(self) -> str:
        """sha256 of the bytes (the per-run image identity)."""
        return hashlib.sha256(self.data).hexdigest()


@dataclass
class ObsBlock:
    """One observation as sent to the model: optional harness notes, the JSON text, its images."""

    observation_id: str
    text: str
    images: list[ImageItem]
    notes: list[str] = field(default_factory=list)


@dataclass
class Turn:
    """A user turn (``blocks``, optionally preceded by the task text) or an assistant turn (``text``)."""

    role: str
    text: str = ""
    blocks: list[ObsBlock] = field(default_factory=list)


class Conversation:
    """The episode's messages. :meth:`messages` applies :class:`ImageRetention` over observations (the K most
    recent observation blocks keep their images)."""

    def __init__(self, system_prompt: str, retention: ImageRetention | None = None) -> None:
        self.system_prompt = system_prompt
        self.retention = retention or ImageRetention()
        self.turns: list[Turn] = []
        #: Images ever evicted by the provider guard (``(observation_id, index)``); ``run.json``
        #: ``images_evicted_provider_guard`` is its size.
        self.guard_evicted: set[tuple[str, int]] = set()

    # -- building
    def add_user(self, blocks: list[ObsBlock], task: str | None = None) -> None:
        """Append a user turn. When the last turn is already a user turn (an unsolicited observation after an
        interrupted request), the blocks are appended to it so roles keep alternating."""
        if self.turns and self.turns[-1].role == "user" and task is None:
            self.turns[-1].blocks.extend(blocks)
            return
        self.turns.append(Turn("user", text=task or "", blocks=list(blocks)))

    def add_assistant(self, text: str) -> None:
        """Append the model's reply verbatim."""
        self.turns.append(Turn("assistant", text=text))

    # -- views
    def blocks(self) -> list[ObsBlock]:
        """All observation blocks, oldest first."""
        return [b for t in self.turns if t.role == "user" for b in t.blocks]

    def retained(self) -> set[int]:
        """``id()`` of the observation blocks whose images are sent at full size (by the retention policy; the
        provider guard may still evict single images, :meth:`kept_images`)."""
        with_images = [b for b in self.blocks() if b.images]
        k = self.retention.keep_last
        if k is None:
            return {id(b) for b in with_images}
        return {id(b) for b in (with_images[-k:] if k else [])}

    def kept_images(self) -> set[tuple[int, int]]:
        """``(id(block), image index)`` of every image sent at full size: the retained blocks' images, minus the
        oldest ones when the request would exceed ``retention.max_per_request`` (recorded in
        :attr:`guard_evicted`)."""
        keep = self.retained()
        imgs = [(b, i) for b in self.blocks() if id(b) in keep for i in range(1, len(b.images) + 1)]
        over = len(imgs) - self.retention.max_per_request
        if over > 0:
            for b, i in imgs[:over]:
                self.guard_evicted.add((b.observation_id, i))
            imgs = imgs[over:]
        return {(id(b), i) for b, i in imgs}

    def image_hashes(self) -> set[str]:
        """Distinct image hashes of every observation so far (sent or about to be sent)."""
        return {im.sha256 for b in self.blocks() for im in b.images}

    def messages(self) -> list[Message]:
        """The request: system prompt plus every turn, with images outside the retention window evicted."""
        keep = self.kept_images()
        out = [Message("system", self.system_prompt)]
        for t in self.turns:
            if t.role == "assistant":
                out.append(Message("assistant", t.text))
                continue
            parts: list[Any] = []
            if t.text:
                parts.append(TextPart(t.text))
            for b in t.blocks:
                for n in b.notes:
                    parts.append(TextPart(f"HARNESS NOTE: {n}"))
                parts.append(TextPart(b.text))
                for i, im in enumerate(b.images, 1):
                    if (id(b), i) in keep:
                        parts.append(TextPart(f"[image {i}: {im.tag or f'{im.render_id} {im.variant}'}]"))
                        parts.append(ImagePart(im.data, "image/png", self.retention.detail))
                    else:
                        parts.append(TextPart(f"[image {im.render_id} evicted: {im.caption}]"))
            out.append(Message("user", parts))
        return out


#: Decimal places kept for floats in the observation text sent to the model (0.1 mm in metres). The transcript keeps
#: the full-precision observation; only the prompt copy is rounded, to save context.
FLOAT_DECIMALS = 4


def _round_floats(x: Any, nd: int = FLOAT_DECIMALS) -> Any:
    if isinstance(x, float):
        r = round(x, nd)
        return 0.0 if r == 0 else r
    if isinstance(x, dict):
        return {k: _round_floats(v, nd) for k, v in x.items()}
    if isinstance(x, list):
        return [_round_floats(v, nd) for v in x]
    return x


def observation_text(obs: Any) -> str:
    """Compact observation JSON for the model: schema-validated (``Observation.to_json``), floats rounded to
    :data:`FLOAT_DECIMALS` places, no whitespace."""
    obs.to_json()  # validates against the observation schema
    return json.dumps(_round_floats(obs.to_dict()), separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def observation_block(obs: Any, engine: Any, notes: list[str] | None = None) -> ObsBlock:
    """Turn an engine ``Observation`` into an :class:`ObsBlock` (:func:`observation_text` plus the image files of
    its ``images`` from the engine's render registry)."""
    items = []
    for ref in obs.images:
        entry = engine.renders[ref.render_id]
        rel = entry.paths.get(ref.variant) or entry.record.variants.get(ref.variant)
        if rel is None:
            continue
        path = Path(rel)
        if not path.is_absolute():
            path = engine.rundir.abs(rel)
        items.append(ImageItem(str(ref.render_id), ref.variant, path, caption(entry.record, ref.variant)))
    comp = getattr(engine, "composites", {}).get(str(obs.observation_id))
    if comp is not None:
        items.append(composite_item(obs, engine, comp))
    return ObsBlock(str(obs.observation_id), observation_text(obs), items, list(notes or []))


def composite_item(obs: Any, engine: Any, rel: str) -> ImageItem:
    """The composite first view of ``obs`` as an :class:`ImageItem`: one image without a render ID; its
    tag and eviction caption name the tile renders (``result.first_view.tiles``)."""
    fv = (obs.result or {}).get("first_view") or {}
    tiles = ",".join(str(t.get("render_id")) for t in fv.get("tiles") or [])
    path = Path(rel)
    if not path.is_absolute():
        path = engine.rundir.abs(rel)
    return ImageItem("composite", "composite", path,
                     f"2x2 first view ({fv.get('layout')}); its tiles {tiles} remain usable renders",
                     tag=f"composite overview, no render_id; tiles {tiles}, tile-local pixels")


def task_text(task: str, max_batch: int = 1) -> str:
    """The task block that opens the first user message. ``max_batch > 1``: the reply
    may hold up to that many actions."""
    if max_batch > 1:
        return (f"TASK: {task}\n\nThe initial observation(s) follow. Reply to the latest observation with "
                f"1-{max_batch} pch/1 actions, one per line.")
    return (f"TASK: {task}\n\nThe initial observation(s) follow. Reply to the latest observation with exactly one "
            f"pch/1 action.")


__all__ = ["PROVIDER_MAX_IMAGES_PER_REQUEST", "Conversation", "ImageItem", "composite_item", "ImageRetention", "ObsBlock", "Turn", "caption", "observation_block",
           "task_text"]
