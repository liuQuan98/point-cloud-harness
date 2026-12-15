"""``pch replay``: playback of a run directory, contact sheet and static HTML timeline.

Playback only: everything here reads ``events.jsonl``, ``run.json`` and the PNGs
through :class:`pcharness.runtime.RunReader`. Nothing constructs an engine, runs a tool or commits a command.
The only files written are the requested contact sheet and HTML page.
"""

from __future__ import annotations

import base64
import html
import io
import json
import os
from pathlib import Path
from typing import IO, Any

from pcharness.cli.printer import EventPrinter
from pcharness.contracts import EventType

SHEET_COLUMNS = 4
SHEET_SCALE = 0.5
CAPTION_PX = 18
#: Width (pixels) of the JPEG thumbnails inlined in ``replay.html`` (the composite overview gets 1.5x); each links to
#: its full-size PNG next to the page. About 15-30 kB per image, so a run's page stays well under a megabyte.
THUMB_W = 320
THUMB_QUALITY = 72


def print_events(reader: Any, out: IO[str], *, verbose: bool = False, json_mode: bool = False) -> int:
    """Print every event of the run with the same :class:`EventPrinter` as live runs. Returns the event count."""
    printer = EventPrinter(out, verbose=verbose, json_mode=json_mode)
    n = 0
    for ev in reader.events():
        printer(ev)
        n += 1
    return n


def write_contact_sheet(reader: Any, out_path: str | Path, *, columns: int = SHEET_COLUMNS,
                        scale: float = SHEET_SCALE) -> Path | None:
    """Tile every agent-visible image (observation order) into one PNG at ``out_path``, each captioned with its
    observation, render ID and variant. Tiles are ``scale`` times the render size (the renders themselves are
    untouched). Returns the path, or None when the run has no images."""
    from PIL import Image, ImageDraw, ImageFont

    items = [im for im in reader.images() if im.path.exists()]
    if not items:
        return None
    thumbs = []
    for im in items:
        with Image.open(im.path) as img:
            img = img.convert("RGB")
            w, h = max(1, round(img.width * scale)), max(1, round(img.height * scale))
            thumbs.append((im, img.resize((w, h), Image.BILINEAR) if scale != 1 else img.copy()))
    tw = max(t.width for _, t in thumbs)
    th = max(t.height for _, t in thumbs)
    cols = max(1, min(columns, len(thumbs)))
    rows = -(-len(thumbs) // cols)
    pad = 4
    cell_w, cell_h = tw + pad, th + CAPTION_PX + pad
    sheet = Image.new("RGB", (cols * cell_w + pad, rows * cell_h + pad), (255, 255, 255))
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default()
    for i, (im, t) in enumerate(thumbs):
        x = pad + (i % cols) * cell_w
        y = pad + (i // cols) * cell_h
        draw.text((x + 2, y + 3), f"{im.render_id} {im.variant}  ({im.observation_id})", fill=(0, 0, 0), font=font)
        sheet.paste(t, (x, y + CAPTION_PX))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp-{os.getpid()}")
    sheet.save(tmp, format="PNG")
    os.replace(tmp, out)
    return out


_CSS = """
body{font:14px/1.45 system-ui,sans-serif;margin:16px;background:#fafafa;color:#222}
h1{font-size:18px} .meta{color:#555;margin-bottom:12px}
.nav{margin-bottom:8px}
.question,.answer,.verdict{background:#fff;border:1px solid #ccc;border-radius:6px;padding:8px 10px;margin:8px 0}
.answer .text{font-size:16px;font-weight:600;white-space:pre-wrap}
.verdict.ok{background:#e6f4e6}.verdict.bad{background:#fbe7e7}
.ev{font-family:ui-monospace,monospace;font-size:12px;white-space:pre-wrap;margin:1px 0;color:#444}
.obs{background:#fff;border:1px solid #ddd;border-radius:6px;padding:8px;margin:10px 0}
.obs .line{font-family:ui-monospace,monospace;font-size:12px;color:#555}
.obs.error .line{color:#a00}
.step{font-size:14px;margin:2px 0}
.memo{font-size:13px;color:#335;margin:0 0 4px 14px;font-style:italic}
.imgs{display:flex;flex-wrap:wrap;gap:8px;margin-top:6px}
figure{margin:0} figcaption{font-size:12px;color:#555;max-width:320px}
img{max-width:100%;height:auto;border:1px solid #ccc}
figure.notshown img{border:2px dashed #c00;opacity:.75}
figure.notshown figcaption{color:#a00;font-weight:600}
details{margin-top:4px} summary{cursor:pointer;color:#555;font-size:12px}
pre{font-size:11px;overflow-x:auto;background:#f3f3f3;padding:6px;white-space:pre-wrap}
.batch{border-left:3px solid #7a8fc4;padding-left:10px;margin:10px 0}
.batch .head{font-size:13px;font-weight:600;color:#3a4f8a}
.batch td{font-size:12px;padding:1px 8px 1px 0;font-family:ui-monospace,monospace}
.batch td.not_run,.batch td.error{color:#a00}
"""


def _batch_table(entries: list[dict[str, Any]]) -> str:
    """The rows of a batch observation: action, tool, status, error code or reason, and
    the renders that were not shown to the agent (``not_shown``)."""
    rows = []
    for e in entries:
        st = str(e.get("status"))
        why = (e.get("error") or {}).get("code") if st == "error" else e.get("reason") if st == "not_run" else ""
        ns = e.get("not_shown") or []
        hidden = f"not shown to the agent: {', '.join(map(str, ns))}" if ns else ""
        rows.append(f"<tr><td>{html.escape(str(e.get('action_id')))}</td><td>{html.escape(str(e.get('tool')))}</td>"
                    f'<td class="{html.escape(st)}">{html.escape(st)}</td><td>{html.escape(str(why or ""))}</td>'
                    f'<td class="not_run">{html.escape(hidden)}</td></tr>')
    return "<table>" + "".join(rows) + "</table>"


def _thumb_src(path: Path, width: int) -> str | None:
    """``data:image/jpeg;base64,...`` of a ``width``-pixel-wide thumbnail of ``path`` (None if unreadable)."""
    try:
        from PIL import Image

        with Image.open(path) as im:
            im = im.convert("RGB")
            if im.width > width:
                im = im.resize((width, max(1, round(im.height * width / im.width))), Image.BILINEAR)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=THUMB_QUALITY, optimize=True)
    except (OSError, ValueError):
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _figure(src_path: Path, cap: str, out: Path, *, inline: bool, thumbs: bool, wide: bool = False,
            cls: str = "") -> str:
    """One image of the timeline: a full-size base64 PNG (``inline``), an inlined JPEG thumbnail linking to the
    full PNG next to the page (``thumbs``, the default), or a plain link to the PNG."""
    rel = Path(os.path.relpath(src_path.resolve(), out.parent.resolve())).as_posix()
    if inline and src_path.exists():
        src = "data:image/png;base64," + base64.b64encode(src_path.read_bytes()).decode("ascii")
        img = f'<img src="{html.escape(src)}" alt="{html.escape(cap)}">'
    else:
        thumb = _thumb_src(src_path, int(THUMB_W * (1.5 if wide else 1))) if thumbs and src_path.exists() else None
        img = f'<a href="{html.escape(rel)}"><img src="{html.escape(thumb or rel)}" alt="{html.escape(cap)}"></a>'
    klass = f' class="{cls}"' if cls else ""
    return f"<figure{klass}>{img}<figcaption>{html.escape(cap)}</figcaption></figure>"


def _plain_steps(reader: Any) -> tuple[dict[str, list[tuple[str, str | None]]], Any]:
    """``({observation_id: [(plain sentence, memo)]}, model)``: the GUI's plain-language step sentences
    (:func:`pcharness.gui.narrate.plain_card`) and the agent's memos, per observation, from the run's events."""
    from pcharness.gui.narrate import plain_card
    from pcharness.gui.viewmodel import WorkspaceModel

    cfg = reader.manifest.get("config") or {}
    m = WorkspaceModel(reader.root, question=cfg.get("question") or None, ego=cfg.get("ego_pose"))
    try:
        m.apply_all(reader.events())
    except Exception:  # noqa: BLE001  (a damaged trace still gets its raw timeline)
        return {}, m
    out: dict[str, list[tuple[str, str | None]]] = {}
    cards = m.card_list()
    for i, c in enumerate(cards):
        key = c.observation_id or c.key
        run_over = m.finished and i == len(cards) - 1
        out.setdefault(str(key), []).append((plain_card(c, m.handle_info, run_over), c.memo))
    return out, m


def _answer_box(reader: Any, man: dict[str, Any]) -> str:
    """The final answer in full (``artifacts/answer.json``): text, confidence, limitations, grounding; or why the run
    has none."""
    oc = man.get("outcome") or {}
    p = reader.root / str(oc.get("answer_path") or "artifacts/answer.json")
    try:
        ans = json.loads(p.read_text(encoding="utf-8")) if oc.get("outcome") == "answer" else None
    except (OSError, ValueError):
        ans = None
    if ans is None:
        from pcharness.gui.narrate import outcome_sentence

        return f"<div class='answer'><b>Outcome:</b> {html.escape(outcome_sentence(oc) if oc else 'unfinished')}</div>"
    e = html.escape
    rows = [f"<div class='text'>{e(str(ans.get('answer', '')))}</div>"]
    bits = []
    if ans.get("abstain"):
        bits.append("the agent abstained")
    if ans.get("confidence") is not None:
        bits.append(f"confidence {float(ans['confidence']):.0%}")
    if bits:
        rows.append(f"<div>{e('; '.join(bits))}</div>")
    if ans.get("limitations"):
        rows.append(f"<div><b>Limitations:</b> {e(str(ans['limitations']))}</div>")
    for g in ans.get("grounding") or []:
        n = g.get("n_active", g.get("n_total"))
        rows.append(f"<div>grounding: {e(str(g.get('role')))} {e(str(g.get('handle')))}"
                    + (f", {int(n):,} points" if n is not None else "") + "</div>")
    return "<div class='answer'><b>Final answer</b>" + "".join(rows) + "</div>"


def write_html(reader: Any, out_path: str | Path, *, inline: bool = False, thumbs: bool = True,
               verdict: str | None = None, verdict_ok: bool | None = None, index_href: str | None = None) -> Path:
    """A static, self-contained timeline page: the question, the full final answer and (in a review pack)
    the verdict and a link back to the pack's ``index.html`` at the top; then every event line, each observation as
    a card with the GUI's plain-language sentence of each step, the agent's memos, its images and the observation
    JSON folded. Images are inlined JPEG thumbnails linking to the full PNGs next to the page (``thumbs``, default),
    full base64 PNGs (``inline``), or plain links (``thumbs=False``). Renders that were never shown to the agent
    (``not_shown``) are drawn with a dashed red border and say so. The events of a batch reply, from its
    first ``action_proposed`` to the observation that answers it, are grouped in one block with
    a table of the actions' statuses."""
    out = Path(out_path)
    printer = EventPrinter(None, verbose=False)
    renders = reader.renders()
    comps = reader.composites()
    man = reader.manifest
    steps, _ = _plain_steps(reader)
    body: list[str] = []
    in_batch = False
    for ev in reader.events():
        line = printer.format(ev)
        p = ev.payload
        if ev.type == EventType.ACTION_PROPOSED and p.get("batch_index") == 1 and (p.get("batch_len") or 0) > 1:
            if in_batch:
                body.append("</div>")
            body.append(f'<div class="batch"><div class="head">{html.escape(str(p.get("batch_id")))}: the model '
                        f'sent {int(p["batch_len"])} actions in one reply</div>')
            in_batch = True
        if ev.type == EventType.OBSERVATION:
            p = ev.payload
            oid = str(p.get("observation_id"))
            cls = "obs error" if p.get("status") == "error" else "obs"
            figs = []
            comp = comps.get(oid)
            if comp is not None:  # the composite first view: one image without a render ID
                tiles = ((p.get("result") or {}).get("first_view") or {}).get("tiles") or []
                figs.append(_figure(comp, "composite first view (no render_id); tiles "
                                    + ", ".join(str(t.get("render_id")) for t in tiles), out, inline=inline,
                                    thumbs=thumbs, wide=True))
            for im in p.get("images") or []:
                rec = renders.get(str(im.get("render_id")))
                rel = rec.variants.get(im.get("variant")) if rec is not None else None
                if rel:
                    figs.append(_figure(reader.root / rel, f"{im.get('render_id')} {im.get('variant')} "
                                        f"{im.get('width')}x{im.get('height')}", out, inline=inline, thumbs=thumbs))
            for e in p.get("batch") or []:            # renders over the reply's image budget (section 25.7)
                for rid in e.get("not_shown") or []:
                    rec = renders.get(str(rid))
                    if rec is None:
                        continue
                    rel = next((rec.variants[v] for v in ("clean", "marked", "highlight") if v in rec.variants), None)
                    if rel:
                        figs.append(_figure(reader.root / rel, f"{rid}: NOT SHOWN to the agent (image budget of "
                                            f"the reply)", out, inline=inline, thumbs=thumbs, cls="notshown"))
            plain = "".join(
                f"<div class='step'>{html.escape(s)}</div>"
                + (f"<div class='memo'>memo: {html.escape(memo)}</div>" if memo else "")
                for s, memo in steps.get(oid, []))
            body.append(f'<div class="{cls}">{plain}<div class="line">{html.escape(line or "")}</div>'
                        + (_batch_table(p["batch"]) if p.get("batch") else "")
                        + (f'<div class="imgs">{"".join(figs)}</div>' if figs else "")
                        + "<details><summary>observation JSON</summary><pre>"
                        + html.escape(json.dumps(p, indent=1, ensure_ascii=False)) + "</pre></details></div>")
            if in_batch:
                body.append("</div>")
                in_batch = False
        elif line is not None:
            body.append(f'<div class="ev">{html.escape(line)}</div>')
    if in_batch:
        body.append("</div>")
    title = f"pch run {man.get('run_id', reader.root.name)}"
    scene = (man.get("scene") or {}).get("scene_id")
    meta = (f"scene {scene} &middot; track {man.get('track')} &middot; edit {man.get('edit')} &middot; "
            f"{man.get('contracts_version')} &middot; outcome {html.escape(json.dumps(man.get('outcome')))}")
    cfg = man.get("config") or {}
    task, question = str(cfg.get("task") or ""), str(cfg.get("question") or "")
    head = ""
    if index_href:
        head += f"<div class='nav'><a href='{html.escape(index_href)}'>&larr; back to the review index</a></div>"
    if question or task:
        shown = question or task
        head += (f"<div class='question'><b>{'Question' if question else 'Task'}:</b> "
                 f"{html.escape(shown).replace(chr(10), '<br>')}</div>")
        if question and task:
            head += f"<details><summary>full task prompt sent to the model</summary><pre>{html.escape(task)}</pre>" \
                    f"</details>"
    head += _answer_box(reader, man)
    if verdict:
        vcls = " ok" if verdict_ok is True else " bad" if verdict_ok is False else ""
        head += f"<div class='verdict{vcls}'><b>Verdict:</b> {html.escape(verdict)}</div>"
    page = (f"<!doctype html><html><head><meta charset='utf-8'><meta name='viewport' "
            f"content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title>"
            f"<style>{_CSS}</style></head><body><h1>{html.escape(title)}</h1><div class='meta'>{meta}</div>"
            + head + "\n".join(body) + "</body></html>\n")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.tmp-{os.getpid()}")
    tmp.write_text(page, encoding="utf-8")
    os.replace(tmp, out)
    return out
