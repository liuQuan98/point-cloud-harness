"""Entry point of the ``pch`` command: manual, run, chat, replay, render, scenes, gui.

Exit codes: 0 finished with an answer, 1 usage or setup error, 2 no_answer,
3 cancelled, 4 failed, 5 budget refused. Run directories go to ``outputs/runs/<run_id>/`` unless ``--run-dir``.
``run``/``chat`` drive the agent (:mod:`pcharness.cli.agent_cmds`) and need ``--llm``: only a live route
(``--llm ROUTE[:MODEL]``, see ``configs/llm.yaml``) makes API calls, and it prints the planned maximum number of calls
and images before the first one. There is no default route.
"""

from __future__ import annotations

from pcharness.runtime.batch import FRONT_END_MAX_BATCH, MAX_BATCH_LIMIT
from pcharness.runtime.first_view import FRONT_END_FIRST_VIEW

import argparse
import re
import sys
from pathlib import Path

from pcharness import __version__
from pcharness.contracts import CONTRACTS_VERSION, PROTOCOL_VERSION

from pcharness.cli.session import EXIT_ERROR, FAKE_SCENE, REPO_ROOT

_COMMANDS = ("manual", "run", "chat", "replay", "render", "scenes", "gui")


class _Parser(argparse.ArgumentParser):
    """argparse exits with 2 on usage errors, which is the ``no_answer`` code here; use 1 instead."""

    def error(self, message: str):  # type: ignore[override]
        self.print_usage(sys.stderr)
        self.exit(EXIT_ERROR, f"{self.prog}: error: {message}\n")


def _scene_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--scene", help=f"<adapter>:<scene>, e.g. s3dis:Area_5/office_19, synthetic:table_chairs, or "
                                   f"'{FAKE_SCENE}' (fakes; no data needed)")
    p.add_argument("--voxel", type=float, default=None, metavar="M",
                   help="voxel size in metres passed to the adapter (default: the adapter's own, 0.02 for S3DIS)")


def _episode_args(p: argparse.ArgumentParser) -> None:
    _scene_args(p)
    p.add_argument("--track", default="T1", choices=("T0", "T1", "T2"))
    p.add_argument("--edit", action="store_true", help="enable destructive tools (edit.*)")
    p.add_argument("--run-dir", default=None, help="run directory (default outputs/runs/<run_id>)")
    p.add_argument("--approve-all", action="store_true",
                   help="approve every destructive command (default when non-interactive: deny)")
    p.add_argument("--json", action="store_true", help="print raw events as JSON lines")
    p.add_argument("-v", "--verbose", action="store_true", help="also print state/render/view/artifact events")
    p.add_argument("--no-sheet", action="store_true", help="do not write contact_sheet.png at the end")


def _max_batch_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--max-batch", type=int, default=None, metavar="N",
                   help=f"actions per model reply, 1..{MAX_BATCH_LIMIT} (default "
                        f"{FRONT_END_MAX_BATCH}, or with --llm replay:RUN_DIR the recorded run's value); 1 = exactly "
                        f"one action per reply")


def _agent_args(p: argparse.ArgumentParser) -> None:
    p.set_defaults(track=None)  # None: the task file's track, else T1
    p.add_argument("--llm", default=None, metavar="SPEC",
                   help="required: ROUTE or ROUTE:MODEL (live API; routes in configs/llm.yaml, e.g. openai, azure, "
                        "openrouter, gemini, anthropic, vllm, ollama, lmstudio, custom) | mock:FILE | replay:RUN_DIR")
    p.add_argument("--max-requests", type=int, default=None,
                   help="model requests allowed, retries included (default: the task's, else 10; with --llm "
                        "replay:RUN_DIR the recorded run's)")
    p.add_argument("--max-images", type=int, default=None,
                   help="distinct images allowed (default: no limit; replay: the recorded run's)")
    p.add_argument("--effort", default="medium", help="reasoning effort: low|medium|high|xhigh|max")
    p.add_argument("--max-completion-tokens", type=int, default=16000, help="reasoning plus the JSON reply")
    p.add_argument("--keep-images", type=int, default=3, help="observations whose images stay in context (K)")
    p.add_argument("--task-file", default=None, metavar="TASKS_JSONL",
                   help="agent-safe tasks file (one AgentTask JSON object per line); needs --task-id")
    p.add_argument("--task-id", default=None, help="task in --task-file: sets scene, prompt, track, edit, views, budget")
    p.add_argument("--interrupt-on-human", action="store_true",
                   help="a human message cancels the in-flight request and resends (costs a request)")
    p.add_argument("--print-prompt", action="store_true", help="print the system prompt to stderr before starting")
    p.add_argument("--first-view", default=None, choices=("default", "composite_a", "composite_b"),
                   help=f"o:0 image: one 2x2 composite (composite_a: four obliques 90 deg "
                        f"apart; composite_b: plan + three obliques) or the task's own initial views (default). "
                        f"Default {FRONT_END_FIRST_VIEW}; with --llm replay:RUN_DIR the recorded run's own first view")
    _max_batch_arg(p)


def build_parser() -> argparse.ArgumentParser:
    """The ``pch`` argument parser."""
    parser = _Parser(prog="pch", description=(
        f"pch: point_cloud_harness CLI. Protocol {PROTOCOL_VERSION}, {CONTRACTS_VERSION}. "
        "Exit codes: 0 answer, 1 usage/setup error, 2 no_answer, 3 cancelled, 4 failed, 5 budget refused."))
    parser.add_argument("--version", action="version", version=f"pcharness {__version__} ({CONTRACTS_VERSION})")
    sub = parser.add_subparsers(dest="command", metavar="{" + ",".join(_COMMANDS) + "}", parser_class=_Parser)

    m = sub.add_parser("manual", help="REPL: one pch/1 action per line (stdin or --actions FILE.jsonl)",
                       description="Read one pch/1 action per line, print one line per event, write PNGs to the "
                                   "run dir. Meta-commands: :ledger :renders :undo :approve :deny :say :obs :help "
                                   ":quit. Non-interactive input (pipe or --actions) denies approvals unless "
                                   "--approve-all or a scripted :approve line precedes the action.")
    _episode_args(m)
    m.add_argument("--actions", default=None, metavar="FILE", help="read actions from a JSONL file")
    m.add_argument("--task", default="", help="task text recorded in run_started / o:0")
    m.add_argument("--obs", action="store_true", help="also print each observation as one JSON line")

    r = sub.add_parser("run", help="one agent episode (--llm ROUTE[:MODEL] is live; mock:FILE / replay:RUN_DIR "
                                   "offline)")
    _episode_args(r)
    r.add_argument("--task", default="", help="the task for the agent")
    _agent_args(r)

    c = sub.add_parser("chat", help="REPL with the agent: the first line is the task, later lines human input",
                       description="The first input line is the task; later lines are human_input for the next "
                                   "observation. Meta-commands: :pause :resume :cancel :approve :deny :quit.")
    _episode_args(c)
    _agent_args(c)

    rp = sub.add_parser("replay", help="playback of a run dir (never executes)")
    rp.add_argument("run_dir")
    rp.add_argument("--json", action="store_true", help="print raw events as JSON lines")
    rp.add_argument("-v", "--verbose", action="store_true")
    rp.add_argument("--sheet", nargs="?", const="", default=None, metavar="PNG",
                    help="write a contact sheet of every agent-visible image (default RUN_DIR/contact_sheet.png)")
    rp.add_argument("--html", nargs="?", const="", default=None, metavar="HTML",
                    help="write a static timeline page (default RUN_DIR/replay.html)")
    rp.add_argument("--inline", action="store_true", help="embed images in the HTML page (base64)")
    rp.add_argument("--quiet", action="store_true", help="do not print the event lines")
    rp.add_argument("--no-scene", action="store_true",
                    help="play the log back without the dataset scene (ScanNet runs otherwise need the scan)")

    rd = sub.add_parser("render", help="one-off render to a PNG (no run dir)")
    _scene_args(rd)
    rd.add_argument("--preset", default="top", choices=("top", "front", "back", "left", "right", "oblique"))
    rd.add_argument("--projection", default=None, choices=("ortho", "perspective"),
                    help="default: ortho for top, perspective otherwise")
    rd.add_argument("--focus", default=None, metavar="X,Y,Z", help="frame a point (with --radius) instead of all")
    rd.add_argument("--radius", type=float, default=None, metavar="M")
    rd.add_argument("--color-mode", default="rgb", choices=("rgb", "height", "intensity", "neutral"))
    rd.add_argument("--point-size", type=float, default=2.0)
    rd.add_argument("--width", type=int, default=640)
    rd.add_argument("--height", type=int, default=478)
    rd.add_argument("--out", default=None, help="PNG path (default outputs/render/<scene>_<preset>.png)")

    sc = sub.add_parser("scenes", help="list loadable scene ids")
    sc.add_argument("--dataset", default=None, help="only this adapter (e.g. s3dis, synthetic)")

    g = sub.add_parser("gui", help="Open3D GUI: live viewer + agent workspace (needs a display)",
                       description="3D viewer of the scene (left) and the agent workspace (right): chat, step "
                                   "timeline, controls, approvals, Ctrl+click hints, manual actions, agent camera "
                                   "glyph/frustum/trail and the Agent view. --replay plays a run dir back (never "
                                   "executes). Only a live --llm route makes API calls, at most --max-requests.")
    _scene_args(g)
    g.add_argument("--replay", default=None, metavar="RUN_DIR", help="play back a run dir instead of a live session")
    g.add_argument("--llm", default=None,
                   help="mock:FILE | replay:RUN_DIR | ROUTE[:MODEL] (live API, routes in configs/llm.yaml); "
                        "default none: manual mode only")
    g.add_argument("--track", default=None, choices=("T0", "T1", "T2"), help="default T1 (or the task's track)")
    g.add_argument("--edit", action="store_true", help="enable destructive tools (edit.*); each needs approval")
    g.add_argument("--task", default="", help="task text (or type it in the message box before Run)")
    g.add_argument("--task-file", default=None, metavar="TASKS_JSONL",
                   help="tasks file; needs --task-id. Live: an agent-safe task file (sets scene, prompt, track, edit, "
                        "initial views and budget). With --replay: the benchmark experiment's tasks.jsonl (found "
                        "automatically when the run dir lies inside its experiment)")
    g.add_argument("--task-id", default=None, help="task in --task-file")
    g.add_argument("--private", default=None, metavar="GT_DIR",
                   help="ground truth for --task-file: a folder of <bench>.jsonl ground-truth rows, or the benchmark "
                        "experiment dir (rows then come from the original benchmark files in configs/data.yaml). "
                        "Enables the 'Show ground truth' toggle and the verdict (display only; never sent to the "
                        "agent; needs pcharness.eval)")
    g.add_argument("--max-requests", type=int, default=None, help="model requests per run, retries included "
                                                                   "(default 10, or the task's budget)")
    g.add_argument("--max-images", type=int, default=None, help="distinct images per run (default: no limit)")
    g.add_argument("--effort", default="medium", help="reasoning effort: low|medium|high|xhigh")
    g.add_argument("--mock-delay", type=float, default=1.0, metavar="S",
                   help="seconds each mock:FILE reply takes (interruptible), default 1.0")
    g.add_argument("--run-dir", default=None, help="run directory of the first run (default outputs/runs/<id>)")
    g.add_argument("--first-view", default=None, choices=("default", "composite_a", "composite_b"),
                   help=f"o:0 image of the runs started here; default {FRONT_END_FIRST_VIEW}, "
                        f"with --llm replay:RUN_DIR the recorded run's own first view")
    _max_batch_arg(g)
    return parser


def _need_scene(args: argparse.Namespace) -> bool:
    if args.scene:
        return True
    print(f"pch {args.command}: --scene is required (e.g. --scene s3dis:Area_5/office_19, or --scene "
          f"{FAKE_SCENE}); see pch {args.command} --help", file=sys.stderr)
    return False


def cmd_replay(args: argparse.Namespace) -> int:
    """``pch replay``: print the events; optionally write the contact sheet and HTML page. Never executes."""
    from pcharness.cli.replay import print_events, write_contact_sheet, write_html
    from pcharness.runtime import RunReader

    try:
        reader = RunReader(args.run_dir)
    except FileNotFoundError as e:
        print(f"pch replay: {e}", file=sys.stderr)
        return EXIT_ERROR
    from pcharness.cli.samples import check_scene, expected_verdict

    if not args.no_scene:
        ok, note = check_scene(reader.root)
        if not ok:
            print(f"pch replay: {note}\nTo print the recorded log without the scene: pch replay --no-scene "
                  f"{args.run_dir}", file=sys.stderr)
            return EXIT_ERROR
        if note:
            print(f"pch: {note}", file=sys.stderr)
    if not args.quiet:
        print_events(reader, sys.stdout, verbose=args.verbose, json_mode=args.json)
    verdict = expected_verdict(reader.root)
    if verdict is not None:
        print(f"pch: reference: {verdict[0]}", file=sys.stderr)
    if args.sheet is not None:
        path = write_contact_sheet(reader, args.sheet or reader.root / "contact_sheet.png")
        print(f"pch: contact sheet {path}" if path else "pch: no agent-visible images; no contact sheet",
              file=sys.stderr)
    if args.html is not None:
        path = write_html(reader, args.html or reader.root / "replay.html", inline=args.inline,
                          verdict=verdict[0] if verdict else None, verdict_ok=verdict[1] if verdict else None)
        print(f"pch: html {path}", file=sys.stderr)
    from pcharness.cli.session import exit_code

    return exit_code(reader.outcome())


def cmd_render(args: argparse.Namespace) -> int:
    """``pch render``: load, frame a preset camera, render once, write the PNG. Writes no run dir."""
    import json

    import numpy as np
    from PIL import Image

    from pcharness.cli.session import load_store, split_scene_id
    from pcharness.render import Renderer, RenderOpts, cameras

    try:
        if args.scene == FAKE_SCENE:
            raise ValueError("pch render needs a real scene (the fake renderer is not a projection)")
        adapter, sid = split_scene_id(args.scene)
        store = load_store(args.scene, args.voxel)
        focus = [float(v) for v in args.focus.split(",")] if args.focus else None
        if focus is not None and len(focus) != 3:
            raise ValueError("--focus takes X,Y,Z")
        cam = cameras.preset(store.state, args.preset, args.projection, focus, args.radius, width=args.width,
                             height=args.height)
        rec, images = Renderer(width=args.width, height=args.height).render(
            store.state, cam, RenderOpts(point_size_px=args.point_size, color_mode=args.color_mode))
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"pch render: {e}", file=sys.stderr)
        return EXIT_ERROR
    out = Path(args.out) if args.out else (REPO_ROOT / "outputs" / "render" /
                                           f"{adapter}_{re.sub(r'[^A-Za-z0-9_.-]', '_', sid)}_{args.preset}_"
                                           f"{cam.projection}.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.asarray(images["rgb"], dtype=np.uint8)).save(out)
    n_hit = int((images["ids"] >= 0).sum())
    print(json.dumps({"out": str(out), "scene_rev": rec.scene_rev, "backend": rec.backend,
                      "color_mode": rec.color_mode, "foreground_px": n_hit, "camera": cam.to_dict()}))
    return 0


def cmd_scenes(args: argparse.Namespace) -> int:
    """``pch scenes``: ``<adapter>:<scene>`` per line for every registered adapter that can list its scenes."""
    from pcharness.data import get_adapter, list_adapters

    names = list_adapters()
    if args.dataset:
        if args.dataset not in names:
            print(f"pch scenes: unknown dataset {args.dataset!r}; registered: {', '.join(names)}", file=sys.stderr)
            return EXIT_ERROR
        names = [args.dataset]
    for name in names:
        try:
            ids = get_adapter(name).list_scenes()
        except NotImplementedError:
            print(f"pch scenes: {name}: adapter cannot list its scenes", file=sys.stderr)
            continue
        except (OSError, KeyError, ValueError) as e:
            print(f"pch scenes: {name}: {e}", file=sys.stderr)
            continue
        for sid in ids:
            print(f"{name}:{sid}")
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """``pch run``: one agent episode."""
    from pcharness.cli.agent_cmds import run_agent

    return run_agent(args)


def cmd_chat(args: argparse.Namespace) -> int:
    """``pch chat``: an agent episode with human input from stdin."""
    from pcharness.cli.agent_cmds import run_chat

    return run_chat(args)


def cmd_gui(args: argparse.Namespace) -> int:
    """``pch gui``: the Open3D GUI (needs a display; Open3D's GUI modules load only here)."""
    from pcharness.gui.app import display_problem, run_app
    from pcharness.gui.controller import GuiConfig

    try:
        st = _gui_settings(args)
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"pch gui: {e}", file=sys.stderr)
        return EXIT_ERROR
    if not st["scene"] and not args.replay:
        print("pch gui: --scene is required (or --replay RUN_DIR, or --task-file/--task-id); e.g. --scene "
              "s3dis:Area_5/office_19", file=sys.stderr)
        return EXIT_ERROR
    if args.replay and not (Path(args.replay) / "events.jsonl").exists():
        print(f"pch gui: no events.jsonl in {args.replay}", file=sys.stderr)
        return EXIT_ERROR
    if args.replay and not args.scene:
        from pcharness.cli.samples import scene_problem

        problem = scene_problem(args.replay)
        if problem:
            print(f"pch gui: {problem}", file=sys.stderr)
            return EXIT_ERROR
    if st["max_requests"] < 0 or (st["max_images"] is not None and st["max_images"] < 0):
        print("pch gui: --max-requests and --max-images must be >= 0", file=sys.stderr)
        return EXIT_ERROR
    problem = display_problem()
    if problem:
        print(f"pch gui: {problem}", file=sys.stderr)
        return EXIT_ERROR
    # A crash inside Open3D's native code ends the process without a Python traceback (silently on Windows);
    # faulthandler prints the Python stack of such a crash to stderr.
    import faulthandler

    faulthandler.enable()
    print(f"pch gui: starting ({'replay ' + str(args.replay) if args.replay else 'scene ' + str(st['scene'])})",
          file=sys.stderr, flush=True)
    cfg = GuiConfig(scene=st["scene"] or "auto", llm=args.llm, track=st["track"], edit=st["edit"],
                    effort=args.effort, task=st["task"], max_requests=st["max_requests"],
                    max_images=st["max_images"], voxel_m=st["voxel"], run_dir=args.run_dir,
                    mock_delay_s=args.mock_delay, task_id=st["task_id"], initial_views=st["initial_views"],
                    max_batch=st["max_batch"], first_view=st["first_view"])
    return run_app(cfg, args.replay, task_file=args.task_file, private_dir=args.private)


def _gui_settings(args: argparse.Namespace) -> dict:
    """``pch gui`` settings: explicit options over the ``--task-file/--task-id`` task (``load_task``, the agent-safe
    file only; not read for ``--replay``, where the task file only serves the ground-truth view). ``--private`` is
    checked to exist and passed to the GUI's display layer."""
    from pcharness.agent import load_task
    from pcharness.cli.session import replay_budget, resolve_first_view, resolve_max_batch

    rb = replay_budget(args.llm)
    out = {"scene": args.scene, "voxel": args.voxel, "track": args.track or "T1", "edit": args.edit,
           "max_batch": resolve_max_batch(getattr(args, "max_batch", None), args.llm),
           "first_view": resolve_first_view(getattr(args, "first_view", None), args.llm),
           "task": args.task, "task_id": None, "initial_views": None,
           "max_requests": rb.get("max_requests", 10) if args.max_requests is None else args.max_requests,
           "max_images": rb.get("max_images") if args.max_images is None else args.max_images}
    if (args.task_file is None) != (args.task_id is None):
        raise ValueError("--task-file and --task-id go together")
    if args.private is not None and args.task_file is None:
        raise ValueError("--private needs --task-file and --task-id")
    if args.private is not None and not Path(args.private).is_dir():
        raise FileNotFoundError(f"no such ground-truth folder: {args.private}")
    if args.task_file is not None and not getattr(args, "replay", None):
        t = load_task(args.task_file, args.task_id)
        out.update(scene=args.scene or t.scene, voxel=args.voxel if args.voxel is not None else t.voxel_m,
                   task=args.task or t.prompt, task_id=t.task_id, initial_views=t.initial_views,
                   edit=args.edit or t.edit, track=args.track or t.track,
                   max_requests=t.max_requests if args.max_requests is None else args.max_requests)
    return out


def main(argv: list[str] | None = None) -> int:
    """Parse ``argv`` (default ``sys.argv[1:]``) and run the command. Returns the process exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:  # --help / --version (0) or a usage error (1)
        return int(e.code or 0) if isinstance(e.code, int) else EXIT_ERROR
    if args.command is None:
        parser.print_help()
        return 0
    if args.command == "manual":
        if not _need_scene(args):
            return EXIT_ERROR
        from pcharness.cli.manual import run_manual

        return run_manual(args)
    return {"run": cmd_run, "chat": cmd_chat, "replay": cmd_replay, "render": cmd_render,
            "scenes": cmd_scenes, "gui": cmd_gui}[args.command](args)


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
