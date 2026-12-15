"""``pch run`` and ``pch chat``: the agent behind the CLI.

Only a live route (``--llm ROUTE[:MODEL]``, routes in ``configs/llm.yaml``) makes API calls, through
``pcharness.llm.LLMClient.from_config`` with a
per-run budget of ``--max-requests`` (attempts, retries included) and ``--max-images``; the plan is printed before
the first call. ``mock:FILE`` and ``replay:RUN_DIR`` never use the network.

``--task-file`` + ``--task-id`` read one agent-safe task: scene, prompt, track, edit flag,
initial views and budget; explicit ``--scene``/``--track``/``--max-requests``/``--max-images`` still override.
"""

from __future__ import annotations

import argparse
import sys
import threading
from typing import Any

from pcharness.cli.session import EXIT_ERROR

#: Defaults when neither the task file nor the command line sets them.
DEFAULT_MAX_REQUESTS = 10
DEFAULT_MAX_IMAGES = None  # no harness image limit unless --max-images is given


def _settings(args: argparse.Namespace) -> dict[str, Any]:
    """Merge ``--task-file/--task-id`` with explicit options. Raises ValueError/KeyError on bad input."""
    from pcharness.agent import DEFAULT_INITIAL_VIEWS, load_task

    out: dict[str, Any] = {"scene": args.scene, "voxel": args.voxel, "track": args.track or "T1", "edit": args.edit,
                           "task": getattr(args, "task", "") or "", "task_id": None,
                           "initial_views": DEFAULT_INITIAL_VIEWS,
                           "max_requests": DEFAULT_MAX_REQUESTS, "max_images": DEFAULT_MAX_IMAGES}
    if (args.task_file is None) != (args.task_id is None):
        raise ValueError("--task-file and --task-id go together")
    if args.task_file is not None:
        t = load_task(args.task_file, args.task_id)
        out.update(scene=args.scene or t.scene, voxel=args.voxel if args.voxel is not None else t.voxel_m,
                   task=out["task"] or t.prompt, task_id=t.task_id, initial_views=t.initial_views,
                   max_requests=t.max_requests, edit=args.edit or t.edit,
                   track=args.track or t.track)
    if args.max_requests is not None:
        out["max_requests"] = args.max_requests
    if args.max_images is not None:
        out["max_images"] = args.max_images
    return out


def _build(args: argparse.Namespace, mode: str, interactive: bool):
    """(settings, session, agent, llm) or raises ValueError/KeyError/FileNotFoundError."""
    from pcharness.agent import Agent, ImageRetention, PromptConfig, is_live, make_llm
    from pcharness.cli.approvals import approval_policy
    from pcharness.cli.session import build_engine, replay_budget, resolve_first_view, resolve_max_batch

    if not args.llm:   # no live default: the user picks a route (or an offline backend) explicitly
        from pcharness.llm import no_llm_message

        raise ValueError(no_llm_message())
    st = _settings(args)
    for k, v in replay_budget(args.llm).items():   # replay:RUN_DIR: the recorded budget unless given explicitly
        if getattr(args, k, None) is None:
            st[k] = v
    if not st["scene"]:
        raise ValueError("--scene is required (or --task-file/--task-id); e.g. --scene s3dis:Area_5/office_19")
    if st["max_requests"] < 0 or (st["max_images"] is not None and st["max_images"] < 0):
        raise ValueError("--max-requests and --max-images must be >= 0")
    max_batch = resolve_max_batch(getattr(args, "max_batch", None), args.llm)
    llm = make_llm(args.llm, max_requests=st["max_requests"], max_images=st["max_images"])
    cfg = PromptConfig(reasoning_effort=args.effort, max_completion_tokens=args.max_completion_tokens,
                       interrupt_on_human=args.interrupt_on_human)
    session = build_engine(st["scene"], track=st["track"], edit=st["edit"], run_dir=args.run_dir, run_prefix=mode,
                           approval_policy=approval_policy(interactive, args.approve_all), voxel_m=st["voxel"],
                           stale_observation="error",
                           first_view=resolve_first_view(getattr(args, "first_view", None), args.llm),
                           max_batch=max_batch,
                           config={"mode": mode, "llm": args.llm, "live": is_live(args.llm),
                                   "max_requests": st["max_requests"], "max_images": st["max_images"],
                                   "task_id": st["task_id"], "reasoning_effort": args.effort,
                                   "max_completion_tokens": args.max_completion_tokens,
                                   "keep_images": args.keep_images, "driver": "pcharness.agent"},
                           notice=lambda m: print(m, file=sys.stderr))
    agent = Agent(session.engine, llm, cfg, ImageRetention(keep_last=args.keep_images))
    return st, session, agent, llm


def _announce(args: argparse.Namespace, st: dict[str, Any], agent: Any, name: str) -> None:
    from pcharness.agent import is_live

    err = sys.stderr
    if args.print_prompt:
        err.write(agent.system_prompt + "\n")
    print(f"pch {name}: system prompt ~{agent.prompt_tokens_est} tokens (chars/3.5), track {st['track']}, "
          f"edit {'on' if st['edit'] else 'off'}, up to {agent.max_batch} action(s) per reply"
          + (f", task {st['task_id']}" if st["task_id"] else ""), file=err)
    if is_live(args.llm):
        imgs = "no image limit" if st["max_images"] is None else f"at most {st['max_images']} distinct images"
        print(f"pch {name}: LIVE model {args.llm}: at most {st['max_requests']} API calls (attempts, retries "
              f"included) and {imgs}; concurrency 1; reasoning_effort "
              f"{args.effort}; max_completion_tokens {args.max_completion_tokens}.", file=err)
    else:
        print(f"pch {name}: offline model {args.llm}: budget {st['max_requests']} requests, "
              f"{st['max_images']} images, 0 live calls.", file=err)


def run_agent(args: argparse.Namespace) -> int:
    """``pch run`` (parsed ``args``). Returns the exit code."""
    from pcharness.cli.approvals import TerminalApprovals
    from pcharness.cli.manual import finish_run_dir
    from pcharness.cli.printer import EventPrinter
    from pcharness.cli.session import exit_code

    interactive = sys.stdin.isatty()
    try:
        st, session, agent, _ = _build(args, "run", interactive)
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"pch run: {e}", file=sys.stderr)
        return EXIT_ERROR
    if not st["task"]:
        print("pch run: notice: empty --task", file=sys.stderr)
    eng = session.engine
    eng.bus.subscribe(EventPrinter(sys.stdout, verbose=args.verbose, json_mode=args.json), lossless=True)
    eng.bus.subscribe(TerminalApprovals(eng, ask=input if interactive else None), lossless=True)
    _announce(args, st, agent, "run")
    print(f"pch run: run dir {session.run_dir}", file=sys.stderr)

    def on_interrupt(_agent: Any) -> bool:
        if not interactive:
            return True
        try:
            return input("\n[c]ancel the run or [r]esume? [c/r] ").strip().lower() != "r"
        except (EOFError, KeyboardInterrupt):
            return True

    try:
        out = agent.run(st["task"], st["max_requests"], max_images=st["max_images"],
                        initial_views=st["initial_views"], on_interrupt=on_interrupt)
    finally:
        eng.close()
    print(f"pch run: {out.state} outcome={out.outcome} requests={out.requests} turns={out.turns} "
          f"actions={out.actions} images={out.images} tokens={out.usage.get('total_tokens')} "
          f"protocol_errors={len(out.protocol_errors)}", file=sys.stderr)
    finish_run_dir(session.run_dir, sheet=not args.no_sheet, out=sys.stderr)
    return exit_code(eng.outcome)


def run_chat(args: argparse.Namespace) -> int:
    """``pch chat``: the first input line is the task; the agent runs in a background thread while later lines
    become human input (``:pause :resume :cancel :approve :deny :quit``). Returns the exit code."""
    from pcharness.cli.approvals import TerminalApprovals
    from pcharness.cli.manual import _lines, finish_run_dir
    from pcharness.cli.printer import EventPrinter
    from pcharness.cli.session import exit_code

    interactive = sys.stdin.isatty()
    err = sys.stderr
    try:
        st, session, agent, _ = _build(args, "chat", interactive)
    except (ValueError, KeyError, FileNotFoundError) as e:
        print(f"pch chat: {e}", file=err)
        return EXIT_ERROR
    eng = session.engine
    eng.bus.subscribe(EventPrinter(sys.stdout, verbose=args.verbose, json_mode=args.json), lossless=True)
    approvals = TerminalApprovals(eng, ask=None, say=lambda m: print(f"pch: {m}", file=err))
    eng.bus.subscribe(approvals, lossless=True)
    _announce(args, st, agent, "chat")
    print(f"pch chat: run dir {session.run_dir}", file=err)
    lines = _lines(None, interactive)
    task = st["task"]
    worker: threading.Thread | None = None
    result: dict[str, Any] = {}

    def work() -> None:
        try:
            result["out"] = agent.run(task, st["max_requests"], max_images=st["max_images"],
                                      initial_views=st["initial_views"])
        except Exception as e:  # noqa: BLE001  (report, then end the run as FAILED)
            result["error"] = repr(e)
            if not agent.done:
                eng.fail(f"agent crashed: {e!r}")

    try:
        for line in lines:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            if worker is None:
                if s.startswith(":"):
                    if s in (":quit", ":q"):
                        break
                    print("pch chat: the first line is the task", file=err)
                    continue
                task = task or s
                worker = threading.Thread(target=work, name="pch-agent", daemon=True)
                worker.start()
                continue
            if agent.done:
                print("pch chat: the run has ended; remaining input ignored", file=err)
                break
            cmd = s.split(" ", 1)[0]
            if cmd == ":pause":
                agent.request_pause()
            elif cmd == ":resume":
                agent.resume()
            elif cmd == ":cancel":
                agent.cancel()
            elif cmd in (":approve", ":deny"):
                approvals.queue_decision(cmd == ":approve")
            elif cmd in (":quit", ":q"):
                agent.cancel()
                break
            elif cmd.startswith(":"):
                print(f"pch chat: unknown meta-command {cmd}", file=err)
            else:
                agent.inject_human(s)
        if worker is not None:
            worker.join()
    except KeyboardInterrupt:
        print("\npch chat: interrupted; cancelling", file=err)
        agent.cancel()
        if worker is not None:
            worker.join(30)
    finally:
        if worker is None and not agent.done and eng.state.value != "IDLE":
            eng.finish("no_answer", "chat ended")
        eng.close()
    if worker is None:
        print("pch chat: no task given", file=err)
        return EXIT_ERROR
    if "error" in result:
        print(f"pch chat: agent error {result['error']}", file=err)
    finish_run_dir(session.run_dir, sheet=not args.no_sheet, out=err)
    return exit_code(eng.outcome)
