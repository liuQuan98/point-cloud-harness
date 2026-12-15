# Building on previous work

How point-cloud-harness relates to the projects it learns from: what each contributed, and what this project
does differently. Back to the [README](../README.md).

This project builds on a fast-growing body of work that connects vision-language models to 3D scenes. Zero-shot
grounding methods showed that a general model can find objects in a scan without task-specific training: ZSVG3D
lets an LLM write visual programs over detected instances, LLM-Grounder and AgentGrounder give an agent tools over an
object table and on-demand renders, and SeeGround, SPAZER and VLM-Grounder show how much a well-chosen rendered or
captured view helps. Active-perception work (Agent3D-Zero, Chain-of-View, and the ViewSuite benchmark with its
trained ViewAgent) shows that letting the model choose where to look improves 3D question answering and view
planning, and MAG-3D combines planning, grounding and coding agents with a shared scene memory. On the tooling side,
3D Visualizer and Open Pointcloud Studio open full point-cloud viewers to any MCP client.

point-cloud-harness brings these ideas together in one interactive environment. The model sees the point cloud only
through renders the harness makes, and acts through a single validated JSON protocol: camera control, exact
pixel-to-point picking, selections and grounded handles that persist across steps, geometric and Mask3D proposals,
measurements and spatial relations, and edits that a person approves. The same engine drives an Open3D GUI, where
you can watch every step, approve, interrupt or give a hint by clicking, and a CLI; every step is logged and can be
replayed. It works with any OpenAI-compatible endpoint, and the same agent is evaluated zero-shot on ten ScanNet
benchmarks covering question answering, captioning, situated reasoning, hallucination and grounding, each with its
public metric.

| System | Input to model | Action interface | Grounding output | Persistent handles/state | Human-in-loop GUI | Logged replay | Model-agnostic endpoint | Benchmarks reported |
|---|---|---|---|---|---|---|---|---|
| **point-cloud-harness (ours)** | Rendered RGB views with overlays; tool results as text | Validated JSON actions (`pch/1`): camera, picking, selections, proposals, measurement, relations, approved edits | Handles: object/point set/box; text answer | Yes (selections, handles across steps) | Yes (Open3D: watch, approve, interrupt, click hints) | Yes (every step) | Yes (any OpenAI-compatible) | ScanQA, Scan2Cap, SQA3D, Real-3DQA, MSQA, ScanReQA, 3D-POPE, ScanRefer, Multi3DRefer |
| [AgentGrounder](https://arxiv.org/abs/2605.25901) | Object table (Mask3D, offline) via tools; renders on demand | Tool calls (retrieval, geometric scoring, planning, rendering) | Object id → box, plus rationale | ? | No | ? | Local Ollama (Qwen3-VL-32B); swapping not documented | ScanRefer (1k subsample), Nr3D |
| [SeeGround](https://arxiv.org/abs/2412.04383) | One rendered image with id markers + text object list | None (fixed viewpoint rule, one VLM call) | Object id → box | No | No | ? | ? (Qwen2-VL-72B) | ScanRefer, Nr3D |
| [SPAZER](https://arxiv.org/abs/2506.21924) | BEV + oblique renders, Mask3D boxes, retrieved camera frames | Staged pipeline; VLM picks the view | Object id → box | ? | No | ? | ? (GPT-4o) | ScanRefer, Nr3D |
| [VLM-Grounder](https://arxiv.org/abs/2410.13860) | Stitched 2D image sequences (no point cloud) | Agent loop with feedback | 2D mask → 3D box | ? | No | ? | ? | ScanRefer, Nr3D |
| [ZSVG3D](https://arxiv.org/abs/2311.15383) | Text (query, object list from Mask3D) | LLM-generated visual programs (code) | Box | No | No | ? | ? (GPT-3.5/4) | ScanRefer, Nr3D |
| [LLM-Grounder](https://arxiv.org/abs/2309.12311) | Text: candidate boxes from tools | Tool calls (Target/Landmark Finder over OpenScene/LERF) | Box | ? | No | ? | ? (GPT-4, GPT-3.5) | ScanRefer |
| [Agent3D-Zero](https://arxiv.org/abs/2403.11835) | BEV image with grid (Set-of-Line), then chosen views | VLM proposes camera poses as text | None (text); SAM regions labelled for segmentation | ? | No | ? | ? (GPT-4V) | ScanQA, ScanNet seg., 3D-LLM held-in |
| [Chain-of-View](https://arxiv.org/abs/2601.05172) | Video frames + BEV + new rendered views | Discrete camera moves + view switch | None (text) | ? | No | ? | Several VLMs tested | OpenEQA, ScanQA, SQA3D |
| [ViewSuite / ViewAgent](https://viewagent.github.io) | Rendered first-person views (Open3D) + top-down view | 12 discrete moves | 6-DoF pose (no object grounding) | ? | No | Rollout replay on project page | 13 VLMs evaluated; ViewAgent fine-tuned | ViewSuite (P2V, V2P, IVP), MindCube |
| [MAG-3D](https://arxiv.org/abs/2604.09167) | RGB frames (optionally point cloud) | Multi-agent: planner, grounding agent, coding agent (programs) | Label + 3D box | Shared scene memory | No | ? | Seed-1.6, GPT-4o tested | Beacon3D, MSQA |
| [3D Visualizer (ply-visualizer)](https://github.com/kleinicke/ply-visualizer) | PNG screenshots via MCP | MCP tools (camera, capture; full profile: selections, measurements, export) | ? | Scene state save/export (full profile) | Yes (viewer) | ? | Any MCP client | None |
| [Open Pointcloud Studio](https://github.com/OpenAEC-Foundation/open-pointcloud-studio) | Text/JSON command results; screenshot tool returns the 3D view as an image | MCP server with one tool per command (open/close scans, camera, section box, select, delete, measure, save views, export, sections, meshing, face detection) | Selections (no grounding answer) | Application state (saved views, undo of up to 8 edits) | Yes (desktop app for direct human work); per-action approval not stated | Not stated | Any MCP client; no built-in model | None for AI (performance figures for point-cloud operations only) |

Entries summarise each project's paper or README as of November 2026; "?" means the source did not say.
