# Samples

Recorded episodes you can play back, step by step, in the terminal, as an HTML page or in the GUI. Six of them
are benchmark episodes recorded with `gpt-6-astra` on ScanNet scenes. One is a synthetic episode that runs with
nothing downloaded.

| sample | benchmark | what it shows | result |
|---|---|---|---|
| `synthetic_boxes/` | none (built-in scene) | a scripted mock model on `synthetic:boxes3`: candidates, a height measurement, a camera move, a grounded answer | correct (mock) |
| `scanrefer_black_chair/` | ScanRefer | grounding by searching over several steps: Mask3D candidates, a plan view, a front view, a closer view, then an inspection | Acc@0.25 and Acc@0.5 |
| `multi3drefer_two_red_chairs/` | Multi3DRefer | grounding two objects, each one separately | F1@0.25 = F1@0.5 = 1 |
| `sqa3d_chairs_in_front/` | SQA3D | a situated question answered from the observer's own view (`view.ego`) | EM@1 correct |
| `absspatialqa_bookshelf_centre/` | AbsSpatialQA | finding an object and measuring its box to pick a coordinate option | correct |
| `pope_no_trash_can/` | 3D-POPE (adversarial) | checking the candidates before answering "no" | correct |
| `scan2cap_bathtub/` | Scan2Cap | describing a given object after looking at it from three angles | counted at IoU 0.5 (CIDEr is a corpus metric) |

## Playing a sample back

```bash
pch replay samples/synthetic_boxes/run                     # no download needed
pch replay samples/scanrefer_black_chair --html            # writes samples/scanrefer_black_chair/replay.html
pch gui --replay samples/scanrefer_black_chair             # the 3D viewer with the agent's camera path
pch run --scene synthetic:boxes3 --llm mock:samples/synthetic_boxes/mock.txt \
    --task "Which box is the tallest? Ground it in your answer."
```

The ScanNet samples hold no scan data. Playback loads the scene from your own ScanNet v2 copy and checks that it
matches the recording (see docs/DATA.md, section "ScanNet"). If the scan is missing, `pch replay` and
`pch gui --replay` stop and name the scan they need. `pch replay --no-scene` still prints the recorded log and
writes the HTML page.

`python scripts/make_gif.py samples/<name> --out episode.gif` turns a sample into an episode replay GIF: a
1280x800 dashboard rendered offline from the log, not a picture of the GUI (described in
[docs/VISUALIZATIONS.md](../docs/VISUALIZATIONS.md)). This also needs the scene. It is how the GIFs
in `docs/assets/` were made.

## What a sample contains

- `events.jsonl`, `run.json`: the run log. The model is recorded once, in the `model` field of `run.json`.
- `renders/*.png`, `artifacts/first_view_o0.png`: only the images the model was shown.
- `artifacts/`: the final answer, the grounded point ids and the candidate sets (point indices into the scan).
- `task.json`: the task exactly as the agent received it. The scene is given by its neutral id.
- `sample.json`: the benchmark, the original item id and the ScanNet scan the sample needs.
- `expected.json`: the reference answer and the verdict under the benchmark's standard metric. People see this
  in the replay page and the GUI; it was never part of the agent's input.

The run, task and scene identifiers were renamed for this release. Observations, images and model replies are as
recorded. `items.jsonl` lists the six benchmark items, so you can run your own model on them with the benchmark
runner (`--ids-file samples/items.jsonl`).
