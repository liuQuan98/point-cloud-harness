# Visualizations

One recorded episode per benchmark, as an **episode replay GIF**.

> **These are GIFs rendered offline, not screenshots of the GUI.** `scripts/make_gif.py` draws them from a recorded
> run's log, after the fact, for documentation. The interactive Open3D window (`pch gui`) looks and works differently:
> see [GUI.md](GUI.md).

Each frame of a replay GIF is a 1280x800 dashboard with four panels:

- **Scene (top left):** the task, always in full, above the scene seen from an overview camera. On the scene are
  the four starting views, the agent's camera path in amber with the frustum of the current view (a pyramid for a
  perspective view, a box for an orthographic one), and for a situated question the observer as an arrow. At the
  end, the points the agent grounded its answer in turn cyan and the answer appears in a card.
- **Agent (top right):** the model and its reasoning effort, and the total time so far, split into time spent
  waiting for the model and time spent in the harness. Below it: the image the model saw at that step, an agent log
  with each step in plain language (the same wording the GUI uses; the agent's notes in yellow), and a table of the
  operations so far.
- **Progress (bottom left):** one slot per model reply, coloured by the kind of tool used, with one stripe per action
  when a reply holds several and a red cross for an action that failed. The first 10 slots are the requests the
  model is shown; slots 11-15 are the hidden margin in which it is asked to finish.
- **Tool call (bottom right):** the current action, written as `tool(argument=value)`, with its result and the
  agent's note.

The answer is deliberately drawn in neutral colours: the card, its tool tag and its result line are white and
grey, never green or red, so the picture does not suggest a verdict. For the shipped samples the reference verdict
appears as plain grey text under the answer; each section below states it in words. Red marks only tool calls that
failed, and the green clock only shows time.

All episodes come from the run behind the [README results](../README.md#results): model `gpt-6-astra`, track T1 with
Mask3D candidates and their class names, at most 10 model requests per item, on the `release_v1` subset. Its
predictions ship in [results/release_v1/](../results/release_v1/README.md). The GIFs were made with
`scripts/make_gif.py`, which replays a recorded run without calling a model. It loads the scene from your own
ScanNet copy ([docs/DATA.md](DATA.md#scannet)), so you need ScanNet to make a GIF yourself:

```bash
EGL_PLATFORM=surfaceless python scripts/make_gif.py samples/scanrefer_black_chair --out episode.gif
```

Item ids are the benchmarks' original ids. Six of the episodes are also shipped as replayable
[samples](../samples/README.md); for those, the section links to the sample.

**Benchmarks:** [ScanQA](#scanqa) · [Scan2Cap](#scan2cap) · [SQA3D](#sqa3d) · [Real-3DQA](#real-3dqa) ·
[MSQA](#msqa) · [RelSpatialQA](#relspatialqa) · [AbsSpatialQA](#absspatialqa) · [3D-POPE](#3d-pope) ·
[ScanRefer](#scanrefer) · [Multi3DRefer](#multi3drefer)

## ScanQA

![ScanQA episode replay GIF: what is above the recycling bin](assets/episode_scanqa.gif)

- **Item:** `val-scene0356-2` (scan `scene0356_00`)
- **Question:** What is above the recycling bin?
- **Answer:** A shelf
- **Reference:** "shelf" or "shelf of desk". Correct under EM@1.

The agent asked Mask3D for candidates, inspected the bin and the shelf candidates together up close, checked with a
relation query that the shelf's centre is above the bin's (by 0.17 m), and grounded the shelf, with the bin as the
reference.

## Scan2Cap

![Scan2Cap episode replay GIF: describing a bathtub](assets/episode_scan2cap.gif)

- **Item:** `scene0702_00|9` (scan `scene0702_00`), sample
  [scan2cap_bathtub](../samples/scan2cap_bathtub)
- **Task:** Describe this object (the object is given as a Mask3D proposal, outlined in cyan).
- **Answer:** This is a light-colored bathtub with raised sides and a deep basin, positioned against the bathroom wall
  beside and in front of a white toilet.
- **Reference:** five annotator captions, for example "The white bath tub against the wall. It is to the left of the
  toilet." No per-item verdict: Scan2Cap is scored with corpus CIDEr over all items. The given proposal overlaps
  the annotated bathtub with IoU 0.99, so this caption is counted at IoU 0.5.

The agent inspected the given object on its own, looked at it in its surroundings from an oblique angle, zoomed in
3x, and then described it.

## SQA3D

![SQA3D episode replay GIF: counting the chairs in front of the observer](assets/episode_sqa3d.gif)

- **Item:** `220602022057` (scan `scene0494_00`), sample
  [sqa3d_chairs_in_front](../samples/sqa3d_chairs_in_front)
- **Situation:** I am leaning on the door behind me and can see the whiteboard.
- **Question:** How many chairs are in front of me?
- **Answer:** 4
- **Reference:** "four". Correct under EM@1.

The agent looked through the observer's eyes twice (`view.ego`, the second time 30 degrees down), asked for Mask3D
candidates, inspected four chairs together and grounded all four.

## Real-3DQA

![Real-3DQA episode replay GIF: are the bookshelves on my left or right](assets/episode_real3dqa.gif)

- **Item:** `220602027761` (scan `scene0300_00`)
- **Situation:** I am picking up my backpack with a chair to my left within reach.
- **Question:** Are the bookshelves on my left or right?
- **Answer:** Right
- **Reference:** "right". Correct under EM.

The agent looked through the observer's eyes, turned the view 90 degrees to the right, where the two bookshelves
are, and marked a point on one of them.

## MSQA

![MSQA episode replay GIF: the lamp and the nightstand on the observer's right](assets/episode_msqa.gif)

- **Item:** `msqa_3854` (scan `scene0389_00`)
- **Situation:** At 4 o'clock, a white and blue bed and a colorful picture on the wall. In my 5 o'clock direction,
  there is a brown and olive green chair made of wood and fabric, and a black tv.
- **Question:** What is the relationship between the lamp and the nightstand near me on my right?
- **Answer:** Above the nightstand
- **Reference:** "the lamp is above the nightstand." Judge score 5 of 5. MSQA is scored with an LLM judge
  (GPT-score, judge scores in [results/release_v1/judge_scores.json](../results/release_v1/judge_scores.json)); a
  score of 4 or more is counted as correct here.

The agent turned the observer's view 90 degrees to the right, moved the camera closer to the bedside, and marked one
point on the lamp and one on the nightstand before answering.

## RelSpatialQA

![RelSpatialQA episode replay GIF: what is on the gray square chair](assets/episode_relspatialqa.gif)

- **Item:** `val-scene0300-35-0` (scan `scene0300_00`)
- **Question:** What is on the gray square chair?
- **Answer:** A backpack
- **Reference:** "the backpack". Correct under EM-R (and EM). Partially correct for the primary metric: RelSpatialQA's
  group accuracy needs every question of a group right, and in this group of four the agent answered "A desk" to
  "What is under the backpack?" (reference: the gray square chair), so the group does not count.

The agent zoomed in, asked Mask3D for candidates, inspected three candidates around the chair and then the object on
the chair up close, and grounded the backpack, with the chair as the reference.

## AbsSpatialQA

![AbsSpatialQA episode replay GIF: the centre coordinate of a bookshelf](assets/episode_absspatialqa.gif)

- **Item:** `val-scene0064-59` (scan `scene0064_00`), sample
  [absspatialqa_bookshelf_centre](../samples/absspatialqa_bookshelf_centre)
- **Question:** The long short bookshelf would be on the right if you were sitting in a tan leather chair. What's the
  central coordinate of the long short bookshelf? Options: A (1.07, 1.17, 1.52), B (0.95, -0.45, 1.01),
  C (1.07, 0.88, 1.50), D (-0.43, 3.23, 1.86). (Wording as in the benchmark, shortened.)
- **Answer:** B
- **Reference:** B. Correct under accuracy.

The agent looked from the front at the coordinate of option B, asked for Mask3D candidates, inspected the bookshelf
candidate, measured its box and answered with the option closest to the box centre.

## 3D-POPE

![3D-POPE episode replay GIF: are there any trash cans in the room](assets/episode_pope.gif)

- **Item:** `scene0314_00$adversarial_template_1$2` (scan `scene0314_00`, adversarial sampling), sample
  [pope_no_trash_can](../samples/pope_no_trash_can)
- **Question:** Are there any trash cans in the room?
- **Answer:** No
- **Reference:** no. Correct under accuracy.

The agent asked for Mask3D candidates, inspected one of them in context, and answered no, noting that occluded parts
of the room cannot be ruled out.

## ScanRefer

![ScanRefer episode replay GIF: the black chair with three chairs to its left](assets/episode_scanrefer.gif)

- **Item:** `scene0088_00|8|2` (scan `scene0088_00`), sample
  [scanrefer_black_chair](../samples/scanrefer_black_chair)
- **Description:** the chair is black and is near a wall. the chair has three to the left of it.
- **Answer:** the black chair at the right end of the row of four near the wall (grounded as points)
- **Reference:** the annotated chair. Correct under Acc@0.25 and Acc@0.5 (box IoU 0.74).

The agent asked for Mask3D candidates, looked at the room from the top, inspected one chair, looked again from the
front and from closer up, compared that chair with three others in one inspection, and grounded it.

## Multi3DRefer

![Multi3DRefer episode replay GIF: two small red chairs next to the blue couch](assets/episode_multi3drefer.gif)

- **Item:** `scene0081_00|0` (scan `scene0081_00`), sample
  [multi3drefer_two_red_chairs](../samples/multi3drefer_two_red_chairs)
- **Description:** a small square-shaped red chair is positioned next to a long blue couch.
- **Answer:** two small square red chairs beside the blue couch, each grounded separately
- **Reference:** two annotated objects (labelled "ottoman" in ScanNet). F1@0.25 = F1@0.5 = 1.00.

The agent asked for Mask3D candidates, inspected the ones next to the couch, took a top view, selected the second
chair with a polygon, and grounded both chairs, one group of points each.

## About these episodes

The episodes were picked to be illustrative: mostly correct, short, and with camera moves and candidate marks that
show what the agent does. They are not a random sample, and most items are harder than these. The measured scores are
in the [README results](../README.md#results) and [docs/RESULTS.md](RESULTS.md).
