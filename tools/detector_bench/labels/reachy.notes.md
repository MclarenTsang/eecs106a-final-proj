# Labels for the `reachy` frame set

74 frames (48 `run1_*`, 25 `run2_*`, `ss1.png`), all 752x423, labelled by hand on 2026-12-18.

## How the labels were made

- Each frame was viewed on a grid with candidate boxes from two detectors run at a
  low threshold: YOLOv8m (COCO) and YOLOv8m-World v2 with the target phrases.
  The candidates helped with drawing but did not decide the labels. Unclear areas
  were viewed again as zoomed crops with a 10 px grid.
- The camera does not move within a recording: phase correlation puts every frame
  within 0.3 px of the first frame of its run. Objects that stay put therefore got
  one rough box per recording, read by eye, and that box was used in every frame
  of the run. Moving or hidden objects (the TurtleBot, a second pink bottle that
  people carried around, the book) and objects that were absent or partly hidden
  were set frame by frame. 29 rough boxes came straight from a detector candidate
  (28 from YOLO-World, 1 from YOLOv8m). The other 443 were drawn by eye.
- Every rough box was snapped with SAM 2.1-S (ultralytics, CPU). The box was
  prompted, and the tight box around the returned mask was kept when the mask
  passed two checks. First, its area had to be 30-100% of the rough box. Second,
  its bounding box had to stay inside the rough box grown by max(5 px, 12%), so a
  mask that spread onto the floor, the plate or a neighbouring object failed.
  Specks under 5% of the mask were dropped first. 469 of 472 boxes were snapped.
  3 were kept as drawn by eye because SAM spread onto something else:
  `ss1.png` robot (SAM took in the floor tag behind it), and the umbrella in
  `run2_t0095.5` and `run2_t0113.1` (legs split it, or SAM spread past them).
- Each frame was rendered at 2x with its final boxes and SAM outlines and checked
  by eye. 7 frames were fixed and checked again. Contact sheets of the final
  overlays are in `DATA/labels_review/reachy/`. The scripts are in
  `DATA/scripts/labelling_reachy/`; `spec.py` holds the rough boxes.

## Counts

| class    | boxes | hard |
|----------|------:|-----:|
| apple    |    74 |    0 |
| orange   |    70 |    0 |
| bottle   |    68 |    4 |
| cup      |    74 |    0 |
| laptop   |    74 |    1 |
| umbrella |    25 |    4 |
| book     |    13 |    1 |
| robot    |    74 |    5 |
| total    |   472 |   15 |

Every frame has at least one target object. No frame is empty.

## Judgement calls

- Bottles. `run1` has two bottles. One is a purple-labelled bottle that stays
  lying on the floor at the left. The other is a pink drink bottle that people
  put down and pick up in different places. Both are labelled `bottle` wherever
  they can be seen, held in a hand too (`run1_t0193.5`). The pink bottle appears
  in 20 frames. The `ss1.png` bottle is green.
- The left bottle with the robot in front of it (`run1_t0046.5`, `t0060.5`,
  `t0064.0`, `t0183.0`) shows only its cap and shoulder, about 45-51% of its usual
  mask area. Box on the visible part, hard. In `run1_t0011.6` an arm hides it
  completely, so it is not labelled there.
- The orange is not labelled where the robot hides it completely: `run1_t0039.5`,
  `t0172.5`, `t0263.5` and `t0274.0`. In `run1_t0260.0` the robot hides its
  lower part. In `t0071.0`, `t0074.5` and `t0197.0` the pink bottle hides its
  right edge. In all of these the box covers the visible part and the orange is
  not hard.
- Disagreement with the extraction notes: in `run1_t0036.0` I see the whole
  orange, with the robot beside it and not in front, so it is not hard.
- Robot marked hard: behind the laptop (`run1_t0088.5`, `run2_t0071.0`), cut by
  the right edge with less than half in frame (`run1_t0095.5`, `run1_t0102.5`),
  and a thin strip between an arm and the laptop (`run2_t0067.5`). At the right
  edge in `run1_t0106.0` and `t0109.5` more than half is in frame, so not hard.
  The robot is labelled in every frame. Its box covers the visible body, wheels
  and tags, but not the floor tag it sometimes drives over.
- Laptop: when the pink bottle (`run1_t0106`-`t0144.5`, `t0211`-`t0239`) or the
  robot (`run1_t0281.0`, `run2_t0092.1`) covers part of it, the box covers the
  visible part and it is not hard. These cases show 59-64% of its usual area. In
  `run2_t0067.5` an arm covers about half of it, so it is hard.
- Umbrella: in `run2_t0092.1`, `t0095.5`, `t0099.1` and `t0113.1` a person's legs
  stand in front of it and split it into pieces. SAM masks there are 53-73% of
  its usual area. I marked it hard because roughly half is hidden and the visible
  part is fragmented. That follows the brief's rule to mark hard when in doubt.
  The box covers all visible pieces.
- Book: `run2_t0088.5` box on the visible book, which overlaps the robot's base
  and is partly overlapped by the apple, not hard. `run2_t0092.1` is being
  carried at the top edge, motion-blurred and hard to recognise, so hard.
- Apple and orange: fruit only, not the plate or napkin. Laptop: screen plus
  base.
- Not labelled: people, shoes, floor tags (YOLOv8m often calls the floor tag
  `book` or `tv`), napkins, the plate, chairs, the paper bag, cables, and the
  Reachy robot.
