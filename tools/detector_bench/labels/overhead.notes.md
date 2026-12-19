# Labels for the `overhead` set

40 frames (1920x1080) from a phone video held above the floor (`IMG_9090.MOV`).

## How they were made

1. I looked at every frame on a copy with a 100 px grid drawn on it and wrote
   down a box by eye for every target object.
2. I ran three detectors at a low threshold as a drawing aid: YOLOv8m (COCO),
   YOLO-World v2 m and YOLOE-11m (text prompts). Where a candidate box agreed
   with my eye box (IoU >= 0.75, whatever its label), I used the candidate
   box as the rough box. Otherwise I kept my eye box. I set every label myself.
3. I refined each rough box with SAM 2.1-S (box prompt, CPU) and took the
   bounding box of the mask, but only if the mask was 30-100% of the rough box
   area and its bounding box stayed within the rough box grown by 6% (at least
   6 px) on each side. Otherwise I kept the rough box.
4. I rendered every frame with its boxes plus zoomed crops of each box and
   viewed all of them. 14 boxes needed a fix: I redrew them by eye, re-snapped
   10 of them and set 4 robot boxes by eye. Then I viewed the changed frames
   again.

Scripts, candidates and review images are in `DETBENCH_DATA/scripts/labelling_overhead/`.
Contact sheets are in `DETBENCH_DATA/labels_review/overhead/`.

## Counts

| class | total | hard |
|---|---|---|
| apple | 40 | 0 |
| orange | 40 | 0 |
| bottle | 52 | 2 |
| cup | 40 | 0 |
| laptop | 40 | 0 |
| robot | 40 | 0 |
| umbrella, book | 0 | 0 |
| **all** | **252** | **2** |

Every frame has at least one target. Sources of the rough boxes: 232 came from
detector candidates (YOLOv8m 148, YOLO-World v2 m 58, YOLOE-11m 26) and 20 were
drawn by eye. 46 of those 232 candidates had the wrong model label and I
corrected it. Examples: the apple was called "bowl", the orange "apple", the
lying bottle "person" or "skateboard", the robot "car", "motorcycle",
"dining table" and other COCO classes, and the laptop "tv". 246 final boxes are
SAM-snapped. 6 are by eye: 4 robot boxes, plus the 2 hard bottles, which are
too blurred for SAM.

## Judgement calls

- **Laptop.** It is a tablet in an open keyboard folio. I labelled it laptop
  and the box covers the screen, keyboard and the foot of the stand.
- **Two bottles.** A dark bottle with a pink cap and label lies on its side at
  the lower left in all 40 frames. A pink/red bottle with a white cap stands
  upright in 10 frames (t = 40.3 to 82.6 s, moved by a person between them).
  Both are labelled bottle.
- **Hard bottles in `oh_t0055.7` and `oh_t0086.4`.** There is a motion-blurred
  pink blob at the top edge next to a foot. The standing bottle is missing from
  the floor in exactly these frames, so I read the blob as the bottle being
  carried. Both are marked hard, because I cannot really tell what it is.
- **Robot.** The box includes everything attached to the TurtleBot: the red
  flag, the wooden plate, cables and the white plug hanging off it. It excludes
  the shadow and the floor tag. In 40.3 and 78.7 the robot's red cable sits
  next to the tag, so part of the tag falls inside the box anyway.
- **Robot against the lying bottle (25.0 to 36.5).** The bottle's base is lit
  red by the robot's LED. I counted that red end as bottle and ended the
  bottle box there. In 32.7 SAM pulled the robot mask onto it, so I set that
  robot box by eye. In 28.8 the robot's clear plate overlaps the bottle end,
  so the two boxes overlap.
- **Robot over the floor tag (17.3, 21.1, 78.7).** SAM merged the robot with
  the tag or missed a plug on the robot, so I set these boxes by eye from
  zoomed crops.
- **Robot over the laptop's keyboard corner (124.8 to 136.3).** The boxes
  overlap. The laptop stays well over half visible, so it is not hard.
- **Small parts the detector boxes clipped.** These were the cup handle (28.8,
  117.1), the robot's wheels or side (9.6, 128.7) and the orange's edge (32.7,
  74.9, 105.6, 117.1, 151.7). I fixed them by redrawing the rough box and
  snapping again.
- **Orange edge.** The orange has a soft, blurred rim. Where SAM's mask
  included the rim I kept it.
- **Not labelled:** the white Reachy robot and its orange Blaisdell's box
  (detectors call the box "book"), shoes and slippers (detectors call them
  "cup"), feet and legs, the floor tag, napkins and plates.
- **Frame edges.** No target is cut off by the frame edge. The laptop touches
  the top edge in 21.1 and 25.0 but is whole.
