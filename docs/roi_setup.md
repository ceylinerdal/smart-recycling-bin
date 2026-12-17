# Setting the ROI on the real bin

The ROI (region of interest) is the part of the camera image the vision system looks at:
**only the chamber floor**, where the item lands. Everything else (walls, the slot the item
falls through, the gate, the world outside the bin) is cut away before anything else
happens - also before the face check and before an image could ever be stored.

```
 camera view                              ROI = floor only
┌──────────────────────────────┐        ┌──────────────────────────────┐
│ wall                         │        │                              │
│   ┌──────────────────────┐   │        │   ┌──────────────────────┐   │
│   │ floor        ▓▓ gate │   │   →    │   │ ┌──────────────┐     │   │
│   │                      │   │        │   │ │   ROI        │     │   │
│   │                      │   │        │   │ └──────────────┘     │   │
│   └──────────────────────┘   │        │   └──────────────────────┘   │
└──────────────────────────────┘        └──────────────────────────────┘
```

Why not the whole image? The trigger decides "an item arrived" from what changed in the ROI.
A wall that the LED lights differently, the gate opening, a hand at the slot or a person
next to the bin would all count as change. And the face guard only has to drop frames
where a face reaches the ROI.

## Before the bin exists (laptop tests)

Keep the default ROI or set a rough one; it does not have to be exact. On the MacBook,
point the camera at a piece of brown cardboard (or a sheet of paper) on the table and run `smartbin roi --auto --camera 1`
(below) - or set it by hand with `smartbin roi X Y W H`.

## On the real bin: 3 commands, about 5 minutes

Do this once after the camera is screwed in place, and again only if the camera or the
LED is moved.

1. **Empty bin, LED on, lid closed, nobody looking into the bin.**
2. Find the floor by itself:
   ```
   smartbin roi --auto --camera 1
   ```
   It looks at 15 frames of the empty bin (nothing is stored), takes the colour in the
   **middle** of the view as the floor colour, finds the plain area of that colour around
   the middle, puts the largest rectangle inside it, keeps a 5 % margin from its edges and
   saves it to `configs/local.yaml`. Use `--dry-run` to only print it.
3. Check it:
   ```
   smartbin preview --camera 1
   ```
   The ROI box must lie on the floor only. Drop a few items: the yellow item box must
   follow them, and the empty floor must stay `floor empty`.
4. Only if the box is wrong: read the grid in the preview (0.1 steps) and set it by hand,
   ```
   smartbin roi 0.25 0.30 0.50 0.45
   ```
   (x, y of the top-left corner, width, height - fractions of the image).

## When `--auto` refuses

| Message | Cause | Fix |
|---|---|---|
| the view is too dark | LED off, lid open at night | switch the LED on |
| the centre of the view is not plain floor | an item lies in the middle, or the camera does not look at the floor | empty the bin; aim the camera at the middle of the floor |
| the plain floor covers only N % | patterned / mid-grey floor, strong shadow, item in the bin | plain matte kraft-cardboard floor (`docs/webcam.md`), even light, empty bin |
| a face is in view | someone looks into the bin | step away, run again |

## Why it is not automatic all the time

The ROI is found **once, at set-up**, and then stays fixed:
- the trigger learns the empty floor inside the ROI; a ROI that moved during sorting would
  make every frame look like a new item;
- an item lying in the bin could be taken for the edge of the floor and shrink the ROI;
- a fixed ROI is what the test results and the report refer to.

If the camera is knocked out of place, the trigger notices (the view stops matching the
learned floor) and relearns after ~30 s; run `smartbin roi --auto` again to re-centre.

Settings: `roi_auto:` in `src/smartbin_vision/default.yaml` (frames, colour tolerance,
margin, minimum floor area). Code: `src/smartbin_vision/floor_roi.py`.
