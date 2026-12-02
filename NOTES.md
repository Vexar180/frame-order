# Frame order

RIFE 4.25 Lite is the final adjacent-swap pass. Robot elevator footage gained
61 true joins across 12 recordings, but one elevator recording both gained and
lost seven. Use the per-clip results when evaluating changes. [Per-clip transfer results](rife/evidence/transfer-clips.csv).

I treated reconstruction as a path through the frames. Each frame is reduced to
a thumbnail. Coarse RGB cells capture the overall scene, while grayscale pixels
and their horizontal and vertical differences capture moving detail. The filename
baseline in order.js ignores the pixels and is included for comparison.

The solver joins visually similar endpoints into chains. Each frame can have at
most two neighbors, and a link cannot close a loop. Each pass keeps up to eight
candidate neighbors per free endpoint, then recalculates after merging chains.
This bounds distance-matrix memory, though the first pass still compares every
pair. The darker endpoint comes first as a weak guess at playback direction.

The offline Docker run returned the five supplied digits in ascending order.
On shuffled synthetic sequences it recovered all neighboring pairs for a
40-frame camera pan, a 32-frame moving spot, and a 20-frame fade. The pan
played backward. I also checked that empty and single-frame inputs and a set
of identical images preserved the expected output filenames and counts.

Local similarity gives little evidence about time direction. It can also join
the wrong moments across a cut, in a repeated motion, or when a camera returns
to the same view. Identical frames are interchangeable.

On real footage the greedy path missed 16 neighboring pairs across the two
Carphone windows. I tried reversing segments of up to 48 frames when their
new boundary links reduced total Euclidean distance. This recovered six more
Carphone pairs, although three fewer pairs ran forward. Doubling thumbnail
resolution recovered fewer Carphone pairs than refinement alone. Suppressing
global brightness differences gave the same development counts as refinement
alone. I kept the original features, added the reversal pass, and evaluated
that version on three additional clips. Full counts and reproduction commands
are in the README.

A pixel-change direction cue improved the development score but lost 136
correct forward transitions on 24 windows from eight new videos. A second
candidate that matched moving patches lost 9 on a separate 14-window test.
I kept the existing path builder. The new direction cue only changes playback
when enough frame pairs show consistent vertical scrolling on a dark field.
On a fourth film it corrected five entire backward windows. It does not solve
general direction ambiguity or establish the order of unrelated shots.

I tested whether a MoViNet-A0 video model could choose which end of an
already reconstructed sequence to play first. On 126 held-out 32-frame
clips (96 UCF101 action clips and 30 DAVIS tracking scenes), the locked
solver picked the correct end on 100. A linear direction classifier using
MoViNet features picked it on 67. It corrected 13 backward clips and
reversed 46 that had played forward, reducing exact forward transitions
from 3,061 to 2,019 out of 3,906. Even with the frames supplied in their
original order, the classifier recognized forward playback on 65 of 126.
Calibration selected zero overrides, so I kept the existing direction rule.

I also ran [Jumbled Video Fixing](https://github.com/gaur-avvv/Jumbled-Video-Fixing/tree/88770cc622debe1b0ba94c5f449a93feda7f5254)
on the same 126 clips. It picked the correct end on 56 and recovered 1,417
exact forward transitions, compared with 100 and 3,061 for the locked solver.
On 30 new DAVIS tracking scenes it corrected ten backward starts and broke
five correct ones. It gained 39 forward transitions but lost 112 true
neighboring pairs overall. I also tried orienting the locked joins by agreement
with its full sequence. That gained 63 forward transitions on the new scenes
and lost 1,311 on the original comparison. I kept the existing solver.

I trained Oxford's [Made to Order](https://github.com/charigyang/made2order/tree/554be401c0c37033998675e866732be3a43c6e8d)
on 425 separate recordings. On the original 126 comparison clips its direct
32-frame reconstruction recovered 598 true joins out of 3,906. The locked
solver recovered 3,829. With our joins fixed, a calibrated five-frame rule
corrected four starts across 74 tracking clips and broke none, including
two complete corrections on 14 new MOT16 recordings. It also reversed nine
correct UCF101 action clips. Across all 170 clips, exact forward transitions
fell from 3,676 to 3,521. It made no calls on the 19 previously studied
96-frame RealSense and Kinect clips. I kept the existing solver.

I locked a metadata-assisted join repair after testing 126 real clips with
injected PNG frame indices. Accurate indices repaired one clip and added eight
exact forward transitions (3,061 to 3,069). Reversed indices, randomly shuffled
indices, and indices with one random adjacent swap each changed zero outputs.
The pixel solver still chooses playback direction. Misleading local indices
could pass the visual continuity checks on ambiguous footage.
