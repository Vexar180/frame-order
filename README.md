# Frame order

Recover a plausible playback order from a directory of shuffled, same-size PNG frames. The solver runs offline on CPU and prints each input filename exactly once, one per line.

## Run with Docker

From the repository root, build the image and run it against the five shuffled frames in the digits example. The example below uses PowerShell.

```powershell
docker build -t frame-order .
docker run --rm --network none --mount "type=bind,source=$((Resolve-Path examples/digits).Path),target=/frames,readonly" frame-order
```

To order another clip, replace `examples/digits` with the directory containing its PNGs. The image includes the model weights and runtime dependencies.

## How the solver works

The solver finishes with a CPU-only RIFE 4.25 Lite pass. It tests
each interior adjacent pair against two predicted intermediate frames. It swaps
the pair when both predictions prefer the exchanged order. On 24 held-out
action clips this restored 42 true joins with zero lost. On 67 transfer clips
it restored 88 and lost 21. These counts score temporal neighbors in either
direction. [Action results](rife/evidence/clips.csv) | [Transfer results](rife/evidence/transfer-clips.csv).

The strong encoding fallback is the default for eligible 32-frame clips.
It reverses the two-cue output when the existing encoding model scores that
direction below −0.25. Across 141 tracking windows from 67 videos, this
corrected seven starts and broke one. The encoding fallback applies only at that length.

This CPU solver builds a path through visually similar frames. For 32 to 64
frames it checks those joins against fine pixel detail and local motion,
including whether frames two positions apart fit together. Detected scrolling
credits keep their original path. A separate rule selects the playback end.

The package runs the pixel solver first. It then looks for embedded frame
numbers, presentation timestamps, or capture times, including EXIF
DateTimeOriginal and subseconds. It requires a complete, unique ordering
and agreement between available fields. Near the pixel solution, a proposed
repair must reduce total adjacent-frame visual distance by more than 1% and
must preserve or improve distance across two-frame steps. Each frame may
move at most one eighth of the clip length, rounded down, with a minimum
allowance of one position. This keeps a metadata-only reversal from changing
playback. The check ignores filenames, filesystem times, and PNG edit times.

For 32 to 64 frames, a motion model and a fixed-setting video encoder can
jointly overrule the initial playback direction. Across 194 confirmation
clips, this corrected seven wrong starting ends and broke one correct start.
Forward transitions rose from 5,230 to 5,476 out of 6,910. Tracking footage
accounted for 25 of the 39 remaining wrong starts.

The join repair raised correct forward transitions from 2,347 to 2,824 out of
3,410 on 110 fresh UCF101 clips (68.8% to 82.8%) with the playback rule held
fixed. It gained 356 more forward transitions on 44 longer UCF101 clips and
lost two on 94 tracking windows. In 27 tracking windows it recovered every
neighbor and played the entire clip backward.

![Shuffled, reconstructed, and original Coastguard footage, with source frame numbers below each panel](coastguard.gif)

Each panel plays the same 48 sampled frames. The numbers show their positions
in the original sample and are added after reconstruction. In this Coastguard
window the solver recovered all 47 transitions in the correct direction.
It also got every neighbor right in both Foreman windows and played both backward.

## Full-solver accuracy and runtime

On 32 robot clips of 96 frames each, the visual path recovered 2,370 of 3,040 true neighboring pairs. After RIFE, the solver recovered 2,431 (80.0%). A pair counts in either playback direction. A fully reversed clip can therefore have every join correct. [Per-clip scores](rife/evidence/open-tsp-clips.csv).

On a separate timing benchmark of four 96-frame clips, median command-line runtime fell from 5.55 to 4.21 seconds after optimization. The pooled median covers three runs per clip per version, including startup and PNG reads. All 18 paired runs across the four robot clips and two shorter inputs produced byte-identical filename output. [Timings and output hashes](rife/evidence/runtime-pass.csv).

## Playback direction on scrolling credits

The solver checks whether bright content on a dark background moves vertically
by a consistent offset. It estimates the shift in eight horizontal regions per
frame, then counts how many adjacent frames agree on a direction. Sustained
scrolling favors upward playback. Other sequences retain the endpoint
brightness rule. Downward-moving bright objects can fool this cue.

| Prespecified sample | Windows | Correct forward transitions before | After |
| --- | ---: | ---: | ---: |
| Big Buck Bunny, Sintel, Tears of Steel | 63 | 1,501 / 2,961 | 1,783 / 2,961 |
| Elephants Dream, evaluated after locking the cue | 21 | 548 / 987 | 783 / 987 |
| Earlier benchmark footage and two additional Xiph sets | 89 | 1,692 / 4,071 | 1,692 / 4,071 |

The film evaluation deliberately emphasizes endings. For each film it samples
14 four-second windows in the last two minutes and seven in the body. Across
four films the cue reversed eleven windows, each of which had all 47 adjacent
transitions backward. It preserved all other outputs. This sample measures a
scrolling-credit behavior on this sample.

To compare two pixel-ordering implementations on a local movie, supply the
candidate scripts to the scrolling benchmark. The example assumes a baseline
script named `previous.py` and uses PyAV 16.1.0 to decode frames.

```sh
python benchmark_scroll.py movie.ogv previous.py order.py
```

The regression test used the ed_1024.ogv release linked by the
[Elephants Dream project](https://orange.blender.org/download/).
This comparison exercises the standalone pixel-ordering stage. The Docker command above runs the full solver.

## Early pixel-path benchmark on real footage

Each cell gives **adjacent / forward** counts out of 94 transitions across two
windows. Adjacent counts a true neighboring pair in either direction. Forward
requires the original direction as well. Each window was solved independently.

| Clip | Split | Original solver | With segment reversal |
| --- | --- | ---: | ---: |
| Foreman | Development | 94 / 0 | 94 / 0 |
| Coastguard | Development | 94 / 47 | 94 / 47 |
| Carphone | Development | 78 / 10 | 84 / 7 |
| Akiyo | Held out | 83 / 15 | 84 / 33 |
| Hall Monitor | Held out | 94 / 47 | 94 / 47 |
| Container | Held out | 94 / 0 | 94 / 0 |
| **Total** | | **537 / 119** | **544 / 134** |

The pixel-path solver with segment reversal recovered 272 of 282 neighboring pairs on held-out clips.
Only 80 of those 282 transitions ran forward. The darker-endpoint heuristic is
a weak direction cue. Across these twelve runs the updated solver took
0.34 to 0.40 seconds per window on the test machine, including Python startup
and PNG reads. Runtime excludes extracting the test frames and writing the GIF.

### Reproduce

Download the six QCIF Y4M files from the [Xiph test collection](https://media.xiph.org/video/derf/).
Save each as its clip name in a cache directory, for example
`coastguard.y4m` or `hall_monitor.y4m`. The clips are 176 by 144 pixels.
With the NumPy and Pillow versions listed in the Dockerfile, run these commands from the repository root.

```sh
python benchmark.py /path/to/cache order.py dev --demo coastguard.gif
python benchmark.py /path/to/cache order.py holdout
```

Each clip contributes 48 consecutive frames starting at zero-based index 12,
then 48 frames sampled every third frame starting at index 84. The benchmark
assigns random filenames using seed 20261124 and checks that each solver
returns a permutation. The animation uses the second Coastguard window.
The benchmark measures short windows from six standard-definition clips.

## Playback direction on 288 clips

Five playback rules were compared on identical frame joins across action, tracking, RGB-D camera, and robot footage. Full-context scoring used all available frames on clips shorter than 96 frames. The consecutive rule recovered 15,280 exact forward transitions, and the interleaved rule picked the correct starting end on 197 of 288 clips.

[Evidence chart and ten side-by-side playback examples](playback-evidence/README.md) · [Benchmark report](playback-evidence/report.md) · [Per-clip results](playback-evidence/results.csv)

## Attribution

The CPU interpolation stage uses [Practical-RIFE](https://github.com/hzwer/Practical-RIFE) 4.25 Lite. The bundled code and weights are accompanied by the [upstream MIT license](rife/LICENSE).
