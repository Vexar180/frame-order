# Playback on matched frame paths

Correct start means that the first output frame was recorded before the last. Exact forward transitions count consecutive source frames in recorded order. Each method receives the same reconstructed path. Missing or misleading joins can still lower the transition count even with the right starting end.

Each recording supplies its middle 96 frames or its entire available clip when shorter. Original source pixels and opaque shuffled filenames are used. For shorter clips the three consecutive 32-frame views overlap. The three interleaved views each take one frame from each of 32 temporal bins, together covering every available frame. A view never repeats a frame. Where views overlap, their votes are correlated. Middle 32 uses only the middle window as the control. Agreement uses the previously frozen -1.0 threshold for both full-context scores.

Counts pool clips and give each clip one vote. The comparison covers the earlier 170 action/tracking recordings, 19 previously studied RGB-D clips and 99 previously measured robot clips. These are existing benchmark sources; the longer-context nonrobot comparisons and short-clip adaptation are new. The robot rule was identified on 24 of the 99 robot clips, and the agreement threshold was chosen using another 24. Interpret pooled scores descriptively.

## Action

96 clips. Available lengths 63 to 96 frames.

| Rule | Correct starts | Fixes / breaks vs. locked | Exact forward transitions |
| --- | ---: | ---: | ---: |
| Locked | 70/96 | 0 / 0 | 6191/8988 |
| Middle 32 | 71/96 | 12 / 11 | 6018/8988 |
| Consecutive | 71/96 | 13 / 12 | 6135/8988 |
| Interleaved | 66/96 | 19 / 23 | 5347/8988 |
| Agreement | 72/96 | 2 / 0 | 6279/8988 |

## DAVIS dev

30 clips. Available lengths 52 to 96 frames.

| Rule | Correct starts | Fixes / breaks vs. locked | Exact forward transitions |
| --- | ---: | ---: | ---: |
| Locked | 15/30 | 0 / 0 | 1125/2261 |
| Middle 32 | 16/30 | 10 / 9 | 1067/2261 |
| Consecutive | 13/30 | 9 / 11 | 919/2261 |
| Interleaved | 14/30 | 8 / 9 | 1133/2261 |
| Agreement | 14/30 | 0 / 1 | 1060/2261 |

## DAVIS challenge

30 clips. Available lengths 35 to 96 frames.

| Rule | Correct starts | Fixes / breaks vs. locked | Exact forward transitions |
| --- | ---: | ---: | ---: |
| Locked | 12/30 | 0 / 0 | 829/2192 |
| Middle 32 | 14/30 | 6 / 4 | 1062/2192 |
| Consecutive | 18/30 | 11 / 5 | 1376/2192 |
| Interleaved | 16/30 | 10 / 6 | 1297/2192 |
| Agreement | 12/30 | 0 / 0 | 829/2192 |

## Pedestrians

14 clips. Available lengths 96 to 96 frames.

| Rule | Correct starts | Fixes / breaks vs. locked | Exact forward transitions |
| --- | ---: | ---: | ---: |
| Locked | 8/14 | 0 / 0 | 754/1330 |
| Middle 32 | 8/14 | 3 / 3 | 754/1330 |
| Consecutive | 9/14 | 4 / 3 | 849/1330 |
| Interleaved | 9/14 | 3 / 2 | 849/1330 |
| Agreement | 9/14 | 1 / 0 | 849/1330 |

## RealSense

11 clips. Available lengths 96 to 96 frames.

| Rule | Correct starts | Fixes / breaks vs. locked | Exact forward transitions |
| --- | ---: | ---: | ---: |
| Locked | 4/11 | 0 / 0 | 350/1045 |
| Middle 32 | 6/11 | 4 / 2 | 533/1045 |
| Consecutive | 5/11 | 4 / 3 | 438/1045 |
| Interleaved | 8/11 | 4 / 0 | 718/1045 |
| Agreement | 4/11 | 0 / 0 | 350/1045 |

## Kinect

8 clips. Available lengths 96 to 96 frames.

| Rule | Correct starts | Fixes / breaks vs. locked | Exact forward transitions |
| --- | ---: | ---: | ---: |
| Locked | 6/8 | 0 / 0 | 531/760 |
| Middle 32 | 5/8 | 1 / 2 | 550/760 |
| Consecutive | 4/8 | 1 / 3 | 455/760 |
| Interleaved | 7/8 | 2 / 1 | 527/760 |
| Agreement | 6/8 | 0 / 0 | 531/760 |

## Robot

99 clips. Available lengths 96 to 96 frames.

| Rule | Correct starts | Fixes / breaks vs. locked | Exact forward transitions |
| --- | ---: | ---: | ---: |
| Locked | 58/99 | 0 / 0 | 4129/9405 |
| Middle 32 | 70/99 | 26 / 14 | 4762/9405 |
| Consecutive | 76/99 | 30 / 12 | 5108/9405 |
| Interleaved | 77/99 | 34 / 15 | 5106/9405 |
| Agreement | 66/99 | 9 / 1 | 4526/9405 |

## Original 170

170 clips. Available lengths 35 to 96 frames.

| Rule | Correct starts | Fixes / breaks vs. locked | Exact forward transitions |
| --- | ---: | ---: | ---: |
| Locked | 105/170 | 0 / 0 | 8899/14771 |
| Middle 32 | 109/170 | 31 / 27 | 8901/14771 |
| Consecutive | 111/170 | 37 / 31 | 9279/14771 |
| Interleaved | 105/170 | 40 / 40 | 8626/14771 |
| Agreement | 107/170 | 3 / 1 | 9017/14771 |

## All nonrobot

189 clips. Available lengths 35 to 96 frames.

| Rule | Correct starts | Fixes / breaks vs. locked | Exact forward transitions |
| --- | ---: | ---: | ---: |
| Locked | 115/189 | 0 / 0 | 9780/16576 |
| Middle 32 | 120/189 | 36 / 31 | 9984/16576 |
| Consecutive | 120/189 | 42 / 37 | 10172/16576 |
| Interleaved | 120/189 | 46 / 41 | 9871/16576 |
| Agreement | 117/189 | 3 / 1 | 9898/16576 |

## Under 96

68 clips. Available lengths 35 to 95 frames.

| Rule | Correct starts | Fixes / breaks vs. locked | Exact forward transitions |
| --- | ---: | ---: | ---: |
| Locked | 35/68 | 0 / 0 | 2524/5081 |
| Middle 32 | 37/68 | 16 / 14 | 2632/5081 |
| Consecutive | 37/68 | 19 / 17 | 2703/5081 |
| Interleaved | 36/68 | 18 / 17 | 2875/5081 |
| Agreement | 34/68 | 0 / 1 | 2459/5081 |

## All clips

288 clips. Available lengths 35 to 96 frames.

| Rule | Correct starts | Fixes / breaks vs. locked | Exact forward transitions |
| --- | ---: | ---: | ---: |
| Locked | 173/288 | 0 / 0 | 13909/25981 |
| Middle 32 | 190/288 | 62 / 45 | 14746/25981 |
| Consecutive | 196/288 | 72 / 49 | 15280/25981 |
| Interleaved | 197/288 | 80 / 56 | 14977/25981 |
| Agreement | 183/288 | 12 / 2 | 14424/25981 |
