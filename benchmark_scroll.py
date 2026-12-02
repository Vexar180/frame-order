"""Compare two solver entry points on prespecified windows of an edited film."""
import argparse
import csv
from pathlib import Path
import random
import subprocess
import sys
import tempfile

import av
from PIL import Image


def extract(container, stream, start):
    container.seek(int(start / stream.time_base), stream=stream)
    frames = []
    for frame in container.decode(stream):
        if frame.time + 1e-5 < start + len(frames) / 12:
            continue
        image = frame.to_image()
        image.thumbnail((320, 240), Image.Resampling.LANCZOS)
        frames.append(image)
        if len(frames) == 48:
            return frames
    raise ValueError(f"Missing frames at {start:.3f} seconds")


def run(solver, directory, names):
    output = subprocess.check_output([sys.executable, solver, directory], text=True).splitlines()
    if sorted(output) != sorted(names):
        raise ValueError(f"{solver} returned an invalid permutation")
    return [names.index(name) for name in output]


def forward(sequence):
    return sum(b == a + 1 for a, b in zip(sequence, sequence[1:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("film", type=Path)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    writer = csv.writer(sys.stdout)
    writer.writerow(["window", "baseline_forward", "candidate_forward", "changed"])
    names = [f"{n:08d}.png" for n in random.Random(20261124).sample(range(10**8), 48)]
    with av.open(str(args.film)) as container:
        stream = container.streams.video[0]
        duration = float(stream.duration * stream.time_base) if stream.duration else container.duration / av.time_base
        if duration < 120:
            raise ValueError("This evaluation schedule requires a film of at least 120 seconds")
        windows = [(f"tail{t}", duration - t) for t in range(16, 121, 8)]
        windows.extend((f"body{p}", duration * p / 100) for p in (10, 20, 30, 40, 60, 70, 80))
        for label, start in windows:
            with tempfile.TemporaryDirectory() as tmp:
                for image, name in zip(extract(container, stream, start), names):
                    image.save(Path(tmp) / name)
                baseline = run(args.baseline, tmp, names)
                candidate = run(args.candidate, tmp, names)
            if candidate != baseline and candidate != baseline[::-1]:
                raise AssertionError("The candidate changed the undirected path")
            writer.writerow([label, forward(baseline), forward(candidate), candidate != baseline])


if __name__ == "__main__":
    main()
