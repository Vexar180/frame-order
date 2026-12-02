"""Local offline candidate. Prints the reconstructed PNG names, one per line."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
import order
from blocks import block_features


class Direction:
    def __init__(self):
        with np.load(ROOT / "broader-head.npz") as data:
            if data["kind"].item() != "block matching":
                raise ValueError("Expected the locked block-matching rule")
            self.scale = data["scale"]
            self.weights = data["w"]
            self.threshold = data["threshold"].item()

    def margin(self, frames):
        blocks = block_features(frames)
        features = np.clip(blocks / self.scale, -6, 6) / np.sqrt(blocks.size)
        return float(features @ self.weights)

    def solve(self, directory, details=False):
        paths = sorted(p for p in Path(directory).iterdir() if p.is_file() and p.suffix.lower() == ".png")
        if not paths:
            return ([], [], False, 0.0) if details else []
        features, light, profiles = zip(*(order.describe(p) for p in paths))
        seq = order.recover(np.stack(features))
        scrolling = order.scroll_direction(profiles, seq)
        if 32 <= len(seq) <= 64 and not scrolling and getattr(self, "repair_joins", True):
            from joins import repair
            seq = repair(paths,seq)
            scrolling = order.scroll_direction(profiles, seq)
        if scrolling < 0 or (scrolling == 0 and light[seq[0]] > light[seq[-1]]):
            seq.reverse()
        baseline = [paths[i] for i in seq]
        called, margin = False, 0.0
        if len(seq) >= 32 and scrolling == 0:
            # For an odd length there are two equally central 32-frame windows.
            starts = sorted({(len(seq)-32)//2, (len(seq)-31)//2})
            margins = []
            for start in starts:
                frames = []
                for path in baseline[start:start+32]:
                    with Image.open(path) as im:
                        frames.append(im.convert("RGB"))
                margins.append(self.margin(frames))
            margin = float(np.mean(margins))
            called = margin != 0 and abs(margin) >= self.threshold
        result = baseline[::-1] if called and margin < 0 else baseline
        names = [p.name for p in result]
        if details:
            return names, [p.name for p in baseline], called, margin
        return names


if __name__ == "__main__":
    for name in Direction().solve(sys.argv[1] if len(sys.argv) > 1 else "/frames"):
        print(name)
