"""Infer the likely resize factor from the PNGs and choose a playback direction."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from blocks import block_features
from preview_direction import Direction


SCALES = (1.0, 0.75, 0.8)


def resize(frames, scale):
    if scale == 1:
        return frames
    return [im.resize((round(im.width*scale), round(im.height*scale)),
                      Image.Resampling.LANCZOS) for im in frames]


def signature(frames):
    gray = np.stack([np.asarray(im.convert("L"), dtype=np.float32) for im in frames[::4]])
    descriptor = []
    for axis in (1, 2):
        for derivative in (1, 2):
            difference = np.abs(np.diff(gray, n=derivative, axis=axis))
            energy = difference.mean(axis=(0, 3-axis))
            for period in (3, 4, 6, 8):
                profile = np.array([energy[i::period].mean() for i in range(period)])
                profile = profile / (0.5 + profile.mean())
                descriptor.extend(profile-profile.mean())
    return np.array(descriptor)


class ScaleDirection(Direction):
    def __init__(self):
        with np.load(Path(__file__).with_name("scale-head.npz")) as data:
            self.mean = data["mean"]
            self.sd = data["sd"]
            self.classifier = data["classifier"]
            self.heads = data["heads"]
            self.scales = data["scales"]
        self.threshold = 0.0

    def margin(self, frames):
        if min(frames[0].size) < 32:
            return 0.0
        sig = (signature(frames) + signature(frames[::-1])) / 2
        inputs = np.r_[np.clip((sig-self.mean)/self.sd, -8, 8), 1.0]
        selected = int(np.argmax(inputs @ self.classifier))
        blocks = np.concatenate([block_features(resize(frames, 1/s)) for s in SCALES])
        features = np.clip(blocks/self.scales[selected], -6, 6) / np.sqrt(blocks.size)
        return float(features @ self.heads[selected])


if __name__ == "__main__":
    for name in ScaleDirection().solve(sys.argv[1] if len(sys.argv)>1 else "/frames"):
        print(name)
