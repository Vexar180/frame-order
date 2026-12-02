"""Experimental strong-encoding fallback for 32-frame inputs."""
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
import playback
from codec import codec_features


def solve(directory):
    locked,prior,m,c=playback.solve(directory,details=True)
    if m is None or len(locked)!=32:return locked
    if c is None:
        frames=[]
        for name in locked:
            with Image.open(Path(directory)/name) as im:frames.append(im.convert("RGB"))
        x=codec_features(frames)
        with np.load(Path(playback.__file__).with_name("corroboration.npz")) as gate:
            support=float((np.clip(x/gate["scale"],-6,6)/np.sqrt(len(x)))@gate["w"])
    else:
        support=c if locked==prior else -c
    return locked[::-1] if support < -.25 else locked


if __name__=="__main__":
    for name in solve(sys.argv[1] if len(sys.argv)>1 else "/frames"):print(name)
