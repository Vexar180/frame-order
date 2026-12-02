"""Apply a conservative playback-direction override to the locked join solver."""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parent
sys.dont_write_bytecode=True
from scale_direction import ScaleDirection
from codec import codec_features
from cues import patch_and_flow
from trajectory import trajectory_features


def decision(frames,baseline_strength):
    """Frames enter in the locked solver's chosen direction."""
    with np.load(ROOT/"direction-rule.npz") as motion, np.load(ROOT/"corroboration.npz") as gate:
        assert motion["kind"].item()=="all"
        starts=sorted({0,(len(frames)-32)//2,len(frames)-32})
        windows=[frames[s:s+32] for s in starts]
        scores=[]
        for window in windows:
            x=np.r_[patch_and_flow(window),trajectory_features(window)]
            scores.append((np.clip(x/motion["scale"],-6,6)/np.sqrt(x.size))@motion["w"])
        m=float(np.mean(scores)+float(motion["blend"])*baseline_strength)
        if m>=-gate["m"]:
            return False,m,None
        scores=[]
        for window in windows:
            x=codec_features(window)
            scores.append((np.clip(x/gate["scale"],-6,6)/np.sqrt(x.size))@gate["w"])
        c=float(np.mean(scores))
        return c < -gate["c"],m,c


def solve(directory,details=False):
    cv2.setNumThreads(1)
    names,_,called,margin=ScaleDirection().solve(directory,details=True)
    result=names
    m=c=None
    if called and 32<=len(names)<=64:
        frames=[]
        for name in names:
            with Image.open(Path(directory)/name) as im:
                frames.append(im.convert("RGB"))
        if min(frames[0].size)>=32:
            flip,m,c=decision(frames,abs(margin))
            if flip:result=names[::-1]
    return (result,names,m,c) if details else result

if __name__=="__main__":
    for name in solve(sys.argv[1] if len(sys.argv)>1 else "/frames"):
        print(name)
