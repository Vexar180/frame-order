"""Use only decoded PNG pixels to measure the cost of predicting each frame."""
from fractions import Fraction

import av
import numpy as np
from PIL import Image

def sizes(frames,qp,gop):
    ctx=av.CodecContext.create("libx264","w")
    ctx.width,ctx.height=frames[0].width,frames[0].height
    ctx.pix_fmt="yuv420p"
    ctx.time_base=Fraction(1,25)
    ctx.thread_count=1
    ctx.options={"preset":"veryfast","tune":"zerolatency","qp":str(qp),
                 "x264-params":f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0:ref=1:ipratio=1:aq-mode=0:mbtree=0:repeat-headers=0:threads=1"}
    out=[]
    for i,fr in enumerate(frames):
        fr.pts=i
        fr.pict_type=av.video.frame.PictureType.NONE
        out.extend(p.size for p in ctx.encode(fr))
    out.extend(p.size for p in ctx.encode(None))
    assert len(out)==len(frames)
    return np.log1p(out)

def codec_features(frames):
    w,h=frames[0].size
    cw,ch=(min(w,224)//2)*2,(min(h,160)//2)*2
    x,y=16*((w-cw)//32),16*((h-ch)//32)
    factor=min(1,224/w,160/h)
    shape=(max(2,2*round(w*factor/2)),max(2,2*round(h*factor/2)))
    views=([im.crop((x,y,x+cw,y+ch)) for im in frames],
           [im.resize(shape,Image.Resampling.LANCZOS) for im in frames])
    features=[]
    for images in views:
        yuv=[av.VideoFrame.from_image(im).reformat(format="yuv420p") for im in images]
        for qp in (16,30):
            for gop in (4,100):
                ahead=sizes(yuv,qp,gop)
                behind=sizes(yuv[::-1],qp,gop)[::-1]
                # Omit matched positions where either direction had a key frame.
                pos=np.arange(len(frames))
                valid=(pos%gop!=0)&(pos[::-1]%gop!=0)
                delta=(behind-ahead)[valid]
                features.extend((delta.mean(),np.median(delta),np.sign(delta).mean(),
                                 np.quantile(delta,.2)+np.quantile(delta,.8),np.mean(delta*np.abs(delta))))
    return np.array(features)
