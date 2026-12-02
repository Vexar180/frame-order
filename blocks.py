"""Directional evidence from pixels at the source resolution. Input order is the only temporal input."""
import cv2
import numpy as np


def block_features(frames):
    w, h = frames[0].size
    radius = 8
    height = min(128, ((h-2*radius)//16)*16)
    width = min(160, ((w-2*radius)//16)*16)
    if min(height,width) < 32:
        return np.zeros(54)
    top = max(16, ((h-height)//32)*16)
    left = max(16, ((w-width)//32)*16)
    # Leave the same search margin on both sides of the anchor grid.
    height = min(height, ((h-top-radius)//16)*16)
    width = min(width, ((w-left-radius)//16)*16)
    box = (left-radius, top-radius, left+width+radius, top+height+radius)
    offsets = [(dx,dy) for dx in (-4,-2,0,2,4) for dy in (-4,-2,0,2,4)]
    offsets += [(dx*s,dy*s) for dx,dy in ((0,1),(1,0),(1,1),(1,-1)) for s in (-8,-1,1,8)]
    features = []
    for i in range(0,31,3):
        a, b = (np.asarray(frame.crop(box).convert("L")) for frame in frames[i:i+2])
        best = [np.full((2,height//bs,width//bs), np.inf) for bs in (8,16)]
        for dx,dy in offsets:
            # Compare the same pixel pairs in both directions. Only the frame
            # on which we anchor the block grid changes.
            ya,yb = max(0,-dy), max(0,dy)
            xa,xb = max(0,-dx), max(0,dx)
            nh,nw = a.shape[0]-abs(dy),a.shape[1]-abs(dx)
            delta = cv2.absdiff(a[ya:ya+nh,xa:xa+nw], b[yb:yb+nh,xb:xb+nw])
            # The bounded crop keeps every integer sum exactly representable in float32.
            integral = cv2.integral(delta, sdepth=cv2.CV_32F)
            for k,bs in enumerate((8,16)):
                for axis,(y,x) in enumerate(((ya,xa),(yb,xb))):
                    y0,x0=radius-y,radius-x
                    yy=slice(y0,y0+height,bs)
                    xx=slice(x0,x0+width,bs)
                    yend=slice(y0+bs,y0+height+bs,bs)
                    xend=slice(x0+bs,x0+width+bs,bs)
                    grid=(integral[yend,xend]-integral[yy,xend]
                          -integral[yend,xx]+integral[yy,xx])/(bs*bs)
                    np.minimum(best[k][axis],grid,out=best[k][axis])
        pair=[]
        for costs in best:
            a_cost,b_cost=costs
            diff=(a_cost-b_cost)/(1+a_cost+b_cost)
            pair += [diff.mean(),np.mean(diff*np.abs(diff)),
                     (np.sqrt(a_cost+.1)-np.sqrt(b_cost+.1)).mean(),
                     np.mean(np.log1p(a_cost)-np.log1p(b_cost)),
                     np.mean((a_cost < 1).astype(float)-(b_cost < 1)),
                     np.mean((a_cost < 3).astype(float)-(b_cost < 3)),
                     np.mean(np.sign(a_cost-b_cost)),
                     np.quantile(diff,.1)+np.quantile(diff,.9),
                     np.median(diff)]
        features.append(pair)
    values=np.array(features)
    return np.concatenate([values.mean(0),np.median(values,axis=0),
                           np.quantile(values,.2,axis=0)+np.quantile(values,.8,axis=0)])
