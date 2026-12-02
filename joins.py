"""Score visual links symmetrically. Playback direction is decided by the frozen solver."""
from pathlib import Path

import numpy as np
from PIL import Image


def patch_costs(images):
    n,h,w = images.shape
    # Use up to 144 textured samples on a regular, block-aligned grid.
    ys = np.arange(8,h-14,8)
    xs = np.arange(8,w-14,8)
    if not len(ys) or not len(xs):
        return [np.zeros((n,n)) for _ in range(5)]
    ys = ys[np.linspace(0,len(ys)-1,min(10,len(ys)),dtype=int)]
    xs = xs[np.linspace(0,len(xs)-1,min(14,len(xs)),dtype=int)]
    sy,sx = np.meshgrid(ys,xs,indexing="ij")
    py,px = np.mgrid[0:8:2,0:8:2]
    ay = sy.reshape(-1,1) + py.ravel()
    ax = sx.reshape(-1,1) + px.ravel()
    anchor = images[:,ay,ax].transpose(1,0,2).astype("f")
    norms = (anchor**2).sum(2)
    best = None
    for dy,dx in [(0,0)]+[(dy,dx) for dy in (-6,-3,0,3,6) for dx in (-6,-3,0,3,6) if dx or dy]+[(dy,dx) for dy in (-1,0,1) for dx in (-1,0,1) if dx or dy]:
        shifted = images[:,ay+dy,ax+dx].transpose(1,0,2).astype("f")
        error = norms[:,:,None]+(shifted**2).sum(2)[:,None,:]-2*(anchor@shifted.transpose(0,2,1))
        if best is None:
            best = error
        else:
            np.minimum(best,error,out=best)
    error = np.sqrt(np.maximum(0,best)/16)
    texture = anchor.std(2)
    weight = np.minimum(1,texture/12)[:,:,None]
    def average(value):
        return (value*weight).sum(0)/np.maximum(1,weight.sum(0))
    values = [average(error),average(np.log1p(error)),average(error>1),average(error>4),average(error>12)]
    return [(v+v.T)/2 for v in values]


def descriptor(images):
    gray = np.stack([np.asarray(im.convert("L")) for im in images])
    n,h,w = gray.shape
    sy,sx = max(1,h//56),max(1,w//72)
    # Subtracting a local average retains sensor and compression detail that
    # disappears when the source is reduced to a small thumbnail.
    pixels = gray.astype(np.int16)
    residual = 4*pixels-np.roll(pixels,1,1)-np.roll(pixels,-1,1)-np.roll(pixels,1,2)-np.roll(pixels,-1,2)
    matrices = []
    for source in (pixels,residual):
        data=source[:,1::sy,1::sx].reshape(n,-1)
        if data.shape[1]==0:
            data=source.reshape(n,-1)
        costs=np.zeros((5,n,n),dtype="f")
        for i in range(n):
            delta=np.abs(data[i]-data)
            costs[:,i]=[delta.mean(1),np.log1p(delta.astype("f")).mean(1),
                        (delta>0).mean(1),(delta>3).mean(1),(delta>15).mean(1)]
        matrices.extend(costs)
    thumb=np.stack([np.asarray(im.convert("RGB").resize((40,30),Image.Resampling.BOX),dtype="f").ravel() for im in images])
    costs=np.stack([np.sqrt(np.mean((a-thumb)**2,axis=1)) for a in thumb])
    matrices.append(costs)
    matrices.extend(patch_costs(gray))
    features=[]
    for cost in matrices:
        # Rank and relative cost distinguish close matches in clips with
        # different amounts of motion. Tied distances get the same rank.
        ranked=cost.copy()
        np.fill_diagonal(ranked,np.inf)
        sorted_cost=np.sort(ranked,axis=1)
        rank=np.stack([np.searchsorted(values,row,side="left") for values,row in zip(sorted_cost,ranked)])
        relative=(cost+.02)/(sorted_cost[:,min(2,n-2),None]+.02)
        features.extend([cost,np.minimum(rank,rank.T),np.maximum(rank,rank.T),
                         np.minimum(relative,relative.T),np.maximum(relative,relative.T)])
    return np.stack(features,axis=-1).astype("f")


def predict(features,filename="join-model.npz"):
    with np.load(Path(__file__).with_name(filename)) as model:
        scores=np.full(features.shape[:2],model["intercept"].item())
        flat=features.reshape(-1,features.shape[-1])
        row=np.arange(len(flat))
        for tree in model["trees"]:
            pos=np.zeros(len(flat),dtype=int)
            for _ in range(int(model["depth"])):
                node=tree[pos]
                pos=np.where(node["leaf"],pos,np.where(flat[row,node["feature"]]<=node["cut"],node["left"],node["right"]))
            scores+=tree[pos]["value"].reshape(scores.shape)
    return scores


def best_path(scores,base):
    # Grow an open path from every possible first endpoint. Keep the best
    # partial path reaching an equivalent visited set and last frame.
    n=len(base)
    width=64
    paths=np.arange(n)[:,None]
    used=np.left_shift(np.uint64(1),np.arange(n,dtype=np.uint64))
    bits=used.copy()
    totals=np.zeros(n)
    for _ in range(1,n):
        extended=totals[:,None]+scores[paths[:,-1]]
        extended[(used[:,None]&bits)!=0]=-np.inf
        flat=extended.ravel()
        limit=min(flat.size,width*3)
        top=np.argpartition(-flat,limit-1)[:limit]
        seen=set()
        keep=[]
        for idx in top[np.argsort(-flat[top],kind="stable")]:
            if not np.isfinite(flat[idx]):
                break
            parent,end=divmod(int(idx),n)
            state=(int(used[parent]|bits[end]),end)
            if state not in seen:
                seen.add(state)
                keep.append(idx)
                if len(keep)==width:
                    break
        parent,end=np.divmod(keep,n)
        paths=np.column_stack((paths[parent],end))
        used=used[parent]|bits[end]
        totals=flat[keep]
    candidates=[list(base),paths[0].tolist()]
    for path in candidates:
        for _ in range(n):
            gains=scores[np.ix_(path,path)]
            # Removing two boundary links and reconnecting the two endpoints
            # reverses the segment while keeping every internal link.
            padded=np.pad(gains,1)
            a,b=np.triu_indices(n,1)
            delta=padded[a,b+1]+padded[a+1,b+2]-padded[a,a+1]-padded[b+1,b+2]
            choice=int(np.argmax(delta))
            if delta[choice]<1e-8:
                break
            left,right=a[choice],b[choice]+1
            path[left:right]=path[left:right][::-1]
    return max(candidates,key=lambda p:scores[p[:-1],p[1:]].sum())


def two_step_path(scores,second,base,weight):
    """Reward agreement on both the immediate link and the next-but-one link."""
    n=len(base)
    width=80
    paths=np.arange(n)[:,None]
    bits=np.left_shift(np.uint64(1),np.arange(n,dtype=np.uint64))
    used=bits.copy()
    totals=np.zeros(n)
    for length in range(1,n):
        extended=totals[:,None]+scores[paths[:,-1]]
        if length>1:
            extended+=weight*second[paths[:,-2]]
        extended[(used[:,None]&bits)!=0]=-np.inf
        flat=extended.ravel()
        top=np.argpartition(-flat,min(flat.size,width*3)-1)[:width*3]
        seen=set()
        keep=[]
        for idx in top[np.argsort(-flat[top],kind="stable")]:
            if not np.isfinite(flat[idx]): break
            parent,end=divmod(int(idx),n)
            state=(int(used[parent]|bits[end]),int(paths[parent,-1]),end)
            if state not in seen:
                seen.add(state)
                keep.append(idx)
                if len(keep)==width: break
        parent,end=np.divmod(keep,n)
        paths=np.column_stack((paths[parent],end))
        used=used[parent]|bits[end]
        totals=flat[keep]
    def value(p):
        return scores[p[...,:-1],p[...,1:]].sum(-1)+weight*second[p[...,:-2],p[...,2:]].sum(-1)
    left,right=np.triu_indices(n,1)
    positions=np.arange(n)
    permutations=np.where((positions>=left[:,None])&(positions<=right[:,None]),
                          (left+right)[:,None]-positions,positions)
    best=None
    for seed in (base,paths[0]):
        path=np.asarray(seed)
        for _ in range(n):
            choices=path[permutations]
            values=value(choices)
            i=int(np.argmax(values))
            if values[i]<=value(path)+1e-8:break
            path=choices[i]
        if best is None or value(path)>value(best):
            best=path
    return best.tolist()


def repair(paths,base):
    if not 5<=len(base)<=64:
        return base
    images=[]
    for path in paths:
        with Image.open(path) as im:
            # Bound memory while retaining native pixels on ordinary SD inputs.
            im=im.convert("RGB")
            im.thumbnail((640,480),Image.Resampling.LANCZOS)
            images.append(im)
    features=descriptor(images)
    scores=predict(features)
    first=best_path(scores,base)
    return two_step_path(scores,predict(features,"second-model.npz"),first,.15)
