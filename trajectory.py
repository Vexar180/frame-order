"""Compare short motion trajectories traced in the two possible directions."""
import cv2
import numpy as np


def summarize(flows):
    h,w=flows[0].shape[:2]
    yy,xx=np.mgrid[0:9,0:12].astype("f")
    xy=np.stack(((xx+.5)*w/12,(yy+.5)*h/9),axis=-1)
    tracks=[]
    for start in range(0,25,4):
        pos=xy.copy()
        velocities=[]
        for flow in flows[start:start+7]:
            v=cv2.remap(flow,pos,None,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
            velocities.append(v)
            pos+=v
        tracks.append(velocities)
    tracks=np.array(tracks)
    output=[]
    for v in (tracks,tracks-np.median(tracks,axis=(2,3),keepdims=True)):
        speed=np.linalg.norm(v,axis=-1)
        for ys,xs in ((slice(None),slice(None)),(slice(0,4),slice(None)),(slice(4,None),slice(None)),
                      (slice(2,7),slice(3,9))):
            region=v[:,:,ys,xs]
            length=speed[:,:,ys,xs]
            unit=region/(.5+length[...,None])
            output.extend(np.mean(unit,axis=(0,1,2,3)))
            divergence=np.diff(region[...,0],axis=3).mean()+np.diff(region[...,1],axis=2).mean()
            output.extend([divergence,np.mean(np.log1p(length)),np.mean(length>.5)])
        # Fit an autoregressive predictor to track velocities. Measure how its
        # error varies with starting speed, direction, and recent acceleration.
        a=v[:,:-2].reshape(-1,2)
        b=v[:,1:-1].reshape(-1,2)
        c=v[:,2:].reshape(-1,2)
        x=np.column_stack([a,b,np.ones(len(a))])
        coef=np.linalg.solve(x.T@x+np.eye(5)*.1,x.T@c)
        err=c-x@coef
        e=np.linalg.norm(err,axis=1)
        variables=[b[:,0],b[:,1],np.linalg.norm(b,axis=1),np.linalg.norm(b-a,axis=1)]
        output.extend([np.log1p(e).mean(),np.quantile(e,.9)])
        for variable in variables:
            value=(variable-variable.mean())/(.1+variable.std())
            for response in [e,err[:,0],err[:,1],np.log1p(e)]:
                output.append(np.mean(value*(response-response.mean()))/(.1+response.std()))
        output.extend(np.mean(b*(np.abs(c)-np.abs(a))/(1+np.abs(a)+np.abs(c)),axis=0))
    return np.array(output)


def trajectory_features(frames):
    w,h=frames[0].size
    scale=min(1.,192/w,144/h)
    shape=max(16,round(w*scale)),max(16,round(h*scale))
    images=[cv2.resize(np.asarray(im.convert("L")),shape,interpolation=cv2.INTER_AREA) for im in frames]
    dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    fwd=[dis.calc(a,b,None) for a,b in zip(images,images[1:])]
    back=[dis.calc(b,a,None) for a,b in zip(images,images[1:])][::-1]
    return summarize(fwd)-summarize(back)
