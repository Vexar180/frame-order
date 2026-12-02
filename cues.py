"""Time-asymmetric pixel evidence. All inputs are frames in a candidate order."""
import cv2
import numpy as np

def patch_and_flow(frames):
    from blocks import block_features
    w,h=frames[0].size
    cw,ch=min(w,208),min(h,160)
    blocks=[]
    for fraction in (.15,.85):
        left=16*int(fraction*(w-cw)/16)
        top=16*int(fraction*(h-ch)/16)
        patches=[im.crop((left,top,left+cw,top+ch)) for im in frames]
        blocks.append(block_features(patches))
    return np.concatenate([direction_features(frames),np.mean(blocks,axis=0)])


def direction_features(frames):
    # Preserve native detail in a central crop; also measure motion over the whole image.
    gray=[np.asarray(im.convert("L")) for im in frames]
    h,w=gray[0].shape
    if min(h,w)<16:
        raise ValueError("motion cues require at least 16 pixels per dimension")
    height,width=min(h,160),min(w,224)
    y,x=(h-height)//2,(w-width)//2
    native=[im[y:y+height,x:x+width].copy() for im in gray]
    size=(max(16,round(w*min(1,224/w,160/h))),max(16,round(h*min(1,224/w,160/h))))
    views=(native,[cv2.resize(im,size,interpolation=cv2.INTER_AREA) for im in gray])
    pieces=[]
    for images in views:
        high=[cv2.Laplacian(im,cv2.CV_32F) for im in images]
        h,w=images[0].shape
        yy,xx=np.mgrid[:h,:w].astype("f")
        dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
        shrink=np.s_[4:-4,4:-4]
        def evidence(i,j):
            flow=dis.calc(images[i],images[j],None)
            fx,fy=flow.transpose(2,0,1)
            mx,my=xx+fx,yy+fy
            def warp(image):
                return cv2.remap(image,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101)[shrink]
            target=images[i][shrink].astype("f")
            source=warp(images[j].astype("f"))
            th,sh=high[i][shrink],warp(high[j])
            err=target-source
            motion=np.hypot(fx,fy)[shrink]
            grad=np.abs(th)+np.abs(sh)
            valid=((mx>=2)&(mx<w-2)&(my>=2)&(my<h-2))[shrink]
            output=[]
            for weights in (np.ones_like(motion),np.minimum(1,motion),np.minimum(1,grad/20)):
                weights=weights*valid
                def mean(value):return np.sum(weights*value)/(np.sum(weights)+1e-6)
                output.extend((mean(abs(err)),mean(np.log1p(abs(err))),mean(abs(err)<1),
                               mean(abs(th-sh)),mean(err*th/(4+grad)),mean(err*sh/(4+grad)),
                               mean((abs(th)-abs(sh))/(4+grad)),mean(motion)))
            return np.array(output)
        pairs=[]
        for i in range(0,31,3):
            pairs.append(evidence(i,i+1)-evidence(i+1,i))
        v=np.stack(pairs)
        pieces.extend((v.mean(0),np.median(v,axis=0)))
        # Odd/even field alignment and temporal tails can survive frame extraction.
        stack=np.stack(images).astype("f")
        def temporal(stack):
            delta=np.diff(stack,axis=0)
            a,b=delta[:-1],delta[1:]
            magnitude=abs(a)+abs(b)
            difference=(abs(a)-abs(b))/(2+magnitude)
            fields=stack[:,:2*(h//2)]
            # Align both odd/even comparisons to the same vertical midpoint.
            odd=fields[:,1::2]
            even=fields[:,::2]
            even=(even[:,1:]+even[:,:-1])*.5
            odd=odd[:,:-1]
            fwd=abs(odd[:-1]-even[1:])
            rev=abs(odd[1:]-even[:-1])
            return [np.mean(difference*(a*b>0)),np.mean(difference*(a*b<0)),
                    np.mean(difference*np.minimum(magnitude/8,1)),
                    np.mean(np.log1p(fwd)-np.log1p(rev)),np.mean((fwd-rev)/(2+fwd+rev))]
        for channel in (stack,np.stack(high)):
            pieces.append(np.asarray(temporal(channel)))
    return np.concatenate(pieces)
