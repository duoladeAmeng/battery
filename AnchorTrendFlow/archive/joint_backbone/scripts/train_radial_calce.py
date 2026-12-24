"""Train radial basis networks that directly emit the future SOH trajectory."""
import itertools
import json
import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.special import softmax
from threadpoolctl import threadpool_limits
from train_joint_calce import OUT, HORIZONS, read_split


def distances(x, centers, channels):
    values = []
    for c in channels:
        left = x[:, :, c] - x[:, :, c].mean(axis=1,keepdims=True)
        right = centers[:, :, c] - centers[:, :, c].mean(axis=1,keepdims=True)
        values.append(cdist(left, right, "sqeuclidean")/left.shape[1])
    return np.exp(np.mean(np.log(np.stack(values)+1e-6),axis=0))


def activations(distance, width, scale):
    return softmax(-np.log1p(distance/scale) / width, axis=1)


def predict(model, history):
    x=np.asarray(history)
    d=distances(x[:,-int(model["context"]):],model["centers"],model["channels"])
    a=activations(d,model["width"],model["scale"])
    return x[:,-1:,0] + a @ model["weights"]


def main():
    threadpool_limits(1)
    out=OUT/"radial"
    out.mkdir(exist_ok=True)
    train,mean,scale=read_split("train")
    val,_,_=read_split("val")
    records=[]
    for h in HORIZONS:
        x,y,*_=train[h]
        x,y=x.numpy(),y.numpy()
        vx,_,actual,*_=val[h]
        vx=vx.numpy()
        target=y-x[:,-1:,0]
        best=float("inf")
        for context, channels in itertools.product((12,25,50),((0,),(0,1,3,4))):
            centers=x[:,-context:].copy()
            td=distances(centers,centers,channels)
            vd=distances(vx[:,-context:],centers,channels)
            scale_d=max(1e-6,float(np.median(np.partition(td,3,axis=1)[:,3])))
            for width in (.125,.35,.7):
                a=activations(td,width,scale_d)
                b=activations(vd,width,scale_d)
                gram=a.T@a
                rhs=a.T@target
                for penalty in (.005,.1,1.,10.):
                    weights=solve(gram+penalty*np.eye(len(gram)),rhs,assume_a="pos")
                    p=(vx[:,-1:,0]+b@weights)*scale+mean
                    rmse=np.sqrt(np.mean(((p-actual)*100)**2))
                    records.append(dict(H=h,context=context,channels=str(channels),width=width,penalty=penalty,rmse=rmse))
                    if rmse<best:
                        best=rmse
                        saved=dict(centers=centers,context=context,channels=channels,width=width,
                                   scale=scale_d,weights=weights,penalty=penalty)
        np.savez_compressed(out/f"model_H{h}.npz",**saved)
        print(h,best,flush=True)
    pd.DataFrame(records).to_csv(out/"validation_search.csv",index=False)

if __name__=="__main__":
    main()
