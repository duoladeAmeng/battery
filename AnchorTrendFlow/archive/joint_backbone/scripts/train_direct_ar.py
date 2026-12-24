"""Direct multi-output autoregressive backbone with smooth lead-wise coefficients.

Fits a single conditional mean function to measured future SOH, directly from
history. All coefficient matrices are estimated from the training batteries.
"""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.linalg import solve
from train_joint_calce import OUT, HORIZONS, read_split


def design(x, context, channel_mode):
    x = np.asarray(x, dtype=np.float64)
    # Regress on changes and local deviations, using the same weights across SOH levels.
    channels = {"soh": [0], "efficiency": [0, 3], "all": list(range(9))}[channel_mode]
    hist = x[:, -context:, channels]
    recent = hist[:, -1]
    parts = [np.ones((len(x), 1))]
    for lag in (1, 2, 3, 5, 8, 12, 20, 32, 49):
        if lag < context:
            parts.append(recent - hist[:, -lag-1])
            parts.append(recent - hist[:, -lag-1:-1].mean(1))
    return np.column_stack(parts)


class DirectAR:
    def __init__(self, context, channel_mode, penalty, robust):
        self.context = context
        self.channel_mode = channel_mode
        self.penalty = penalty
        self.robust = robust

    def fit(self, x, y):
        a = design(x, self.context, self.channel_mode)
        self.scale = np.maximum(a.std(0), 0.025)
        self.scale[0] = 1
        a /= self.scale
        target = np.asarray(y) - np.asarray(x)[:, -1:, 0]
        w = np.ones(len(a))
        for _ in range(4 if self.robust else 1):
            covariance = a.T @ (w[:, None]*a) + self.penalty * np.eye(a.shape[1])
            self.weight = solve(covariance, a.T @ (w[:, None]*target), assume_a="pos")
            residual = np.sqrt(np.mean((target-a@self.weight)**2, axis=1))
            w = np.minimum(1, .06 / np.maximum(residual, 1e-8))
        return self

    def predict(self, x):
        return np.asarray(x)[:, -1:, 0] + design(x, self.context, self.channel_mode)/self.scale @ self.weight


def main():
    import itertools
    import joblib
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)
    out=OUT/"direct_ar"
    out.mkdir(exist_ok=True)
    train,mean,scale=read_split("train")
    val,_,_=read_split("val")
    rows=[]
    models={}
    for h in HORIZONS:
        x,y,*_=train[h]
        vx,_,raw,*_=val[h]
        best=float("inf")
        for ctx,channels,penalty,robust in itertools.product((8,20,50),("soh","efficiency","all"),(1.,30.,300.,3000.),(False,True)):
            model=DirectAR(ctx,channels,penalty,robust).fit(x,y)
            pred=model.predict(vx)*scale+mean
            rmse=float(np.sqrt(np.mean(((pred-raw)*100)**2)))
            rows.append(dict(H=h,context=ctx,channels=channels,penalty=penalty,robust=robust,rmse=rmse))
            if rmse<best:
                models[h]=model
                best=rmse
        print(h,best,flush=True)
        m=models[h]
        np.savez(out/f"model_H{h}.npz",weight=m.weight,scale=m.scale,context=m.context,channel_mode=m.channel_mode)
    pd.DataFrame(rows).to_csv(out/"validation_search.csv",index=False)
    return out,models

if __name__=="__main__":
    main()
