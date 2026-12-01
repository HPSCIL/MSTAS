import numpy as np


def metrics(reference, prediction):
    y, p = np.asarray(reference, float).ravel(), np.asarray(prediction, float).ravel()
    if y.shape != p.shape or not np.all(np.isfinite(y)) or not np.all(np.isfinite(p)):
        raise ValueError('Metrics require equally shaped, finite reference and prediction arrays')
    if not len(y):
        return dict(rmse=None, r2=None)
    sse = float(np.sum((y-p)**2))
    sst = float(np.sum((y-y.mean())**2))
    return dict(rmse=float(np.sqrt(sse/len(y))), r2=1-sse/sst if sst>0 else None)


def evaluate(x, monthly, selected, config, observed_mask=None):
    from .gp import GP
    keep=np.ones(len(monthly),bool); keep[selected]=False
    gp=GP(nu=config['nu'],params=config['params'],jitter=config['jitter'])
    gp.fit(x[selected].reshape(-1,3), monthly[selected].ravel(), optimize=False)
    if not keep.any():
        return dict(rmse=None,r2=None,observed_only=dict(rmse=None,r2=None))
    pred,_=gp.predict(x[keep].reshape(-1,3))
    result=metrics(monthly[keep],pred)
    mask=np.ones(monthly[keep].size,bool) if observed_mask is None else observed_mask[keep].ravel()
    result['observed_only']=metrics(monthly[keep].ravel()[mask],pred[mask])
    return result
