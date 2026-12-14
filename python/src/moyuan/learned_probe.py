"""Calibrate observed neural evidence while retaining frozen cheap comparators."""
import numpy as np
from .route_features import _INTENTS,_orders

PROBE_FEATURE_COUNT=63

def probe_features(row,budget,pair_scores,scorer):
    from .adaptive_experts import scorer_features
    c,so,co=_orders(row,scorer);sp={j:p for p,j in enumerate(so)};cp={j:p for p,j in enumerate(co)}
    intent=[float(p.search(row.get('query','')) is not None) for p in _INTENTS]
    extra=np.asarray([intent+[float(c[j]),1/(1+sp[j]),1/(1+cp[j])] for j in range(len(c))])
    result=np.concatenate([scorer_features(row,budget,pair_scores),extra],axis=1)
    if result.shape[1]!=PROBE_FEATURE_COUNT or not np.isfinite(result).all():raise ValueError('invalid probe features')
    return result
