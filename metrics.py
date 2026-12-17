import numpy as np
from sklearn.metrics import f1_score,precision_score,recall_score,roc_auc_score,accuracy_score
from scipy.spatial.distance import cdist

def segmentation_metrics(pred,gt,spacing=(1.0,1.0)):
    p=np.asarray(pred).astype(bool); g=np.asarray(gt).astype(bool)
    tp=np.logical_and(p,g).sum(); fp=np.logical_and(p,~g).sum(); fn=np.logical_and(~p,g).sum()
    f1=2*tp/max(2*tp+fp+fn,1); ji=tp/max(tp+fp+fn,1); prec=tp/max(tp+fp,1); rec=tp/max(tp+fn,1)
    if p.any() and g.any():
        a=np.argwhere(p)*np.asarray(spacing); b=np.argwhere(g)*np.asarray(spacing)
        d=cdist(a,b); hd95=float(max(np.percentile(d.min(1),95),np.percentile(d.min(0),95)))
    else: hd95=float('nan')
    return {"f1":float(f1),"jaccard":float(ji),"precision":float(prec),"recall":float(rec),"hd95":hd95}

def classification_metrics(y_true,probs):
    y=np.asarray(y_true); probs=np.asarray(probs); pred=probs.argmax(1)
    out={"accuracy":float(accuracy_score(y,pred)),"f1_macro":float(f1_score(y,pred,average='macro',zero_division=0)),
         "precision_macro":float(precision_score(y,pred,average='macro',zero_division=0)),
         "recall_macro":float(recall_score(y,pred,average='macro',zero_division=0))}
    try: out['auc_ovr_macro']=float(roc_auc_score(y,probs,multi_class='ovr',average='macro'))
    except ValueError: out['auc_ovr_macro']=float('nan')
    return out
