import torch
import torch.nn.functional as F

def dice_loss(logits,target,eps=1e-6):
    p=torch.sigmoid(logits); dims=(1,2,3)
    inter=(p*target).sum(dims); den=p.sum(dims)+target.sum(dims)
    return (1-(2*inter+eps)/(den+eps)).mean()

def joint_loss(outputs,masks,labels,lambda_seg=1.0,lambda_cls=1.0,label_smoothing=0.05):
    ls=dice_loss(outputs['seg_logits'],masks)
    lc=F.cross_entropy(outputs['cls_logits'],labels,label_smoothing=label_smoothing)
    return lambda_seg*ls+lambda_cls*lc, {"dice_loss":ls.detach(),"classification_loss":lc.detach()}
