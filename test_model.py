import torch
from bcar_net import BCARNet

def test_forward_shapes():
    model=BCARNet(in_channels=1,num_classes=3,base=16,embed=24,window=4)
    x=torch.randn(2,1,224,224)
    y=model(x)
    assert y['seg_logits'].shape==(2,1,224,224)
    assert y['cls_logits'].shape==(2,3)
    assert torch.isfinite(y['seg_logits']).all()
    assert torch.isfinite(y['cls_logits']).all()
