"""BCAR-Net: dual-encoder breast lesion segmentation/classification model.

This is an executable research implementation of the architecture described in
this repository. It is not a reproduction of measured results in the manuscript.
"""
from __future__ import annotations
import torch
from torch import nn
import torch.nn.functional as F


def conv_norm_act(cin, cout, k=3, stride=1, dilation=1):
    pad = dilation * (k // 2)
    return nn.Sequential(nn.Conv2d(cin, cout, k, stride, pad, dilation=dilation, bias=False),
                         nn.BatchNorm2d(cout), nn.GELU())


class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride=1):
        super().__init__()
        self.conv1 = conv_norm_act(cin, cout, 3, stride)
        self.conv2 = nn.Sequential(nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if cin == cout and stride == 1 else nn.Sequential(
            nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        self.act = nn.GELU()
    def forward(self, x):
        return self.act(self.conv2(self.conv1(x)) + self.skip(x))


class CNNEncoder(nn.Module):
    """ResNet-18-inspired half-width encoder with four feature scales."""
    def __init__(self, in_channels=1, base=32):
        super().__init__()
        self.stem = nn.Sequential(conv_norm_act(in_channels, base, 7, 2), nn.MaxPool2d(3, 2, 1))
        self.s1 = nn.Sequential(ResidualBlock(base, base), ResidualBlock(base, base))
        self.s2 = nn.Sequential(ResidualBlock(base, base*2, 2), ResidualBlock(base*2, base*2))
        self.s3 = nn.Sequential(ResidualBlock(base*2, base*4, 2), ResidualBlock(base*4, base*4))
        self.s4 = nn.Sequential(ResidualBlock(base*4, base*8, 2), ResidualBlock(base*8, base*8))
        self.channels = [base, base*2, base*4, base*8]
    def forward(self, x):
        x = self.stem(x)
        a = self.s1(x); b = self.s2(a); c = self.s3(b); d = self.s4(c)
        return [a, b, c, d]


def window_partition(x, window):
    # x: B,H,W,C; H,W are padded to window multiples
    b,h,w,c = x.shape
    x = x.view(b, h//window, window, w//window, window, c)
    return x.permute(0,1,3,2,4,5).contiguous().view(-1, window*window, c)


def window_reverse(windows, window, b, h, w, c):
    x = windows.view(b, h//window, w//window, window, window, c)
    return x.permute(0,1,3,2,4,5).contiguous().view(b,h,w,c)


class WindowAttention(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        assert dim % heads == 0
        self.heads, self.scale = heads, (dim//heads) ** -0.5
        self.qkv = nn.Linear(dim, dim*3)
        self.proj = nn.Linear(dim, dim)
    def forward(self, x):
        b,n,c = x.shape
        qkv = self.qkv(x).reshape(b,n,3,self.heads,c//self.heads).permute(2,0,3,1,4)
        q,k,v = qkv.unbind(0)
        a = (q*self.scale) @ k.transpose(-2,-1)
        a = a.softmax(dim=-1)
        z = (a @ v).transpose(1,2).reshape(b,n,c)
        return self.proj(z)


class SwinBlock(nn.Module):
    """Window/shifted-window attention block; cyclic shift plus roll-back."""
    def __init__(self, dim, heads, window=7, shift=0, mlp_ratio=4):
        super().__init__()
        self.window, self.shift = window, shift
        self.norm1 = nn.LayerNorm(dim); self.attn = WindowAttention(dim, heads)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, dim*mlp_ratio), nn.GELU(), nn.Linear(dim*mlp_ratio, dim))
    def forward(self, x):
        b,c,h0,w0 = x.shape
        z = x.permute(0,2,3,1)
        ph = (self.window-h0%self.window)%self.window
        pw = (self.window-w0%self.window)%self.window
        z = F.pad(z, (0,0,0,pw,0,ph))
        _,h,w,_ = z.shape
        shortcut = z
        z = self.norm1(z)
        if self.shift:
            z = torch.roll(z, shifts=(-self.shift,-self.shift), dims=(1,2))
        parts = window_partition(z,self.window)
        parts = self.attn(parts)
        z = window_reverse(parts,self.window,b,h,w,c)
        if self.shift:
            z = torch.roll(z, shifts=(self.shift,self.shift), dims=(1,2))
        z = shortcut + z
        z = z + self.mlp(self.norm2(z))
        z = z[:,:h0,:w0,:].permute(0,3,1,2).contiguous()
        return z


class SwinEncoder(nn.Module):
    """Compact hierarchical Swin-style encoder, initialized from scratch."""
    def __init__(self, in_channels=1, embed=48, window=7, depths=(2,2,4,2), heads=(3,6,12,24)):
        super().__init__()
        self.patch = nn.Sequential(nn.Conv2d(in_channels,embed,4,4), nn.BatchNorm2d(embed), nn.GELU())
        dims=[embed,embed*2,embed*4,embed*8]
        self.stages=nn.ModuleList(); self.down=nn.ModuleList()
        for i,(dim,dep,head) in enumerate(zip(dims,depths,heads)):
            self.stages.append(nn.Sequential(*[SwinBlock(dim,head,window,shift=0 if j%2==0 else window//2) for j in range(dep)]))
            if i<3: self.down.append(nn.Sequential(nn.Conv2d(dim,dims[i+1],2,2),nn.BatchNorm2d(dims[i+1]),nn.GELU()))
        self.channels=dims
    def forward(self,x):
        x=self.patch(x); outs=[]
        for i,stage in enumerate(self.stages):
            x=stage(x); outs.append(x)
            if i<3: x=self.down[i](x)
        return outs


class BSIM(nn.Module):
    """Boundary-aware spatial interaction between adjacent feature maps."""
    def __init__(self, channels):
        super().__init__()
        self.refine=conv_norm_act(channels,channels,3)
        self.gate=nn.Sequential(nn.Conv2d(channels,channels,1),nn.Sigmoid())
        self.edge=nn.Sequential(nn.Conv2d(channels,channels,3,padding=1,groups=channels,bias=False),nn.BatchNorm2d(channels),nn.GELU())
    def forward(self,x):
        e=self.edge(x)
        g=self.gate(torch.cat([x,e],dim=1)) if False else self.gate(x+e)
        return x + g*self.refine(e)


class ALRM(nn.Module):
    """Adaptive lesion retention using parallel dilated paths and a gate."""
    def __init__(self,channels):
        super().__init__()
        self.d1=conv_norm_act(channels,channels,3,dilation=1)
        self.d2=conv_norm_act(channels,channels,3,dilation=2)
        self.gate=nn.Sequential(nn.Conv2d(channels*2,channels,1),nn.Sigmoid())
        self.project=conv_norm_act(channels,channels,1)
    def forward(self,x):
        a,b=self.d1(x),self.d2(x)
        g=self.gate(torch.cat([a,b],1))
        return x + self.project(g*a+(1-g)*b)


class GCAM(nn.Module):
    """Gated fusion of channel-aligned CNN and Transformer features."""
    def __init__(self, c_cnn, c_trans, out):
        super().__init__()
        self.c=conv_norm_act(c_cnn,out,1); self.t=conv_norm_act(c_trans,out,1)
        self.gate=nn.Sequential(nn.Conv2d(out*2,out,1),nn.Sigmoid())
        self.fuse=conv_norm_act(out,out,3)
    def forward(self,c,t):
        if t.shape[-2:] != c.shape[-2:]: t=F.interpolate(t,size=c.shape[-2:],mode='bilinear',align_corners=False)
        a,b=self.c(c),self.t(t); g=self.gate(torch.cat([a,b],1))
        return self.fuse(g*a+(1-g)*b)


class DecoderBlock(nn.Module):
    def __init__(self,cin,skip,cout):
        super().__init__(); self.block=nn.Sequential(conv_norm_act(cin+skip,cout,3),ResidualBlock(cout,cout))
    def forward(self,x,skip):
        x=F.interpolate(x,size=skip.shape[-2:],mode='bilinear',align_corners=False)
        return self.block(torch.cat([x,skip],1))


class BCARNet(nn.Module):
    def __init__(self,in_channels=1,num_classes=3,base=32,embed=48,window=7):
        super().__init__()
        self.cnn=CNNEncoder(in_channels,base)
        self.swin=SwinEncoder(in_channels,embed,window)
        out_ch=[base,base*2,base*4,base*8]
        self.fusions=nn.ModuleList([GCAM(c,t,o) for c,t,o in zip(self.cnn.channels,self.swin.channels,out_ch)])
        self.bsim=nn.ModuleList([BSIM(c) for c in out_ch])
        self.alrm=nn.ModuleList([ALRM(c) for c in out_ch])
        self.dec3=DecoderBlock(out_ch[3],out_ch[2],out_ch[2])
        self.dec2=DecoderBlock(out_ch[2],out_ch[1],out_ch[1])
        self.dec1=DecoderBlock(out_ch[1],out_ch[0],out_ch[0])
        self.seg_head=nn.Sequential(conv_norm_act(out_ch[0],out_ch[0]//2,3),nn.Conv2d(out_ch[0]//2,1,1))
        self.cls_head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Flatten(),nn.Linear(out_ch[0]*8, out_ch[0]*2),nn.GELU(),nn.Dropout(.25),nn.Linear(out_ch[0]*2,num_classes))
    def forward(self,x):
        cf=self.cnn(x); tf=self.swin(x)
        fused=[]
        for c,t,f,b,a in zip(cf,tf,self.fusions,self.bsim,self.alrm):
            z=a(b(f(c,t))); fused.append(z)
        d=self.dec3(fused[3],fused[2]); d=self.dec2(d,fused[1]); d=self.dec1(d,fused[0])
        seg=self.seg_head(d)
        seg=F.interpolate(seg,size=x.shape[-2:],mode='bilinear',align_corners=False)
        # Classification uses deepest fused representation; global pooling.
        cls=self.cls_head(fused[3])
        return {"seg_logits":seg,"cls_logits":cls}
