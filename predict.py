#!/usr/bin/env python3
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse
from pathlib import Path
import numpy as np, torch
from PIL import Image
from bcar_net import BCARNet

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--image',required=True); ap.add_argument('--checkpoint',required=True); ap.add_argument('--outdir',default='prediction'); ap.add_argument('--image-size',type=int,default=224); ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); a=ap.parse_args()
 dev=torch.device(a.device); ck=torch.load(a.checkpoint,map_location=dev); cfg=ck.get('config',{}); model=BCARNet(base=cfg.get('base',32),embed=cfg.get('embed',48)).to(dev); model.load_state_dict(ck['model']); model.eval()
 im=Image.open(a.image).convert('L').resize((a.image_size,a.image_size)); x=torch.from_numpy(np.asarray(im,dtype=np.float32)/255).unsqueeze(0).unsqueeze(0).to(dev)
 with torch.no_grad(): o=model(x); mask=(torch.sigmoid(o['seg_logits'])[0,0].cpu().numpy()>.5).astype(np.uint8)*255; prob=torch.softmax(o['cls_logits'],1)[0].cpu().numpy()
 out=Path(a.outdir); out.mkdir(parents=True,exist_ok=True); Image.fromarray(mask).save(out/'mask.png')
 labels=['normal','benign','malignant']; print({k:float(v) for k,v in zip(labels,prob)}); print('Saved',out/'mask.png')
if __name__=='__main__': main()
