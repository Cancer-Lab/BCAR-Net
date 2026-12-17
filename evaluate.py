#!/usr/bin/env python3
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse,json
from pathlib import Path
import numpy as np,torch
from torch.utils.data import DataLoader
from bcar_net import BCARNet
from bcar_net.data import BreastImageDataset
from bcar_net.metrics import segmentation_metrics,classification_metrics

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--csv',required=True); ap.add_argument('--checkpoint',required=True); ap.add_argument('--output',default='evaluation.json'); ap.add_argument('--batch-size',type=int,default=4); ap.add_argument('--image-size',type=int,default=224); ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); args=ap.parse_args()
 dev=torch.device(args.device); ck=torch.load(args.checkpoint,map_location=dev); cfg=ck.get('config',{})
 ds=BreastImageDataset(args.csv,args.image_size,False); dl=DataLoader(ds,batch_size=args.batch_size,shuffle=False)
 model=BCARNet(base=cfg.get('base',32),embed=cfg.get('embed',48)).to(dev); model.load_state_dict(ck['model']); model.eval()
 segs=[]; ys=[]; probs=[]; rows=[]
 with torch.no_grad():
  for batch in dl:
   x=batch['image'].to(dev); out=model(x); p=torch.sigmoid(out['seg_logits']).cpu().numpy()[:,0]>.5
   gt=batch['mask'].numpy()[:,0]>.5; cp=torch.softmax(out['cls_logits'],1).cpu().numpy(); y=batch['label'].numpy()
   for j in range(len(y)):
    segs.append(segmentation_metrics(p[j],gt[j])); ys.append(y[j]); probs.append(cp[j]); rows.append({'patient_id':batch['patient_id'][j],'modality':batch['modality'][j]})
 result={'segmentation_macro':{k:float(np.nanmean([s[k] for s in segs])) for k in segs[0]},'classification':classification_metrics(ys,probs),'n':len(ds),'per_image':rows}
 Path(args.output).write_text(json.dumps(result,indent=2)); print(json.dumps({k:v for k,v in result.items() if k!='per_image'},indent=2))
if __name__=='__main__': main()
