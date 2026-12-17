#!/usr/bin/env python3
"""Train BCAR-Net. Splits by patient to reduce leakage; saves best validation checkpoint."""
import sys
from pathlib import Path as _Path
sys.path.insert(0, str(_Path(__file__).resolve().parents[1]))
import argparse, json, random
from pathlib import Path
import numpy as np, pandas as pd, torch
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import GroupShuffleSplit
from bcar_net import BCARNet
from bcar_net.data import BreastImageDataset
from bcar_net.losses import joint_loss


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def patient_split(df,seed):
    groups=df.patient_id.astype(str).values; idx=np.arange(len(df))
    s1=GroupShuffleSplit(n_splits=1,test_size=.30,random_state=seed)
    tr,rest=next(s1.split(idx,groups=groups))
    # split remaining group-wise into validation/test, approximately 50:50
    s2=GroupShuffleSplit(n_splits=1,test_size=.50,random_state=seed+1)
    va_rel,te_rel=next(s2.split(rest,groups=groups[rest]))
    return tr,rest[va_rel],rest[te_rel]

def run_epoch(model,loader,opt,device,train=True):
    model.train(train); total=0.; n=0
    for batch in loader:
        x=batch['image'].to(device); m=batch['mask'].to(device); y=batch['label'].to(device)
        with torch.set_grad_enabled(train):
            out=model(x); loss,_=joint_loss(out,m,y)
            if train:
                opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
        total+=float(loss.detach())*x.size(0); n+=x.size(0)
    return total/max(n,1)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--csv',required=True); ap.add_argument('--output',default='runs/bcar_net')
    ap.add_argument('--epochs',type=int,default=100); ap.add_argument('--batch-size',type=int,default=4)
    ap.add_argument('--lr',type=float,default=.01); ap.add_argument('--weight-decay',type=float,default=1e-4)
    ap.add_argument('--image-size',type=int,default=224); ap.add_argument('--workers',type=int,default=4)
    ap.add_argument('--seed',type=int,default=42); ap.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    ap.add_argument('--base',type=int,default=32); ap.add_argument('--embed',type=int,default=48)
    args=ap.parse_args(); seed_everything(args.seed)
    outdir=Path(args.output); outdir.mkdir(parents=True,exist_ok=True)
    full=BreastImageDataset(args.csv,args.image_size,augment=False); tr,va,te=patient_split(full.df,args.seed)
    train_ds=BreastImageDataset(args.csv,args.image_size,augment=True)
    train_loader=DataLoader(Subset(train_ds,tr),batch_size=args.batch_size,shuffle=True,num_workers=args.workers,pin_memory=True)
    val_loader=DataLoader(Subset(full,va),batch_size=args.batch_size,shuffle=False,num_workers=args.workers)
    test_loader=DataLoader(Subset(full,te),batch_size=args.batch_size,shuffle=False,num_workers=args.workers)
    device=torch.device(args.device); model=BCARNet(base=args.base,embed=args.embed).to(device)
    opt=torch.optim.SGD(model.parameters(),lr=args.lr,momentum=.9,weight_decay=args.weight_decay)
    scheduler=torch.optim.lr_scheduler.ReduceLROnPlateau(opt,mode='min',patience=4,factor=.2)
    best=float('inf'); history=[]
    for epoch in range(1,args.epochs+1):
        tl=run_epoch(model,train_loader,opt,device,True); vl=run_epoch(model,val_loader,opt,device,False); scheduler.step(vl)
        row={'epoch':epoch,'train_loss':tl,'val_loss':vl,'lr':opt.param_groups[0]['lr']}; history.append(row)
        print(json.dumps(row),flush=True)
        if vl<best:
            best=vl; torch.save({'model':model.state_dict(),'config':vars(args),'best_val_loss':best},outdir/'best.pt')
    (outdir/'history.json').write_text(json.dumps(history,indent=2))
    # Test once after model selection.
    ck=torch.load(outdir/'best.pt',map_location=device); model.load_state_dict(ck['model'])
    test_loss=run_epoch(model,test_loader,opt,device,False)
    (outdir/'test_loss.json').write_text(json.dumps({'test_loss':test_loss,'n_test':len(te)},indent=2))
    print(f'Best validation loss={best:.5f}; held-out test loss={test_loss:.5f}')
    print('Note: run scripts/evaluate.py for full metrics. Do not report planning estimates as measured results.')
if __name__=='__main__': main()
