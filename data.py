"""CSV-driven dataset loader. See docs/DATA_FORMAT.md for required columns."""
from pathlib import Path
import pandas as pd
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

CLASS_TO_ID={"normal":0,"benign":1,"malignant":2}

class BreastImageDataset(Dataset):
    def __init__(self,csv_file,image_size=224,augment=False):
        self.csv_file=Path(csv_file); self.root=self.csv_file.parent
        self.df=pd.read_csv(csv_file)
        required={"image","mask","label","modality","patient_id"}
        missing=required-set(self.df.columns)
        if missing: raise ValueError(f"CSV missing columns: {sorted(missing)}")
        self.size=image_size; self.augment=augment
        self.df=self.df.reset_index(drop=True)
    def _path(self,p):
        if pd.isna(p) or str(p).strip()=="": return None
        p=Path(str(p)); return p if p.is_absolute() else self.root/p
    def __len__(self): return len(self.df)
    def __getitem__(self,i):
        r=self.df.iloc[i]; ip=self._path(r["image"])
        if ip is None or not ip.exists(): raise FileNotFoundError(f"Image not found: {ip}")
        im=Image.open(ip).convert('L').resize((self.size,self.size),Image.Resampling.BILINEAR)
        x=np.asarray(im,dtype=np.float32)/255.
        mp=self._path(r["mask"])
        if mp is None: mask=np.zeros((self.size,self.size),dtype=np.float32)
        else:
            if not mp.exists(): raise FileNotFoundError(f"Mask not found: {mp}")
            mask=np.asarray(Image.open(mp).convert('L').resize((self.size,self.size),Image.Resampling.NEAREST),dtype=np.float32)
            mask=(mask>0).astype(np.float32)
        label=str(r["label"]).strip().lower()
        if label not in CLASS_TO_ID: raise ValueError(f"Unknown label {label}; use normal/benign/malignant")
        if self.augment:
            if np.random.rand()<.5: x=x[:,::-1].copy(); mask=mask[:,::-1].copy()
            if np.random.rand()<.5: x=x[::-1,:].copy(); mask=mask[::-1,:].copy()
            if np.random.rand()<.3: x=np.clip(x*np.random.uniform(.9,1.1)+np.random.normal(0,.015,x.shape),0,1)
        return {"image":torch.from_numpy(x.astype(np.float32,copy=True)).unsqueeze(0),"mask":torch.from_numpy(mask.astype(np.float32,copy=True)).unsqueeze(0),
                "label":torch.tensor(CLASS_TO_ID[label],dtype=torch.long),"modality":str(r["modality"]),
                "patient_id":str(r["patient_id"])}
