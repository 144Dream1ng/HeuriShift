import argparse
import csv
import hashlib
import json
from pathlib import Path
import time

import h5py
import numpy as np
import torch
from torch import nn

from analyze_six import check
from audit_h import DATA, digest
from dataset import make_channels
from pilot import read, save
from resnet import DistanceNet
from six import get_board


def validation_subset(group, seed, size):
    # Sample global row positions without altering the component distribution.
    total = sum(len(ds) for ds in group.values())
    indices = np.sort(np.random.default_rng(seed).choice(total,size,replace=False))
    inputs, targets = [], []
    offset = 0
    for ds in group.values():
        lo,hi = np.searchsorted(indices,[offset,offset+len(ds)])
        if lo<hi:
            subset = ds[:][indices[lo:hi]-offset]
            b = get_board(json.loads(ds.attrs["metadata"]))
            inputs.append(make_channels(b,subset["key"]))
            targets.append(subset["distance"])
        offset += len(ds)
    return np.concatenate(inputs),np.concatenate(targets)


def train(folder, seed, epochs):
    folder.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(3)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    gpu = torch.cuda.is_available()
    device = "cuda" if gpu else "cpu"
    batch = 1024
    model = DistanceNet().to(device,memory_format=torch.channels_last)
    settings = dict(seed=seed,epochs=epochs,batch=batch,validation_seed=670001,validation_size=32768,
        lr=0.003,weight_decay=0.0001,loss="MSE",schedule="cosine by epoch",optimizer="AdamW",
        torch=torch.__version__,device=torch.cuda.get_device_name() if gpu else device,
        width=32, blocks=4,parameters=sum(p.numel() for p in model.parameters()),
        data=hashlib.sha256(DATA.read_bytes()).hexdigest(),
        hashes={n:digest(n) for n in ("train_resnet.py","resnet.py","dataset.py","solvers.py")},
        selection="min unmodified MSE on fixed uniform validation rows",
        search="goal zero; nonnegative nearest integer (half up); FIFO and IDA* per phase 3")
    check(settings["data"]==read(DATA.parent/"summary.json")["sha256"],"dataset digest")
    save(folder/"plan.json",settings)
    print(settings,flush=True)
    with h5py.File(DATA) as f:
        g = f["balanced_0_12"]
        x = g["boards"][:]
        y = g["index"]["distance"]
        check(np.bincount(y).tolist()==[10750]*13,"dataset version")
        xv,yv = validation_subset(f["validation"],settings["validation_seed"],settings["validation_size"])
    def tensor(a):
        return torch.from_numpy(a).to(device=device,dtype=torch.float32)
    x, y = tensor(x).permute(0,2,3,1).contiguous(),tensor(y)
    xv, yv = tensor(xv).contiguous(memory_format=torch.channels_last),tensor(yv)
    opt = torch.optim.AdamW(model.parameters(),lr=settings["lr"],weight_decay=settings["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt,T_max=epochs)
    lossfn = nn.MSELoss()
    best = float("inf")
    start = time.perf_counter()
    with (folder/"training.csv").open("x",newline="") as out:
        writer = csv.writer(out)
        writer.writerow(["epoch","lr","train_mse","val_mse","val_mae","elapsed_s"])
        for epoch in range(1,epochs+1):
            model.train()
            mse = torch.zeros((),device=device)
            for ix in torch.randperm(len(x),device=device).split(batch):
                opt.zero_grad(set_to_none=True)
                loss = lossfn(model(x[ix].permute(0,3,1,2)),y[ix])
                loss.backward()
                opt.step()
                mse += loss.detach()*len(ix)
            model.eval()
            with torch.inference_mode():
                diff = torch.cat([model(t) for t in xv.split(batch)])-yv
                val_mse = diff.square().mean().item()
                val_mae = diff.abs().mean().item()
            check(np.isfinite(val_mse),"nonfinite validation loss")
            row = [epoch,opt.param_groups[0]["lr"],mse.item()/len(x),val_mse,val_mae,
                   time.perf_counter()-start]
            writer.writerow(row)
            out.flush()
            print("epoch %d lr %.6f train %.4f val %.4f mae %.4f elapsed %.1fs"%tuple(row),flush=True)
            if val_mse<best:
                torch.save(model.state_dict(),folder/"best.pt")
                save(folder/"best.json",dict(epoch=epoch,val_mse=val_mse,val_mae=val_mae))
                best = val_mse
            scheduler.step()
    save(folder/"completed.json",dict(wall_s=time.perf_counter()-start,
         peak_tensor_bytes=torch.cuda.max_memory_allocated() if gpu else None,
         checkpoint=hashlib.sha256((folder/"best.pt").read_bytes()).hexdigest()))


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path)
    p.add_argument("--seed",type=int,default=670000)
    p.add_argument("--epochs",type=int,default=24)
    args = p.parse_args()
    train(args.folder,args.seed,args.epochs)
