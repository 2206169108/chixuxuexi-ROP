"""Full, leakage-controlled continual-learning experiment for current ROP.

A0/A2/A3/A4: source training
A5: base-model and continual-strategy validation only
A6: final prequential test, touched only after all choices are frozen
"""
from __future__ import annotations

import argparse
import copy
import csv
import itertools
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs_full"
SOURCE_FILES = ["USROP_A 0 N-NA_F-9_Ad.csv", "USROP_A 2 N-SH_F-14d.csv",
                "USROP_A 3 N-SH-F-15d.csv", "USROP_A 4 N-SH_F-15Sd.csv"]
VALID_FILE = "USROP_A 5 N-SH-F-5d.csv"
TEST_FILE = "USROP_A 6 N-SH_F-9d.csv"
ALIASES = {
    "Measured Depth m":"MD", "Weight on Bit kkgf":"WOB",
    "Average Standpipe Pressure kPa":"SPPA", "Average Surface Torque kN.m":"Torque",
    "Rate of Penetration m/h":"ROP", "Average Rotary Speed rpm":"RPM",
    "Mud Flow In L/min":"TFLO", "Mud Density In g/cm3":"MudWeight",
    "Diameter mm":"Diameter", "Average Hookload kkgf":"HKLD",
    "Hole Depth (TVD) m":"TVD", "USROP Gamma gAPI":"Gamma",
    "Mud Weight":"MudWeight", "Hole Diameter":"Diameter", "Gamma gAPI":"Gamma",
}
BASE_FEATURES = ["WOB","SPPA","Torque","RPM","TFLO","MudWeight",
                 "Diameter","HKLD","TVD","Gamma"]


@dataclass(frozen=True)
class ModelConfig:
    channels: tuple[int, int]
    dropout: float
    lr: float
    batch: int = 256


@dataclass(frozen=True)
class CLConfig:
    update_block: int
    replay_size: int
    lr: float
    epochs: int


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_data(name, use_history):
    d=pd.read_csv(ROOT/name).rename(columns=ALIASES)
    cols=["MD","ROP"]+BASE_FEATURES
    d=d[cols].apply(pd.to_numeric,errors="coerce").dropna()
    d=d.sort_values("MD").drop_duplicates("MD",keep="first").reset_index(drop=True)
    if use_history:
        d["LagROP"]=d.ROP.shift(1); d=d.dropna().reset_index(drop=True)
    return d


def make_sequences(d, features, seq_len, stride=1):
    x=d[features].to_numpy(np.float32); y=d.ROP.to_numpy(np.float32); md=d.MD.to_numpy(np.float32)
    ends=np.arange(seq_len-1,len(d),stride)
    return np.stack([x[e-seq_len+1:e+1] for e in ends]),y[ends],md[ends]


class TCN(nn.Module):
    def __init__(self,n_features,cfg):
        super().__init__(); c1,c2=cfg.channels
        self.encoder=nn.Sequential(
            nn.Conv1d(n_features,c1,3,padding=2,dilation=1),nn.ReLU(),
            nn.Conv1d(c1,c2,3,padding=4,dilation=2),nn.ReLU(),
            nn.AdaptiveAvgPool1d(1),nn.Flatten())
        self.head=nn.Sequential(nn.Linear(c2+n_features,32),nn.ReLU(),
                                nn.Dropout(cfg.dropout),nn.Linear(32,1))
    def forward(self,x):
        z=self.encoder(x.transpose(1,2))
        return self.head(torch.cat([z,x[:,-1,:]],1)).squeeze(-1)


def batches(X,y,batch,shuffle):
    return DataLoader(TensorDataset(torch.from_numpy(X),torch.from_numpy(y)),
                      batch_size=batch,shuffle=shuffle)


@torch.no_grad()
def predict(model,X,batch=2048):
    model.eval(); parts=[]
    for i in range(0,len(X),batch): parts.append(model(torch.from_numpy(X[i:i+batch])).numpy())
    return np.concatenate(parts)


def score(y,p):
    e=y-p; ss=float(np.sum((y-y.mean())**2))
    # R2 is undefined when every true value in a short block is identical.
    # Keep the block and its error metrics, but mark only its R2 as unavailable.
    r2 = 1-float(np.sum(e*e))/ss if ss > 1e-12 else None
    return {"R2":r2,"RMSE":float(np.sqrt(np.mean(e*e))),
            "MAE":float(np.mean(np.abs(e))),
            "SMAPE_pct":float(np.mean(200*np.abs(e)/(np.abs(y)+np.abs(p)+1e-8)))}


def train_epoch(model,X,y,opt,batch):
    model.train(); loss_fn=nn.HuberLoss(); total=0.0
    for xb,yb in batches(X,y,batch,True):
        opt.zero_grad(); loss=loss_fn(model(xb),yb); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); opt.step()
        total+=float(loss)*len(xb)
    return total/len(X)


def train_early_stop(X,y,Xv,yv,cfg,max_epochs,patience,seed):
    seed_all(seed); model=TCN(X.shape[-1],cfg); opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr)
    best_state=None; best=float("inf"); wait=0; history=[]
    for epoch in range(1,max_epochs+1):
        tl=train_epoch(model,X,y,opt,cfg.batch)
        pv=predict(model,Xv); vl=float(np.mean(np.abs(yv-pv)))
        history.append({"epoch":epoch,"train_huber":tl,"valid_mae_scaled":vl})
        if vl < best-1e-4:
            best=vl; best_state=copy.deepcopy(model.state_dict()); best_epoch=epoch; wait=0
        else:
            wait+=1
            if wait>=patience: break
    model.load_state_dict(best_state)
    return model,best_epoch,history


def update_model(model,X,y,cfg,batch=128):
    opt=torch.optim.AdamW(model.parameters(),lr=cfg.lr)
    for _ in range(cfg.epochs): train_epoch(model,X,y,opt,batch)


def prequential(model,X,y,y_raw,y_mu,y_sd,replay,cl_cfg,collect=False):
    model=copy.deepcopy(model); Xr,yr=replay; preds=[]; blocks=[]
    for start in range(0,len(X),cl_cfg.update_block):
        end=min(start+cl_cfg.update_block,len(X)); p=predict(model,X[start:end])*y_sd+y_mu
        preds.append(p); blocks.append({"block":len(blocks)+1,"start":start,"end":end,
                                       **score(y_raw[start:end],p)})
        # Current block is scored before its labels participate in training.
        Xu=np.concatenate([X[start:end],Xr]); yu=np.concatenate([y[start:end],yr])
        update_model(model,Xu,yu,cl_cfg)
    pred=np.concatenate(preds)
    return score(y_raw,pred),pred,blocks,model


def configs(profile):
    if profile=="quick":
        models=[ModelConfig((24,32),.1,1e-3),ModelConfig((32,48),.1,5e-4)]
        cls=[CLConfig(500,1500,1e-4,3),CLConfig(250,1500,1e-4,3)]
        return models,cls,35,5,[42]
    models=[ModelConfig(c,d,lr) for c,d,lr in [
        ((16,24),.1,1e-3),((24,32),.1,1e-3),((32,48),.1,1e-3),
        ((24,32),.2,5e-4),((32,48),.2,5e-4),((48,64),.1,3e-4)]]
    cls=[CLConfig(b,r,lr,e) for b,r,lr,e in itertools.product(
        [250,500],[750,1500],[1e-4,3e-4],[3,5])]
    return models,cls,100,10,[21,42,84]


def run_mode(mode,args,model_grid,cl_grid,max_epochs,patience,seeds):
    use_history=mode=="with_history"; features=BASE_FEATURES+(["LagROP"] if use_history else [])
    source=[load_data(n,use_history) for n in SOURCE_FILES]
    valid=load_data(VALID_FILE,use_history)
    raw=pd.concat(source,ignore_index=True)
    mu=raw[features].mean().to_numpy(np.float32); sd=raw[features].std().replace(0,1).to_numpy(np.float32)
    y_mu=np.float32(raw.ROP.mean()); y_sd=np.float32(raw.ROP.std())
    def seq(d,stride=1):
        X,y,md=make_sequences(d,features,args.seq_len,stride)
        return (X-mu)/sd,(y-y_mu)/y_sd,md,y
    src=[seq(d,args.train_stride) for d in source]
    X=np.concatenate([z[0] for z in src]); y=np.concatenate([z[1] for z in src])
    Xv,yv,mdv,yvraw=seq(valid)

    mode_dir=OUT/mode; mode_dir.mkdir(parents=True,exist_ok=True)
    search=[]; candidates=[]
    for i,cfg in enumerate(model_grid,1):
        print(f"[{mode}] base {i}/{len(model_grid)} {cfg}",flush=True)
        model,epoch,hist=train_early_stop(X,y,Xv,yv,cfg,max_epochs,patience,args.search_seed)
        m=score(yvraw,predict(model,Xv)*y_sd+y_mu)
        search.append({"candidate":i,**asdict(cfg),"best_epoch":epoch,**m})
        candidates.append((m["MAE"],model,cfg,epoch,hist))
    candidates.sort(key=lambda z:z[0]); _,base_model,best_mcfg,best_epoch,best_hist=candidates[0]
    selected_A5_static=score(yvraw,predict(base_model,Xv)*y_sd+y_mu)
    pd.DataFrame(search).to_csv(mode_dir/"base_model_search_A5.csv",index=False)
    pd.DataFrame(best_hist).to_csv(mode_dir/"best_training_curve.csv",index=False)

    cl_search=[]; best_cl=None
    for i,cfg in enumerate(cl_grid,1):
        rng=np.random.default_rng(args.search_seed+cfg.replay_size)
        idx=rng.choice(len(X),min(cfg.replay_size,len(X)),replace=False)
        m,_,_,_=prequential(base_model,Xv,yv,yvraw,y_mu,y_sd,(X[idx],y[idx]),cfg)
        cl_search.append({"candidate":i,**asdict(cfg),**m})
        if best_cl is None or m["MAE"]<best_cl[0]: best_cl=(m["MAE"],cfg,m)
        print(f"[{mode}] CL {i}/{len(cl_grid)} MAE={m['MAE']:.3f}",flush=True)
    best_cl_cfg=best_cl[1]; selected_A5_continual=best_cl[2]
    pd.DataFrame(cl_search).to_csv(mode_dir/"continual_strategy_search_A5.csv",index=False)

    # All choices are now frozen. A6 is loaded only below this point.
    test=load_data(TEST_FILE,use_history); Xt,yt,mdt,ytraw=seq(test)
    seed_results=[]; seed_predictions=[]; seed_blocks=[]
    for seed in seeds:
        # Refit source model for exactly the A5-selected epoch count; A5 is not added to training.
        seed_all(seed); model=TCN(len(features),best_mcfg); opt=torch.optim.AdamW(model.parameters(),lr=best_mcfg.lr)
        curve=[]
        for _ in range(best_epoch): curve.append(train_epoch(model,X,y,opt,best_mcfg.batch))
        rng=np.random.default_rng(seed); idx=rng.choice(len(X),min(best_cl_cfg.replay_size,len(X)),replace=False)
        m,p,b,_=prequential(model,Xt,yt,ytraw,y_mu,y_sd,(X[idx],y[idx]),best_cl_cfg)
        seed_results.append({"seed":seed,**m}); seed_predictions.append(p); seed_blocks.append(b)
    pd.DataFrame(seed_results).to_csv(mode_dir/"final_A6_metrics_by_seed.csv",index=False)
    metric_names=["R2","RMSE","MAE","SMAPE_pct"]
    summary={k:{"mean":float(np.mean([r[k] for r in seed_results])),
                "std":float(np.std([r[k] for r in seed_results],ddof=1)) if len(seeds)>1 else 0.0}
             for k in metric_names}
    # Median-MAE seed is used only for visualization, never reported as the final metric.
    med_idx=int(np.argsort([r["MAE"] for r in seed_results])[len(seeds)//2])
    pred=seed_predictions[med_idx]
    pd.DataFrame({"MD_m":mdt,"ROP_true_m_h":ytraw,"ROP_pred_m_h":pred}).to_csv(
        mode_dir/"final_A6_predictions_median_seed.csv",index=False)
    pd.DataFrame(seed_blocks[med_idx]).to_csv(mode_dir/"final_A6_block_metrics_median_seed.csv",index=False)
    result={"mode":mode,"features":features,"best_model":asdict(best_mcfg),
            "selected_epochs":best_epoch,"best_continual_strategy":asdict(best_cl_cfg),
            "A5_static_validation":selected_A5_static,
            "A5_continual_strategy_validation":selected_A5_continual,
            "A6_summary":summary,"seeds":seeds,"median_plot_seed":seeds[med_idx]}
    (mode_dir/"result.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    return result,mdt,ytraw,pred


def main():
    ap=argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--profile",choices=["quick","full"],default="full")
    ap.add_argument("--feature-modes",nargs="+",choices=["no_history","with_history"],
                    default=["no_history","with_history"])
    ap.add_argument("--seq-len",type=int,default=20)
    ap.add_argument("--train-stride",type=int,default=2)
    ap.add_argument("--search-seed",type=int,default=42)
    args=ap.parse_args(); OUT.mkdir(exist_ok=True)
    model_grid,cl_grid,max_epochs,patience,seeds=configs(args.profile)
    started=time.time(); outputs=[]
    for mode in args.feature_modes:
        outputs.append(run_mode(mode,args,model_grid,cl_grid,max_epochs,patience,seeds))
    fig,axes=plt.subplots(len(outputs),1,figsize=(14,4.6*len(outputs)),dpi=160,sharex=True)
    axes=np.atleast_1d(axes)
    colors={"no_history":"#0072b2","with_history":"#d55e00"}
    for ax,(res,md,y,p) in zip(axes,outputs):
        ax.plot(md,y,color="#222",lw=1,label="True ROP"); ax.plot(md,p,color=colors[res["mode"]],lw=.85,label=res["mode"])
        s=res["A6_summary"]; ax.set_ylabel("ROP (m/h)"); ax.legend(frameon=False,ncol=2)
        ax.set_title(f"{res['mode']}: R²={s['R2']['mean']:.3f}±{s['R2']['std']:.3f}, "
                     f"MAE={s['MAE']['mean']:.2f}±{s['MAE']['std']:.2f} m/h",loc="left")
    axes[-1].set_xlabel("Measured depth (m)"); fig.tight_layout()
    fig.savefig(OUT/"final_A6_comparison.png",bbox_inches="tight"); plt.close(fig)
    manifest={"profile":args.profile,"elapsed_minutes":(time.time()-started)/60,
              "source_files":SOURCE_FILES,"validation_file":VALID_FILE,"final_test_file":TEST_FILE,
              "results":[x[0] for x in outputs]}
    (OUT/"run_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps(manifest,indent=2,ensure_ascii=False))


if __name__=="__main__": main()
