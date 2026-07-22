from __future__ import annotations

import copy
import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
SEED = 42
SEQ_LEN = 20
TRAIN_STRIDE = 2
UPDATE_BLOCK = 500
REPLAY_SIZE = 1500

ALIASES = {
    "Measured Depth m": "MD", "Weight on Bit kkgf": "WOB",
    "Average Standpipe Pressure kPa": "SPPA",
    "Average Surface Torque kN.m": "Torque",
    "Rate of Penetration m/h": "ROP", "Average Rotary Speed rpm": "RPM",
    "Mud Flow In L/min": "TFLO", "Mud Density In g/cm3": "MudWeight",
    "Diameter mm": "Diameter", "Average Hookload kkgf": "HKLD",
    "Hole Depth (TVD) m": "TVD", "USROP Gamma gAPI": "Gamma",
    "Mud Weight": "MudWeight", "Hole Diameter": "Diameter",
    "Gamma gAPI": "Gamma",
}
FEATURES = ["WOB", "SPPA", "Torque", "RPM", "TFLO", "MudWeight",
            "Diameter", "HKLD", "TVD", "Gamma", "LagROP"]


def seed_all(seed: int = SEED):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_csv(name: str) -> pd.DataFrame:
    d = pd.read_csv(ROOT / name).rename(columns=ALIASES)
    cols = ["MD", "ROP"] + [c for c in FEATURES if c != "LagROP"]
    d = d[cols].apply(pd.to_numeric, errors="coerce").dropna()
    d = d.sort_values("MD").drop_duplicates(subset="MD", keep="first").reset_index(drop=True)
    # LagROP at row t is ROP(t-1). Current ROP is never present in model input.
    d["LagROP"] = d["ROP"].shift(1)
    return d.dropna().reset_index(drop=True)


def sequences(d: pd.DataFrame, stride: int = 1):
    x = d[FEATURES].to_numpy(np.float32)
    y = d["ROP"].to_numpy(np.float32)
    md = d["MD"].to_numpy(np.float32)
    ends = np.arange(SEQ_LEN - 1, len(d), stride)
    X = np.stack([x[e-SEQ_LEN+1:e+1] for e in ends])
    return X, y[ends], md[ends]


class TCN(nn.Module):
    def __init__(self, n_features: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv1d(n_features, 24, 3, padding=2, dilation=1), nn.ReLU(),
            nn.Conv1d(24, 32, 3, padding=4, dilation=2), nn.ReLU(),
            nn.AdaptiveAvgPool1d(1), nn.Flatten(),
        )
        # Preserve the current drilling state instead of forcing the model to
        # recover it from a temporal average.
        self.head = nn.Sequential(nn.Linear(32+n_features, 32), nn.ReLU(),
                                  nn.Dropout(0.1), nn.Linear(32, 1))
    def forward(self, x):
        temporal = self.encoder(x.transpose(1, 2))
        return self.head(torch.cat([temporal, x[:, -1, :]], dim=1)).squeeze(-1)


def fit(model, X, y, epochs, lr, batch=256):
    model.train(); opt = torch.optim.Adam(model.parameters(), lr=lr)
    loss_fn = nn.HuberLoss(delta=1.0)
    dl = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                    batch_size=batch, shuffle=True)
    for _ in range(epochs):
        for xb, yb in dl:
            opt.zero_grad(); loss = loss_fn(model(xb), yb); loss.backward(); opt.step()


@torch.no_grad()
def predict(model, X, batch=1024):
    model.eval(); out=[]
    for i in range(0, len(X), batch): out.append(model(torch.from_numpy(X[i:i+batch])).numpy())
    return np.concatenate(out)


def metrics(y, p):
    err = y-p
    ss_res=float(np.sum(err**2)); ss_tot=float(np.sum((y-y.mean())**2))
    return {"R2": 1-ss_res/ss_tot, "RMSE": float(np.sqrt(np.mean(err**2))),
            "MAE": float(np.mean(np.abs(err))),
            "SMAPE_pct": float(np.mean(200*np.abs(err)/(np.abs(y)+np.abs(p)+1e-8)))}


def main():
    global FEATURES
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-history", action="store_true",
                        help="Exclude all lagged ROP inputs")
    args = parser.parse_args()
    if args.no_history:
        FEATURES = [f for f in FEATURES if f != "LagROP"]
    suffix = "_no_history" if args.no_history else ""
    seed_all(); OUT.mkdir(exist_ok=True)
    train_names = ["USROP_A 0 N-NA_F-9_Ad.csv", "USROP_A 2 N-SH_F-14d.csv",
                   "USROP_A 3 N-SH-F-15d.csv", "USROP_A 4 N-SH_F-15Sd.csv"]
    valid_name = "USROP_A 5 N-SH-F-5d.csv"
    test_name = "USROP_A 6 N-SH_F-9d.csv"
    # A1 is excluded because it overlaps 89.3% with A6 on exact MD-ROP pairs.
    train_frames = [load_csv(n) for n in train_names]
    valid = load_csv(valid_name); test = load_csv(test_name)

    # Normalization is learned only from source training wells.
    raw_train = pd.concat(train_frames, ignore_index=True)
    mu = raw_train[FEATURES].mean().to_numpy(np.float32)
    sd = raw_train[FEATURES].std().replace(0, 1).to_numpy(np.float32)
    y_mu = np.float32(raw_train.ROP.mean()); y_sd = np.float32(raw_train.ROP.std())

    def norm_seq(d, stride=1):
        X,y,md=sequences(d,stride); return (X-mu)/sd, (y-y_mu)/y_sd, md, y

    tr = [norm_seq(d, TRAIN_STRIDE) for d in train_frames]
    Xtr=np.concatenate([z[0] for z in tr]); ytr=np.concatenate([z[1] for z in tr])
    Xv,yv,_,yv_raw=norm_seq(valid, 1)
    Xt,yt,mdt,yt_raw=norm_seq(test, 1)

    model=TCN(len(FEATURES)); fit(model,Xtr,ytr,epochs=7,lr=1e-3)
    base_state=copy.deepcopy(model.state_dict())
    val_pred=predict(model,Xv)*y_sd+y_mu

    static_pred=predict(model,Xt)*y_sd+y_mu
    continual_pred=np.empty(len(Xt),np.float32)
    rng=np.random.default_rng(SEED)
    replay_idx=rng.choice(len(Xtr), size=min(REPLAY_SIZE,len(Xtr)), replace=False)
    Xrep,yrep=Xtr[replay_idx],ytr[replay_idx]

    block_metrics=[]
    for start in range(0,len(Xt),UPDATE_BLOCK):
        end=min(start+UPDATE_BLOCK,len(Xt))
        pred=predict(model,Xt[start:end])*y_sd+y_mu
        continual_pred[start:end]=pred
        block_metrics.append({"block":len(block_metrics)+1,"start":start,"end":end,
                              **metrics(yt_raw[start:end],pred)})
        # Test-then-train: labels from this block are used only after its predictions.
        Xu=np.concatenate([Xt[start:end],Xrep]); yu=np.concatenate([yt[start:end],yrep])
        fit(model,Xu,yu,epochs=3,lr=1e-4,batch=128)

    result={
        "task": ("Predict current ROP_t without any historical ROP" if args.no_history else
                 "Predict current ROP_t from engineering/geology window through t and ROP only through t-1"),
        "train_files":train_names,"validation_file":valid_name,"test_stream":test_name,
        "sequence_length":SEQ_LEN,"update_block_samples":UPDATE_BLOCK,
        "validation_static":metrics(yv_raw,val_pred),
        "test_static":metrics(yt_raw,static_pred),
        "test_continual_prequential":metrics(yt_raw,continual_pred),
        "blocks":block_metrics,
    }
    (OUT/f"continual_rop_metrics{suffix}.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    pd.DataFrame({"MD_m":mdt,"ROP_true_m_h":yt_raw,"ROP_static_m_h":static_pred,
                  "ROP_continual_m_h":continual_pred}).to_csv(OUT/f"final_test_predictions{suffix}.csv",index=False)
    torch.save({"state_dict":model.state_dict(),"base_state_dict":base_state,
                "features":FEATURES,"mu":mu,"sd":sd,"y_mu":y_mu,"y_sd":y_sd},
               OUT/f"continual_tcn_model{suffix}.pt")

    plt.style.use("seaborn-v0_8-whitegrid")
    fig,ax=plt.subplots(figsize=(14,5.6),dpi=160)
    ax.plot(mdt,yt_raw,label="True ROP",color="#222222",lw=1.15)
    ax.plot(mdt,static_pred,label="Static TCN",color="#8da0b3",lw=.8,alpha=.75)
    ax.plot(mdt,continual_pred,label="Continual TCN",color="#d55e00",lw=.9,alpha=.9)
    title = "Final test stream: no historical ROP" if args.no_history else "Final test stream: with lagged ROP"
    ax.set(xlabel="Measured depth (m)",ylabel="ROP (m/h)",title=title)
    ax.legend(ncol=3,frameon=False); fig.tight_layout()
    fig.savefig(OUT/f"final_test_rop_comparison{suffix}.png",bbox_inches="tight"); plt.close(fig)
    print(json.dumps(result,indent=2,ensure_ascii=False))

if __name__ == "__main__": main()
