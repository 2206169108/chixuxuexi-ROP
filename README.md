# Continual-learning ROP prediction

TCN-based current rate-of-penetration (ROP) prediction using drilling and
formation measurements. The project compares models with and without lagged
true ROP and evaluates continual learning using a strict test-then-train flow.

## Data protocol

- Source training: USROP A0, A2, A3, A4
- Strategy validation: USROP A5
- Final prequential stream: USROP A6
- A1 is excluded because it strongly overlaps A6.

Raw USROP CSV files are intentionally not committed. Put the seven source CSV
files beside the scripts using their original filenames before running.

## Environment

The experiments were run with Python at `D:\miniconda\python.exe` and a CPU
build of PyTorch.

```powershell
python -m pip install -r requirements.txt
```

## Run

Quick check:

```powershell
python run_full_continual_rop.py --profile quick
```

Full experiment:

```powershell
python run_full_continual_rop.py --profile full
```

Only the model without historical ROP:

```powershell
python run_full_continual_rop.py --profile full --feature-modes no_history
```

Hyperparameters and continual-learning rules are selected using A5. A6 is
loaded only after those choices are frozen. Results are written to
`outputs_full/`.

## Current full-run summary

| Input mode | A6 R2 (mean +/- SD) | A6 RMSE (m/h) | A6 MAE (m/h) |
|---|---:|---:|---:|
| No historical ROP | 0.444 +/- 0.052 | 14.848 +/- 0.692 | 10.600 +/- 0.259 |
| True lagged ROP | 0.9831 +/- 0.0001 | 2.587 +/- 0.010 | 0.613 +/- 0.019 |

The lagged-ROP model is intended for short-term tracking when the previous true
ROP is available. The no-history model is more relevant to parameter-response
and optimization studies but shows substantially larger cross-dataset error.

