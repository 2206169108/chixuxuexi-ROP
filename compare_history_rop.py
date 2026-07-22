from pathlib import Path
import json
import matplotlib.pyplot as plt
import pandas as pd

root = Path(__file__).resolve().parent
out = root / "outputs"
with_hist = pd.read_csv(out / "final_test_predictions.csv")
no_hist = pd.read_csv(out / "final_test_predictions_no_history.csv")
mh = json.loads((out / "continual_rop_metrics.json").read_text(encoding="utf-8"))
mn = json.loads((out / "continual_rop_metrics_no_history.json").read_text(encoding="utf-8"))

fig, axes = plt.subplots(2, 1, figsize=(14, 8), dpi=160, sharex=True, sharey=True)
styles = [(with_hist, "With lagged ROP", "#d55e00", mh),
          (no_hist, "Without historical ROP", "#0072b2", mn)]
for ax, (d, label, color, metrics) in zip(axes, styles):
    ax.plot(d.MD_m, d.ROP_true_m_h, color="#222222", lw=1.05, label="True ROP")
    ax.plot(d.MD_m, d.ROP_continual_m_h, color=color, lw=.85,
            alpha=.9, label=f"Continual TCN — {label.lower()}")
    m = metrics["test_continual_prequential"]
    ax.text(.01, .96, f"R²={m['R2']:.3f}   RMSE={m['RMSE']:.2f} m/h   MAE={m['MAE']:.2f} m/h",
            transform=ax.transAxes, va="top", fontsize=10,
            bbox=dict(boxstyle="round,pad=.3", facecolor="white", edgecolor="#bbbbbb", alpha=.9))
    ax.set_ylabel("ROP (m/h)"); ax.set_title(label, loc="left"); ax.legend(frameon=False, ncol=2)
axes[-1].set_xlabel("Measured depth (m)")
fig.suptitle("Current ROP prediction: effect of historical ROP input", y=.995)
fig.tight_layout()
fig.savefig(out / "history_rop_model_comparison.png", bbox_inches="tight")
