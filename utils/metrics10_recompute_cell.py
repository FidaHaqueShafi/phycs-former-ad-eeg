# Recompute all 10 metrics at subject level from saved predictions (no retraining needed)
import numpy as np, pandas as pd
from pathlib import Path
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, recall_score, precision_score, f1_score,
                             matthews_corrcoef, cohen_kappa_score, roc_auc_score, average_precision_score)
def metrics10(y, p):
    pr = (p >= 0.5).astype(int); two = len(np.unique(y)) > 1
    return dict(acc=accuracy_score(y, pr), bal_acc=balanced_accuracy_score(y, pr),
                sens=recall_score(y, pr, pos_label=1, zero_division=0), spec=recall_score(y, pr, pos_label=0, zero_division=0),
                prec=precision_score(y, pr, zero_division=0), f1=f1_score(y, pr, zero_division=0),
                mcc=matthews_corrcoef(y, pr), kappa=cohen_kappa_score(y, pr),
                auc=roc_auc_score(y, p) if two else np.nan, pr_auc=average_precision_score(y, p) if two else np.nan)
cols = ["acc", "bal_acc", "sens", "spec", "prec", "f1", "mcc", "kappa", "auc", "pr_auc"]
pd.set_option("display.width", 250)
root = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
for f in sorted(root.rglob("subject_predictions*.csv")):
    d = pd.read_csv(f)
    r = pd.DataFrame([dict(model=m, seed=s, fold=k, **metrics10(g.label.values, g.prob_AD.values))
                      for (m, s, k), g in d.groupby(["model", "seed", "fold"])])
    g = r.groupby("model")[cols]
    print(f"=== {f.name}: subject level, mean ± std over {r.groupby(['seed', 'fold']).ngroups} folds ===")
    print((g.mean().round(3).astype(str) + " ± " + g.std().round(3).astype(str)).to_string(), "\n")
    r.to_csv(f.with_name(f.stem.replace("subject_predictions", "metrics10_folds") + ".csv"), index=False)
