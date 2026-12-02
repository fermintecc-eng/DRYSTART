"""ROC of labeled comparison scores. Never synthesizes samples from totals."""
import argparse
import csv
import json
import math
from pathlib import Path


def read_scores(path,split):
    with Path(path).open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f)
        required={"pair_id","session_id","user_id","split","mode","y_true","score"}
        if not required <= set(reader.fieldnames or []):
            raise ValueError("Faltan columnas: "+repr(required-set(reader.fieldnames or [])))
        rows=list(reader)
    seen=set(); sessions={}
    for r in rows:
        if not r["pair_id"] or r["pair_id"] in seen: raise ValueError("pair_id vacío o repetido")
        seen.add(r["pair_id"])
        if r["split"] not in {"calibration","test"}: raise ValueError("split inválido")
        if not r["session_id"]: raise ValueError("Falta session_id")
        sessions.setdefault(r["session_id"],set()).add(r["split"])
        if r["y_true"] not in {"0","1"}: raise ValueError("y_true debe ser 0/1")
        x=float(r["score"])
        if not math.isfinite(x) or not -1<=x<=1: raise ValueError("Coseno fuera de [-1,1]")
    if any(len(s)>1 for s in sessions.values()): raise ValueError("Fuga: una sesión está en calibración y prueba")
    selected=[r for r in rows if r["split"]==split]
    if {r["y_true"] for r in selected}!={"0","1"}: raise ValueError("ROC requiere genuinos e impostores en el split elegido")
    if len({r['mode'] for r in selected})!=1: raise ValueError("Evalúa color e IR por separado")
    return selected


def evaluate(rows,threshold):
    import numpy as np
    from sklearn.metrics import roc_curve,roc_auc_score,confusion_matrix
    y=np.array([int(r["y_true"]) for r in rows]); scores=np.array([float(r["score"]) for r in rows])
    fpr,tpr,th=roc_curve(y,scores,drop_intermediate=False)
    tn,fp,fn,tp=confusion_matrix(y,scores>=threshold,labels=[0,1]).ravel()
    return {"scope":"identity comparison pairs, not end-to-end system or PAD", "n":len(rows),
            "mode":rows[0]["mode"],"split":rows[0]["split"], "threshold_fixed":threshold,
            "auc":float(roc_auc_score(y,scores)),"confusion":{"TP":int(tp),"FN":int(fn),"FP":int(fp),"TN":int(tn)},
            "FAR":float(fp/(fp+tn)),"FRR":float(fn/(fn+tp)),
            "roc":[{"fpr":float(a),"tpr":float(b),"threshold":float(c) if math.isfinite(c) else None} for a,b,c in zip(fpr,tpr,th)],
            "limitation":"Comparison pairs may share users/templates; use session/user clusters for inference, not independent-pair sample size."}


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    p.add_argument("--split",choices=["calibration","test"],default="test")
    p.add_argument("--threshold",type=float,required=True,help="Frozen from independent calibration, not selected on test")
    p.add_argument("--out",type=Path,default=Path("outputs/local/roc.json"))
    a=p.parse_args()
    if not -1<=a.threshold<=1: p.error("Umbral fuera de [-1,1]")
    try: rows=read_scores(a.csv,a.split)
    except ValueError as e: p.error(str(e))
    result=evaluate(rows,a.threshold)
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(result,indent=2,allow_nan=False))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.figure(figsize=(5,5)); plt.plot([r["fpr"] for r in result["roc"]],[r["tpr"] for r in result["roc"]],label=f'AUC={result["auc"]:.3f}')
    plt.plot([0,1],[0,1],"--",color="gray"); plt.xlabel("FPR");plt.ylabel("TPR");plt.title("ROC de pares de identidad");plt.legend();plt.tight_layout()
    plt.savefig(a.out.with_suffix(".png"),dpi=180); print(a.out)
