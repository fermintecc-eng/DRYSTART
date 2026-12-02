"""System metrics from real v12/v13 pruebas.csv, separate from pair ROC."""
import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path


def ratio(a,b):
    return a/b if b else None


def wilson(k,n,z=1.959963984540054):
    if not n: return [None,None]
    p=k/n; div=1+z*z/n
    mid=(p+z*z/(2*n))/div
    half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/div
    return [max(0,mid-half),min(1,mid+half)]


def evaluate(rows):
    valid_types={"registrado","desconocido","foto","video"}
    for r in rows:
        if r.get("tipo") not in valid_types:
            raise ValueError("tipo desconocido: "+str(r.get("tipo")))
        if r.get("resultado") not in {"autorizado","denegado","sin_rostro","falla","cancelado"}:
            raise ValueError("resultado desconocido: "+str(r.get("resultado")))
        if r["tipo"] == "registrado" and not r.get("esperado"):
            raise ValueError("Falta esperado para un registrado")
    canceled=[r for r in rows if r["resultado"]=="cancelado"]
    attempts=[r for r in rows if r["resultado"]!="cancelado"]
    valid=[r for r in attempts if r["resultado"]!="falla" and r.get("error")!="falla_camara"]
    failures=len(attempts)-len(valid)
    real=[r for r in valid if r["tipo"] in {"registrado","desconocido"}]
    genuine=[r for r in real if r["tipo"]=="registrado"]
    unknown=[r for r in real if r["tipo"]=="desconocido"]
    tp=sum(r["resultado"]=="autorizado" and r.get("detectado")==r["esperado"] for r in genuine)
    wrong=sum(r["resultado"]=="autorizado" and r.get("detectado")!=r["esperado"] for r in genuine)
    # Correct-user success counts wrong identities as unsuccessful genuine trials.
    fn=len(genuine)-tp
    fp=sum(r["resultado"]=="autorizado" for r in unknown)
    tn=len(unknown)-fp
    attempts_genuine=[r for r in attempts if r["tipo"]=="registrado"]
    attacks={}
    for typ in ("foto","video"):
        sub=[r for r in valid if r["tipo"]==typ]
        accepted=sum(r["resultado"]=="autorizado" for r in sub)
        attacks[typ]={"n":len(sub),"accepted":accepted,"observed_attack_acceptance":ratio(accepted,len(sub)),
                      "zero_error_one_sided_upper_95":1-0.05**(1/len(sub)) if sub and accepted==0 else None}
    times=[]
    for r in genuine:
        if r.get("tiempo_s"):
            t=float(r["tiempo_s"])
            if math.isfinite(t) and t>=0: times.append(t)
    result={"rows":len(rows),"cancelled":len(canceled),"attempts":len(attempts),"camera_failures":failures,
            "availability":ratio(len(valid),len(attempts)),"valid_attempts":len(valid),
            "genuine":{"n":len(genuine),"correct_authorizations":tp,"wrong_identity_authorizations":wrong,
                       "correct_user_success":ratio(tp,len(genuine)),"unsuccessful_genuine_rate":ratio(fn,len(genuine)),
                       "wilson_95":wilson(tp,len(genuine)),"success_including_camera_failures":ratio(tp,len(attempts_genuine))},
            "unknown":{"n":len(unknown),"false_authorizations":fp,"FAR":ratio(fp,len(unknown)),
                       "zero_error_one_sided_upper_95":1-0.05**(1/len(unknown)) if unknown and fp==0 else None},
            "confusion_system_binary": {"TP":sum(r["resultado"]=="autorizado" for r in genuine),
                                        "FN":sum(r["resultado"]!="autorizado" for r in genuine), "FP":fp,"TN":tn,
                                        "scope":"authorized membership, valid live-person attempts only",
                                        "note":"Wrong registered identity is a separate identity error."},
            "attacks":attacks,"rejection_reasons":dict(Counter(r.get("causa","unknown") for r in valid if r["resultado"]!="autorizado")),
            "genuine_timing":{"n_with_times":len(times),"max_s":max(times) if times else None,
                              "all_genuine_within_2s_rate":ratio(sum(t<=2 for t in times),len(times)),
                              "correct_and_within_2s_rate":ratio(sum(r["resultado"]=="autorizado" and r.get("detectado")==r["esperado"] and bool(r.get("tiempo_s")) and float(r["tiempo_s"])<=2 for r in attempts_genuine),len(attempts_genuine))},
            "warnings":["No pooling RGB/L515: supply a single mode/run file.","Repeated trials within the same person/session are correlated.","No ROC is inferred from terminal decisions or rounded/missing scores."]}
    if not unknown: result["warnings"].append("No unknown-person trials: FAR is unavailable.")
    return result


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("csv",type=Path)
    p.add_argument("--out",type=Path,default=Path("outputs/local/system_metrics.json"))
    a=p.parse_args()
    with a.csv.open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    modes={r.get("camara") for r in rows if r.get("camara")}
    if len(modes)>1: p.error("Separa las cámaras antes de evaluar: "+repr(modes))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    a.out.write_text(json.dumps(evaluate(rows),indent=2,ensure_ascii=False,allow_nan=False))
    print(a.out)
