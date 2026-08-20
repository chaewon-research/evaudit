"""Validate report confusion-count arithmetic and referenced configuration files."""
from __future__ import annotations
import csv, json
from pathlib import Path
ROOT=Path(__file__).resolve().parent
SENTINEL="NOT_INCLUDED"
def close(a,b,tol=5e-4): return abs(a-b)<=tol
def main():
    lock=json.loads((ROOT/"report_evaluation_counts.json").read_text()); availability=lock["data_availability"]
    if not availability.get("aggregate_table_cells_mapped"): raise RuntimeError("aggregate table cells are not mapped")
    if availability.get("raw_prediction_exports_included") or availability.get("cluster_bootstrap_exports_included"): raise RuntimeError("data-availability flags are inconsistent")
    U=int(lock["report_dataset"]["unsupported_count"]); S=int(lock["report_dataset"]["supported_count"]); N=U+S
    rows=list(csv.DictReader((ROOT/"report_confusion_counts.csv").open(newline="")))
    if len(rows)<8: raise RuntimeError("too few report methods")
    for row in rows:
        tp=int(row["unsupported_flagged"]);fp=int(row["supported_flagged"]);fn=int(row["unsupported_not_flagged"]);tn=int(row["supported_not_flagged"])
        if tp+fn!=U or fp+tn!=S: raise RuntimeError(f"denominator mismatch for {row['method_id']}")
        flagged=tp+fp
        checks={"unsupported_removal":tp/U,"flag_precision":tp/flagged if flagged else 0.0,"true_discovery_retention":1-fp/S,"retained_fdr":fn/(fn+tn),"flagged_fraction":flagged/N,"review_burden_reduction":1-flagged/N}
        for key,expected in checks.items():
            if not close(float(row[key]),expected): raise RuntimeError(f"{row['method_id']} {key} mismatch")
        if not (ROOT/row["config_path"]).is_file(): raise RuntimeError(f"missing config {row['config_path']}")
        if row["raw_predictions_path"]!=SENTINEL or row["cluster_bootstrap_path"]!=SENTINEL: raise RuntimeError(f"unexpected data-path value for {row['method_id']}")
    stab={r["method_id"]:r for r in rows}["evaudit_stability"]
    if len(list(csv.DictReader((ROOT/"topology_random_seeds.csv").open())))!=20: raise RuntimeError("topology seed count")
    manifest=json.loads((ROOT/"claim_to_artifact_map.json").read_text())
    for rel in manifest["primary_files"].values():
        if not (ROOT/rel).exists(): raise RuntimeError(f"manifest path missing: {rel}")
    print("report_metric_validation=PASS")
if __name__=="__main__": main()
