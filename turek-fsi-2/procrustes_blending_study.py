"""
Offline studies on the transformation of the reduced coordinates and on the online blending
(Turek-Hron benchmark, benchmark parameter, 40 s evaluation; no FSI coupling needed).

See lid-driven/procrustes_blending_study.py for the description of the studies.

Run from this folder:  python procrustes_blending_study.py
"""

import argparse
import functools
import os
import pickle
import shutil
import sys
import time

import numpy as np

sys.path.append("..")

import ablation_weighting_and_online_data as abl
from procrustes_study_core import DiagTracked, VARIANTS, before_after, print_summary, print_records


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./trainData")
    parser.add_argument("--output-dir", default="results_figures_arrays")
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    names, solidReducSaved, solidROM, _ = abl.prepare(args.data_root)
    test = abl.load_test(args.data_root)

    results = {}
    for name in args.variants:
        t0 = time.time()
        abl.TrackedParamDynSurrogate = functools.partial(DiagTracked, **VARIANTS[name])
        t_build = time.time()
        model = abl.build(names, solidReducSaved, abl.RETRAIN_THRES, abl.UPDATE_THRES, True)
        t_build = time.time() - t_build
        err = abl.run_online(model, solidROM, test)[:-4]
        print_summary(name, err)
        results[name] = dict(err=err, records=model.records, act_steps=model.act_steps, t_build=t_build)
        print(f"    [{time.time() - t0:.0f} s, ROM construction {t_build:.1f} s, {len(model.records)} activations]")

    ref = results.get("proposed")
    if ref is not None:
        print("\nDiagnostics of the proposed model at each basis activation")
        print_records(ref["records"])
        ba = before_after(ref["err"], ref["act_steps"])
        print("\nPrediction error right before / after the activations (proposed model)")
        print({k: v for k, v in ba.items() if k not in ("pre", "post", "ratio", "window_ratio")})
        print("  pre :", np.round(ba["pre"], 5))
        print("  post:", np.round(ba["post"], 5))
        results["before_after"] = ba
    with open(f"{args.output_dir}/procrustes_blending_turek.pkl", "wb") as f:
        pickle.dump(results, f)
    shutil.rmtree(abl.SIDE_FOLDER, ignore_errors=True)
    print("Done.")
