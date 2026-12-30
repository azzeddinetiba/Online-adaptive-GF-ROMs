"""
Offline studies on the transformation of the reduced coordinates and on the online blending
(FSI lid-driven cavity, dt = 0.3 s, benchmark parameter; no FSI coupling needed).

  A. Diagnostics at every basis activation of the proposed model: principal angles between the working
     basis before and after the activation, error of the Procrustes (polar) matrix Q and of the projection
     matrix Phi_new^T Phi_old applied to the buffered online data (w.r.t. the data re-encoded in the new
     basis), accumulation of the error over successive activations, and the prediction error right
     before / after each activation.
  B. Variants: projection matrix instead of Q (in the buffer rotation, in the prediction, in both), no
     alignment, and fixed blending weights of the online regression.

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
sys.path.append("./dataLoadingScripts/")

import ablation_weighting_and_online_data as abl
from importData import importData
from procrustes_study_core import DiagTracked, VARIANTS, before_after, print_summary, print_records


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default="./fomData")
    parser.add_argument("--output-dir", default="results_figures_arrays")
    parser.add_argument("--variants", nargs="*", default=list(VARIANTS))
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    names = [f"{args.data_root}/train_dt03/{code}/coSimData/" for code in abl.F_MU_CODES]
    loadD, dispD, loadConvD, *_ = importData(names, abl.REMOVE_DTS * abl.P, return_list=True, **abl.import_kwargs())
    solidROM = abl.train_solid_rom(names)
    (loadT, dispT, loadConvT, *_) = importData(
        [f"{args.data_root}/dt03/10mu10/coSimData/"], abl.REMOVE_DTS, **abl.import_kwargs())

    results = {}
    for name in args.variants:
        t0 = time.time()
        abl.TrackedParamDynSurrogate = functools.partial(DiagTracked, **VARIANTS[name])
        t_build = time.time()
        model = abl.build((loadD, dispD, loadConvD), abl.PARAM_INS, solidROM, abl.RETRAIN_THRES,
                          abl.UPDATE_THRES, True)
        t_build = time.time() - t_build
        err = abl.run_online(model, solidROM, dispT, loadConvT, loadT, abl.BENCHMARK)[:-4]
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
    with open(f"{args.output_dir}/procrustes_blending_lid.pkl", "wb") as f:
        pickle.dump(results, f)
    shutil.rmtree(abl.SIDE_FOLDER, ignore_errors=True)
    print("Done.")
