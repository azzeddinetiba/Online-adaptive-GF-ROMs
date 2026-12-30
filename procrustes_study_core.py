"""
Shared tools of the Procrustes / blending studies (offline, no FSI coupling).

DiagTracked extends TrackedParamDynSurrogate without changing its default behaviour. It adds:
  - the choice of the transformation applied to the output of the local regressions in the prediction
    (`align`) and to the online data buffer at the basis activation (`buffer`):
        "polar"    : orthogonal Procrustes matrix Q = U V^T, with U S V^T = SVD(Phi_new^T Phi_old) (proposed)
        "proj"     : the projection matrix Phi_new^T Phi_old itself (exact for data lying in span(Phi_old))
        "identity" : no alignment
  - a fixed blending weight `fixed_omega` of the online regression (None: proposed schedule),
  - diagnostics recorded at every basis activation (principal angles, error of the transformations
    on the buffered data, accumulation over successive activations).
"""

import collections

import numpy as np

from rom_am.tracked_param_dyn_surrogate import TrackedParamDynSurrogate


def polar(M):
    u, _, vh = np.linalg.svd(M)
    return u @ vh


def transform(mode, M):
    if mode == "polar":
        return polar(M)
    if mode == "proj":
        return M
    if mode == "identity":
        return np.eye(M.shape[0])
    raise ValueError(mode)


def col_rel_err(A, B):
    return np.linalg.norm(A - B, axis=0) / np.linalg.norm(B, axis=0)


class DiagTracked(TrackedParamDynSurrogate):
    def __init__(self, *args, align="polar", buffer="polar", fixed_omega=None, **kwargs):
        self.fixed_omega = None
        self._ot = None
        super().__init__(*args, **kwargs)
        self.align, self.buffer, self.fixed_omega = align, buffer, fixed_omega
        self._zprev = collections.deque(maxlen=self.maxLen)
        self._zcur = collections.deque(maxlen=self.maxLen)
        self._age = collections.deque(maxlen=self.maxLen)
        self._step = 0
        self.act_steps = []
        self.records = []

    @property
    def _omega_terms(self):
        if self.fixed_omega is not None:
            return (1 - self.fixed_omega, self.fixed_omega)
        return self._ot

    @_omega_terms.setter
    def _omega_terms(self, value):
        self._ot = value

    def _compute_calibrations(self, njobs=1, alg=None, already_computed_calibs=None):
        cur = self.reducState.pod.modes
        cross = [cur.T @ loc.pod.modes for loc in self.reducStateLocals]
        self.calibrationQs = [transform(self.buffer, M) for M in cross]
        self.stacked_calib = np.stack([transform(self.align, M) for M in cross])

    def augmentData(self, newControlData, newPrevStateData, newStateData, *args, **kwargs):
        if not self._predictedBasis:
            self.initialize_predictions(kwargs.get("params"), njobs=self.njobs_online, alg=self.alg_square_matrices)
        rom = self.reducState.rom
        self._zprev.appendleft(rom.normalize(rom.center(newPrevStateData)).ravel())
        self._zcur.appendleft(rom.normalize(rom.center(newStateData)).ravel())
        self._age.appendleft(0)
        self._step += 1
        n_act = len(self.records)
        super().augmentData(newControlData, newPrevStateData, newStateData, *args, **kwargs)
        if len(self.records) > n_act:
            self.act_steps.append(self._step - 1)

    def _updateStateBasis(self, controlReduc, current_t=-1):
        old = self.reducState.pod.modes.copy()
        super()._updateStateBasis(controlReduc, current_t)
        self._record(old, self.reducState.pod.modes)

    def _record(self, old, new):
        M = new.T @ old
        s = np.clip(np.linalg.svd(M, compute_uv=False), -1.0, 1.0)
        gam = np.arccos(s)
        Q = polar(M)
        Zc = np.column_stack(self._zcur)
        Zp = np.column_stack(self._zprev)
        ages = np.array(self._age)
        Yo, Yn = old.T @ Zc, new.T @ Zc
        Xo, Xn = old.T @ Zp, new.T @ Zp
        rec = dict(
            step=self._step - 1,
            gamma_max_deg=float(np.degrees(gam.max())),
            gamma_mean_deg=float(np.degrees(gam.mean())),
            grassmann_dist=float(np.sqrt(np.sum(gam ** 2))),
            sigma_min=float(s.min()),
            polar_minus_proj=float(np.linalg.norm(Q - M, 2)),
            # one-step errors on the buffered data, w.r.t. the coordinates in the new basis
            e_polar=float(np.median(np.r_[col_rel_err(Q @ Yo, Yn), col_rel_err(Q @ Xo, Xn)])),
            e_proj=float(np.median(np.r_[col_rel_err(M @ Yo, Yn), col_rel_err(M @ Xo, Xn)])),
            e_identity=float(np.median(np.r_[col_rel_err(Yo, Yn), col_rel_err(Xo, Xn)])),
            # share of the buffered data energy that leaves the new subspace (irreducible part)
            out_of_subspace=float(np.median(1 - np.linalg.norm(Yn, axis=0) ** 2 / np.linalg.norm(Zc, axis=0) ** 2)),
            n_buffer=int(Zc.shape[1]),
        )
        # accumulation: content of the buffer as actually transformed (active variant) vs re-encoded data
        Ybuf = np.column_stack(self.trainOut)
        if Ybuf.shape[1] == Zc.shape[1]:
            e = col_rel_err(Ybuf, Yn)
            ages_after = ages + 1
            rec["chain_err_by_age"] = {int(a): float(np.median(e[ages_after == a])) for a in np.unique(ages_after)}
        self._age = collections.deque((ages + 1).tolist(), maxlen=self.maxLen)
        self.records.append(rec)


def before_after(err, act_steps, window=5):
    """Prediction error right before / after each basis activation, vs. the step-to-step variability."""
    err = np.asarray(err)
    pre, post, w_pre, w_post = [], [], [], []
    for i in act_steps:
        if i + window < len(err) and i - window + 1 >= 0:
            pre.append(err[i])
            post.append(err[i + 1])
            w_pre.append(err[i - window + 1:i + 1].mean())
            w_post.append(err[i + 1:i + 1 + window].mean())
    pre, post, w_pre, w_post = map(np.array, (pre, post, w_pre, w_post))
    ratio = post / pre
    all_ratio = err[1:] / err[:-1]
    return dict(
        n=len(pre), pre=pre, post=post, ratio=ratio, window_ratio=w_post / w_pre,
        median_ratio=float(np.median(ratio)), max_ratio=float(ratio.max()),
        median_window_ratio=float(np.median(w_post / w_pre)),
        ref_ratio_median=float(np.median(all_ratio)),
        ref_ratio_p10=float(np.percentile(all_ratio, 10)), ref_ratio_p90=float(np.percentile(all_ratio, 90)),
    )


VARIANTS = {
    "proposed": dict(),
    "projection in eq. (buffer) only": dict(buffer="proj"),
    "projection in prediction only": dict(align="proj"),
    "projection in both": dict(align="proj", buffer="proj"),
    "no alignment": dict(align="identity", buffer="identity"),
    "omega = 0": dict(fixed_omega=0.0),
    "omega = 0.5": dict(fixed_omega=0.5),
    "omega = 1": dict(fixed_omega=1.0),
}


def print_summary(name, err, model=None):
    q = 3 * len(err) // 4
    print(f"  {name:36s} median={np.median(err):.3e} mean={np.mean(err):.3e} "
          f"last-quarter median={np.median(err[q:]):.3e}", flush=True)


def print_records(records):
    print("  act step | gamma_max[deg] gamma_mean[deg] sigma_min |P-Q|_2 | e_polar e_proj e_identity out-of-subspace | buffer")
    for r in records:
        print(f"  {r['step']:8d} | {r['gamma_max_deg']:9.3f} {r['gamma_mean_deg']:9.3f} {r['sigma_min']:.6f} "
              f"{r['polar_minus_proj']:.2e} | {r['e_polar']:.2e} {r['e_proj']:.2e} {r['e_identity']:.2e} "
              f"{r['out_of_subspace']:.2e} | {r['n_buffer']}")
    last = [r for r in records if "chain_err_by_age" in r]
    if last:
        print("  accumulation, median error of the transformed buffer vs re-encoded data, by number of transformations:")
        for r in last[-3:]:
            print("   step", r["step"], {k: f"{v:.2e}" for k, v in r["chain_err_by_age"].items()})
