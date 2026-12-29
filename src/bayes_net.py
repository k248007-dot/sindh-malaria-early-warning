"""Discrete Bayesian network for outbreak risk, written with NumPy.

Expert structure (directed acyclic graph):
    Season -> Rain,  Season -> Humidity,  Season -> Outbreak
    Prev   -> Outbreak,  Rain -> Outbreak,  Humidity -> Outbreak
Season   : season of the target month (winter Dec-Feb, pre-monsoon Mar-Jun, monsoon Jul-Aug, post-monsoon Sep-Nov)
Prev     : cases in the latest observed month relative to that district-month's training mean (tertiles)
Rain     : rainfall in the latest two observed months (<10 mm, 10-100 mm, >100 mm)
Humidity : relative humidity in the latest observed month (training tertiles)
Outbreak : target month above the endemic-channel threshold
Parameters: maximum likelihood with Dirichlet smoothing. Inference: exact enumeration,
so rows with missing Prev / Rain / Humidity are handled by marginalising over the missing node.
"""
import itertools
import numpy as np
import pandas as pd

SEASON = {12: 0, 1: 0, 2: 0, 3: 1, 4: 1, 5: 1, 6: 1, 7: 2, 8: 2, 9: 3, 10: 3, 11: 3}
SEASON_NAMES = ["winter", "pre-monsoon", "monsoon", "post-monsoon"]


class BayesNetOutbreak:
    def __init__(self, a_out=4.0, a=1.0):
        self.a_out, self.a = a_out, a

    def _discretise(self, df, fit=False):
        anom = df.ly_l0 - df.clim_o
        rain2 = np.expm1(df.rain_sum2)
        if fit:
            self.q_prev = np.nanquantile(anom, [1 / 3, 2 / 3])
            self.q_rh = np.nanquantile(df.RH2M_l0, [1 / 3, 2 / 3])
        S = df.target_month.map(SEASON).values
        P = np.where(anom.isna(), -1, np.digitize(anom, self.q_prev))
        R = np.where(rain2.isna(), -1, np.digitize(rain2, [10, 100]))
        H = np.where(df.RH2M_l0.isna(), -1, np.digitize(df.RH2M_l0, self.q_rh))
        return S.astype(int), P.astype(int), R.astype(int), H.astype(int)

    def fit(self, df):
        S, P, R, H = self._discretise(df, fit=True)
        O = df.outbreak.values.astype(int)
        self.base = O.mean()
        self.pP = np.bincount(P[P >= 0], minlength=3) + self.a; self.pP = self.pP / self.pP.sum()
        self.pR = np.ones((4, 3)) * self.a; self.pH = np.ones((4, 3)) * self.a
        for s, r in zip(S, R):
            if r >= 0: self.pR[s, r] += 1
        for s, h in zip(S, H):
            if h >= 0: self.pH[s, h] += 1
        self.pR /= self.pR.sum(1, keepdims=True); self.pH /= self.pH.sum(1, keepdims=True)
        n = np.zeros((4, 3, 3, 3)); k = np.zeros((4, 3, 3, 3))
        ok = (P >= 0) & (R >= 0) & (H >= 0)
        for s, pp, r, h, o in zip(S[ok], P[ok], R[ok], H[ok], O[ok]):
            n[s, pp, r, h] += 1; k[s, pp, r, h] += o
        self.pO = (k + self.a_out * self.base) / (n + self.a_out)   # P(Outbreak=1 | S, P, R, H)
        return self

    def _posterior(self, s, pp, r, h):
        Ps = [pp] if pp >= 0 else [0, 1, 2]
        Rs = [r] if r >= 0 else [0, 1, 2]
        Hs = [h] if h >= 0 else [0, 1, 2]
        num = den = 0.0
        for a, b, c in itertools.product(Ps, Rs, Hs):
            w = (self.pP[a] if pp < 0 else 1) * (self.pR[s, b] if r < 0 else 1) * (self.pH[s, c] if h < 0 else 1)
            num += w * self.pO[s, a, b, c]; den += w
        return num / den

    def predict_proba(self, df):
        S, P, R, H = self._discretise(df)
        return np.array([self._posterior(*v) for v in zip(S, P, R, H)])

    def describe(self):
        """P(Outbreak=1 | single piece of evidence), marginalising the rest, for reporting."""
        out = {"base_rate": round(float(self.base), 3)}
        for s in range(4):
            out[f"season={SEASON_NAMES[s]}"] = round(float(np.mean(
                [self._posterior(s, -1, -1, -1)])), 3)
        for name, levels in [("prev", ["low", "mid", "high"]), ("rain", ["<10mm", "10-100mm", ">100mm"]),
                             ("humidity", ["low", "mid", "high"])]:
            for i, lv in enumerate(levels):
                vals = []
                for s in range(4):
                    args = {"prev": (s, i, -1, -1), "rain": (s, -1, i, -1), "humidity": (s, -1, -1, i)}[name]
                    vals.append(self._posterior(*args) * (1 / 4))
                out[f"{name}={lv}"] = round(float(sum(vals)), 3)
        return out
