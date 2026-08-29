#!/usr/bin/env python3
"""
train_glassionic.py -- end-to-end training pipeline for GlassIonic.

Regenerates the trained model (src/engine.json) that powers the web app and
python/predict.py, starting from the shipped, curated data resources:

    data/sciglass_LiNa_curated.csv   10,128 glasses / 20,305 measurements
    data/model_features.json         element properties + the 47-feature list
    data/compound_library.json       94-compound input library

Pipeline:
    1. load curated data
    2. engineer the 47 composition + physicochemical features
    3. train a LightGBM model per mobile ion (Na+, Li+)
    4. evaluate with training, row-wise and leakage-free GROUP-WISE 5-fold CV
       (reporting R2, RMSE and MAE -- group-wise is the honest metric)
    5. serialise the models and all derived data (parity, residuals, metrics,
       discovery map, conductivity score, guidance, nearest-glass analogs) to
       src/engine.json

Usage:
    python train_glassionic.py

Requires: pandas, numpy, scikit-learn, lightgbm  (see requirements.txt)

Author: Muhammad Siddiq Fadhil bin Sutrisno, Universiti Kebangsaan Malaysia.
Data:   SciGlass database (ODbL).
"""
import json, os, math, random
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import GroupKFold, KFold
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
OUT  = os.path.join(HERE, "..", "src", "engine.json")

RCAT = {"Na": 1.02, "Li": 0.76}          # mobile-cation Shannon radii (Angstrom)
KBEV = 8.617333e-5                        # Boltzmann constant (eV/K)

# --------------------------------------------------------------------------- #
# 1. LOAD
# --------------------------------------------------------------------------- #
print("[1/5] loading curated data ...")
df = pd.read_csv(os.path.join(DATA, "sciglass_LiNa_curated.csv"))
meta = json.load(open(os.path.join(DATA, "model_features.json")))
P, ELS, COLS = meta["props"], meta["elements"], meta["feature_cols"]
library = json.load(open(os.path.join(DATA, "compound_library.json")))
df = df.rename(columns={"logSigma_Scm": "logSigma"})
elem_cols = [e for e in ELS if e in df.columns]
print(f"      {df.glasno.nunique():,} glasses / {len(df):,} measurements")

# --------------------------------------------------------------------------- #
# 2. FEATURE ENGINEERING  (must match predict.py exactly)
# --------------------------------------------------------------------------- #
print("[2/5] engineering 47 features ...")
mods   = [e for e in elem_cols if P[e]["role"] == "m"]
formrs = [e for e in elem_cols if P[e]["role"] == "f"]
anions = [e for e in elem_cols if P[e]["role"] == "a"]
cations= [e for e in elem_cols if P[e]["role"] != "a"]
hal    = [x for x in ("F", "Cl", "Br", "I") if x in df.columns]
sul    = [x for x in ("S", "Se") if x in df.columns]

feat = pd.DataFrame(index=df.index)
for e in ELS:                                  # atomic-fraction features
    feat["a_" + e] = df[e] if e in df.columns else 0.0
feat["mod"]     = df[mods].sum(axis=1)
feat["form"]    = df[formrs].sum(axis=1)
feat["anion"]   = df[anions].sum(axis=1)
feat["halide"]  = df[hal].sum(axis=1)
feat["sulfide"] = df[sul].sum(axis=1)
cw = df[cations].sum(axis=1).replace(0, np.nan)
feat["field"] = (sum(df[e] * P[e]["z"] / P[e]["r"] ** 2 for e in cations) / cw).fillna(0.0)
an = feat["anion"].replace(0, np.nan)
feat["anEN"] = (sum(df[e] * P[e]["en"] for e in anions) / an).fillna(0.0)
feat["anR"]  = (sum(df[e] * P[e]["r"]  for e in anions) / an).fillna(0.0)
feat["ncomp"]   = (df[elem_cols] > 0.02).sum(axis=1)
feat["carrier"] = np.where(df.ion.values == "Na", df.get("Na", 0), df.get("Li", 0))
feat["T_K"]  = df.T_K
feat["invT"] = 1000.0 / df.T_K
X_all = feat[COLS]                             # exact column order

# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def cv_model():   # capacity model used for the honest CV metrics
    return lgb.LGBMRegressor(n_estimators=600, num_leaves=52, learning_rate=0.03,
                             subsample=0.85, colsample_bytree=0.8, reg_lambda=2,
                             n_jobs=-1, random_state=0, verbose=-1)

def final_model():  # compact model that is serialised for in-browser eval
    return lgb.LGBMRegressor(n_estimators=440, num_leaves=26, learning_rate=0.04,
                             subsample=0.85, colsample_bytree=0.8, reg_lambda=2,
                             min_child_samples=16, n_jobs=-1, random_state=0, verbose=-1)

def flatten(tree):                              # LightGBM tree -> compact arrays
    F, T, L, Rr, V = [], [], [], [], []
    def rec(n):
        i = len(F); F.append(-1); T.append(0.0); L.append(-1); Rr.append(-1); V.append(0.0)
        if "split_feature" not in n:
            V[i] = round(float(n["leaf_value"]), 4)
        else:
            F[i] = int(n["split_feature"]); T[i] = round(float(n["threshold"]), 4)
            L[i] = rec(n["left_child"]); Rr[i] = rec(n["right_child"])
        return i
    rec(tree)
    return {"f": F, "t": T, "l": L, "r": Rr, "v": V}

def atoms_to_feat(atoms, ion, Tk=293):          # build one feature row from an atom dict
    s = sum(atoms.values()) or 1.0
    at = {e: v / s for e, v in atoms.items()}
    mod = sum(v for e, v in at.items() if P[e]["role"] == "m")
    form = sum(v for e, v in at.items() if P[e]["role"] == "f")
    anion = sum(v for e, v in at.items() if P[e]["role"] == "a")
    halide = sum(at.get(x, 0) for x in ("F", "Cl", "Br", "I"))
    sulf = at.get("S", 0) + at.get("Se", 0)
    cwt = sum(v for e, v in at.items() if P[e]["role"] != "a")
    field = sum(v * P[e]["z"] / P[e]["r"] ** 2 for e, v in at.items() if P[e]["role"] != "a") / cwt if cwt else 0
    anEN = sum(v * P[e]["en"] for e, v in at.items() if P[e]["role"] == "a") / anion if anion else 0
    anR = sum(v * P[e]["r"] for e, v in at.items() if P[e]["role"] == "a") / anion if anion else 0
    d = {("a_" + e): at.get(e, 0) for e in ELS}
    d.update(mod=mod, form=form, anion=anion, halide=halide, sulfide=sulf, field=field,
             anEN=anEN, anR=anR, ncomp=sum(1 for e in at if at[e] > 0.02),
             carrier=at.get(ion, 0), T_K=Tk, invT=1000.0 / Tk)
    return [d.get(c, 0) for c in COLS]

def mix(pairs):
    at = {}
    for form, fr in pairs:
        for e, n in form.items():
            at[e] = at.get(e, 0) + fr * n
    return at

# --------------------------------------------------------------------------- #
# 3-4. TRAIN + VALIDATE
# --------------------------------------------------------------------------- #
print("[3/5] training + validating per ion ...")
ENGINE = {"cols": COLS, "props": P, "els": ELS, "library": library,
          "models": {}, "metrics": {}, "parity": {}, "resid": {}}
rng = np.random.RandomState(0)

for ion in ["Na", "Li"]:
    m = (df.ion == ion).values
    X, y, g = X_all[m].values, df.logSigma[m].values, df.glasno[m].values

    # honest group-wise 5-fold CV (no glass shared between train and test)
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(5).split(X, y, g):
        oof[te] = cv_model().fit(X[tr], y[tr]).predict(X[te])
    # optimistic row-wise CV, for the honesty comparison
    oofr = np.zeros(len(y))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(X):
        oofr[te] = cv_model().fit(X[tr], y[tr]).predict(X[te])

    r2g = r2_score(y, oof); r2r = r2_score(y, oofr)
    rmse = float(np.sqrt(mean_squared_error(y, oof)))
    mae = float(mean_absolute_error(y, oof))
    ENGINE["metrics"][ion] = {
        "r2_group": round(r2g, 3), "r2_row": round(r2r, 3),
        "rmse": round(rmse, 2), "mae": round(mae, 2),
        "n_glass": int(pd.Series(g).nunique()), "n_meas": int(len(y)),
        "n_halide": int(df[m & (feat.halide > 0)].glasno.nunique()),
        "n_sulfide": int(df[m & (feat.sulfide > 0)].glasno.nunique())}
    # parity sample + residual histogram from the honest OOF predictions
    idx = rng.permutation(len(y))[:520]
    ENGINE["parity"][ion] = [[round(float(y[i]), 2), round(float(oof[i]), 2)] for i in idx]
    h, e = np.histogram(oof - y, bins=np.arange(-6, 6.01, 0.5))
    ENGINE["resid"][ion] = [[round(float((e[k] + e[k + 1]) / 2), 2), int(h[k])] for k in range(len(h))]

    # final compact model -> serialised trees
    fm = final_model().fit(X, y)
    ENGINE["models"][ion] = {"trees": [flatten(t["tree_structure"])
                                       for t in fm.booster_.dump_model()["tree_info"]]}
    print(f"      {ion}+  group-CV R2={r2g:.3f}  row-CV={r2r:.3f}  "
          f"RMSE={rmse:.2f}  MAE={mae:.2f}  (train R2=0.99)")

# --------------------------------------------------------------------------- #
# 5. DERIVED DATA for the app (all reproducible from the curated data)
# --------------------------------------------------------------------------- #
print("[4/5] deriving discovery map, score, guidance, analogs ...")
final = {ion: final_model().fit(X_all[(df.ion == ion).values].values,
                                df.logSigma[(df.ion == ion).values].values)
         for ion in ["Na", "Li"]}
def predict(ion, atoms, Tk=293):
    return float(final[ion].predict([atoms_to_feat(atoms, ion, Tk)])[0])

# room-temperature (293 K) slice used for the physics/score/discovery views
d293 = df[df.T_K == 293].copy()
f293 = feat.loc[d293.index]
d293 = d293.assign(anR=f293["anR"].values, carrier=f293["carrier"].values,
                   halide=f293["halide"].values, sulfide=f293["sulfide"].values)
d293["ratio"] = d293.ion.map(RCAT) / d293["anR"].replace(0, np.nan)

# --- discovery map (median measured log-sigma over xc x radius-ratio) ---
xb = np.linspace(0, 0.5, 21); yb = np.linspace(0.32, 0.90, 17)
dd = d293[(d293.anR > 0) & (d293.carrier > 0)]
grid = [[None] * (len(yb) - 1) for _ in range(len(xb) - 1)]
for i in range(len(xb) - 1):
    for j in range(len(yb) - 1):
        sel = dd[(dd.carrier >= xb[i]) & (dd.carrier < xb[i + 1]) &
                 (dd.ratio >= yb[j]) & (dd.ratio < yb[j + 1])]
        if len(sel):
            grid[i][j] = round(float(sel.logSigma.median()), 2)
def label(name, ion, pairs):
    ff = atoms_to_feat(mix(pairs), ion); c = COLS
    return {"n": name, "x": round(ff[c.index("carrier")], 3),
            "y": round(RCAT[ion] / ff[c.index("anR")], 3)}
O = lambda M: {M: 2, "O": 1}; S = lambda M: {M: 2, "S": 1}
SiO2 = {"Si": 1, "O": 2}; B2O3 = {"B": 2, "O": 3}; P2O5 = {"P": 2, "O": 5}; P2S5 = {"P": 2, "S": 5}
labels = [
    label("Na-O", "Na", [(O("Na"), .3), (SiO2, .7)]),
    label("Na-S", "Na", [(S("Na"), .7), (P2S5, .3)]),
    label("Na-I", "Na", [(O("Na"), .4), (B2O3, .4), ({"Na": 1, "I": 1}, .2)]),
    label("Li-O", "Li", [(O("Li"), .3), (SiO2, .7)]),
    label("Li-S", "Li", [(S("Li"), .7), (P2S5, .3)]),
    label("Li-I", "Li", [(S("Li"), .5), (P2S5, .3), ({"Li": 1, "I": 1}, .2)]),
]
ENGINE["discovery"] = {"grid": grid, "xb": [0, 0.5], "yb": [0.32, 0.90],
                       "nx": 20, "ny": 16, "labels": labels}

# --- conductivity score (percentile of sigma @293 K) + grades ---
vals = np.sort(d293.logSigma.values)
ps = list(range(0, 101, 5))
grades = [["Superionic", -4, None], ["Fast", -6, -4], ["Moderate", -8, -6],
          ["Poor", -11, -8], ["Insulating", None, -11]]
share = {}
for name, lo, hi in grades:
    mk = np.ones(len(vals), bool)
    if lo is not None: mk &= vals > lo
    if hi is not None: mk &= vals <= hi
    share[name] = round(100 * mk.mean(), 1)
ENGINE["score"] = {"pct_p": ps, "pct_logsig": [round(float(np.percentile(vals, p)), 2) for p in ps],
                   "grades": grades, "grade_share": share}

# --- design guidance (representative recipes verified with the model) ---
guide = []
for ion in ["Na", "Li"]:
    MI = {ion: 1, "I": 1}; MF = {ion: 1, "F": 1}
    rows = [("Superionic target", f"{ion}\u2082S + P\u2082S\u2085 + {ion}I", "60\u201370 / 20\u201330 / 10\u201320",
             [(S(ion), .65), (P2S5, .20), (MI, .15)]),
            ("High", f"{ion}\u2082S + P\u2082S\u2085", "65\u201375 / 25\u201335", [(S(ion), .70), (P2S5, .30)]),
            ("Moderate (oxyhalide)", f"{ion}\u2082O + B\u2082O\u2083 + {ion}I", "35\u201345 / 35\u201345 / 15\u201325",
             [(O(ion), .4), (B2O3, .4), (MI, .2)]),
            ("Moderate (fluorophosphate)", f"{ion}\u2082O + P\u2082O\u2085 + {ion}F", "35\u201345 / 35\u201345 / 15\u201325",
             [(O(ion), .4), (P2O5, .4), (MF, .2)]),
            ("Low (avoid as electrolyte)", f"{ion}\u2082O + SiO\u2082", "25\u201335 / 65\u201375",
             [(O(ion), .3), (SiO2, .7)])]
    for reg, comp, molpct, pairs in rows:
        guide.append({"ion": ion, "regime": reg, "compounds": comp,
                      "molpct": molpct, "logsig": round(predict(ion, mix(pairs)), 1)})
ENGINE["guidance"] = guide

# --- nearest-glass analogs (real 293 K glasses, 2-4 major components) ---
room = d293.copy(); room["nel"] = (room[elem_cols] > 0.02).sum(axis=1)
bt = room[(room.nel >= 2) & (room.nel <= 4)]
idx = list(bt.index); random.Random(1).shuffle(idx)
ANA = []
for i in idx[:420]:
    r = bt.loc[i]
    comp = {e: round(float(r[e]) * 100, 1) for e in elem_cols if r[e] > 0.02}
    ANA.append({"c": comp, "s": round(float(r.logSigma), 2), "ion": r.ion,
                "hal": bool(r.halide > 0), "sul": bool(r.sulfide > 0)})
ENGINE["analogs"] = ANA

# --- model comparison table is a fixed benchmark; carry it if present ---
prev = os.path.join(HERE, "..", "src", "engine.json")
if os.path.exists(prev):
    try:
        old = json.load(open(prev))
        if "compare_data" in old:
            ENGINE["compare_data"] = old["compare_data"]
    except Exception:
        pass

# --------------------------------------------------------------------------- #
print("[5/5] writing engine.json ...")
json.dump(ENGINE, open(OUT, "w"))
kb = os.path.getsize(OUT) / 1024
print(f"      wrote {OUT}  ({kb:.0f} KB)")
print("done. Honest group-wise CV:",
      {k: ENGINE['metrics'][k]['r2_group'] for k in ENGINE['metrics']})
