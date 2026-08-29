#!/usr/bin/env python3
"""
GlassIonic — standalone Python predictor.
Predicts Li+/Na+ ionic conductivity (log10 sigma, S/cm) of an oxide / halide /
sulfide glass from composition, using the same LightGBM model that powers the
web app (src/engine.json). No training or internet required.

Usage:
    python predict.py --ion Na --T 293 "Na2O:30, SiO2:70"
    python predict.py --ion Li --T 293 "Li2S:70, P2S5:30"
"""
import argparse, json, math, os, re

HERE = os.path.dirname(os.path.abspath(__file__))
ENGINE = os.path.join(HERE, "..", "src", "engine.json")

def load_engine():
    with open(ENGINE) as f:
        return json.load(f)

def parse_formula(f):
    at = {}
    for sym, cnt in re.findall(r'([A-Z][a-z]?)(\d*)', f):
        if sym:
            at[sym] = at.get(sym, 0) + (int(cnt) if cnt else 1)
    return at

def composition_to_atoms(comp_str):
    """ 'Na2O:30, SiO2:70' -> normalised atomic fractions """
    atoms, tot = {}, 0.0
    for part in comp_str.split(","):
        formula, frac = part.split(":")
        frac = float(frac)
        for e, n in parse_formula(formula.strip()).items():
            atoms[e] = atoms.get(e, 0) + frac * n
            tot += frac * n
    return {e: v / tot for e, v in atoms.items()} if tot else {}

def build_features(at, ion, T, E):
    P, ELS, COLS = E["props"], E["els"], E["cols"]
    mod = sum(v for e, v in at.items() if P.get(e, {}).get("role") == "m")
    form = sum(v for e, v in at.items() if P.get(e, {}).get("role") == "f")
    anion = sum(v for e, v in at.items() if P.get(e, {}).get("role") == "a")
    halide = sum(at.get(x, 0) for x in ("F", "Cl", "Br", "I"))
    sulfide = at.get("S", 0) + at.get("Se", 0)
    cw = sum(v for e, v in at.items() if P.get(e, {}).get("role") != "a")
    field = sum(v * P[e]["z"] / P[e]["r"]**2 for e, v in at.items()
                if e in P and P[e]["role"] != "a") / cw if cw else 0
    anEN = sum(v * P[e]["en"] for e, v in at.items() if e in P and P[e]["role"] == "a") / anion if anion else 0
    anR = sum(v * P[e]["r"] for e, v in at.items() if e in P and P[e]["role"] == "a") / anion if anion else 0
    d = {f"a_{e}": at.get(e, 0) for e in ELS}
    d.update(mod=mod, form=form, anion=anion, halide=halide, sulfide=sulfide,
             field=field, anEN=anEN, anR=anR,
             ncomp=sum(1 for e in at if at[e] > 0.02),
             carrier=at.get(ion, 0), T_K=T, invT=1000.0 / T)
    return [d.get(c, 0) for c in COLS]

def eval_model(ion, x, E):
    s = 0.0
    for tr in E["models"][ion]["trees"]:
        n = 0
        while tr["f"][n] >= 0:
            n = tr["l"][n] if x[tr["f"][n]] <= tr["t"][n] else tr["r"][n]
        s += tr["v"][n]
    return s

def diffusion_coeff(logs, at, ion, T, E):
    c = at.get(ion, 0)
    if c <= 0:
        return None
    P = E["props"]
    V = sum(at[e] * (4/3 * math.pi * P[e]["r"]**3) for e in at if e in P)
    if V <= 0:
        return None
    nC = (1e24 / V) * c * 1e6            # carriers per m^3
    q, kB = 1.602176634e-19, 1.380649e-23
    return (10**logs * 100) * kB * T / (nC * q * q) * 1e4   # cm^2/s

def main():
    ap = argparse.ArgumentParser(description="Predict glass ionic conductivity.")
    ap.add_argument("composition", help="e.g. 'Na2O:30, SiO2:70' (mol%)")
    ap.add_argument("--ion", choices=["Na", "Li"], default="Na")
    ap.add_argument("--T", type=float, default=293.0, help="temperature in K (293/373/423/573)")
    args = ap.parse_args()

    E = load_engine()
    at = composition_to_atoms(args.composition)
    if at.get(args.ion, 0) <= 0:
        raise SystemExit(f"No {args.ion} in composition.")
    x = build_features(at, args.ion, args.T, E)
    logs = eval_model(args.ion, x, E)
    D = diffusion_coeff(logs, at, args.ion, args.T, E)
    m = E["metrics"][args.ion]
    print(f"Composition : {args.composition}")
    print(f"Ion / T     : {args.ion}+  at {args.T:.0f} K")
    print(f"log10 sigma : {logs:.2f}")
    print(f"sigma       : {10**logs:.2e} S/cm  (+/- {m['rmse']} decades, group-CV)")
    if D:
        print(f"D_sigma     : {D:.2e} cm^2/s (Nernst-Einstein)")

if __name__ == "__main__":
    main()
