"""
Live demo: vet a Kepler signal with the project's gradient-boosting model.

Usage (from the project folder):
    python demo/vet_signal.py K00752.01            # look up any KOI by name
    python demo/vet_signal.py --random             # pick a random unconfirmed candidate
    python demo/vet_signal.py --manual period=12.3 depth=850 prad=2.4 duration=3.1 impact=0.3 snr=40
                                                   # type in your own made-up signal
    python demo/vet_signal.py --tour               # walk through 3 prepared examples

The model is the same one as in the notebook (HistGradientBoosting, physical features only,
trained on all 7,587 confirmed planets + false positives). It is trained once and cached in models/.
"""
import argparse, sys, pickle
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data" / "kepler_koi_cumulative.csv"
MODEL = ROOT / "models" / "gb_vetting_model.pkl"
R_EARTH_PER_R_SUN = 1 / 109.1
LOG_COLS = ["koi_period", "koi_duration", "koi_depth", "koi_prad", "koi_teq",
            "koi_insol", "koi_model_snr", "koi_num_transits", "koi_srad"]


def engineer(d):  # identical to the notebook
    X = pd.DataFrame(index=d.index)
    for c in LOG_COLS:
        X["log_" + c.replace("koi_", "")] = np.log10(d[c].clip(lower=1e-3))
    X["impact"] = d["koi_impact"]; X["steff"] = d["koi_steff"]
    X["slogg"] = d["koi_slogg"]; X["kepmag"] = d["koi_kepmag"]
    expected_ppm = ((d["koi_prad"] * R_EARTH_PER_R_SUN) / d["koi_srad"]) ** 2 * 1e6
    X["log_depth_ratio"] = np.log10((expected_ppm / d["koi_depth"]).clip(lower=1e-4))
    X["log_snr_per_transit"] = np.log10((d["koi_model_snr"] / np.sqrt(d["koi_num_transits"].clip(lower=1))).clip(lower=1e-3))
    return X.replace([np.inf, -np.inf], np.nan)


def load_model(df):
    if MODEL.exists():
        return pickle.loads(MODEL.read_bytes())
    print("Training model (first run only)...")
    lab = df[df.koi_disposition.isin(["CONFIRMED", "FALSE POSITIVE"])]
    m = Pipeline([("impute", SimpleImputer(strategy="median")),
                  ("model", HistGradientBoostingClassifier(max_iter=400, learning_rate=0.05, random_state=42))])
    m.fit(engineer(lab), (lab.koi_disposition == "CONFIRMED").astype(int))
    MODEL.parent.mkdir(exist_ok=True); MODEL.write_bytes(pickle.dumps(m))
    return m


def reasons(r):
    out = []
    if r.koi_prad > 22: out.append(f"radius {r.koi_prad:.0f} R_earth is bigger than any planet -> probably a star")
    elif r.koi_prad < 4: out.append(f"radius {r.koi_prad:.1f} R_earth is in the common planet range")
    if r.koi_depth > 20000: out.append(f"dims the star by {r.koi_depth/1e4:.1f}% -> deep, eclipsing-binary-like")
    if pd.notna(r.koi_impact) and r.koi_impact > 1: out.append(f"impact parameter {r.koi_impact:.2f} > 1 -> grazing, a classic false-positive sign")
    if r.koi_model_snr < 12: out.append(f"weak signal (SNR {r.koi_model_snr:.0f}) -> model has few training examples like this")
    if r.koi_period < 1.5: out.append(f"very short {r.koi_period:.2f}-day orbit -> common for eclipsing binaries")
    return out or ["no single red flag; the decision comes from combining features"]


def bar(p, width=40):
    n = int(round(p * width))
    return "[" + "#" * n + "." * (width - n) + "]"


def report(m, row):
    p = float(m.predict_proba(engineer(row.to_frame().T.astype({c: float for c in LOG_COLS})))[0, 1])
    r = row
    verdict = ("STRONG PLANET" if p >= .9 else "LIKELY PLANET" if p >= .5
               else "UNCERTAIN" if p >= .1 else "LIKELY FALSE POSITIVE")
    print("\n" + "=" * 62)
    print(f"  Signal: {r.get('kepoi_name', 'manual input')}   ({r.get('kepler_name') if pd.notna(r.get('kepler_name')) else 'no Kepler name'})")
    print("=" * 62)
    print(f"  Orbital period     {r.koi_period:10.2f} days")
    print(f"  Planet radius      {r.koi_prad:10.2f} Earth radii")
    print(f"  Transit depth      {r.koi_depth:10.0f} ppm")
    print(f"  Transit duration   {r.koi_duration:10.2f} hours")
    print(f"  Signal-to-noise    {r.koi_model_snr:10.1f}")
    print("-" * 62)
    print(f"  P(planet) = {p:.3f}  {bar(p)}")
    print(f"  Verdict:  {verdict}")
    if "koi_disposition" in r and pd.notna(r.koi_disposition):
        print(f"  NASA's label: {r.koi_disposition}")
    print("  Why:")
    for s in reasons(r): print("   -", s)
    print("=" * 62)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("koi", nargs="?")
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--tour", action="store_true")
    ap.add_argument("--manual", nargs="+")
    a = ap.parse_args()
    df = pd.read_csv(DATA)
    m = load_model(df)
    if a.tour:
        for k in ["K00752.01", "K00742.01", "K03034.01"]:
            report(m, df[df.kepoi_name == k].iloc[0])
            try:
                input("  (press Enter for the next signal)")
            except EOFError:
                print()
    elif a.random:
        report(m, df[df.koi_disposition == "CANDIDATE"].sample(1).iloc[0])
    elif a.manual:
        kv = dict(s.split("=") for s in a.manual)
        med = df[df.koi_disposition == "CONFIRMED"].median(numeric_only=True)
        row = med.astype(object)
        keys = {"period": "koi_period", "depth": "koi_depth", "prad": "koi_prad", "duration": "koi_duration",
                "impact": "koi_impact", "snr": "koi_model_snr", "teq": "koi_teq", "steff": "koi_steff", "srad": "koi_srad"}
        for k, v in kv.items(): row[keys[k]] = float(v)
        row["kepoi_name"] = "manual input"; row["kepler_name"] = np.nan; row["koi_disposition"] = np.nan
        report(m, row)
    elif a.koi:
        hit = df[df.kepoi_name == a.koi]
        if hit.empty: sys.exit(f"No KOI named {a.koi}. Try e.g. K00752.01")
        report(m, hit.iloc[0])
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
