"""
NHANES Download - ALL 10 cycles (1999-2018)
Gives ~10,000+ diabetic patients vs 2,931 from 3 cycles
"""
import os, urllib.request, warnings
import pandas as pd
warnings.filterwarnings("ignore")

OUT = "data/nhanes"
os.makedirs(OUT, exist_ok=True)

BASE    = "https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public"
HEADERS = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0.0.0 Safari/537.36"}

# All 10 NHANES cycles with correct CDC year folders
ALL_CYCLES = [
    {"cycle": "1999-2000", "year": 1999, "suffix": ""},
    {"cycle": "2001-2002", "year": 2001, "suffix": "B"},
    {"cycle": "2003-2004", "year": 2003, "suffix": "C"},
    {"cycle": "2005-2006", "year": 2005, "suffix": "D"},
    {"cycle": "2007-2008", "year": 2007, "suffix": "E"},
    {"cycle": "2009-2010", "year": 2009, "suffix": "F"},
    {"cycle": "2011-2012", "year": 2011, "suffix": "G"},
    {"cycle": "2013-2014", "year": 2013, "suffix": "H"},
    {"cycle": "2015-2016", "year": 2015, "suffix": "I"},
    {"cycle": "2017-2018", "year": 2017, "suffix": "J"},
]

COMPONENTS = ["DEMO", "DIQ", "GHB", "GLU", "BMX", "BPX", "TCHOL", "HDL", "BPQ"]

def fetch(url, local):
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req, timeout=60) as r:
        data = r.read()
    if len(data) < 5000:
        raise ValueError(f"Too small ({len(data)} bytes) - likely error page")
    with open(local, "wb") as f:
        f.write(data)

def read_xpt(path):
    for enc in ["utf-8", "latin-1"]:
        try:
            df = pd.read_sas(path, format="xport", encoding=enc)
            if len(df) > 0:
                return df
        except Exception:
            pass
    try:
        import pyreadstat
        df, _ = pyreadstat.read_xport(path)
        return df if len(df) > 0 else None
    except Exception:
        return None

def download_cycle(info):
    year   = info["year"]
    suffix = info["suffix"]
    cycle  = info["cycle"]
    cycle_dfs = {}

    for comp in COMPONENTS:
        name  = f"{comp}_{suffix}" if suffix else comp
        # Try .xpt (lowercase) first, then .XPT
        for ext in [".xpt", ".XPT"]:
            url   = f"{BASE}/{year}/DataFiles/{name}{ext}"
            local = os.path.join(OUT, f"{name}{ext}")
            if os.path.exists(local) and os.path.getsize(local) > 5000:
                df = read_xpt(local)
                if df is not None:
                    cycle_dfs[comp] = df
                    break
            try:
                fetch(url, local)
                df = read_xpt(local)
                if df is not None:
                    cycle_dfs[comp] = df
                    print(f"    OK  {name}: {len(df):,} rows")
                    break
            except Exception as e:
                if os.path.exists(local):
                    os.remove(local)
        else:
            if comp not in cycle_dfs:
                pass  # silently skip missing components

    return cycle_dfs

def merge_cycle(cycle_dfs, cycle_name):
    merged = None
    for comp, df in cycle_dfs.items():
        df = df.copy()
        if "SEQN" not in df.columns:
            continue
        df["SEQN"] = pd.to_numeric(df["SEQN"], errors="coerce")
        if merged is None:
            merged = df
        else:
            dup = [c for c in df.columns if c != "SEQN" and c in merged.columns]
            merged = merged.merge(df.drop(columns=dup), on="SEQN", how="outer")
    if merged is not None:
        merged["cycle"] = cycle_name
    return merged

def download_all():
    print("="*65)
    print("NHANES Download: ALL 10 cycles (1999-2018)")
    print("Expected: ~10,000+ diabetic patients")
    print("="*65)

    all_frames = []

    for info in ALL_CYCLES:
        cycle = info["cycle"]
        print(f"\nCycle: {cycle}")
        cycle_dfs = download_cycle(info)

        if not cycle_dfs:
            print(f"  No data for {cycle}")
            continue

        merged = merge_cycle(cycle_dfs, cycle)
        if merged is not None:
            all_frames.append(merged)
            print(f"  Merged: {merged.shape}")
        else:
            print(f"  Merge failed for {cycle}")

    if not all_frames:
        print("No data downloaded.")
        return None

    combined = pd.concat(all_frames, ignore_index=True)
    out = os.path.join(OUT, "nhanes_raw.csv")
    combined.to_csv(out, index=False)

    print(f"\n{'='*65}")
    print(f"DOWNLOAD COMPLETE")
    print(f"{'='*65}")
    print(f"  Total records  : {len(combined):,}")
    print(f"  Total columns  : {len(combined.columns)}")
    vc = combined["cycle"].value_counts().sort_index()
    for c, n in vc.items():
        print(f"  {c}: {n:,}")

    # Quick diabetic count
    if "DIQ010" in combined.columns:
        diab = combined[combined["DIQ010"].isin([1, 3])]
        print(f"\n  Diabetic/borderline: {len(diab):,}")

    print(f"\n  Saved: {out}")
    return combined

if __name__ == "__main__":
    df = download_all()
    if df is not None:
        print("\nNext: python ml_training/nhanes/2_preprocess_nhanes.py")
