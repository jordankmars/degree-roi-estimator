"""Data loading and leakage-safe feature engineering for program-level debt-to-earnings risk.

One row = one program (institution x 4-digit CIP field x credential level) from the College Scorecard
Field of Study file, joined to institution characteristics from the Institution-level file.

Design constraints that prevent target leakage and restrict the feature set:
* Median debt and median earnings are excluded from X; they are used only to construct targets and peer benchmarks.
* Peer benchmarks (field x credential means of other programs' outcomes) are computed out-of-fold by
  institution group for training rows, and from training rows only for evaluation rows.
* Racial and gender composition variables are excluded, because the unit of analysis is the program and these
  variables would attribute demographic earnings disparities to program characteristics. The HBCU and women-only
  designations are retained as institutional classifications.
"""
from __future__ import annotations

import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

NA = ["PS", "PrivacySuppressed", "NULL", "NA", "N/A", ""]

# 10-year standard loan at 6%: annual payment per $1 borrowed; 8% payment rule -> ratio cutoff
RATE, YEARS, PAY_SHARE = 0.06, 10, 0.08
PAY_FACTOR = 12 * (RATE / 12) / (1 - (1 + RATE / 12) ** (-12 * YEARS))
RATIO_CUTOFF = PAY_SHARE / PAY_FACTOR

FOS_COLS = ["UNITID", "OPEID6", "INSTNM", "CONTROL", "MAIN", "CIPCODE", "CIPDESC", "CREDLEV", "CREDDESC",
            "IPEDSCOUNT1", "IPEDSCOUNT2", "DISTANCE", "DEBT_ALL_STGP_EVAL_MDN", "EARN_MDN_1YR", "EARN_MDN_5YR"]

INST_NUM = ["ADM_RATE", "SAT_AVG", "UGDS", "GRADS", "PCTPELL", "PCTFLOAN", "C150_4", "RET_FT4", "COSTT4_A",
            "TUITIONFEE_IN", "TUITIONFEE_OUT", "INEXPFTE", "TUITFTE", "AVGFACSAL", "PFTFAC", "PPTUG_EF", "UG25ABV",
            "PAR_ED_PCT_1STGEN", "MD_FAMINC", "ENDOWBEGIN", "NUMBRANCH", "STUFACR", "LATITUDE", "LONGITUDE"]
INST_CAT = ["REGION", "LOCALE", "CCBASIC", "ICLEVEL", "HIGHDEG", "PREDDEG", "ST_FIPS", "HBCU", "WOMENONLY",
            "OPENADMP", "DISTANCEONLY"]
LOG_COLS = ["UGDS", "GRADS", "INEXPFTE", "TUITFTE", "ENDOWBEGIN", "MD_FAMINC", "COSTT4_A", "TUITIONFEE_IN",
            "TUITIONFEE_OUT", "AVGFACSAL", "NUMBRANCH"]

CRED_ORDER = ["Undergraduate Certificate or Diploma", "Associate's Degree", "Bachelor's Degree",
              "Post-baccalaureate Certificate", "Master's Degree", "Doctoral Degree", "First Professional Degree",
              "Graduate/Professional Certificate"]

# Peer-benchmark targets and the rows each one is estimated on
PEER_TARGETS = {"debt": "LOG_DEBT", "earn": "LOG_EARN", "ratio": "LOG_RATIO", "risk": "RISK"}
SMOOTH = 10.0  # pseudo-count for shrinking a cell toward its parent cell

# Feature lists used by the models
PROGRAM_NUM = ["log_completers", "DISTANCE", "MAIN"]
PEER_NUM = [f"pe_{t}_fc" for t in PEER_TARGETS] + ["pe_logn_fc", "pe_debt_f", "pe_earn_f"]
INST_NUM_FEATS = [("log_" + c if c in LOG_COLS else c) for c in INST_NUM]
CAT_FEATS = ["CRED", "CONTROL", "CIP2"] + INST_CAT
NUM_FEATS = PROGRAM_NUM + PEER_NUM + INST_NUM_FEATS
ALL_FEATS = NUM_FEATS + CAT_FEATS

FAMILIES = {
    "Field of study": ["CIP2", "pe_debt_f", "pe_earn_f"],
    "Credential level": ["CRED"],
    "Field x credential benchmark": [f"pe_{t}_fc" for t in PEER_TARGETS] + ["pe_logn_fc"],
    "Program size & delivery": ["log_completers", "DISTANCE", "MAIN"],
    "Control & institution type": ["CONTROL", "CCBASIC", "ICLEVEL", "HIGHDEG", "PREDDEG", "OPENADMP",
                                   "DISTANCEONLY", "log_NUMBRANCH"],
    "Borrowing & cost": ["PCTFLOAN", "log_COSTT4_A", "log_TUITIONFEE_IN", "log_TUITIONFEE_OUT", "log_TUITFTE"],
    "Institutional resources": ["log_INEXPFTE", "log_AVGFACSAL", "PFTFAC", "STUFACR", "log_ENDOWBEGIN"],
    "Student body & selectivity": ["ADM_RATE", "SAT_AVG", "PCTPELL", "PAR_ED_PCT_1STGEN", "log_MD_FAMINC",
                                   "UG25ABV", "PPTUG_EF", "C150_4", "RET_FT4"],
    "Size & location": ["log_UGDS", "log_GRADS", "REGION", "LOCALE", "ST_FIPS", "LATITUDE", "LONGITUDE", "HBCU",
                        "WOMENONLY"],
}
FEATURE_FAMILY = {f: fam for fam, fs in FAMILIES.items() for f in fs}
# Raw columns to shuffle for grouped permutation importance (derived peer features are recomputed)
PERM_GROUPS = {
    "Field of study (CIP)": ["CIP4"],
    "Credential level": ["CRED"],
    "Program size & delivery": ["log_completers", "DISTANCE", "MAIN"],
    "Control & institution type": FAMILIES["Control & institution type"] + ["CONTROL"],
    "Borrowing & cost": FAMILIES["Borrowing & cost"],
    "Institutional resources": FAMILIES["Institutional resources"],
    "Student body & selectivity": FAMILIES["Student body & selectivity"],
    "Size & location": FAMILIES["Size & location"],
}

FRIENDLY = {
    "pe_debt_fc": "Peer median debt (field x credential)", "pe_earn_fc": "Peer earnings (field x credential)",
    "pe_ratio_fc": "Peer debt/earnings (field x credential)", "pe_risk_fc": "Peer share risky (field x credential)",
    "pe_logn_fc": "Number of peer programs", "pe_debt_f": "Peer debt (field, all levels)",
    "pe_earn_f": "Peer earnings (field, all levels)", "CRED": "Credential level", "CIP2": "Field family (CIP 2-digit)",
    "CONTROL": "Public / private control", "log_completers": "Program completers (log)", "DISTANCE": "Distance education",
    "MAIN": "Main campus", "PCTFLOAN": "Share of students with federal loans", "log_COSTT4_A": "Cost of attendance",
    "log_TUITIONFEE_IN": "In-state tuition", "log_TUITIONFEE_OUT": "Out-of-state tuition",
    "log_TUITFTE": "Tuition revenue per FTE", "log_INEXPFTE": "Instructional spending per FTE",
    "log_AVGFACSAL": "Average faculty salary", "PFTFAC": "Share full-time faculty", "STUFACR": "Student-faculty ratio",
    "log_ENDOWBEGIN": "Endowment", "ADM_RATE": "Admission rate", "SAT_AVG": "Average SAT", "PCTPELL": "Pell share",
    "PAR_ED_PCT_1STGEN": "First-generation share", "log_MD_FAMINC": "Median family income", "UG25ABV": "Share age 25+",
    "PPTUG_EF": "Part-time share", "C150_4": "Completion rate (4-yr)", "RET_FT4": "Retention rate",
    "log_UGDS": "Undergraduate enrollment", "log_GRADS": "Graduate enrollment", "REGION": "Region", "LOCALE": "Locale",
    "ST_FIPS": "State", "LATITUDE": "Latitude", "LONGITUDE": "Longitude", "HBCU": "HBCU", "WOMENONLY": "Women-only",
    "CCBASIC": "Carnegie classification", "ICLEVEL": "Institution level", "HIGHDEG": "Highest degree offered",
    "PREDDEG": "Predominant degree", "OPENADMP": "Open admissions", "DISTANCEONLY": "Distance-only institution",
    "log_NUMBRANCH": "Number of branch campuses",
}


def load_programs(fos_path: str, inst_path: str) -> pd.DataFrame:
    """All Field of Study rows with targets (where reported) and raw features."""
    fos = pd.read_csv(fos_path, usecols=FOS_COLS, na_values=NA, low_memory=False, encoding_errors="replace",
                      dtype={"UNITID": str, "OPEID6": str, "CIPCODE": str})
    for c in ["IPEDSCOUNT1", "IPEDSCOUNT2", "DISTANCE", "DEBT_ALL_STGP_EVAL_MDN", "EARN_MDN_1YR", "EARN_MDN_5YR",
              "CREDLEV", "MAIN"]:
        fos[c] = pd.to_numeric(fos[c], errors="coerce")
    src = inst_path
    if str(inst_path).endswith(".zip"):  # the Scorecard zip also holds a macOS metadata file
        zf = zipfile.ZipFile(inst_path)
        src = zf.open(next(n for n in zf.namelist() if n.endswith(".csv") and not n.startswith("__MACOSX")))
    inst = pd.read_csv(src, usecols=["UNITID"] + INST_NUM + INST_CAT, na_values=NA, low_memory=False,
                       dtype={"UNITID": str})
    inst = inst.drop_duplicates("UNITID")
    for c in INST_NUM + INST_CAT:
        inst[c] = pd.to_numeric(inst[c], errors="coerce")
    df = fos.merge(inst, on="UNITID", how="left")

    df["CIP4"] = df["CIPCODE"].astype(str).str.replace(r"\D", "", regex=True).str.zfill(4)
    df["CIP2"] = df["CIP4"].str[:2]
    df["CRED"] = df["CREDDESC"].fillna("Unknown")
    df["CONTROL"] = df["CONTROL"].fillna("Unknown")
    df["GROUP"] = df["OPEID6"].fillna(df["UNITID"])
    df["COMPLETERS"] = df[["IPEDSCOUNT1", "IPEDSCOUNT2"]].sum(axis=1, min_count=1)
    df["log_completers"] = np.log1p(df["COMPLETERS"])
    for c in LOG_COLS:
        df["log_" + c] = np.log1p(df[c].clip(lower=0))

    d, e = df["DEBT_ALL_STGP_EVAL_MDN"], df["EARN_MDN_1YR"]
    df["HAS_DEBT"], df["HAS_EARN"] = d.gt(0), e.gt(0)
    df["USABLE"] = df["HAS_DEBT"] & df["HAS_EARN"]
    df["LOG_DEBT"] = np.where(df["HAS_DEBT"], np.log(d.where(d > 0)), np.nan)
    df["LOG_EARN"] = np.where(df["HAS_EARN"], np.log(e.where(e > 0)), np.nan)
    df["LOG_RATIO"] = df["LOG_DEBT"] - df["LOG_EARN"]
    df["RATIO"] = np.exp(df["LOG_RATIO"])
    df["RISK"] = np.where(df["USABLE"], (df["RATIO"] > RATIO_CUTOFF).astype(float), np.nan)
    df["PROGRAM_ID"] = df["UNITID"] + "_" + df["CIP4"] + "_" + df["CREDLEV"].astype("Int64").astype(str)
    return df.reset_index(drop=True)


class PeerEncoder:
    """Hierarchically smoothed peer means of outcomes for field x credential cells.

    cell CIP4 x CRED  shrinks toward  CIP2 x CRED  shrinks toward  CRED  shrinks toward  global.
    Field-only cells (CIP4 pooled over credentials) shrink toward CIP2 then global.
    """

    def fit(self, df: pd.DataFrame) -> "PeerEncoder":
        self.tables = {}
        for key, col in PEER_TARGETS.items():
            rows = df[df[col].notna()]
            g = rows[col].mean()
            cred = self._shrink(rows.groupby("CRED")[col].agg(["sum", "count"]), g)
            c2 = rows.groupby(["CIP2", "CRED"])[col].agg(["sum", "count"])
            c2_prior = cred.reindex(c2.index.get_level_values("CRED")).fillna(g).values
            c2 = self._shrink(c2, c2_prior)
            c4 = rows.groupby(["CIP4", "CRED"])[col].agg(["sum", "count"])
            cip4, cr = c4.index.get_level_values("CIP4"), c4.index.get_level_values("CRED")
            c4_prior = pd.Series(c2.reindex(pd.MultiIndex.from_arrays([cip4.str[:2], cr])).values)
            c4_prior = c4_prior.fillna(pd.Series(cred.reindex(cr).values)).fillna(g).values
            c4 = self._shrink(c4, c4_prior)
            f2 = self._shrink(rows.groupby("CIP2")[col].agg(["sum", "count"]), g)
            f4 = rows.groupby("CIP4")[col].agg(["sum", "count"])
            f4 = self._shrink(f4, f2.reindex(f4.index.str[:2]).fillna(g).values)
            self.tables[key] = dict(g=g, cred=cred, c2=c2, c4=c4, f2=f2, f4=f4)
            if key == "ratio":
                self.count_c4 = rows.groupby(["CIP4", "CRED"]).size()
        return self

    @staticmethod
    def _shrink(agg: pd.DataFrame, prior) -> pd.Series:
        return (agg["sum"] + SMOOTH * np.asarray(prior)) / (agg["count"] + SMOOTH)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        k4 = pd.MultiIndex.from_arrays([df["CIP4"], df["CRED"]])
        k2 = pd.MultiIndex.from_arrays([df["CIP2"], df["CRED"]])
        for key, t in self.tables.items():
            v = pd.Series(t["c4"].reindex(k4).values, index=df.index)
            v = v.fillna(pd.Series(t["c2"].reindex(k2).values, index=df.index))
            v = v.fillna(df["CRED"].map(t["cred"])).fillna(t["g"])
            out[f"pe_{key}_fc"] = v
            if key in ("debt", "earn"):
                f = df["CIP4"].map(t["f4"]).fillna(df["CIP2"].map(t["f2"])).fillna(t["g"])
                out[f"pe_{key}_f"] = f
        out["pe_logn_fc"] = np.log1p(pd.Series(self.count_c4.reindex(k4).fillna(0).values, index=df.index))
        return out


def oof_peer_features(df: pd.DataFrame, n_splits: int = 5) -> pd.DataFrame:
    """Peer features for every row of df, each computed without the row's own institution group."""
    out = pd.DataFrame(index=df.index, columns=PEER_NUM, dtype=float)
    for fit_idx, enc_idx in GroupKFold(n_splits=n_splits).split(df, groups=df["GROUP"]):
        enc = PeerEncoder().fit(df.iloc[fit_idx])
        out.iloc[enc_idx] = enc.transform(df.iloc[enc_idx])[PEER_NUM].values
    return out


def family_of(col: str) -> str:
    """Feature family of a model-matrix column (one-hot columns are named 'RAW=value')."""
    return FEATURE_FAMILY.get(col.split("=")[0], "Other")


class FeatureBuilder:
    """Turns raw rows + peer features into an all-numeric model matrix.

    Categoricals are one-hot encoded (not native HGB categorical splits) so that TreeSHAP values stay exact.
    """

    @staticmethod
    def _cat(df: pd.DataFrame, c: str) -> pd.Series:
        if c in INST_CAT:
            return df[c].astype("Int64").astype(str).replace("<NA>", np.nan)
        return df[c].astype(str)

    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        self.cats = {c: sorted(self._cat(df, c).dropna().unique()) for c in CAT_FEATS}
        return self

    def transform(self, df: pd.DataFrame, peer: pd.DataFrame) -> pd.DataFrame:
        X = pd.DataFrame(index=df.index)
        for c in PROGRAM_NUM + INST_NUM_FEATS:
            X[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
        for c in PEER_NUM:
            X[c] = peer[c].astype(float).values
        onehots = {}
        for c in CAT_FEATS:
            s = self._cat(df, c)
            for v in self.cats[c]:
                onehots[f"{c}={v}"] = (s == v).astype(float).values
        X = pd.concat([X[NUM_FEATS], pd.DataFrame(onehots, index=df.index)], axis=1)
        self.columns_ = list(X.columns)
        return X
