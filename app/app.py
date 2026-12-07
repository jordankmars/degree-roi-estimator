"""Program Debt Risk Explorer: Streamlit interface to the program-level debt-to-earnings models.

Run from the project root:  .venv/bin/streamlit run app/app.py
Requires models/bundle.joblib, data/processed/programs.parquet and outputs/metrics.json, produced by src/train.py.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import shap
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from features import FRIENDLY, PEER_NUM, PAY_FACTOR, RATIO_CUTOFF, family_of  # noqa: E402

st.set_page_config(page_title="Program Debt Risk Explorer", page_icon=":mortar_board:", layout="wide")

LOW, HIGH = 1 / 3, 2 / 3
BAND_COLORS = {"Low": "#3a8f5c", "Moderate": "#e0a21e", "High": "#c0392b"}


# ------------------------------------------------------------------ loading
@st.cache_data(show_spinner="Loading programs...")
def load_programs() -> pd.DataFrame:
    return pd.read_parquet(ROOT / "data/processed/programs.parquet")


@st.cache_resource(show_spinner="Loading models...")
def load_bundle():
    return joblib.load(ROOT / "models/bundle.joblib")


@st.cache_data
def load_metrics() -> dict:
    with open(ROOT / "outputs/metrics.json") as fh:
        return json.load(fh)


@st.cache_resource
def explainer(fold: int, head: str):
    b = load_bundle()
    models = b["final"] if fold < 0 else b["fold_models"][fold]
    return shap.TreeExplainer(models[head])


def band(p: float) -> str:
    return "Low" if p < LOW else ("Moderate" if p < HIGH else "High")


def money(x) -> str:
    return "—" if x is None or pd.isna(x) else f"${x:,.0f}"


def pct(x, d=1) -> str:
    return "—" if x is None or pd.isna(x) else f"{100 * x:.{d}f}%"


def model_row(row: pd.Series) -> pd.DataFrame:
    b = load_bundle()
    frame = row.to_frame().T
    for c in frame.columns:
        if c not in ("CRED", "CONTROL", "CIP2", "CIP4", "INSTNM", "CIPDESC", "pred_source", "PROGRAM_ID", "UNITID",
                     "OPEID6", "GROUP", "STABBR_NAME"):
            frame[c] = pd.to_numeric(frame[c], errors="coerce")
    return b["feature_builder"].transform(frame, frame[PEER_NUM])


def explain(row: pd.Series, head: str) -> pd.Series:
    """SHAP values (model's own scale) aggregated to raw variables, for the model that produced the estimate."""
    X = model_row(row)
    sv = np.asarray(explainer(int(row["fold"]), head).shap_values(X))
    if sv.ndim == 3:
        sv = sv[:, :, 1]
    s = pd.Series(sv[0], index=X.columns)
    return s.groupby([c.split("=")[0] for c in X.columns]).sum()


def bar_chart(s: pd.Series, title: str, unit: str, n: int = 8) -> go.Figure:
    s = s.reindex(s.abs().sort_values(ascending=False).index).head(n)[::-1]
    labels = [FRIENDLY.get(i, i) for i in s.index]
    fig = go.Figure(go.Bar(x=s.values, y=labels, orientation="h",
                           marker_color=["#c0392b" if v > 0 else "#2b5c8f" for v in s.values],
                           text=[f"{v:+.1f}{unit}" for v in s.values], textposition="outside", cliponaxis=False))
    fig.update_layout(title=title, height=60 + 32 * len(s), margin=dict(l=10, r=40, t=40, b=10),
                      xaxis_title=None, showlegend=False)
    return fig


# ------------------------------------------------------------------ data
progs = load_programs()
metrics = load_metrics()
summary = load_bundle()["metrics_summary"]

st.sidebar.title("Program selection")
inst_names = sorted(progs.INSTNM.dropna().unique())
default_inst = inst_names.index("University of Arizona") if "University of Arizona" in inst_names else 0
inst = st.sidebar.selectbox("Institution", inst_names, index=default_inst)
at = progs[progs.INSTNM == inst]
fields = sorted(at.CIPDESC.dropna().unique())
default_field = next((i for i, f in enumerate(fields) if f.startswith("Computer Science")), 0)
field = st.sidebar.selectbox("Field of study", fields, index=default_field)
creds = at[at.CIPDESC == field].sort_values("CREDLEV")
cred = st.sidebar.selectbox("Credential", creds.CRED.tolist())
row = creds[creds.CRED == cred].iloc[0]
my_debt = st.sidebar.number_input("Hypothetical debt amount ($, optional)", min_value=0, max_value=500_000, value=0, step=1000)
st.sidebar.caption("Source: U.S. Department of Education, College Scorecard (Field of Study and Institution files). "
                   "Estimates describe programs in aggregate and are intended for research and screening purposes. "
                   "They do not constitute financial advice to individual borrowers.")

tab_prog, tab_explore, tab_model = st.tabs(["Program", "Program rankings", "Methodology"])

# ------------------------------------------------------------------ program tab
with tab_prog:
    st.title("Program Debt Risk Explorer")
    st.markdown(f"**{row.INSTNM}** · {row.CIPDESC.rstrip('.')} · {row.CRED}  \n"
                f"{row.CONTROL} · {row.STABBR_NAME or ''} · {int(row.COMPLETERS) if pd.notna(row.COMPLETERS) else '—'} recent completers")

    reported = bool(row.USABLE)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Reported median debt", money(row.DEBT_ALL_STGP_EVAL_MDN))
    c2.metric("Reported 1-yr earnings", money(row.EARN_MDN_1YR))
    c3.metric("Debt / earnings", f"{row.RATIO:.2f}" if reported else "—")
    pay_share = row.RATIO * PAY_FACTOR if reported else np.nan
    c4.metric("Loan payment / earnings", pct(pay_share), delta=None if not reported else
              ("above 8% benchmark" if pay_share > 0.08 else "within 8% benchmark"),
              delta_color="inverse" if reported and pay_share > 0.08 else "normal")
    if not reported:
        st.info("College Scorecard does not report both median debt and median earnings for this program, typically "
                "because the completer cohort falls below the privacy-suppression threshold. Only the model estimate "
                "is available.")

    st.subheader("Model estimate")
    p = float(row.risk_prob)
    bnd = band(p)
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Estimated probability of high risk", "<1%" if p < 0.005 else pct(p, 0))
    m1.markdown(f"<span style='color:{BAND_COLORS[bnd]};font-weight:700'>{bnd} risk</span>", unsafe_allow_html=True)
    m2.metric("Predicted median debt", money(row.pred_debt))
    m3.metric("Predicted 1-yr earnings", money(row.pred_earn))
    m4.metric("Predicted debt / earnings", f"{row.pred_ratio:.2f}")
    st.caption(f"Estimate source: {row.pred_source}. A program is classified as high risk when the annual payment on "
               f"its median debt, amortized over 10 years at 6%, exceeds 8% of median first-year earnings "
               f"(debt/earnings > {RATIO_CUTOFF:.2f}). The program's own debt and earnings are excluded from the model "
               "inputs.")

    if my_debt > 0:
        earn = row.EARN_MDN_1YR if pd.notna(row.EARN_MDN_1YR) else row.pred_earn
        src = "reported" if pd.notna(row.EARN_MDN_1YR) else "predicted"
        monthly = my_debt * PAY_FACTOR / 12
        share = my_debt * PAY_FACTOR / earn
        st.markdown(f"**Hypothetical scenario:** ${my_debt:,.0f} amortized at 6% over 10 years corresponds to a "
                    f"payment of approximately **${monthly:,.0f} per month**, or **{share:.1%}** of the {src} median "
                    f"first-year earnings ({money(earn)}). "
                    + ("This exceeds the 8% benchmark." if share > 0.08 else "This is within the 8% benchmark."))

    st.subheader("Feature contributions")
    e1, e2, e3 = st.columns(3)
    s_risk = explain(row, "clf")
    e1.plotly_chart(bar_chart(s_risk, "Risk score (log-odds)", "", 8), width="stretch")
    s_debt = (np.exp(explain(row, "debt")) - 1) * 100
    e2.plotly_chart(bar_chart(s_debt, "Predicted debt (% change)", "%", 8), width="stretch")
    s_earn = (np.exp(explain(row, "earn")) - 1) * 100
    e3.plotly_chart(bar_chart(s_earn, "Predicted earnings (% change)", "%", 8), width="stretch")
    st.caption("SHAP values from the gradient-boosting models that produced this estimate. Red bars increase the "
               "estimated risk or dollar amount relative to the average program, and blue bars decrease it. The "
               "contributions describe statistical associations in the data and should not be interpreted causally.")

    st.subheader("Distribution among peer programs")
    peers = progs[(progs.CIP4 == row.CIP4) & (progs.CRED == row.CRED) & progs.USABLE]
    if len(peers) >= 3:
        fig = go.Figure(go.Histogram(x=peers.RATIO.clip(upper=4), nbinsx=40, marker_color="#2b5c8f", name="Peers"))
        fig.add_vline(x=RATIO_CUTOFF, line_dash="dash", line_color="#c0392b", annotation_text="8% threshold")
        x_mark = row.RATIO if reported else row.pred_ratio
        fig.add_vline(x=min(x_mark, 4), line_color="#3a8f5c", line_width=3,
                      annotation_text="this program" + ("" if reported else " (estimate)"))
        fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), xaxis_title="Debt / earnings (capped at 4)",
                          yaxis_title="Programs", showlegend=False)
        st.plotly_chart(fig, width="stretch")
        st.caption(f"Programs in the same field and credential level at other institutions. {len(peers):,} report "
                   f"both values, and {peers.RISK.mean():.0%} of these exceed the threshold.")
    else:
        st.write("Fewer than three programs in this field and credential level report both values, so no peer "
                 "distribution is shown.")

# ------------------------------------------------------------------ explore tab
with tab_explore:
    st.subheader("Programs ranked by estimated risk")
    f1, f2, f3, f4 = st.columns(4)
    cred_f = f1.multiselect("Credential", sorted(progs.CRED.unique()), default=["Bachelor's Degree"])
    ctrl_f = f2.multiselect("Control", sorted(progs.CONTROL.unique()))
    state_f = f3.multiselect("State", sorted(s for s in progs.STABBR_NAME.unique() if s))
    field_q = f4.text_input("Field contains", "")
    only_rep = st.checkbox("Restrict to programs reporting both debt and earnings", value=False)
    view = progs
    if cred_f:
        view = view[view.CRED.isin(cred_f)]
    if ctrl_f:
        view = view[view.CONTROL.isin(ctrl_f)]
    if state_f:
        view = view[view.STABBR_NAME.isin(state_f)]
    if field_q:
        view = view[view.CIPDESC.str.contains(field_q, case=False, na=False)]
    if only_rep:
        view = view[view.USABLE]
    table = view.sort_values("risk_prob", ascending=False)[
        ["INSTNM", "CIPDESC", "CRED", "CONTROL", "STABBR_NAME", "DEBT_ALL_STGP_EVAL_MDN", "EARN_MDN_1YR", "RATIO",
         "pred_debt", "pred_earn", "pred_ratio", "risk_prob"]].rename(columns={
            "INSTNM": "Institution", "CIPDESC": "Field", "CRED": "Credential", "CONTROL": "Control", "STABBR_NAME": "State",
            "DEBT_ALL_STGP_EVAL_MDN": "Reported debt", "EARN_MDN_1YR": "Reported earnings", "RATIO": "Reported ratio",
            "pred_debt": "Predicted debt", "pred_earn": "Predicted earnings", "pred_ratio": "Predicted ratio",
            "risk_prob": "Risk probability"})
    st.caption(f"{len(table):,} programs match the selected filters. The 500 with the highest estimated risk are "
               "shown.")
    st.dataframe(table.head(500), width="stretch", hide_index=True, column_config={
        "Reported debt": st.column_config.NumberColumn(format="$%d"), "Reported earnings": st.column_config.NumberColumn(format="$%d"),
        "Predicted debt": st.column_config.NumberColumn(format="$%d"), "Predicted earnings": st.column_config.NumberColumn(format="$%d"),
        "Reported ratio": st.column_config.NumberColumn(format="%.2f"), "Predicted ratio": st.column_config.NumberColumn(format="%.2f"),
        "Risk probability": st.column_config.ProgressColumn(format="%.2f", min_value=0, max_value=1)})
    st.download_button("Download filtered table (CSV)", table.to_csv(index=False).encode(), "program_risk.csv", "text/csv")

# ------------------------------------------------------------------ model tab
with tab_model:
    st.subheader("Methodology")
    d = metrics["data"]
    st.markdown(f"""
**Data.** The sample contains {d['rows']:,} programs (institution × four-digit CIP field × credential level) from the
College Scorecard Field of Study file. Of these, {d['usable']:,} report both median debt and median first-year
earnings, {d['has_debt']:,} report debt and {d['has_earn']:,} report earnings.

**Outcome.** A program is classified as high risk when the annual payment on its median debt, amortized over 10 years
at 6% interest, exceeds 8% of median first-year earnings, which corresponds to a debt-to-earnings ratio above
{RATIO_CUTOFF:.2f}. Under this definition, {d['risk_rate']:.1%} of reporting programs are high risk.

**Features.** The inputs are field of study and credential level; peer benchmarks, defined as the smoothed mean
outcomes of the same field and credential at other institutions; program size and delivery mode; and institutional
characteristics, including control, Carnegie classification, cost, instructional spending, selectivity, student-body
composition and location. The program's own debt and earnings are used only to construct the outcome.

**Models.** All models are gradient-boosted decision trees (scikit-learn HistGradientBoosting). The final estimate
averages a direct risk classifier with a decomposed model that predicts debt and earnings separately. Hyperparameters
were tuned by five-fold cross-validation grouped by institution.

**Performance on {summary['test_groups']} held-out institution groups ({summary['test_n']:,} programs).** AUC
{summary['test_auc']:.3f}; average precision {summary['test_ap']:.3f}, against a no-skill baseline of
{metrics['test_clf']['No skill']['ap']:.3f}; R² {summary['test_r2']:.3f} on the log debt-to-earnings ratio. At the
selected classification threshold, precision is {summary['precision']:.2f} and recall is {summary['recall']:.2f}.

**Out-of-sample estimates.** Estimates for programs that report outcomes are produced by models trained without their
institution (five-fold cross-fitting by institution group). Consequently, no reported program is evaluated by a model
that observed it during training.
""")
    st.markdown("""
**Exclusion of race and gender.** The model does not use the racial or gender composition of an institution's
students. The unit of analysis is the academic program, and the objective is to estimate how a program's structure
(its field, credential level, cost and institutional setting) relates to graduates' debt and earnings. Median earnings
in the Scorecard data partly reflect labor-market disparities by race and gender that originate outside the program.
Including composition variables would allow the model to attribute those disparities to the program, and estimates
for otherwise comparable programs could differ solely because of the demographic profile of their students. Because
the estimates are intended to characterize programs rather than individual applicants or student populations, these
variables are excluded. Two institutional designations are retained: historically Black college or university (HBCU)
status and women-only status. These are fixed classifications of institutional mission rather than measures of
enrollment composition, and together they account for less than 0.3% of the mean absolute SHAP attribution in each
model. Socioeconomic indicators (Pell grant share, first-generation share and median family income) are retained as
measures of institutional context.
""")
    st.markdown("**Limitations.** First-year earnings understate long-run earnings in fields that require residencies, "
                "such as medicine. Program medians do not capture the dispersion of outcomes within a program. Programs "
                "that do not report outcomes are smaller than those used for training, so their estimates are less "
                "certain. Finally, the 8% threshold is a policy convention rather than an empirical boundary.")
    for f in ["classification.png", "importance.png"]:
        path = ROOT / "outputs/figures" / f
        if path.exists():
            st.image(str(path), width="stretch")
