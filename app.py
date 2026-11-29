"""
Telco Customer Churn — Interactive Dashboard
============================================
Streamlit dashboard built from the notebook `Telco_Churn_Analysis.ipynb`.
All preprocessing, statistical tests, K-Means/PCA segmentation and classification
models are re-implemented exactly as in the notebook (same features, same
RANDOM_STATE = 42, same stratified 80/20 split, same pipelines and tuned
hyper-parameters). Nothing is invented: every number shown is computed live
from the dataset, or quoted from the notebook where it is a reported result.

Run with:   streamlit run app.py
Data:       place `WA_Fn-UseC_-Telco-Customer-Churn.csv` next to this file
            (or upload it from the sidebar).
"""
import inspect
import io
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve, silhouette_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")

st.set_page_config(page_title="Telco Churn Dashboard", page_icon="📡", layout="wide",
                   initial_sidebar_state="expanded")

# ----------------------------------------------------------------------------------------
# Constants (taken from the notebook)
# ----------------------------------------------------------------------------------------
RANDOM_STATE = 42
BLUE, RED, GREY = "#4C72B0", "#C44E52", "#8c8c8c"
CHURN_COLORS = {"No": BLUE, "Yes": RED}
SEG_PALETTE = px.colors.qualitative.Safe

NUM_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]
CAT_COLS = ["gender", "SeniorCitizen", "Partner", "Dependents", "PhoneService", "MultipleLines",
            "InternetService", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod"]
KEY_CATS = ["Contract", "InternetService", "PaymentMethod", "TechSupport",
            "OnlineSecurity", "PaperlessBilling", "SeniorCitizen", "Partner"]
EXPECTED_COLS = {"customerID", "Churn", *NUM_COLS, *CAT_COLS}
SERVICE_COLS = ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
                "StreamingTV", "StreamingMovies"]
CSV_NAMES = ["WA_Fn-UseC_-Telco-Customer-Churn.csv", "Telco-Customer-Churn.csv"]

# Hyper-parameters selected by 5-fold stratified GridSearchCV (ROC-AUC) in the notebook
BEST_PARAMS = {
    "Logistic Regression": {"C": 10},
    "KNN": {"n_neighbors": 41, "weights": "uniform"},
    "Decision Tree": {"max_depth": 5, "min_samples_leaf": 50},
    "Random Forest": {"max_depth": 10, "min_samples_leaf": 20},
    "Naive Bayes": {"var_smoothing": 0.1},
}
# Cross-validated ROC-AUC on the training set, as reported in the notebook (Section 6)
NOTEBOOK_CV_AUC = {"Logistic Regression": 0.846, "KNN": 0.835, "Decision Tree": 0.831,
                   "Random Forest": 0.848, "Naive Bayes": 0.823}

# Segment names / interpretation written in the notebook (Section 4)
SEG_NAMES = {0: "Established one-year premium", 1: "Phone-only budget",
             2: "At-risk fiber month-to-month", 3: "Light DSL month-to-month",
             4: "Loyal fully-loaded two-year"}
SEG_DESC = {
    0: "Tenure ~47 mo, ~$82/mo, 2.2 protection add-ons, all on one-year contracts",
    1: "No internet service, ~$21/mo, mixed contracts",
    2: "Tenure ~22 mo, ~$87/mo, all fiber + month-to-month, <1 protection add-on, "
       "79% paperless billing, 61% electronic check, 30% seniors",
    3: "Tenure ~17 mo, ~$49/mo, all DSL, 92% month-to-month",
    4: "Tenure ~63 mo, ~$86/mo, ~3 protection add-ons, all on two-year contracts",
}
SEG_RECO = {
    2: ("Highest", "Contract-conversion offers (discount or price lock for a 12-month commitment); "
                   "bundle a free/discounted online security + tech support trial; proactive "
                   "service-quality check for fiber customers; push migration from electronic check "
                   "to auto-pay; dedicated support path for seniors."),
    3: ("High", "Low-cost upgrade/commitment incentives (e.g. one-year contract with a small discount); "
                "introduce add-ons as an entry-level bundle; early-tenure onboarding follow-up."),
    0: ("Medium", "Renewal campaign ahead of contract end, offering a move to a two-year plan with "
                  "loyalty perks; this is where the one-year to two-year step pays off."),
    1: ("Low / maintain", "Minimal intervention; low spend per customer — consider cross-selling internet "
                          "only if the economics justify it."),
    4: ("Protect", "Loyalty recognition, early renewal and referral programs; monitor satisfaction "
                   "rather than discounting."),
}
MODEL_NOTES = {
    "Logistic Regression": "Nearly as accurate as Random Forest and the easiest to explain (coefficients give direction of effect).",
    "KNN": "Highest accuracy and precision, but misses a large share of churners (lowest recall).",
    "Decision Tree": "Close to the best F1; shallow tree (depth 5) is fully interpretable.",
    "Random Forest": "Best CV ROC-AUC and best F1 / balance between recall and precision.",
    "Naive Bayes": "Catches the most churners (highest recall) but flags many who would have stayed; weakest AUC.",
}
PRESETS = {
    "High-risk example": dict(gender="Female", SeniorCitizen="No", Partner="No", Dependents="No", tenure=3,
                              PhoneService="Yes", MultipleLines="No", InternetService="Fiber optic",
                              OnlineSecurity="No", OnlineBackup="No", DeviceProtection="No",
                              TechSupport="No", StreamingTV="Yes", StreamingMovies="Yes",
                              Contract="Month-to-month", PaperlessBilling="Yes",
                              PaymentMethod="Electronic check", MonthlyCharges=95.0),
    "Low-risk example": dict(gender="Male", SeniorCitizen="No", Partner="Yes", Dependents="Yes", tenure=60,
                             PhoneService="Yes", MultipleLines="Yes", InternetService="DSL",
                             OnlineSecurity="Yes", OnlineBackup="Yes", DeviceProtection="Yes",
                             TechSupport="Yes", StreamingTV="No", StreamingMovies="No",
                             Contract="Two year", PaperlessBilling="No",
                             PaymentMethod="Bank transfer (automatic)", MonthlyCharges=75.0),
}

# ----------------------------------------------------------------------------------------
# UI helpers
# ----------------------------------------------------------------------------------------
_PLOTLY_HAS_WIDTH = "width" in inspect.signature(st.plotly_chart).parameters
_DF_HAS_WIDTH = "width" in inspect.signature(st.dataframe).parameters


def pchart(fig, height=None, key=None):
    """Render a Plotly figure full-width (works across Streamlit versions)."""
    fig.update_layout(margin=dict(l=10, r=10, t=50, b=10), legend_title_text="")
    if height:
        fig.update_layout(height=height)
    kw = {"width": "stretch"} if _PLOTLY_HAS_WIDTH else {"use_container_width": True}
    st.plotly_chart(fig, key=key, **kw)


def dframe(data, **kwargs):
    """Render a dataframe full-width (works across Streamlit versions)."""
    kw = {"width": "stretch"} if _DF_HAS_WIDTH else {"use_container_width": True}
    st.dataframe(data, hide_index=kwargs.pop("hide_index", True), **kw, **kwargs)


def kpi(col, label, value, help_=None):
    with col:
        with st.container(border=True):
            st.metric(label, value, help=help_)


def banner(title, subtitle):
    st.markdown(
        f"""<div style="padding:1.1rem 1.4rem;border-radius:14px;margin-bottom:1rem;
        background:linear-gradient(120deg,#1f3b73 0%,#4C72B0 60%,#6c8fc7 100%);color:white;">
        <div style="font-size:1.6rem;font-weight:700;line-height:1.2">{title}</div>
        <div style="opacity:.9;margin-top:.25rem">{subtitle}</div></div>""",
        unsafe_allow_html=True)


def pct(x, d=1):
    return f"{x:.{d}f}%"


st.markdown("""
<style>
.block-container {padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px;}
[data-testid="stMetricValue"] {font-size: 1.6rem;}
[data-testid="stMetricLabel"] p {font-size: .85rem; opacity: .8;}
</style>""", unsafe_allow_html=True)

# ----------------------------------------------------------------------------------------
# Data loading & preprocessing (notebook Section 1)
# ----------------------------------------------------------------------------------------


def find_csv():
    here = Path(__file__).resolve().parent
    for d in [here, here / "data", Path.cwd(), Path.cwd() / "data", Path("/mnt/user-data/uploads")]:
        for n in CSV_NAMES:
            if (d / n).exists():
                return d / n
        if d.exists():
            for p in sorted(d.glob("*.csv")):
                if "churn" in p.name.lower() or "telco" in p.name.lower():
                    return p
    return None


@st.cache_data(show_spinner="Loading data …")
def load_raw(file_bytes: bytes) -> pd.DataFrame:
    return pd.read_csv(io.BytesIO(file_bytes))


@st.cache_data(show_spinner=False)
def prepare(raw: pd.DataFrame):
    """Exactly the notebook's preprocessing. Returns (clean df, info dict)."""
    df = raw.copy()
    tc_text = df["TotalCharges"].astype(str).str.strip()
    df["TotalCharges"] = pd.to_numeric(tc_text, errors="coerce")
    blank = df[df["TotalCharges"].isna()]
    info = {
        "rows": len(raw), "cols": raw.shape[1],
        "blank_tc": len(blank),
        "blank_tc_tenure0": bool((blank["tenure"] == 0).all()) if len(blank) else True,
        "blank_tc_churned": int((blank["Churn"] == "Yes").sum()),
        "dup_id": int(raw["customerID"].duplicated().sum()),
        "dup_rows": int(raw.drop(columns="customerID").duplicated().sum()),
        "nan_total": int(raw.isna().sum().sum()),
    }
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)
    df = df.drop(columns="customerID")
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})
    df["churn"] = (df["Churn"] == "Yes").astype(int)
    return df, info


# ----------------------------------------------------------------------------------------
# Statistical analysis (notebook Section 3)
# ----------------------------------------------------------------------------------------
@st.cache_data(show_spinner="Running hypothesis tests …")
def run_tests(df: pd.DataFrame):
    rows = []
    for c in CAT_COLS:
        ct = pd.crosstab(df[c], df["churn"])
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        rows.append({"feature": c, "chi2": chi2, "dof": dof, "p_value": p, "cramers_v": v})
    chi_res = pd.DataFrame(rows).sort_values("cramers_v", ascending=False).reset_index(drop=True)
    alpha_c = 0.05 / len(chi_res)
    chi_res["significant"] = chi_res["p_value"] < alpha_c
    chi_res["effect"] = pd.cut(chi_res["cramers_v"], [0, 0.1, 0.3, 0.5, 1],
                               labels=["negligible", "small", "medium", "large"]).astype(str)

    rows = []
    for c in NUM_COLS:
        a = df.loc[df.churn == 1, c]
        b = df.loc[df.churn == 0, c]
        u, p_mw = stats.mannwhitneyu(a, b, alternative="two-sided")
        cliff = 2 * u / (len(a) * len(b)) - 1
        t, p_t = stats.ttest_ind(a, b, equal_var=False)
        rows.append({"feature": c, "median_churned": a.median(), "median_retained": b.median(),
                     "mann_whitney_U": u, "p_mw": p_mw, "cliffs_delta": cliff, "welch_t": t, "p_t": p_t})
    num_res = pd.DataFrame(rows)
    return chi_res, alpha_c, num_res, 0.05 / len(NUM_COLS)


# ----------------------------------------------------------------------------------------
# Segmentation (notebook Section 4)
# ----------------------------------------------------------------------------------------
def build_features(d: pd.DataFrame, columns=None) -> pd.DataFrame:
    yes = lambda c: (d[c] == "Yes").astype(int)
    feat = pd.DataFrame({
        "tenure": d["tenure"],
        "MonthlyCharges": d["MonthlyCharges"],
        "n_protection": sum(yes(c) for c in ["OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport"]),
        "n_streaming": sum(yes(c) for c in ["StreamingTV", "StreamingMovies"]),
        "PhoneService": yes("PhoneService"),
        "MultipleLines": yes("MultipleLines"),
        "PaperlessBilling": yes("PaperlessBilling"),
        "SeniorCitizen": yes("SeniorCitizen"),
        "Partner": yes("Partner"),
        "Dependents": yes("Dependents"),
    }).join(pd.get_dummies(d[["InternetService", "Contract"]], dtype=int))
    if columns is not None:
        feat = feat.reindex(columns=columns, fill_value=0)
    return feat


def _match_notebook_ids(prof: pd.DataFrame) -> dict:
    """Cluster indices from KMeans are arbitrary; map them to the notebook's numbering
    (0 established, 1 phone-only, 2 at-risk fiber, 3 light DSL, 4 loyal) by their profile."""
    order = [(1, prof["InternetService_No"]),
             (2, prof["InternetService_Fiber optic"] * prof["Contract_Month-to-month"]),
             (4, prof["Contract_Two year"]),
             (0, prof["Contract_One year"]),
             (3, prof["InternetService_DSL"] * prof["Contract_Month-to-month"])]
    id_map, used = {}, []
    for new_id, score in order:
        raw_id = score.drop(index=used).idxmax()
        id_map[int(raw_id)] = new_id
        used.append(raw_id)
    return id_map


@st.cache_resource(show_spinner="Running K-Means (k = 2…8) and PCA …")
def run_segmentation(df: pd.DataFrame):
    feat = build_features(df)
    scaler = StandardScaler().fit(feat)
    X = scaler.transform(feat)
    ks = list(range(2, 9))
    inertia, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(X)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(X, km.labels_))
    best_k = ks[int(np.argmax(sil))]
    km = KMeans(n_clusters=best_k, n_init=20, random_state=RANDOM_STATE).fit(X)

    raw_labels = km.labels_
    if best_k == 5:
        id_map = _match_notebook_ids(feat.groupby(raw_labels).mean())
        names = SEG_NAMES
    else:
        id_map = {i: i for i in range(best_k)}
        names = {i: f"Cluster {i}" for i in range(best_k)}
    labels = pd.Series(raw_labels).map(id_map).values
    centers = np.zeros_like(km.cluster_centers_)
    for r, n in id_map.items():
        centers[n] = km.cluster_centers_[r]

    profile = feat.groupby(labels).mean()
    seg = df.assign(cluster=labels)
    profile.insert(0, "size", seg.groupby("cluster").size())
    profile.insert(1, "share_%", profile["size"] / len(seg) * 100)
    profile.insert(2, "churn_rate_%", seg.groupby("cluster")["churn"].mean() * 100)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    Z = pca.fit_transform(X)
    cent = pca.transform(centers)
    loadings = pd.DataFrame(pca.components_.T, index=feat.columns, columns=["PC1", "PC2"])

    lost = seg.assign(lost=seg["MonthlyCharges"] * seg["churn"]).groupby("cluster")["lost"].sum()
    lost_tbl = pd.DataFrame({"customers_%": seg["cluster"].value_counts(normalize=True).sort_index() * 100,
                             "share_of_lost_monthly_revenue_%": lost / lost.sum() * 100})
    return dict(feat_columns=list(feat.columns), scaler=scaler, km=km, id_map=id_map, names=names,
                ks=ks, inertia=inertia, sil=sil, best_k=best_k, labels=labels, profile=profile,
                Z=Z, cent=cent, var=pca.explained_variance_ratio_, loadings=loadings, lost=lost_tbl)


# ----------------------------------------------------------------------------------------
# Classification (notebook Sections 5-7)
# ----------------------------------------------------------------------------------------
def make_pipe(clf):
    pre = ColumnTransformer([
        ("num", StandardScaler(), NUM_COLS),
        ("cat", OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False), CAT_COLS),
    ])
    return Pipeline([("pre", pre), ("clf", clf)])


def model_specs():
    return {
        "Logistic Regression": (LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE),
                                {"clf__C": [0.01, 0.1, 1, 10]}),
        "KNN": (KNeighborsClassifier(),
                {"clf__n_neighbors": [5, 11, 21, 41], "clf__weights": ["uniform", "distance"]}),
        "Decision Tree": (DecisionTreeClassifier(class_weight="balanced", random_state=RANDOM_STATE),
                          {"clf__max_depth": [3, 5, 7], "clf__min_samples_leaf": [20, 50]}),
        "Random Forest": (RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                 random_state=RANDOM_STATE, n_jobs=-1),
                          {"clf__max_depth": [6, 10], "clf__min_samples_leaf": [5, 20]}),
        "Naive Bayes": (GaussianNB(), {"clf__var_smoothing": [1e-9, 1e-6, 1e-3, 1e-1]}),
    }


@st.cache_resource(show_spinner="Training the five classification models …")
def train_models(df: pd.DataFrame, regrid: bool):
    X = df.drop(columns=["Churn", "churn"])
    y = df["churn"]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y,
                                                        random_state=RANDOM_STATE)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    fitted, rows, rocs, cms, probas = {}, [], {}, {}, {}
    for name, (clf, grid) in model_specs().items():
        if regrid:   # full notebook procedure: 5-fold stratified GridSearchCV on ROC-AUC
            gs = GridSearchCV(make_pipe(clf), grid, scoring="roc_auc", cv=cv, n_jobs=1).fit(X_train, y_train)
            est, params, cv_auc = gs.best_estimator_, {k.replace("clf__", ""): v for k, v in gs.best_params_.items()}, gs.best_score_
        else:        # fit directly with the hyper-parameters the notebook's grid search selected
            est = make_pipe(clf).set_params(**{f"clf__{k}": v for k, v in BEST_PARAMS[name].items()})
            est.fit(X_train, y_train)
            params, cv_auc = BEST_PARAMS[name], NOTEBOOK_CV_AUC[name]
        proba = est.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)
        fitted[name], probas[name] = est, proba
        rocs[name] = roc_curve(y_test, proba)[:2]
        cms[name] = confusion_matrix(y_test, pred)
        rows.append({"Model": name, "Best params": ", ".join(f"{k}={v}" for k, v in params.items()),
                     "CV ROC-AUC (train)": cv_auc, "Accuracy": accuracy_score(y_test, pred),
                     "Precision": precision_score(y_test, pred), "Recall": recall_score(y_test, pred),
                     "F1": f1_score(y_test, pred), "ROC-AUC": roc_auc_score(y_test, proba)})
    results = pd.DataFrame(rows).set_index("Model")
    return dict(fitted=fitted, results=results, rocs=rocs, cms=cms, probas=probas,
                X_train=X_train, X_test=X_test, y_train=y_train, y_test=y_test, regrid=regrid)


@st.cache_resource(show_spinner="Computing permutation importance …")
def compute_importance(_bundle, best_name: str, regrid: bool):
    model, Xt, yt = _bundle["fitted"][best_name], _bundle["X_test"], _bundle["y_test"]
    perm = permutation_importance(model, Xt, yt, scoring="roc_auc", n_repeats=10,
                                  random_state=RANDOM_STATE, n_jobs=1)
    imp = pd.Series(perm.importances_mean, index=Xt.columns).sort_values(ascending=False)
    sd = pd.Series(perm.importances_std, index=Xt.columns)[imp.index]
    lr = _bundle["fitted"]["Logistic Regression"]
    names = lr.named_steps["pre"].get_feature_names_out()
    coef = pd.Series(lr.named_steps["clf"].coef_[0],
                     index=[n.split("__", 1)[1] for n in names]).sort_values()
    return imp, sd, coef


# ----------------------------------------------------------------------------------------
# Load data
# ----------------------------------------------------------------------------------------
st.sidebar.markdown("## 📡 Telco Churn")
csv_path = find_csv()
uploaded = st.sidebar.file_uploader("Upload dataset (optional)", type="csv",
                                    help="IBM Telco Customer Churn CSV (WA_Fn-UseC_-Telco-Customer-Churn.csv)")
if uploaded is not None:
    raw = load_raw(uploaded.getvalue())
elif csv_path is not None:
    raw = load_raw(csv_path.read_bytes())
else:
    banner("Telco Customer Churn Dashboard", "Dataset not found")
    st.warning("Place **WA_Fn-UseC_-Telco-Customer-Churn.csv** in the same folder as `app.py` "
               "(or in a `data/` sub-folder), or upload it from the sidebar.")
    st.stop()

missing = EXPECTED_COLS - set(raw.columns)
if missing:
    st.error(f"The file is missing expected columns: {sorted(missing)}")
    st.stop()

df, info = prepare(raw)

# ----------------------------------------------------------------------------------------
# Sidebar: navigation + global filters
# ----------------------------------------------------------------------------------------
PAGES = ["🏠 Overview", "📊 EDA", "🧪 Statistical Analysis", "🧩 Customer Segmentation",
         "🤖 Churn Prediction", "💡 Business Insights"]
page = st.sidebar.radio("Navigate", PAGES, label_visibility="collapsed")

st.sidebar.markdown("---")
st.sidebar.markdown("### Filters")
st.sidebar.caption("Applied to **Overview** and **EDA**. Statistics, segmentation and models always use "
                   "the full dataset, as in the notebook.")
f_contract = st.sidebar.multiselect("Contract", sorted(df["Contract"].unique()), default=sorted(df["Contract"].unique()))
f_internet = st.sidebar.multiselect("Internet service", sorted(df["InternetService"].unique()),
                                    default=sorted(df["InternetService"].unique()))
f_senior = st.sidebar.multiselect("Senior citizen", ["No", "Yes"], default=["No", "Yes"])
f_tenure = st.sidebar.slider("Tenure (months)", int(df.tenure.min()), int(df.tenure.max()),
                             (int(df.tenure.min()), int(df.tenure.max())))
fdf = df[df["Contract"].isin(f_contract) & df["InternetService"].isin(f_internet)
         & df["SeniorCitizen"].isin(f_senior) & df["tenure"].between(*f_tenure)]
st.sidebar.info(f"**{len(fdf):,}** of {len(df):,} customers selected")
st.sidebar.caption("Source: IBM Telco Customer Churn · analysis from `Telco_Churn_Analysis.ipynb`")

OVERALL = df["churn"].mean() * 100


def need_filtered_data():
    if fdf.empty:
        st.warning("No customers match the current filters — widen the filters in the sidebar.")
        st.stop()


# ========================================================================================
# 1. OVERVIEW
# ========================================================================================
if page == PAGES[0]:
    banner("Telco Customer Churn Dashboard",
           "Who leaves, why, and what to do about it — end-to-end analysis of 7,043 telecom customers")
    need_filtered_data()
    f_churn = fdf["churn"].mean() * 100
    f_rev = fdf.loc[fdf.churn == 1, "MonthlyCharges"].sum() / fdf["MonthlyCharges"].sum() * 100
    c = st.columns(6)
    kpi(c[0], "Customers", f"{len(fdf):,}")
    kpi(c[1], "Churn rate", pct(f_churn), f"Whole dataset: {OVERALL:.1f}%")
    kpi(c[2], "Churned customers", f"{int(fdf.churn.sum()):,}")
    kpi(c[3], "Avg monthly charge", f"${fdf.MonthlyCharges.mean():,.2f}")
    kpi(c[4], "Avg tenure", f"{fdf.tenure.mean():.1f} mo")
    kpi(c[5], "Revenue held by churners", pct(f_rev),
        "Share of monthly recurring revenue billed to customers who churned")

    a, b = st.columns(2)
    with a:
        cnt = fdf["Churn"].value_counts().reindex(["No", "Yes"]).fillna(0)
        fig = go.Figure(go.Pie(labels=["Retained", "Churned"], values=cnt.values, hole=.58,
                               marker_colors=[BLUE, RED], textinfo="label+percent", sort=False))
        fig.update_layout(title="Churn distribution", showlegend=False)
        pchart(fig, 340)
    with b:
        t = fdf.groupby(["Contract", "Churn"]).size().reset_index(name="Customers")
        fig = px.bar(t, x="Contract", y="Customers", color="Churn", color_discrete_map=CHURN_COLORS,
                     barmode="stack", title="Customers by contract type")
        pchart(fig, 340)
    a, b = st.columns(2)
    with a:
        t = fdf.groupby(["InternetService", "Churn"]).size().reset_index(name="Customers")
        fig = px.bar(t, x="InternetService", y="Customers", color="Churn", color_discrete_map=CHURN_COLORS,
                     barmode="stack", title="Customers by internet service")
        pchart(fig, 340)
    with b:
        fig = px.histogram(fdf, x="tenure", color="Churn", nbins=36, barmode="overlay", opacity=.7,
                           color_discrete_map=CHURN_COLORS, title="Tenure distribution (months)")
        pchart(fig, 340)

    with st.expander("🧹 Data & preprocessing (from the notebook)", expanded=False):
        st.markdown(f"""
- **Shape:** {info['rows']:,} rows × {info['cols']} columns; target = `Churn` (Yes/No); **{info['nan_total']}** standard NaNs.
- **`TotalCharges`** is stored as text because **{info['blank_tc']}** cells are blank. All of them have `tenure = 0`
  ({'confirmed' if info['blank_tc_tenure0'] else 'NOT confirmed'}) and **{info['blank_tc_churned']}** churned → filled with **0**
  (new customers have not been billed yet).
- **Duplicates:** {info['dup_id']} duplicate `customerID`s; {info['dup_rows']} rows identical except for the ID are **kept**
  (different customers with the same profile).
- `customerID` dropped (identifier); `SeniorCitizen` recoded 0/1 → No/Yes; numeric target `churn` created.
- "No internet service" / "No phone service" kept as their own categories (structural information).
- Scaling and one-hot encoding happen **inside the model pipelines**, fitted on training data only (no leakage).
""")
        schema = pd.DataFrame({"column": df.columns.drop("churn"),
                               "type": [("numeric" if c in NUM_COLS else "categorical" if c in CAT_COLS else "target")
                                        for c in df.columns.drop("churn")],
                               "unique values": [df[c].nunique() for c in df.columns.drop("churn")]})
        dframe(schema, height=300)
    with st.expander("🔎 Data preview (filtered)"):
        dframe(fdf.drop(columns="churn").head(200), height=320)
        st.download_button("Download filtered data (CSV)", fdf.drop(columns="churn").to_csv(index=False).encode(),
                           "telco_filtered.csv", "text/csv")

# ========================================================================================
# 2. EDA
# ========================================================================================
elif page == PAGES[1]:
    banner("Exploratory Data Analysis", "Customer characteristics and churn patterns — react to the sidebar filters")
    need_filtered_data()
    f_over = fdf["churn"].mean() * 100
    st.caption(f"Dashed lines = churn rate of the current selection ({f_over:.1f}%).")
    t1, t2, t3, t4 = st.tabs(["Numeric features", "Categorical features", "Tenure & correlation", "Explorer"])

    with t1:
        a, b = st.columns([1, 2])
        with a:
            feat_n = st.radio("Numeric feature", NUM_COLS, horizontal=False)
            kind = st.radio("Chart type", ["Box", "Histogram", "Violin"], horizontal=True)
            med = fdf.groupby("Churn")[NUM_COLS].median().round(1)
            st.markdown("**Median by churn**")
            dframe(med.reset_index())
        with b:
            if kind == "Box":
                fig = px.box(fdf, x="Churn", y=feat_n, color="Churn", color_discrete_map=CHURN_COLORS,
                             category_orders={"Churn": ["No", "Yes"]})
            elif kind == "Violin":
                fig = px.violin(fdf, x="Churn", y=feat_n, color="Churn", box=True, color_discrete_map=CHURN_COLORS,
                                category_orders={"Churn": ["No", "Yes"]})
            else:
                fig = px.histogram(fdf, x=feat_n, color="Churn", nbins=40, barmode="overlay", opacity=.7,
                                   color_discrete_map=CHURN_COLORS)
            fig.update_layout(title=f"{feat_n} by churn")
            pchart(fig, 420)
        st.markdown("**Reading:** churners are **new** and pay **more** per month — median tenure 10 vs 38 months, "
                    "monthly charge $79.65 vs $64.43 (whole dataset). Their `TotalCharges` is lower mostly because it grows with tenure.")

    with t2:
        feat_c = st.selectbox("Categorical feature", CAT_COLS, index=CAT_COLS.index("Contract"))
        g = fdf.groupby(feat_c)["churn"].agg(rate="mean", n="size").reset_index()
        g["rate"] *= 100
        g = g.sort_values("rate", ascending=False)
        a, b = st.columns(2)
        with a:
            fig = go.Figure(go.Bar(x=g[feat_c], y=g["rate"], marker_color=BLUE,
                                   text=[f"{r:.1f}%<br>n={n:,}" for r, n in zip(g["rate"], g["n"])],
                                   textposition="outside"))
            fig.add_hline(y=f_over, line_dash="dash", line_color=GREY)
            fig.update_layout(title=f"Churn rate by {feat_c}", yaxis_title="Churn rate (%)",
                              yaxis_range=[0, max(g["rate"].max() * 1.25, 1)])
            pchart(fig, 400)
        with b:
            t = fdf.groupby([feat_c, "Churn"]).size().reset_index(name="Customers")
            fig = px.bar(t, x=feat_c, y="Customers", color="Churn", color_discrete_map=CHURN_COLORS,
                         barmode="group", title=f"Customer counts by {feat_c}")
            pchart(fig, 400)
        if st.toggle("Show the notebook's key-feature panel (8 features)", value=True):
            fig = make_subplots(rows=2, cols=4, subplot_titles=KEY_CATS, vertical_spacing=.22)
            for i, col in enumerate(KEY_CATS):
                rate = fdf.groupby(col)["churn"].mean().mul(100).sort_values(ascending=False)
                r, cc = i // 4 + 1, i % 4 + 1
                fig.add_trace(go.Bar(x=list(rate.index), y=rate.values, marker_color=BLUE, showlegend=False,
                                     text=[f"{v:.0f}%" for v in rate.values], textposition="outside"), row=r, col=cc)
                fig.add_hline(y=f_over, line_dash="dash", line_color=GREY, row=r, col=cc)
                fig.update_yaxes(range=[0, max(rate.max() * 1.25, 1)], row=r, col=cc)
            fig.update_xaxes(tickfont_size=9)
            fig.update_layout(title="Churn rate (%) by key categories")
            pchart(fig, 620)

    with t3:
        a, b = st.columns(2)
        with a:
            tg = fdf.assign(tenure_group=pd.cut(fdf["tenure"], [-1, 12, 24, 48, 72],
                                                labels=["0-12", "13-24", "25-48", "49-72"]))
            tg = tg.groupby("tenure_group", observed=True)["churn"].agg(rate="mean", n="size").reset_index()
            fig = go.Figure(go.Bar(x=tg["tenure_group"].astype(str), y=tg["rate"] * 100, marker_color=BLUE,
                                   text=[f"{r:.0%}<br>n={n:,}" for r, n in zip(tg["rate"], tg["n"])],
                                   textposition="outside"))
            fig.update_layout(title="Churn rate by tenure (months)", yaxis_title="Churn rate (%)",
                              yaxis_range=[0, max(tg["rate"].max() * 125, 1)])
            pchart(fig, 420)
        with b:
            corr = fdf[NUM_COLS + ["churn"]].corr()
            fig = px.imshow(corr, text_auto=".2f", color_continuous_scale="RdBu_r", zmin=-1, zmax=1,
                            title="Correlation (numeric features & churn)")
            fig.update_coloraxes(showscale=False)
            pchart(fig, 420)

    with t4:
        st.markdown("##### Scatter: tenure vs. monthly charges")
        a, b, c3 = st.columns(3)
        n_s = a.slider("Sample size", 200, max(len(fdf), 201), min(2500, len(fdf)), step=100)
        facet = b.selectbox("Split into panels by", ["(none)"] + KEY_CATS)
        opac = c3.slider("Opacity", .1, 1.0, .55)
        samp = fdf.sample(min(n_s, len(fdf)), random_state=RANDOM_STATE)
        fig = px.scatter(samp, x="tenure", y="MonthlyCharges", color="Churn", opacity=opac,
                         color_discrete_map=CHURN_COLORS, facet_col=None if facet == "(none)" else facet,
                         facet_col_wrap=3 if facet != "(none)" else None)
        pchart(fig, 460)
        st.markdown("##### Two-way churn heat-map")
        a, b = st.columns(2)
        r_f = a.selectbox("Rows", CAT_COLS, index=CAT_COLS.index("Contract"), key="hm_r")
        c_f = b.selectbox("Columns", CAT_COLS, index=CAT_COLS.index("InternetService"), key="hm_c")
        if r_f == c_f:
            st.info("Choose two different features.")
        else:
            pv = fdf.pivot_table(index=r_f, columns=c_f, values="churn", aggfunc="mean") * 100
            fig = px.imshow(pv, text_auto=".0f", color_continuous_scale="Reds", aspect="auto",
                            labels=dict(color="Churn %"), title=f"Churn rate (%) — {r_f} × {c_f}")
            pchart(fig, 380)

# ========================================================================================
# 3. STATISTICAL ANALYSIS
# ========================================================================================
elif page == PAGES[2]:
    banner("Statistical Analysis", "Hypothesis tests of every feature against churn (full dataset)")
    chi_res, alpha_c, num_res, alpha_n = run_tests(df)
    n_sig = int(chi_res.significant.sum())
    c = st.columns(4)
    kpi(c[0], "Categorical features tested", len(chi_res))
    kpi(c[1], "Significant (Bonferroni)", f"{n_sig} of {len(chi_res)}", f"α = 0.05 / {len(chi_res)} = {alpha_c:.4f}")
    top = chi_res.iloc[0]
    kpi(c[2], "Strongest association", f"{top.feature}", f"Cramér's V = {top.cramers_v:.3f}")
    kpi(c[3], "Numeric features tested", len(num_res), f"Bonferroni α = {alpha_n:.4f}")

    st.markdown("""
**Methods** — categorical vs churn: **Chi-square test of independence** with **Cramér's V** as effect size
(significance alone is uninformative with n ≈ 7,000). Numeric vs churn: **Mann-Whitney U** (tenure and charges are not
normal) with **Cliff's delta** as effect size; Welch's t-test shown for reference. Significance thresholds are
**Bonferroni-adjusted** per test family.""")

    t1, t2, t3 = st.tabs(["Categorical (Chi-square)", "Numeric (Mann-Whitney U)", "Feature explorer"])
    with t1:
        a, b = st.columns([1.1, 1])
        with a:
            show = chi_res.copy()
            show["p_value"] = show["p_value"].map("{:.2e}".format)
            show["significant"] = show["significant"].map({True: "Yes", False: "No"})
            show = show.rename(columns={"feature": "Feature", "chi2": "χ²", "dof": "df", "p_value": "p-value",
                                        "cramers_v": "Cramér's V", "significant": "Significant", "effect": "Effect"})
            dframe(show, height=620, column_config={
                "χ²": st.column_config.NumberColumn(format="%.1f"),
                "Cramér's V": st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=0.5)})
        with b:
            d = chi_res.sort_values("cramers_v")
            fig = px.bar(d, x="cramers_v", y="feature", orientation="h",
                         color=d["significant"].map({True: "Significant", False: "Not significant"}),
                         color_discrete_map={"Significant": BLUE, "Not significant": GREY},
                         title="Effect size (Cramér's V)")
            fig.add_vline(x=0.1, line_dash="dot", line_color=GREY, annotation_text="small")
            fig.add_vline(x=0.3, line_dash="dot", line_color=GREY, annotation_text="medium")
            fig.update_layout(xaxis_title="Cramér's V", yaxis_title="")
            pchart(fig, 620)
    with t2:
        show = num_res.copy()
        show["p_mw"] = show["p_mw"].map("{:.2e}".format)
        show["p_t"] = show["p_t"].map("{:.2e}".format)
        show = show.rename(columns={"feature": "Feature", "median_churned": "Median (churned)",
                                    "median_retained": "Median (retained)", "mann_whitney_U": "Mann-Whitney U",
                                    "p_mw": "p (MW)", "cliffs_delta": "Cliff's δ", "welch_t": "Welch t", "p_t": "p (Welch)"})
        dframe(show, column_config={c_: st.column_config.NumberColumn(format="%.3f")
                                    for c_ in ["Median (churned)", "Median (retained)", "Cliff's δ", "Welch t"]}
               | {"Mann-Whitney U": st.column_config.NumberColumn(format="%.0f")})
        a, b = st.columns(2)
        with a:
            m = num_res.melt("feature", ["median_retained", "median_churned"], "Group", "Median")
            m["Group"] = m["Group"].map({"median_retained": "Retained", "median_churned": "Churned"})
            fig = px.bar(m, x="feature", y="Median", color="Group", barmode="group",
                         color_discrete_map={"Retained": BLUE, "Churned": RED}, title="Median by group")
            pchart(fig, 360)
        with b:
            fig = px.bar(num_res, x="feature", y="cliffs_delta", title="Cliff's delta (effect size)",
                         color=num_res["cliffs_delta"] > 0, color_discrete_map={True: RED, False: BLUE})
            fig.update_layout(showlegend=False, yaxis_range=[-1, 1], yaxis_title="δ  (>0: churners higher)")
            pchart(fig, 360)
    with t3:
        feat_c = st.selectbox("Feature", chi_res["feature"].tolist())
        r = chi_res.set_index("feature").loc[feat_c]
        ct = pd.crosstab(df[feat_c], df["Churn"])
        a, b = st.columns([1, 1.3])
        with a:
            st.markdown(f"**χ² = {r.chi2:.1f}**, df = {int(r.dof)}, p = {r.p_value:.2e}  \n"
                        f"**Cramér's V = {r.cramers_v:.3f}** ({r.effect}) → "
                        f"{'significant' if r.significant else 'not significant'} at Bonferroni α = {alpha_c:.4f}")
            dframe(ct.reset_index())
        with b:
            pr = (ct.div(ct.sum(axis=1), axis=0) * 100).reset_index().melt(feat_c, var_name="Churn", value_name="%")
            fig = px.bar(pr, x=feat_c, y="%", color="Churn", color_discrete_map=CHURN_COLORS,
                         title=f"Row-percentage of churn by {feat_c}")
            pchart(fig, 340)

    st.subheader("Significant findings")
    st.markdown(f"""
- **{n_sig} of {len(chi_res)}** categorical features are significantly associated with churn after Bonferroni correction.
  The strongest are `Contract` (V = 0.41), `OnlineSecurity` (0.35), `TechSupport` (0.34), `InternetService` (0.32) and
  `PaymentMethod` (0.30) — all medium effects.
- `gender` (V = 0.01) and `PhoneService` (V = 0.01) show no meaningful association; `MultipleLines` is borderline
  (p ≈ 0.0035, just above the adjusted threshold) with a negligible effect (V = 0.04).
- All three numeric variables differ significantly between churned and retained customers (p < 1e-70). `tenure` has the
  largest effect (Cliff's δ = −0.48: churners have much shorter tenure); `MonthlyCharges` is a small positive effect (+0.24);
  `TotalCharges` is lower for churners (−0.30) mostly because it grows with tenure.
- ⚠️ These are **associations, not proof of causation**.
""")

# ========================================================================================
# 4. CUSTOMER SEGMENTATION
# ========================================================================================
elif page == PAGES[3]:
    banner("Customer Segmentation", "K-Means on behavioural & profile features, visualised with PCA (full dataset)")
    S = run_segmentation(df)
    K, prof, names = S["best_k"], S["profile"], S["names"]
    seg_label = lambda i: f"{i} · {names[i]}"
    worst = prof["churn_rate_%"].idxmax()
    c = st.columns(5)
    kpi(c[0], "Segments (k)", K, "k with the highest mean silhouette score")
    kpi(c[1], "Silhouette", f"{max(S['sil']):.3f}", "≈0.25 → moderate, overlapping structure")
    kpi(c[2], "PCA variance (PC1+PC2)", pct(S["var"].sum() * 100))
    kpi(c[3], "Highest-churn segment", f"{prof.loc[worst, 'churn_rate_%']:.1f}%", seg_label(worst))
    kpi(c[4], "…its share of lost revenue", pct(S["lost"].loc[worst, "share_of_lost_monthly_revenue_%"]),
        f"…while holding {prof.loc[worst, 'share_%']:.1f}% of customers")

    st.caption("Features: tenure, monthly charges, # protection add-ons, # streaming services, phone / multiple lines, "
               "paperless billing, senior, partner, dependents, internet type, contract type (standardised). "
               "Excluded: `Churn` (profiled afterwards, not used to form segments), `TotalCharges`, `gender`.")
    t1, t2, t3, t4 = st.tabs(["Choosing k", "Segment profiles", "PCA map", "Segments & churn"])

    with t1:
        a, b = st.columns(2)
        with a:
            fig = go.Figure(go.Scatter(x=S["ks"], y=S["inertia"], mode="lines+markers", line_color=BLUE))
            fig.update_layout(title="Elbow method", xaxis_title="k", yaxis_title="Inertia (WCSS)")
            pchart(fig, 360)
        with b:
            fig = go.Figure(go.Scatter(x=S["ks"], y=S["sil"], mode="lines+markers", line_color=RED))
            fig.add_vline(x=K, line_dash="dash", line_color=GREY, annotation_text=f"best k = {K}")
            fig.update_layout(title="Silhouette score", xaxis_title="k", yaxis_title="Mean silhouette")
            pchart(fig, 360)
        dframe(pd.DataFrame({"k": S["ks"], "inertia": np.round(S["inertia"], 0), "silhouette": np.round(S["sil"], 4)}))
        st.markdown("The elbow curve has no sharp bend and the silhouette peaks at **k = 5**, only slightly above k = 6 and k = 3. "
                    "Values around 0.25 indicate **moderate, overlapping structure**: the segments are useful descriptive "
                    "groups rather than sharply separated clusters.")

    with t2:
        st.markdown("##### Segment interpretation")
        interp = pd.DataFrame({
            "Cluster": prof.index, "Label": [names[i] for i in prof.index],
            "Size": prof["size"].astype(int).values, "Share %": prof["share_%"].round(1).values,
            "Churn %": prof["churn_rate_%"].round(1).values,
            "Profile": [SEG_DESC.get(i, "") if K == 5 else "" for i in prof.index]})
        dframe(interp, column_config={"Churn %": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100)})
        feats = [c_ for c_ in prof.columns if c_ not in ("size", "share_%", "churn_rate_%")]
        pf = prof[feats].T
        z = pf.sub(pf.mean(axis=1), axis=0).div(pf.std(axis=1).replace(0, 1), axis=0)
        fig = go.Figure(go.Heatmap(z=z.values, x=[seg_label(i) for i in pf.columns], y=list(pf.index),
                                   text=np.round(pf.values, 2), texttemplate="%{text}", colorscale="RdBu_r",
                                   zmid=0, showscale=False))
        fig.update_layout(title="Cluster profile (cell = mean value; colour = relative to other clusters)",
                          yaxis_autorange="reversed")
        pchart(fig, 620)
        with st.expander("Full numeric profile table"):
            dframe(prof.T.round(2).reset_index().rename(columns={"index": "feature"}))

    with t3:
        a, b = st.columns([2.2, 1])
        with b:
            n_pts = st.slider("Points shown", 500, len(df), min(len(df), 4000), step=500)
            show_cent = st.checkbox("Show centroids", True)
            st.markdown(f"**Variance explained:** PC1 {S['var'][0]:.1%}, PC2 {S['var'][1]:.1%} "
                        f"(total {S['var'].sum():.1%}).")
            st.markdown("**Top PC1 loadings**")
            ld = S["loadings"].reindex(S["loadings"]["PC1"].abs().sort_values(ascending=False).index).head(6).round(2)
            dframe(ld.reset_index().rename(columns={"index": "feature"}))
        with a:
            idx = np.random.RandomState(RANDOM_STATE).permutation(len(df))[:n_pts]
            pdf = pd.DataFrame({"PC1": S["Z"][idx, 0], "PC2": S["Z"][idx, 1],
                                "Segment": [seg_label(i) for i in S["labels"][idx]]})
            fig = px.scatter(pdf, x="PC1", y="PC2", color="Segment", opacity=.5,
                             category_orders={"Segment": [seg_label(i) for i in range(K)]},
                             color_discrete_sequence=SEG_PALETTE, title=f"K-Means clusters (k={K}) in PCA space")
            fig.update_traces(marker_size=5)
            if show_cent:
                fig.add_trace(go.Scatter(x=S["cent"][:, 0], y=S["cent"][:, 1], mode="markers+text",
                                         text=[str(i) for i in range(K)], textfont=dict(size=15, color="black"),
                                         marker=dict(size=26, color="white", line=dict(color="black", width=2)),
                                         name="Centroids"))
            pchart(fig, 560)

    with t4:
        a, b = st.columns(2)
        order = list(prof.index)
        with a:
            fig = go.Figure(go.Bar(x=[seg_label(i) for i in order], y=prof["churn_rate_%"],
                                   marker_color=SEG_PALETTE[:K],
                                   text=[f"{v:.1f}%" for v in prof["churn_rate_%"]], textposition="outside"))
            fig.add_hline(y=OVERALL, line_dash="dash", line_color=GREY, annotation_text=f"overall {OVERALL:.1f}%")
            fig.update_layout(title="Churn rate by segment", yaxis_title="Churn rate (%)",
                              yaxis_range=[0, prof["churn_rate_%"].max() * 1.2])
            pchart(fig, 420)
        with b:
            lt = S["lost"].reset_index().melt("cluster", var_name="Metric", value_name="%")
            lt["Metric"] = lt["Metric"].map({"customers_%": "Share of customers",
                                             "share_of_lost_monthly_revenue_%": "Share of lost monthly revenue"})
            lt["Segment"] = lt["cluster"].map(seg_label)
            fig = px.bar(lt, x="Segment", y="%", color="Metric", barmode="group",
                         color_discrete_sequence=[BLUE, RED], title="Customers vs. revenue lost to churn")
            pchart(fig, 420)
        st.markdown(f"Segment **{seg_label(worst)}** holds **{prof.loc[worst, 'share_%']:.0f}%** of customers but accounts "
                    f"for **{S['lost'].loc[worst, 'share_of_lost_monthly_revenue_%']:.0f}%** of the monthly revenue lost to churn "
                    "(churn rate was *not* used to form the clusters).")

# ========================================================================================
# 5. CHURN PREDICTION
# ========================================================================================
elif page == PAGES[4]:
    banner("Churn Prediction", "Five classifiers · stratified 80/20 split · pipelines fitted on training data only")
    regrid = st.toggle("Re-run the full GridSearchCV from the notebook (slower, ~1–3 min)", value=False,
                       help="Off: models are fitted directly with the hyper-parameters the notebook's grid search selected "
                            "(same result, instant). On: repeats the 5-fold stratified grid search.")
    B = train_models(df, regrid)
    res = B["results"]
    best_cv = res["CV ROC-AUC (train)"].idxmax()
    base = 1 - B["y_test"].mean()
    c = st.columns(5)
    kpi(c[0], "Train / test rows", f"{len(B['X_train']):,} / {len(B['X_test']):,}", "Stratified 80/20, random_state = 42")
    kpi(c[1], "Best model (CV ROC-AUC)", best_cv, f"CV ROC-AUC = {res.loc[best_cv, 'CV ROC-AUC (train)']:.3f}")
    kpi(c[2], "Best test ROC-AUC", f"{res['ROC-AUC'].max():.3f}", res["ROC-AUC"].idxmax())
    kpi(c[3], "Best F1", f"{res['F1'].max():.3f}", res["F1"].idxmax())
    kpi(c[4], "“Always stay” accuracy", pct(base * 100), "Accuracy alone is misleading on this imbalanced target")

    t1, t2, t3, t4 = st.tabs(["Model comparison", "Evaluation", "Feature importance", "🔮 Predict a customer"])
    metric_cols = ["CV ROC-AUC (train)", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]

    with t1:
        disp = res.reset_index()[["Model", "Best params"] + metric_cols].sort_values("ROC-AUC", ascending=False)
        dframe(disp, column_config={m: st.column_config.ProgressColumn(format="%.3f", min_value=0, max_value=1)
                                    for m in metric_cols})
        if not regrid:
            st.caption("Test-set metrics are computed live; “CV ROC-AUC (train)” is the value reported in the notebook.")
        mm = res.reset_index().melt("Model", metric_cols[1:], "Metric", "Value")
        fig = px.bar(mm, x="Model", y="Value", color="Metric", barmode="group",
                     color_discrete_sequence=px.colors.qualitative.Set2, title="Test-set metrics by model (threshold 0.5)")
        fig.update_layout(yaxis_range=[0, 1])
        pchart(fig, 420)
        st.markdown("""
- **Discrimination (ROC-AUC) is similar for all models (0.81–0.84).** Random Forest and Logistic Regression lead; the gap
  (~0.003) is within sampling noise on a 1,409-row test set. Naive Bayes is weakest.
- **Accuracy is misleading:** always predicting “stay” scores 73.5%. KNN has the highest accuracy and precision but misses
  43% of churners (recall 0.575).
- **Recall vs precision at 0.5:** Naive Bayes catches the most churners (recall 0.853) but with many false alarms (precision 0.449).
  Random Forest offers the best balance (highest F1), followed closely by Decision Tree and Logistic Regression.
- **Caveat:** single train/test split, default threshold, no calibration or cost-sensitive threshold tuning.""")

    with t2:
        sel = st.selectbox("Model", list(res.index), index=list(res.index).index(best_cv))
        m = st.columns(6)
        for col_, name_ in zip(m, metric_cols):
            kpi(col_, name_.replace(" (train)", " (CV)"), f"{res.loc[sel, name_]:.3f}")
        st.caption(MODEL_NOTES[sel])
        a, b = st.columns(2)
        with a:
            cm = B["cms"][sel]
            fig = px.imshow(cm, text_auto=True, x=["Stay", "Churn"], y=["Stay", "Churn"],
                            color_continuous_scale="Blues", labels=dict(x="Predicted", y="Actual", color="Customers"),
                            title=f"Confusion matrix — {sel}")
            fig.update_coloraxes(showscale=False)
            pchart(fig, 420)
        with b:
            fig = go.Figure()
            for name_, (fpr, tpr) in B["rocs"].items():
                fig.add_trace(go.Scatter(x=fpr, y=tpr, mode="lines", name=f"{name_} ({res.loc[name_, 'ROC-AUC']:.3f})",
                                         line=dict(width=4 if name_ == sel else 1.5), opacity=1 if name_ == sel else .55))
            fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", line=dict(dash="dash", color=GREY),
                                     showlegend=False))
            fig.update_layout(title="ROC curves (test set)", xaxis_title="False positive rate",
                              yaxis_title="True positive rate", legend=dict(x=.45, y=.05))
            pchart(fig, 420)

    with t3:
        imp, sd, coef = compute_importance(B, best_cv, regrid)
        a, b = st.columns(2)
        with a:
            top = imp.head(12)[::-1]
            fig = go.Figure(go.Bar(x=top.values, y=top.index, orientation="h", marker_color=BLUE,
                                   error_x=dict(type="data", array=sd[top.index].values)))
            fig.update_layout(title=f"Permutation importance — {best_cv}", xaxis_title="Mean drop in test ROC-AUC")
            pchart(fig, 480)
        with b:
            tc = pd.concat([coef.head(8), coef.tail(8)])
            fig = go.Figure(go.Bar(x=tc.values, y=tc.index, orientation="h",
                                   marker_color=[BLUE if v < 0 else RED for v in tc.values]))
            fig.update_layout(title="Logistic Regression coefficients (log-odds)<br><sup>red raises churn risk, blue lowers it</sup>")
            pchart(fig, 480)
        st.markdown("""
- **`Contract` is by far the most important predictor**, followed by `tenure`, `TotalCharges`, `InternetService`,
  `OnlineSecurity` and `TechSupport`.
- Permutation importance splits credit among correlated features (`tenure`, `TotalCharges`, `MonthlyCharges`), so each
  understates the combined importance of tenure/billing.
- **Direction (Logistic Regression):** fiber-optic internet, month-to-month contract, streaming services and paperless billing raise risk;
  longer tenure, DSL, two-year contracts and no internet service lower it.
- ⚠️ Do **not** interpret the `MonthlyCharges` and `TotalCharges` coefficients in isolation — they are collinearity artifacts.""")

    with t4:
        st.markdown("Enter a customer profile to score churn risk with any of the trained models.")
        for k_, v_ in PRESETS["High-risk example"].items():
            st.session_state.setdefault(f"p_{k_}", v_)

        def _apply_preset():
            ch = st.session_state["preset_choice"]
            if ch in PRESETS:
                for k2, v2 in PRESETS[ch].items():
                    st.session_state[f"p_{k2}"] = v2

        top_a, top_b, top_c = st.columns(3)
        top_a.selectbox("Load an example", ["—", *PRESETS], key="preset_choice", on_change=_apply_preset)
        pm = top_b.selectbox("Model", list(res.index), index=list(res.index).index(best_cv), key="pred_model")
        thr = top_c.slider("Decision threshold", .1, .9, .5, .05,
                           help="The notebook evaluates all models at 0.5; change it to explore the recall/precision trade-off.")

        opts = {c_: sorted(df[c_].unique()) for c_ in CAT_COLS}
        v = {}
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Profile**")
            v["gender"] = st.selectbox("Gender", opts["gender"], key="p_gender")
            v["SeniorCitizen"] = st.selectbox("Senior citizen", opts["SeniorCitizen"], key="p_SeniorCitizen")
            v["Partner"] = st.selectbox("Partner", opts["Partner"], key="p_Partner")
            v["Dependents"] = st.selectbox("Dependents", opts["Dependents"], key="p_Dependents")
            v["tenure"] = st.slider("Tenure (months)", 0, 72, key="p_tenure")
        with c2:
            st.markdown("**Services**")
            v["PhoneService"] = st.selectbox("Phone service", opts["PhoneService"], key="p_PhoneService")
            if v["PhoneService"] == "Yes":
                v["MultipleLines"] = st.selectbox("Multiple lines", ["No", "Yes"], key="p_MultipleLines")
            else:
                v["MultipleLines"] = "No phone service"
                st.caption("Multiple lines: not applicable (no phone service)")
            v["InternetService"] = st.selectbox("Internet service", opts["InternetService"], key="p_InternetService")
            for sc in SERVICE_COLS:
                if v["InternetService"] == "No":
                    v[sc] = "No internet service"
                else:
                    v[sc] = st.selectbox(sc, ["No", "Yes"], key=f"p_{sc}")
            if v["InternetService"] == "No":
                st.caption("Internet add-ons: not applicable (no internet service)")
        with c3:
            st.markdown("**Contract & billing**")
            v["Contract"] = st.selectbox("Contract", opts["Contract"], key="p_Contract")
            v["PaperlessBilling"] = st.selectbox("Paperless billing", opts["PaperlessBilling"], key="p_PaperlessBilling")
            v["PaymentMethod"] = st.selectbox("Payment method", opts["PaymentMethod"], key="p_PaymentMethod")
            v["MonthlyCharges"] = st.number_input("Monthly charges ($)", 18.0, 125.0, step=0.5, key="p_MonthlyCharges")
            auto_tc = st.checkbox("Estimate TotalCharges = tenure × monthly charges", True)
            v["TotalCharges"] = (v["tenure"] * v["MonthlyCharges"] if auto_tc else
                                 st.number_input("Total charges ($)", 0.0, 9000.0, 1000.0, step=50.0))

        row = pd.DataFrame([v])[B["X_train"].columns]
        proba = float(B["fitted"][pm].predict_proba(row)[0, 1])
        is_churn = proba >= thr
        st.markdown("---")
        a, b = st.columns([1, 1.3])
        with a:
            fig = go.Figure(go.Indicator(
                mode="gauge+number", value=proba * 100, number={"suffix": "%"},
                title={"text": f"Churn probability — {pm}"},
                gauge={"axis": {"range": [0, 100]}, "bar": {"color": RED if is_churn else BLUE},
                       "steps": [{"range": [0, thr * 100], "color": "rgba(76,114,176,.20)"},
                                 {"range": [thr * 100, 100], "color": "rgba(196,78,82,.20)"}],
                       "threshold": {"line": {"color": GREY, "width": 4}, "value": thr * 100}}))
            pchart(fig, 320)
            (st.error if is_churn else st.success)(
                f"**{'Likely to churn' if is_churn else 'Likely to stay'}** at threshold {thr:.2f}")
        with b:
            allp = {n_: float(B["fitted"][n_].predict_proba(row)[0, 1]) for n_ in res.index}
            fig = go.Figure(go.Bar(x=list(allp.values()), y=list(allp.keys()), orientation="h",
                                   marker_color=[RED if p_ >= thr else BLUE for p_ in allp.values()],
                                   text=[f"{p_:.1%}" for p_ in allp.values()], textposition="outside"))
            fig.add_vline(x=thr, line_dash="dash", line_color=GREY)
            fig.update_layout(title="All models", xaxis_range=[0, 1.1], xaxis_title="Churn probability")
            pchart(fig, 240)
            S = run_segmentation(df)
            xrow = S["scaler"].transform(build_features(row, S["feat_columns"]))
            sid = S["id_map"][int(S["km"].predict(xrow)[0])]
            sp = S["profile"].loc[sid]
            st.info(f"**Closest segment:** {sid} · {S['names'][sid]} — historical churn rate in this segment: "
                    f"**{sp['churn_rate_%']:.1f}%**")
        st.caption("Descriptive tool built on the notebook's models; probabilities are not calibrated "
                   "(class-weighted models over-estimate raw risk) and the segment is shown for context only.")

# ========================================================================================
# 6. BUSINESS INSIGHTS
# ========================================================================================
else:
    banner("Business Insights & Recommendations", "What drives churn, where the money is lost, and what to do")
    S = run_segmentation(df)
    prof, names, K = S["profile"], S["names"], S["best_k"]
    rev_share = df.loc[df.churn == 1, "MonthlyCharges"].sum() / df["MonthlyCharges"].sum() * 100
    rate = lambda col, val: df.loc[df[col] == val, "churn"].mean() * 100
    tg = df.assign(g=pd.cut(df.tenure, [-1, 12, 24, 48, 72], labels=["0-12", "13-24", "25-48", "49-72"]))
    tg = tg.groupby("g", observed=True)["churn"].mean() * 100
    worst = prof["churn_rate_%"].idxmax()

    c = st.columns(4)
    kpi(c[0], "Churn rate", pct(OVERALL), f"{int(df.churn.sum()):,} of {len(df):,} customers")
    kpi(c[1], "Revenue held by churners", pct(rev_share), "Share of monthly recurring revenue")
    kpi(c[2], "Month-to-month churn", pct(rate("Contract", "Month-to-month")),
        f"One year {rate('Contract', 'One year'):.1f}% · Two year {rate('Contract', 'Two year'):.1f}%")
    kpi(c[3], "First-year churn", pct(tg["0-12"]), f"After year four: {tg['49-72']:.1f}%")

    st.subheader("Key findings")
    st.markdown(f"""
1. **Churn is concentrated in a clear profile:** new, month-to-month, fiber-optic customers without protection/support add-ons,
   paying by electronic check. Contract type and tenure dominate both the statistical tests and the models.
   Fiber optic churns at **{rate('InternetService', 'Fiber optic'):.1f}%** (DSL {rate('InternetService', 'DSL'):.1f}%,
   no internet {rate('InternetService', 'No'):.1f}%); electronic check at **{rate('PaymentMethod', 'Electronic check'):.1f}%**.
2. **Churn costs more than its headcount suggests:** {OVERALL:.1f}% of customers but **{rev_share:.1f}%** of monthly recurring revenue
   — and the at-risk segment (cluster {worst}) alone represents **{S['lost'].loc[worst, 'share_of_lost_monthly_revenue_%']:.0f}%** of lost monthly revenue.
3. **Add-ons and churn:** customers without tech support churn at **{rate('TechSupport', 'No'):.1f}%** vs **{rate('TechSupport', 'Yes'):.1f}%** with it
   (online security: {rate('OnlineSecurity', 'No'):.1f}% vs {rate('OnlineSecurity', 'Yes'):.1f}%). This is an *association*:
   add-on customers may also be more engaged to begin with, so test before assuming causality.
""")

    a, b = st.columns(2)
    with a:
        order = list(prof.index)
        fig = px.scatter(x=prof["share_%"], y=prof["churn_rate_%"], size=S["lost"]["share_of_lost_monthly_revenue_%"].values + 3,
                         color=[f"{i} · {names[i]}" for i in order], color_discrete_sequence=SEG_PALETTE,
                         size_max=55, labels=dict(x="Share of customers (%)", y="Churn rate (%)"),
                         title="Segment priority map (bubble = share of lost revenue)")
        fig.add_hline(y=OVERALL, line_dash="dash", line_color=GREY)
        pchart(fig, 420)
    with b:
        d = tg.reset_index()
        d.columns = ["Tenure (months)", "Churn rate (%)"]
        fig = px.bar(d, x="Tenure (months)", y="Churn rate (%)", text=d["Churn rate (%)"].map("{:.1f}%".format),
                     title="Churn by lifecycle stage", color_discrete_sequence=[BLUE])
        fig.update_traces(textposition="outside")
        fig.update_layout(yaxis_range=[0, d["Churn rate (%)"].max() * 1.2])
        pchart(fig, 420)

    st.subheader("Recommendations by segment")
    if K == 5:
        rec = pd.DataFrame([{"Segment": f"{i} · {names[i]}", "Priority": SEG_RECO[i][0],
                             "Churn %": round(prof.loc[i, 'churn_rate_%'], 1),
                             "Share of lost revenue %": round(S["lost"].loc[i, "share_of_lost_monthly_revenue_%"], 1),
                             "Suggested actions": SEG_RECO[i][1]} for i in [2, 3, 0, 1, 4]])
        dframe(rec, column_config={
            "Churn %": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
            "Share of lost revenue %": st.column_config.ProgressColumn(format="%.1f%%", min_value=0, max_value=100),
            "Suggested actions": st.column_config.TextColumn(width="large")})
    else:
        st.info("Segment-specific recommendations are defined for the notebook's k = 5 solution.")

    st.subheader("Cross-cutting actions")
    st.markdown(f"""
- **First-year programme:** customers in their first 12 months churn at **{tg['0-12']:.1f}%** — welcome calls, onboarding checks
  and early offers at months 2–6 target the highest-risk window.
- **Use the model for targeting:** score customers with the Random Forest (or Logistic Regression, nearly as accurate and easier to
  explain) and prioritise outreach for high-score customers on month-to-month contracts. Choose the score cut-off using the real cost of an
  offer versus the lifetime value of a retained customer (try the threshold slider in *Churn Prediction*).
- **Measure impact with A/B tests** before scaling any offer — the analysis shows associations, not causal effects.
""")
    st.subheader("Limitations")
    st.markdown("""
- Single snapshot: no churn dates, support interactions, price changes, satisfaction or competitor data, so timing and root causes cannot be established.
- No cost or customer-lifetime-value data, so recommendations are not ROI-ranked.
- Segments are moderately separated (silhouette ≈ 0.25) — use them as working personas, not hard boundaries; model metrics come from one test split.
""")
