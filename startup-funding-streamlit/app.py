from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

st.set_page_config(page_title="Startup Funding and Exit Analysis", layout="wide")
TEAL, AMBER, NAVY = "#0E9AA7", "#F4A259", "#10243E"
DATA = Path(__file__).resolve().parent / "data"   # works from any working directory


@st.cache_data
def load():
    rounds = pd.read_csv(DATA / "rounds_slim.csv")
    feat = pd.read_csv(DATA / "company_features_slim.csv")
    return rounds, feat


rounds, feat = load()


def money(v):
    return f"${v/1e9:,.1f}B" if v >= 1e9 else f"${v/1e6:,.1f}M"


st.sidebar.title("Startup Funding and Exit Analysis")
page = st.sidebar.radio("Page", ["Overview", "Funding landscape", "Exit analysis", "Exit estimator", "Model results", "Data quality"])
st.sidebar.caption("Crunchbase snapshot, about 2013. Patterns from that period, not today's market.")

# ------------------------------------------------------------------ Overview
if page == "Overview":
    st.title("Startup Funding and Exit Analysis")
    st.write("Where does capital go, how do companies progress through funding rounds, and what happens to them in the end?")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Funded companies", f"{len(feat):,}")
    c2.metric("Funding rounds (clean)", f"{len(rounds):,}")
    c3.metric("Exit rate, funded companies", f"{100 * feat.is_exit.mean():.1f}%")
    c4.metric("Exit rate, all 196,553 companies", "5.4%")
    st.subheader("Three questions")
    st.markdown("1. **Where does capital go?** See *Funding landscape*.\n2. **How do companies progress, and what outcomes follow?** See *Exit analysis*.\n3. **Can funding data predict an exit?** See *Exit estimator* and *Model results*.")
    st.info("Exit means a company was acquired or went public. We report associations, not causes.")

# ------------------------------------------------------------------ Funding landscape
elif page == "Funding landscape":
    st.title("Funding landscape")
    sectors = sorted(rounds.sector.dropna().unique())
    countries = sorted(rounds.country.dropna().unique())
    with st.sidebar:
        st.header("Filters")
        ysel = st.slider("Funded year", 1999, 2013, (2000, 2013))
        ssel = st.multiselect("Sector", sectors)
        csel = st.multiselect("Country", countries)
    d = rounds[(rounds.year >= ysel[0]) & (rounds.year <= ysel[1])]
    if ssel:
        d = d[d.sector.isin(ssel)]
    if csel:
        d = d[d.country.isin(csel)]
    k = d.dropna(subset=["raised_amount_usd"])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total funding", money(k.raised_amount_usd.sum()))
    c2.metric("Funded companies", f"{d.company_id.nunique():,}")
    c3.metric("Rounds", f"{len(d):,}")
    c4.metric("Median round", money(k.raised_amount_usd.median()) if len(k) else "n/a")
    if len(d) == 0:
        st.warning("No rounds match the filters.")
    else:
        left, right = st.columns(2)
        s = k.dropna(subset=["sector"]).groupby("sector").raised_amount_usd.sum().nlargest(10).div(1e9).sort_values()
        left.plotly_chart(px.bar(s, orientation="h", labels={"value": "USD billion", "sector": ""}, title="Funding by sector (top 10)", color_discrete_sequence=[TEAL]).update_layout(showlegend=False), width="stretch")
        c = k.dropna(subset=["country"]).groupby("country").raised_amount_usd.sum().nlargest(10).div(1e9).sort_values()
        right.plotly_chart(px.bar(c, orientation="h", labels={"value": "USD billion", "country": ""}, title="Funding by country (top 10)", color_discrete_sequence=[TEAL]).update_layout(showlegend=False), width="stretch")
        left, right = st.columns(2)
        y = k.groupby("year").raised_amount_usd.sum().div(1e9)
        left.plotly_chart(px.line(y, markers=True, labels={"value": "USD billion", "year": "Year"}, title="Recorded funding by year", color_discrete_sequence=[TEAL]).update_layout(showlegend=False), width="stretch")
        order = ["angel", "venture", "series-a", "series-b", "series-c+", "private-equity", "other", "crowdfunding", "post-ipo"]
        m = k.groupby("funding_round_type").raised_amount_usd.median().div(1e6).reindex([o for o in order if o in set(k.funding_round_type)])
        right.plotly_chart(px.bar(m, labels={"value": "USD million", "funding_round_type": ""}, title="Median round size by round type", color_discrete_sequence=[TEAL]).update_layout(showlegend=False), width="stretch")
        unk = 100 * d.raised_amount_usd.isna().mean()
        st.caption(f"Key risk: {unk:.1f}% of the selected rounds have an unknown amount, and 55% of companies in the full data have no country.")

# ------------------------------------------------------------------ Exit analysis
elif page == "Exit analysis":
    st.title("Exit analysis (funded companies)")
    sectors = sorted(feat.category_code.dropna().unique())
    countries = sorted(feat.country_code.dropna().unique())
    with st.sidebar:
        st.header("Filters")
        ysel = st.slider("First funding year", 2000, 2013, (2005, 2010))
        ssel = st.multiselect("Sector", sectors)
        csel = st.multiselect("Country", countries)
        min_n = st.slider("Minimum companies per group", 20, 500, 150, step=10)
    d = feat[(feat.first_round_year >= ysel[0]) & (feat.first_round_year <= ysel[1])]
    if ssel:
        d = d[d.category_code.isin(ssel)]
    if csel:
        d = d[d.country_code.isin(csel)]
    c1, c2, c3 = st.columns(3)
    c1.metric("Companies", f"{len(d):,}")
    c2.metric("Exits (acquired or IPO)", f"{int(d.is_exit.sum()):,}")
    c3.metric("Exit rate", f"{100 * d.is_exit.mean():.1f}%" if len(d) else "n/a")
    if len(d) == 0:
        st.warning("No companies match the filters.")
    else:
        def rate(col):
            g = d.dropna(subset=[col]).groupby(col).is_exit.agg(["size", "mean"])
            g = g[g["size"] >= min_n].sort_values("mean", ascending=False).head(12)
            return (g["mean"] * 100).round(1).sort_values()
        left, right = st.columns(2)
        s = rate("category_code")
        left.plotly_chart(px.bar(s, orientation="h", labels={"value": "Exit rate (%)", "category_code": ""}, title="Exit rate by sector", color_discrete_sequence=[AMBER]).update_layout(showlegend=False), width="stretch")
        c = rate("country_code")
        right.plotly_chart(px.bar(c, orientation="h", labels={"value": "Exit rate (%)", "country_code": ""}, title="Exit rate by country", color_discrete_sequence=[AMBER]).update_layout(showlegend=False), width="stretch")
        left, right = st.columns(2)
        rb = pd.cut(d.n_rounds, [0, 1, 2, 3, 100], labels=["1", "2", "3", "4+"])
        r = (d.groupby(rb, observed=True).is_exit.mean() * 100).round(1)
        left.plotly_chart(px.bar(r, labels={"value": "Exit rate (%)", "n_rounds": "Number of rounds"}, title="Exit rate by number of rounds", color_discrete_sequence=[AMBER]).update_layout(showlegend=False), width="stretch")
        tb = pd.cut(d.total_raised_usd.fillna(0), [-1, 0, 1e6, 1e7, 1e8, 1e12], labels=["unknown", "<1M", "1-10M", "10-100M", "100M+"])
        t = (d.groupby(tb, observed=True).is_exit.mean() * 100).round(1)
        right.plotly_chart(px.bar(t, labels={"value": "Exit rate (%)", "total_raised_usd": "Total raised"}, title="Exit rate by total raised", color_discrete_sequence=[AMBER]).update_layout(showlegend=False), width="stretch")
        st.caption("Later funding years had less time to exit, so exit rates fall for recent cohorts. Compare groups within the same year range.")

# ------------------------------------------------------------------ Exit estimator
elif page == "Exit estimator":
    st.title("Exit estimator (illustrative)")
    st.write("A simple logistic regression trained on funded companies whose first round was in 2005 to 2010. It gives a relative score, not a probability, and is not investment advice.")
    pop = feat[(feat.first_round_year >= 2005) & (feat.first_round_year <= 2010)].copy()
    top_s = pop.category_code.value_counts().head(15).index
    top_c = pop.country_code.value_counts().head(8).index
    pop["sector"] = np.where(pop.category_code.isna(), "unknown", np.where(pop.category_code.isin(top_s), pop.category_code, "other"))
    pop["country"] = np.where(pop.country_code.isna(), "unknown", np.where(pop.country_code.isin(top_c), pop.country_code, "other"))
    pop["first_round_type"] = pop.first_round_type.fillna("unknown")
    pop["log_total"] = np.log10(pop.total_raised_usd.fillna(0) + 1)
    pop["log_first"] = np.log10(pop.first_round_usd.fillna(0) + 1)
    num, cat = ["n_rounds", "log_total", "log_first", "avg_participants"], ["sector", "country", "first_round_type"]

    @st.cache_resource
    def train(df):
        pre = ColumnTransformer([("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), num),
                                 ("c", OneHotEncoder(handle_unknown="ignore"), cat)])
        mdl = Pipeline([("pre", pre), ("m", LogisticRegression(class_weight="balanced", max_iter=2000, C=0.5))])
        mdl.fit(df[num + cat], df.is_exit)
        return mdl, mdl.predict_proba(df[num + cat])[:, 1]

    mdl, base_scores = train(pop)
    sectors = sorted(pop.sector.unique())
    countries = sorted(pop.country.unique())
    types = sorted(pop.first_round_type.unique())
    c1, c2, c3 = st.columns(3)
    sector = c1.selectbox("Sector", sectors, index=sectors.index("software") if "software" in sectors else 0)
    country = c2.selectbox("Country", countries, index=countries.index("USA") if "USA" in countries else 0)
    ftype = c3.selectbox("First round type", types, index=types.index("series-a") if "series-a" in types else 0)
    c1, c2, c3 = st.columns(3)
    n_rounds = c1.slider("Number of rounds", 1, 8, 2)
    total = c2.number_input("Total raised (USD)", 0, 2_000_000_000, 5_000_000, step=500_000)
    first = c3.number_input("First round size (USD)", 0, 500_000_000, 1_000_000, step=250_000)
    x = pd.DataFrame([{"n_rounds": n_rounds, "log_total": np.log10(total + 1), "log_first": np.log10(first + 1),
                       "avg_participants": np.nan, "sector": sector, "country": country, "first_round_type": ftype}])
    score = mdl.predict_proba(x)[:, 1][0]
    pct = 100 * (base_scores < score).mean()
    a, b = st.columns(2)
    a.metric("Relative exit score", f"{100 * score:.0f} / 100")
    b.metric("Higher than", f"{pct:.0f}% of funded companies in the 2005 to 2010 sample")
    st.warning("Model strength is modest (ROC-AUC about 0.68 on a time-aware test). Use it to compare profiles, not to predict a single company.")

# ------------------------------------------------------------------ Model results
elif page == "Model results":
    st.title("Model results")
    st.subheader("Exit classification (time-aware split: train 2005 to 2008, test 2009 to 2010)")
    st.dataframe(pd.read_csv(DATA / "exit_model_metrics.csv"), width="stretch", hide_index=True)
    fi = pd.read_csv(DATA / "feature_importance.csv").sort_values("importance")
    st.plotly_chart(px.bar(fi, x="importance", y="feature", orientation="h", title="Top features (random forest, permutation importance)", color_discrete_sequence=[TEAL]), width="stretch")
    st.subheader("Funding regression (log10 of total raised)")
    st.dataframe(pd.read_csv(DATA / "regression_metrics.csv"), width="stretch", hide_index=True)
    st.markdown("**How to read this**\n- Exit is rare (about 5% of all companies), so we judge models on ROC-AUC, precision and recall, not accuracy.\n- ROC-AUC about 0.68 beats the sector baseline (0.54) but is modest: funding data alone has limited power to predict exits.\n- The regression explains about 74% of the variation, but the first round is part of the total, so part of that is mechanical.\n- Status, closed date, milestones and post-IPO rounds are excluded to avoid leakage.")

# ------------------------------------------------------------------ Data quality
else:
    st.title("Data quality and cleaning")
    st.write("The data was audited with 65 checks in Snowflake and SQL Server. Cleaning is done in views, so the raw data is never changed.")
    audit = pd.DataFrame([
        ["Companies with no country", "55.2%", "Keep as unknown, report coverage"],
        ["Companies with no sector", "37.3%", "Keep as unknown, report coverage"],
        ["Funding total 0 although rounds exist", "3,833 companies", "Set to unknown"],
        ["Rounds of unknown companies", "302", "Excluded"],
        ["Duplicate rounds", "110", "Removed (first kept)"],
        ["Rounds with unknown amount", "5,912", "Amount set to unknown"],
        ["Rounds dated before founding", "1,809", "Kept and flagged"],
        ["Acquisitions with no price", "72.8%", "Price kept only if USD and below $100B"],
        ["Acquisition price of $2.6 trillion", "1", "Flagged as outlier, price removed"],
        ["Unknown targets, self-deals, duplicate deals", "61", "Excluded"],
    ], columns=["Finding", "Scale", "Cleaning rule"])
    st.dataframe(audit, width="stretch", hide_index=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Audit checks matched", "65 / 65")
    c2.metric("Cleaning checks matched", "16 / 16")
    c3.metric("Companies kept", "196,553")
