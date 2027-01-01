from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


DATA_PATH = Path(__file__).resolve().parent / "marketing_campaign.csv"
FEATURES = [
    "Income", "Age", "Total_Children", "Total_Spending", "Total_Purchases",
    "Total_Accepted_Cmp", "CVR", "Recency", "Tenure_Days", "NumWebVisitsMonth",
]


st.set_page_config(page_title="Persona Intelligence", page_icon="P", layout="wide")
st.markdown("""
<style>
[data-testid="stSidebar"]{background:#17162b;color:white}
[data-testid="stSidebar"] *{color:#d9d8e8}
.main .block-container{padding-top:1.4rem;max-width:1450px}
h1,h2,h3{font-family:'Arial',sans-serif}
.hero{padding:30px;border-radius:22px;background:linear-gradient(120deg,#17162b,#5746d5);color:white;margin-bottom:20px}
.hero h1{color:white;margin:0;font-size:38px}.hero p{color:#d8d5ec;font-size:17px}
.kpi{background:white;border:1px solid #e8e8ef;border-radius:14px;padding:18px;box-shadow:0 4px 18px #2222;}
.kpi b{display:block;font-size:26px;margin-top:7px}
.persona{padding:5px 9px;border-radius:20px;background:#ece9ff;color:#6255d2;font-weight:700;font-size:12px}
.rec{background:white;border:1px solid #e8e8ef;border-radius:14px;padding:18px;margin-bottom:14px}
.stAlert{border-radius:12px}
</style>
""", unsafe_allow_html=True)


def read_csv_auto(path):
    for separator in ("\t", ",", ";"):
        try:
            frame = pd.read_csv(path, sep=separator)
            if len(frame.columns) > 1:
                return frame
        except Exception:
            pass
    raise ValueError("Unable to read CSV with tab, comma, or semicolon separator.")


@st.cache_data
def load_clean_data():
    data = read_csv_auto(DATA_PATH).copy()
    data["Income"] = data["Income"].fillna(data["Income"].median())
    data = data.drop_duplicates()
    data["Dt_Customer"] = pd.to_datetime(data["Dt_Customer"], dayfirst=True, errors="coerce")
    data = data[(data["Year_Birth"] >= 1930) & (data["Income"] < 200000)].copy()
    latest = data["Dt_Customer"].max()
    data["Tenure_Days"] = (latest - data["Dt_Customer"]).dt.days
    data["Age"] = latest.year - data["Year_Birth"]
    data["Age_Group"] = pd.cut(data["Age"], [17, 30, 45, 60, 120],
                               labels=["18-30", "31-45", "46-60", "60+"],).astype(str)
    data["Total_Children"] = data["Kidhome"] + data["Teenhome"]
    spending = ["MntWines", "MntFruits", "MntMeatProducts",
                "MntFishProducts", "MntSweetProducts", "MntGoldProds"]
    data["Total_Spending"] = data[spending].sum(axis=1)
    data["Total_Purchases"] = data["NumWebPurchases"] + data["NumCatalogPurchases"] + data["NumStorePurchases"]
    campaigns = [f"AcceptedCmp{i}" for i in range(1, 6)] + ["Response"]
    data["Total_Accepted_Cmp"] = data[campaigns].sum(axis=1)
    data["CVR"] = np.where(data["NumWebVisitsMonth"].fillna(0) > 0,
                           data["NumWebPurchases"] / data["NumWebVisitsMonth"].replace(0, np.nan), 0)
    data["CVR"] = data["CVR"].fillna(0)
    data["Education"] = data["Education"].fillna("Unknown")
    data["Marital_Status"] = data["Marital_Status"].fillna("Unknown")
    data["Dt_Customer"] = data["Dt_Customer"].fillna(latest)
    data["Tenure_Days"] = data["Tenure_Days"].fillna(0)
    return data


@st.cache_data
def quality_counts():
    raw = read_csv_auto(DATA_PATH)
    dedup = raw.drop_duplicates()
    outliers = ((dedup["Year_Birth"] < 1930) | (dedup["Income"] >= 200000)).sum()
    return len(raw), int(raw["Income"].isna().sum()), len(raw) - len(dedup), int(outliers)


def cluster_data(data, k):
    frame = data[FEATURES].replace([np.inf, -np.inf], np.nan).fillna(0)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(frame)
    coordinates = PCA(n_components=2, random_state=42).fit_transform(scaled)
    model = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = model.fit_predict(scaled)
    result = data.copy()
    result["Cluster"] = labels
    result["PCA1"], result["PCA2"] = coordinates[:, 0], coordinates[:, 1]
    silhouette = silhouette_score(scaled, labels)
    return result, scaler, model, silhouette


def persona_name(row):
    income, spending = row["Avg_Income"], row["Avg_Spending"]
    if income >= 65000 and spending >= 900:
        return "High-Value Champions"
    if income >= 45000 and spending >= 500:
        return "Steady Mid-Tier"
    if spending < 250:
        return "Budget-Conscious"
    return "Low-Activity / At-Risk"


def build_profiles(data):
    grouped = data.groupby("Cluster").agg(
        Customer_Count=("ID", "count"), Avg_Income=("Income", "mean"),
        Avg_Spending=("Total_Spending", "mean"), Avg_Purchases=("Total_Purchases", "mean"),
        Avg_Recency=("Recency", "mean"), Avg_Web_Visits=("NumWebVisitsMonth", "mean"),
        Avg_CVR=("CVR", "mean"), Avg_Acceptance=("Total_Accepted_Cmp", "mean"),
    ).reset_index()
    grouped["Share"] = grouped["Customer_Count"] / len(data) * 100
    grouped["Persona"] = grouped.apply(persona_name, axis=1)
    return grouped


def recommendation(row):
    if row["Persona"] == "High-Value Champions":
        return "Catalog + email", "Premium bundles and early access", \
            f"High average income (${row['Avg_Income']:,.0f}) and spending (${row['Avg_Spending']:,.0f}) support premium cross-selling."
    if row["Persona"] == "Steady Mid-Tier":
        return "Web + email", "Tiered rewards and category bundles", \
            f"Mid-tier spending (${row['Avg_Spending']:,.0f}) and healthy purchase frequency favor value-led web campaigns."
    if row["Persona"] == "Budget-Conscious":
        return "Email + web", "Discounts, free shipping, and small bundles", \
            f"Low average spending (${row['Avg_Spending']:,.0f}) suggests price sensitivity and low-risk trial offers."
    return "Re-engagement email", "Win-back incentive and personalized recommendations", \
        f"Low activity with {row['Avg_Recency']:.0f} days average recency indicates re-engagement needs."


data = load_clean_data()
raw_count, missing_income, duplicates, outliers = quality_counts()
cleaned_count = len(data)

with st.sidebar:
    st.markdown("## PersonaIQ")
    page = st.radio("Navigation", ["Overview & KPIs", "Exploratory Data Analysis",
                                   "Clustering Analysis", "Customer Personality Profiles",
                                   "Recommendations & Predictor"])
    st.markdown("---")
    st.markdown("### Global filters")
    education = st.multiselect("Education", sorted(data["Education"].unique()))
    marital = st.multiselect("Marital Status", sorted(data["Marital_Status"].unique()))
    age_group = st.multiselect("Age Group", ["18-30", "31-45", "46-60", "60+"])
    k = st.slider("Clusters (k)", 2, 7, 4)

filtered = data.copy()
if education:
    filtered = filtered[filtered["Education"].isin(education)]
if marital:
    filtered = filtered[filtered["Marital_Status"].isin(marital)]
if age_group:
    filtered = filtered[filtered["Age_Group"].isin(age_group)]

clustered, scaler, kmeans, silhouette = cluster_data(filtered, k)
profiles = build_profiles(clustered)

if page == "Overview & KPIs":
    st.markdown('<div class="hero"><h1>Turn customer behavior into clear action.</h1><p>Explore income, spending, campaigns, channels, and K-Means personas from one intelligent workspace.</p></div>', unsafe_allow_html=True)
    c1, c2, c3, c4, c5 = st.columns(5)
    cards = [
        ("Total Customers", f"{len(filtered):,}", "Cleaned records"),
        ("Average Income", f"${filtered['Income'].mean():,.2f}", "Per customer"),
        ("Average Spending", f"${filtered['Total_Spending'].mean():,.2f}", "Per customer"),
        ("Average CVR", f"{filtered['CVR'].mean()*100:.1f}%", "Web purchase / visits"),
        ("Silhouette Score", f"{silhouette:.4f}", "Cluster separation"),
    ]
    for col, (label, value, note) in zip([c1,c2,c3,c4,c5], cards):
        col.markdown(f'<div class="kpi">{label}<b>{value}</b><small>{note}</small></div>', unsafe_allow_html=True)
    st.markdown("### Customer data preview")
    st.dataframe(filtered[["ID","Education","Marital_Status","Income","Age","Total_Spending",
                            "Total_Purchases","CVR","Dt_Customer"]].head(100), use_container_width=True)
    st.markdown("### Dataset quality")
    st.info(f"Project goal: identify customer personas and recommend targeted campaigns. "
            f"From {raw_count:,} raw rows, {missing_income:,} missing Income values were filled with the median, "
            f"{duplicates:,} duplicates were removed, and {outliers:,} outliers were removed "
            "(Year_Birth < 1930 or Income >= 200000). "
            f"{cleaned_count:,} cleaned records remain after date parsing and feature engineering.")

elif page == "Exploratory Data Analysis":
    st.title("Exploratory Data Analysis")
    left, right = st.columns(2)
    left.subheader("Income vs. Total Spending")
    left.scatter_chart(filtered, x="Income", y="Total_Spending", color="#6c5ce7")
    right.subheader("CVR vs. Income")
    right.scatter_chart(filtered, x="Income", y="CVR", color="#22b8a7")
    st.subheader("Key feature correlation")
    key = ["Income","Age","Total_Spending","Total_Purchases","CVR","Recency","Total_Accepted_Cmp"]
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(filtered[key].corr(), annot=True, fmt=".2f", cmap="Purples", ax=ax)
    st.pyplot(fig)
    c1, c2 = st.columns(2)
    product = filtered[["MntWines","MntFruits","MntMeatProducts","MntFishProducts","MntSweetProducts","MntGoldProds"]].sum()
    product.index = ["Wines","Fruits","Meat","Fish","Sweets","Gold"]
    c1.subheader("Spending by Product")
    c1.bar_chart(product)
    channel = filtered[["NumWebPurchases","NumCatalogPurchases","NumStorePurchases"]].sum()
    channel.index = ["Web","Catalog","Store"]
    c2.subheader("Purchases by Channel")
    c2.bar_chart(channel)

elif page == "Clustering Analysis":
    st.title("K-Means & PCA Clustering")
    st.subheader("PCA 2D Cluster Scatter")
    st.scatter_chart(clustered, x="PCA1", y="PCA2", color="Cluster")
    frame = filtered[FEATURES].replace([np.inf,-np.inf],np.nan).fillna(0)
    scaled = StandardScaler().fit_transform(frame)
    metrics = []
    for candidate in range(2, 8):
        model = KMeans(n_clusters=candidate, random_state=42, n_init=20).fit(scaled)
        metrics.append([candidate, model.inertia_, silhouette_score(scaled, model.labels_)])
    metric_df = pd.DataFrame(metrics, columns=["k","Inertia","Silhouette"])
    c1, c2 = st.columns(2)
    c1.subheader("Elbow Method")
    c1.line_chart(metric_df, x="k", y="Inertia")
    c2.subheader("Silhouette Score")
    c2.line_chart(metric_df, x="k", y="Silhouette")

elif page == "Customer Personality Profiles":
    st.title("Customer Personality Profiles")
    display = profiles[["Cluster","Persona","Customer_Count","Share","Avg_Income","Avg_Spending",
                        "Avg_Purchases","Avg_Recency","Avg_Web_Visits","Avg_CVR"]].copy()
    display["Share"] = display["Share"].round(1).astype(str) + "%"
    st.dataframe(display, use_container_width=True)
    c1, c2 = st.columns(2)
    c1.subheader("Income vs. Spending by Cluster")
    c1.scatter_chart(clustered, x="Income", y="Total_Spending", color="Cluster")
    c2.subheader("Campaign Acceptance & Web Visits")
    c2.bar_chart(profiles, x="Cluster", y=["Avg_Acceptance","Avg_Web_Visits"])

else:
    st.title("Recommendations & Segment Predictor")
    for _, row in profiles.iterrows():
        channel, offer, why = recommendation(row)
        st.markdown(f'<div class="rec"><span class="persona">{row["Persona"]}</span>'
                    f'<h3>Cluster {int(row["Cluster"])} · {row["Customer_Count"]:,} customers · {row["Share"]:.1f}%</h3>'
                    f'<b>Channel:</b> {channel}<br><b>Offer:</b> {offer}<br><b>Why:</b> {why}</div>',
                    unsafe_allow_html=True)
    st.markdown("### Predict Customer Segment")
    with st.form("predict"):
        c1,c2,c3,c4,c5 = st.columns(5)
        income = c1.number_input("Income", 0.0, 300000.0, 60000.0)
        spending = c2.number_input("Total Spending", 0.0, 5000.0, 800.0)
        purchases = c3.number_input("Total Purchases", 0, 100, 15)
        children = c4.number_input("Total Children", 0, 10, 1)
        age = c5.number_input("Age", 18, 100, 45)
        c1,c2,c3,c4,c5 = st.columns(5)
        recency = c1.number_input("Recency", 0, 100, 30)
        tenure = c2.number_input("Tenure Days", 0, 5000, 500)
        cvr = c3.number_input("CVR", 0.0, 10.0, .35)
        accepted = c4.number_input("Accepted Campaigns", 0, 10, 1)
        visits = c5.number_input("Web Visits", 0, 100, 5)
        submit = st.form_submit_button("Predict segment", use_container_width=True)
    if submit:
        values = [income, age, children, spending, purchases, accepted, cvr, recency, tenure, visits]
        scaled = scaler.transform(pd.DataFrame([values], columns=FEATURES))
        cluster = int(kmeans.predict(scaled)[0])
        row = profiles[profiles["Cluster"] == cluster].iloc[0]
        channel, offer, _ = recommendation(row)
        st.success(f"Cluster {cluster} · {row['Persona']} — Recommended action: {offer} via {channel}.")
