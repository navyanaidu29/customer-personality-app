from pathlib import Path
from functools import lru_cache

import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "marketing_campaign.csv"
app = Flask(__name__)


def read_csv_auto(path):
    for separator in ("\t", ",", ";"):
        try:
            frame = pd.read_csv(path, sep=separator)
            if len(frame.columns) > 1:
                return frame
        except Exception:
            pass
    raise ValueError("Unable to read marketing_campaign.csv with tab, comma, or semicolon separators.")


@lru_cache(maxsize=1)
def load_clean_data():
    data = read_csv_auto(DATA_PATH).copy()
    data["Income"] = data["Income"].fillna(data["Income"].median())
    data = data.drop_duplicates()
    data["Dt_Customer"] = pd.to_datetime(data["Dt_Customer"], dayfirst=True, errors="coerce")
    data = data[(data["Year_Birth"] >= 1930) & (data["Income"] < 200000)].copy()
    latest = data["Dt_Customer"].max()
    data["Tenure_Days"] = (latest - data["Dt_Customer"]).dt.days
    data["Age"] = latest.year - data["Year_Birth"]
    data["Age_Group"] = pd.cut(
        data["Age"],
        bins=[17, 30, 45, 60, 120],
        labels=["18-30", "31-45", "46-60", "60+"],
    ).astype(str)
    data["Total_Children"] = data["Kidhome"] + data["Teenhome"]
    spending_columns = [
        "MntWines", "MntFruits", "MntMeatProducts",
        "MntFishProducts", "MntSweetProducts", "MntGoldProds",
    ]
    data["Total_Spending"] = data[spending_columns].sum(axis=1)
    data["Total_Purchases"] = (
        data["NumWebPurchases"] + data["NumCatalogPurchases"] + data["NumStorePurchases"]
    )
    campaign_columns = [f"AcceptedCmp{i}" for i in range(1, 6)] + ["Response"]
    data["Total_Accepted_Cmp"] = data[campaign_columns].sum(axis=1)
    data["CVR"] = np.where(
        data["NumWebVisitsMonth"].fillna(0) > 0,
        data["NumWebPurchases"] / data["NumWebVisitsMonth"].replace(0, np.nan),
        0,
    )
    data["CVR"] = data["CVR"].fillna(0)
    data["Education"] = data["Education"].fillna("Unknown")
    data["Marital_Status"] = data["Marital_Status"].fillna("Unknown")
    data["Dt_Customer"] = data["Dt_Customer"].fillna(latest)
    data["Tenure_Days"] = data["Tenure_Days"].fillna(0)
    return data


def filter_data(data, education=None, marital=None, age_group=None):
    result = data
    if education:
        result = result[result["Education"].isin(education.split(","))]
    if marital:
        result = result[result["Marital_Status"].isin(marital.split(","))]
    if age_group:
        result = result[result["Age_Group"].isin(age_group.split(","))]
    return result.copy()


def cluster_data(data, k):
    features = [
        "Income", "Age", "Total_Children", "Total_Spending", "Total_Purchases",
        "Total_Accepted_Cmp", "CVR", "Recency", "Tenure_Days", "NumWebVisitsMonth",
    ]
    frame = data[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    scaler = StandardScaler()
    scaled = scaler.fit_transform(frame)
    pca = PCA(n_components=2, random_state=42)
    coordinates = pca.fit_transform(scaled)
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=20)
    labels = kmeans.fit_predict(scaled)
    silhouette = silhouette_score(scaled, labels) if len(set(labels)) > 1 else 0
    output = data.copy()
    output["Cluster"] = labels
    output["PCA1"] = coordinates[:, 0]
    output["PCA2"] = coordinates[:, 1]
    return output, scaler, pca, kmeans, silhouette, features


def persona_name(row):
    income, spending = row["Avg Income"], row["Avg Spending"]
    if income >= 65000 and spending >= 900:
        return "High-Value Champions"
    if income >= 45000 and spending >= 500:
        return "Steady Mid-Tier"
    if spending < 250:
        return "Budget-Conscious"
    return "Low-Activity / At-Risk"


def build_profiles(data):
    grouped = data.groupby("Cluster").agg(
        Customer_Count=("ID", "count"),
        Avg_Income=("Income", "mean"),
        Avg_Spending=("Total_Spending", "mean"),
        Avg_Purchases=("Total_Purchases", "mean"),
        Avg_Recency=("Recency", "mean"),
        Avg_Web_Visits=("NumWebVisitsMonth", "mean"),
        Avg_CVR=("CVR", "mean"),
        Avg_Age=("Age", "mean"),
        Avg_Acceptance=("Total_Accepted_Cmp", "mean"),
    ).reset_index()
    grouped["Share"] = grouped["Customer_Count"] / len(data) * 100
    grouped["Persona"] = grouped.apply(
        lambda row: persona_name({
            "Avg Income": row["Avg_Income"], "Avg Spending": row["Avg_Spending"]
        }), axis=1
    )
    return grouped


def recommendation_for(row):
    persona = row["Persona"]
    if persona == "High-Value Champions":
        return {
            "channel": "Catalog + email",
            "offer": "Premium bundles and early access",
            "why": f"High average income (${row['Avg_Income']:,.0f}) and spending (${row['Avg_Spending']:,.0f}) support premium cross-selling.",
        }
    if persona == "Steady Mid-Tier":
        return {
            "channel": "Web + email",
            "offer": "Tiered rewards and category bundles",
            "why": f"Mid-tier spending (${row['Avg_Spending']:,.0f}) and healthy purchase frequency favor value-led web campaigns.",
        }
    if persona == "Budget-Conscious":
        return {
            "channel": "Email + web",
            "offer": "Discounts, free shipping, and small bundles",
            "why": f"Low average spending (${row['Avg_Spending']:,.0f}) suggests price sensitivity and low-risk trial offers.",
        }
    return {
        "channel": "Re-engagement email",
        "offer": "Win-back incentive and personalized recommendations",
        "why": f"Low activity with {row['Avg_Recency']:.0f} days average recency indicates a need for timely re-engagement.",
    }


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/options")
def options():
    data = load_clean_data()
    return jsonify({
        "education": sorted(data["Education"].dropna().unique().tolist()),
        "marital": sorted(data["Marital_Status"].dropna().unique().tolist()),
        "age": ["18-30", "31-45", "46-60", "60+"],
    })


@app.route("/api/overview")
def overview():
    data = filter_data(load_clean_data(), request.args.get("education"), request.args.get("marital"), request.args.get("age"))
    k = int(request.args.get("k", 4))
    clustered, _, _, _, silhouette, _ = cluster_data(data, max(2, min(7, k)))
    raw = read_csv_auto(DATA_PATH)
    deduplicated = raw.drop_duplicates()
    outliers_removed = int(
        ((deduplicated["Year_Birth"] < 1930) | (deduplicated["Income"] >= 200000)).sum()
    )
    preview_columns = [
        "ID", "Education", "Marital_Status", "Income", "Age", "Total_Spending",
        "Total_Purchases", "CVR", "Dt_Customer",
    ]
    full_preview = data[preview_columns].assign(
        Dt_Customer=lambda x: x["Dt_Customer"].dt.strftime("%Y-%m-%d")
    ).to_dict("records")
    return jsonify({
        "customers": int(len(data)),
        "avg_income": round(float(data["Income"].mean()), 2),
        "avg_spending": round(float(data["Total_Spending"].mean()), 2),
        "avg_cvr": round(float(data["CVR"].mean()), 4),
        "silhouette": round(float(silhouette), 4),
        "preview": full_preview[:12],
        "full_preview": full_preview,
        "quality": {
            "raw_rows": int(len(raw)),
            "missing_income_filled": int(raw["Income"].isna().sum()),
            "cleaned_rows": int(len(load_clean_data())),
            "duplicates_removed": int(len(raw) - len(deduplicated)),
            "outliers_removed": outliers_removed,
        },
    })


@app.route("/api/eda")
def eda():
    data = filter_data(load_clean_data(), request.args.get("education"), request.args.get("marital"), request.args.get("age"))
    key = ["Income", "Age", "Total_Spending", "Total_Purchases", "CVR", "Recency", "Total_Accepted_Cmp"]
    return jsonify({
        "scatter_income": data[["Income", "Total_Spending"]].to_dict("records"),
        "scatter_cvr": data[["Income", "CVR"]].to_dict("records"),
        "correlation": data[key].corr().round(3).to_dict(),
        "spending_products": {
            "Wines": float(data["MntWines"].sum()),
            "Fruits": float(data["MntFruits"].sum()),
            "Meat": float(data["MntMeatProducts"].sum()),
            "Fish": float(data["MntFishProducts"].sum()),
            "Sweets": float(data["MntSweetProducts"].sum()),
            "Gold": float(data["MntGoldProds"].sum()),
        },
        "channel_purchases": {
            "Web": int(data["NumWebPurchases"].sum()),
            "Catalog": int(data["NumCatalogPurchases"].sum()),
            "Store": int(data["NumStorePurchases"].sum()),
        },
    })


@app.route("/api/clustering")
def clustering():
    data = filter_data(load_clean_data(), request.args.get("education"), request.args.get("marital"), request.args.get("age"))
    k = int(request.args.get("k", 4))
    clustered, _, _, _, silhouette, _ = cluster_data(data, max(2, min(7, k)))
    metrics = []
    features = ["Income", "Age", "Total_Children", "Total_Spending", "Total_Purchases", "Total_Accepted_Cmp", "CVR", "Recency", "Tenure_Days", "NumWebVisitsMonth"]
    frame = data[features].replace([np.inf, -np.inf], np.nan).fillna(0)
    scaled = StandardScaler().fit_transform(frame)
    for candidate in range(2, 8):
        model = KMeans(n_clusters=candidate, random_state=42, n_init=20).fit(scaled)
        metrics.append({"k": candidate, "inertia": round(float(model.inertia_), 2), "silhouette": round(float(silhouette_score(scaled, model.labels_)), 4)})
    return jsonify({
        "points": clustered[["PCA1", "PCA2", "Cluster", "Income", "Total_Spending"]].to_dict("records"),
        "metrics": metrics,
        "silhouette": round(float(silhouette), 4),
    })


@app.route("/api/profiles")
def profiles():
    data = filter_data(load_clean_data(), request.args.get("education"), request.args.get("marital"), request.args.get("age"))
    k = int(request.args.get("k", 4))
    clustered, _, _, _, _, _ = cluster_data(data, max(2, min(7, k)))
    grouped = build_profiles(clustered)
    rows = grouped.to_dict("records")
    return jsonify({
        "profiles": rows,
        "scatter": clustered[["Income", "Total_Spending", "Cluster"]].to_dict("records"),
        "campaign": grouped[["Cluster", "Avg_Acceptance", "Avg_Web_Visits", "Persona"]].to_dict("records"),
    })


@app.route("/api/recommendations")
def recommendations():
    data = filter_data(load_clean_data(), request.args.get("education"), request.args.get("marital"), request.args.get("age"))
    k = int(request.args.get("k", 4))
    clustered, _, _, _, _, _ = cluster_data(data, max(2, min(7, k)))
    grouped = build_profiles(clustered)
    output = []
    for row in grouped.to_dict("records"):
        item = {"cluster": int(row["Cluster"]), "persona": row["Persona"], "count": int(row["Customer_Count"]), "share": round(float(row["Share"]), 1)}
        item.update(recommendation_for(row))
        output.append(item)
    return jsonify({"recommendations": output})


@app.route("/api/predict", methods=["POST"])
def predict():
    payload = request.get_json(silent=True) or {}
    data = load_clean_data()
    k = int(payload.get("k", 4))
    clustered, scaler, pca, kmeans, _, features = cluster_data(data, max(2, min(7, k)))
    grouped = build_profiles(clustered)
    persona_map = dict(zip(grouped["Cluster"].astype(int), grouped["Persona"]))
    input_values = [
        float(payload.get("income", 0)),
        float(payload.get("age", 0)),
        float(payload.get("total_children", 0)),
        float(payload.get("total_spending", 0)),
        float(payload.get("total_purchases", 0)),
        float(payload.get("accepted_cmp", 0)),
        float(payload.get("cvr", 0)),
        float(payload.get("recency", 0)),
        float(payload.get("tenure_days", 0)),
        float(payload.get("web_visits", 0)),
    ]
    scaled = scaler.transform(pd.DataFrame([input_values], columns=features))
    cluster = int(kmeans.predict(scaled)[0])
    persona = persona_map.get(cluster, "Customer Segment")
    action = recommendation_for(grouped[grouped["Cluster"] == cluster].iloc[0])["offer"]
    return jsonify({"cluster": cluster, "persona": persona, "action": action})


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
