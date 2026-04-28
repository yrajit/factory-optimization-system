from turtle import color
import streamlit as st
import pandas as pd
import numpy as np
import time
import plotly.express as px

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor

# -----------------------------------
# PAGE CONFIG
# -----------------------------------
st.set_page_config(page_title="Factory Optimization System", layout="wide")
st.title("Factory Optimization & Decision System")

# -----------------------------------
# FACTORY DATA
# -----------------------------------
factory_coords = pd.DataFrame({
    "Factory": ["Lot's O' Nuts", "Wicked Choccy's", "Sugar Shack", "Secret Factory", "The Other Factory"],
    "Latitude": [32.881893, 32.076176, 48.11914, 41.446333, 35.1175],
    "Longitude": [-111.768036, -81.088371, -96.18115, -90.565487, -89.971107]
})

product_factory_map = {
    "Wonka Bar - Nutty Crunch Surprise": "Lot's O' Nuts",
    "Wonka Bar - Fudge Mallows": "Lot's O' Nuts",
    "Wonka Bar -Scrumdiddlyumptious": "Lot's O' Nuts",
    "Wonka Bar - Milk Chocolate": "Wicked Choccy's",
    "Wonka Bar - Triple Dazzle Caramel": "Wicked Choccy's",
    "Laffy Taffy": "Sugar Shack",
    "SweeTARTS": "Sugar Shack",
    "Nerds": "Sugar Shack",
    "Fun Dip": "Sugar Shack",
    "Fizzy Lifting Drinks": "Sugar Shack",
    "Everlasting Gobstopper": "Secret Factory",
    "Hair Toffee": "The Other Factory",
    "Lickable Wallpaper": "Secret Factory",
    "Wonka Gum": "Secret Factory",
    "Kazookles": "The Other Factory"
}

# -----------------------------------
# DISTANCE FUNCTION
# -----------------------------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

# -----------------------------------
# LOAD DATA
# -----------------------------------
file = st.sidebar.file_uploader("Upload CSV to Analyze", type=["csv"])
df = pd.read_csv(file) if file else pd.read_csv("Nassau Candy Distributor.csv")

# -----------------------------------
# PREPROCESS
# -----------------------------------
def preprocess(df):
    df = df.copy()

    df["Order Date"] = pd.to_datetime(df["Order Date"], errors="coerce")
    df["Ship Date"] = pd.to_datetime(df["Ship Date"], errors="coerce")

    df["lead_days"] = (df["Ship Date"] - df["Order Date"]).dt.days
    df = df[df["lead_days"] >= 0]

    df["margin_pct"] = df["Gross Profit"] / df["Sales"]
    df["margin_pct"] = df["margin_pct"].replace([np.inf, -np.inf], 0).fillna(0)

    df = df.dropna()
    return df

df = preprocess(df)

# -----------------------------------
# FILTERS (NEW)
# -----------------------------------
region_filter = st.sidebar.selectbox("Select Region", df["Region"].unique())
ship_filter = st.sidebar.selectbox("Select Ship Mode", df["Ship Mode"].unique())

df = df[(df["Region"] == region_filter) & (df["Ship Mode"] == ship_filter)]

# -----------------------------------
# REGION COORDINATES
# -----------------------------------
np.random.seed(42)
region_coords = pd.DataFrame({
    "Region": df["Region"].unique(),
    "Latitude": np.random.uniform(25, 50, len(df["Region"].unique())),
    "Longitude": np.random.uniform(-120, -70, len(df["Region"].unique()))
})

df = df.merge(region_coords, on="Region", how="left")

# -----------------------------------
# MODEL TRAINING
# -----------------------------------
@st.cache_data
def train(df):
    data = df.copy()

    le_r, le_s, le_p = LabelEncoder(), LabelEncoder(), LabelEncoder()

    data["Region_enc"] = le_r.fit_transform(data["Region"])
    data["Ship_enc"] = le_s.fit_transform(data["Ship Mode"])
    data["Product_enc"] = le_p.fit_transform(data["Product Name"])

    X = data[["Region_enc", "Ship_enc", "Product_enc", "Units", "Sales"]]
    y = data["lead_days"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42
    )

    models = {
        "Linear Regression": LinearRegression(),
        
        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            max_depth=10,
            random_state=42
        ),
        
        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            random_state=42
        )
    }

    results, trained = {}, {}

    for name, m in models.items():
        m.fit(X_train, y_train)
        p = m.predict(X_test)

        results[name] = {
            "Error (Penalizes Large Mistakes)": np.sqrt(mean_squared_error(y_test, p)),
            "Avg Prediction Error": mean_absolute_error(y_test, p),
            "Prediction Accuracy (R²)": r2_score(y_test, p)
        }
        trained[name] = m

    best = min(results, key=lambda x: results[x]["Error (Penalizes Large Mistakes)"])
    return trained[best], scaler, le_r, le_s, le_p, results

model, scaler, le_r, le_s, le_p, metrics = train(df)

st.subheader("Model Performance:- ")
st.dataframe(pd.DataFrame(metrics).T)

# OPTIMIZATION PRIORITY (NEW)
# -----------------------------------
priority = st.sidebar.slider(
    "Optimization Priority (Speed ↔ Profit)",
    0.0, 1.0, 0.5
)

# Dynamic weights
lead_w = 1 - priority        # speed focus
profit_w = priority          # profit focus
demand_w = 0.2               # keep stable baseline

st.sidebar.write(f"""
🔹 Lead Time Weight: {round(lead_w,2)}  
🔹 Profit Weight: {round(profit_w,2)}  
🔹 Demand Weight: {round(demand_w,2)}
""")

# -----------------------------------
# PRODUCT SELECT
# -----------------------------------
product = st.selectbox("Select Product", df["Product Name"].unique())

# -----------------------------------
# SIMULATION
# -----------------------------------
def simulate(product):
    data = df[df["Product Name"] == product]
    current_factory = product_factory_map.get(product)

    results = []

    for _, factory in factory_coords.iterrows():

        dist = haversine(factory["Latitude"], factory["Longitude"],
                         data["Latitude"], data["Longitude"])

        temp = data.copy()
        temp["Region_enc"] = le_r.transform(temp["Region"])
        temp["Ship_enc"] = le_s.transform(temp["Ship Mode"])
        temp["Product_enc"] = le_p.transform(temp["Product Name"])

        X = temp[["Region_enc", "Ship_enc", "Product_enc", "Units", "Sales"]]
        preds = model.predict(scaler.transform(X))

        lead = np.mean(preds) + (np.mean(dist) / 500)

        results.append([
            factory["Factory"],
            lead,
            temp["margin_pct"].mean(),
            temp["Units"].sum(),
            np.mean(dist),
            factory["Factory"] == current_factory
        ])

    sim_df = pd.DataFrame(results, columns=["Factory","Lead Time","Margin","Demand","Distance","Is_Current"])

    sim_df["score"] = (
        demand_w * (sim_df["Demand"]/sim_df["Demand"].max()) +
        lead_w * (1 - sim_df["Lead Time"]/sim_df["Lead Time"].max()) +
        profit_w * (sim_df["Margin"]/sim_df["Margin"].max())
    )

    return sim_df.sort_values("score", ascending=False), current_factory

# -----------------------------------
# RUN
# -----------------------------------

st.markdown("""
<style>
div.stButton > button:first-child {
    background-color: green;
    color: white;
    font-size: 16px;
    height: 3em;
    width: 100%;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

if st.button("Optimize For the Best"):
    st.write("Optimization started...")

# if st.button(" Optimize For the Best", color):

    sim_df, current_factory = simulate(product)
    best = sim_df.iloc[0]

    st.subheader("🏆 Recommendation")
    st.success(f"Best Factory: {best['Factory']}")

    # METRICS
    c1, c2, c3 = st.columns(3)
    c1.metric("Lead Time", round(best["Lead Time"],2))
    c2.metric("Margin (%)", round(best["Margin"]*100,2))
    c3.metric("Distance (km)", round(best["Distance"],2))

    # WHAT IF
    st.subheader("🔄 What-If Scenario")
    col1, col2 = st.columns(2)
    col1.metric("Current Factory", current_factory)
    col2.metric("Recommended", best["Factory"])

    # PROFIT IMPACT (NEW)
    current_margin = sim_df[sim_df["Is_Current"] == True]["Margin"].values[0]
    profit_change = (best["Margin"] - current_margin) * 100
    st.metric("💰 Profit Impact %", round(profit_change,2))

     # KPIs (RESTORED)
    st.subheader("📊 KPIs")
    reduction = ((sim_df["Lead Time"].mean()-best["Lead Time"]) / sim_df["Lead Time"].mean())*100

    k1,k2,k3,k4 = st.columns(4)
    k1.metric("Lead Reduction %", round(reduction,2))
    k2.metric("Profit Stability", round(sim_df["Margin"].std(),4))
    k3.metric("Confidence", round((best["score"]/sim_df["score"].max())*100,2))
    k4.metric("Coverage", "100%")

    # RISK
    st.subheader("⚠ Risk Panel")
    if best["Factory"] != current_factory:
        st.warning("Factory change required")
    if best["Margin"] < 0.1:
        st.warning("Low margin risk")
    if best["Lead Time"] > 7:
        st.warning("High lead time risk")

    # TABLE
    st.subheader("📋 Factory Ranking")
    st.dataframe(sim_df)

#    with tab2:
#     st.subheader("📊 Visual Analysis")

#     sim_df, _ = simulate(product)

#     # -----------------------------------
#     # PIE CHART
#     # -----------------------------------
#     st.subheader("📈 Score Distribution")
#     fig1 = px.pie(
#         sim_df,
#         values="score",
#         names="Factory"
#     )
#     st.plotly_chart(fig1, use_container_width=True)

#     # -----------------------------------
#     # DISTANCE BAR
#     # -----------------------------------
#     st.subheader("📍 Distance Comparison")
#     fig2 = px.bar(
#         sim_df,
#         x="Factory",
#         y="Distance",
#         text="Distance"
#     )
#     st.plotly_chart(fig2, use_container_width=True)

#     # -----------------------------------
#     # DISTANCE vs LEAD TIME
#     # -----------------------------------
#     st.subheader("📊 Distance vs Lead Time")
#     fig3 = px.scatter(
#         sim_df,
#         x="Distance",
#         y="Lead Time",
#         color="Factory",
#         size="score",
#         hover_data=["Margin", "Demand"]
#     )
#     st.plotly_chart(fig3, use_container_width=True)

#     # -----------------------------------
#     # EFFICIENCY CHART (FIXED)
#     # -----------------------------------
#     st.subheader("⚡ Efficiency (Score vs Lead Time)")
#     fig4 = px.scatter(
#         sim_df,
#         x="Lead Time",
#         y="score",
#         color="Factory",
#         size="Demand",
#         hover_data=["Distance", "Margin"]
#     )
#     st.plotly_chart(fig4, use_container_width=True)


    # TAB 2 (PLOTLY)
# -----------------------------------
    # -----------------------------------
# SIMULATION
# -----------------------------------
sim_df, _ = simulate(product)

# -----------------------------------
# PIE CHART (Score Distribution)
# -----------------------------------
st.subheader("📈 Score Distribution")
fig1 = px.pie(
    sim_df,
    values="score",
    names="Factory"
)
st.plotly_chart(fig1, use_container_width=True)

# -----------------------------------
# DISTANCE BAR
# -----------------------------------
st.subheader("📍 Distance Comparison")
fig2 = px.bar(
    sim_df,
    x="Factory",
    y="Distance",
    text="Distance"
)
st.plotly_chart(fig2, use_container_width=True)

# -----------------------------------
# DISTANCE vs LEAD TIME
# -----------------------------------
st.subheader("📊 Distance vs Lead Time")
fig3 = px.scatter(
    sim_df,
    x="Distance",
    y="Lead Time",
    color="Factory",
    size="score",
    hover_data=["Margin", "Demand"]
)
st.plotly_chart(fig3, use_container_width=True)

# -----------------------------------
# EFFICIENCY (Score vs Lead Time)
# -----------------------------------
st.subheader("⚡ Efficiency (Score vs Lead Time)")
fig4 = px.scatter(
    sim_df,
    x="Lead Time",
    y="score",
    color="Factory",
    size="Demand",
    hover_data=["Distance", "Margin"]
)
st.plotly_chart(fig4, use_container_width=True)

# DOWNLOAD
csv = sim_df.to_csv(index=False).encode("utf-8")
st.download_button("⬇ Download Results", csv, "results.csv")