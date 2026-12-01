import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler


# Page configuration
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="🛍️",
    layout="wide"
)


# Load dataset
@st.cache_data
def load_data():
    file_path = Path(__file__).parent / "dataset" / "Mall_Customers.csv"
    return pd.read_csv(file_path)


df = load_data()


# Title
st.title("🛍️ Customer Segmentation Dashboard")

st.markdown(
    """
    Explore customer purchasing behavior using
    **K-Means Clustering Machine Learning Algorithm**.

    This dashboard identifies different customer groups
    based on their annual income and spending score.
    """
)

st.divider()


# Sidebar
st.sidebar.header("⚙️ Model Settings")

k = st.sidebar.slider(
    "Select Number of Clusters (K)",
    min_value=2,
    max_value=10,
    value=5
)


# Feature selection
features = df[
    ["Annual Income (k$)", "Spending Score (1-100)"]
]

scaler = StandardScaler()
scaled_features = scaler.fit_transform(features)


# Train KMeans
kmeans = KMeans(
    n_clusters=k,
    random_state=42,
    n_init=10
)

df["Cluster"] = kmeans.fit_predict(scaled_features)


# Metrics
col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Total Customers", len(df))

with col2:
    st.metric("Number of Clusters", k)

with col3:
    st.metric(
        "Average Annual Income",
        f"${df['Annual Income (k$)'].mean():.2f}k"
    )


st.divider()


# Cluster visualization
st.subheader("📊 Customer Segmentation Visualization")

fig = px.scatter(
    df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    color=df["Cluster"].astype(str),
    hover_data=["CustomerID", "Age", "Gender"],
    title="Annual Income vs Spending Score",
    labels={"color": "Cluster"},
    template="plotly_white"
)

fig.update_traces(marker=dict(size=12))

st.plotly_chart(fig, use_container_width=True)


# Cluster analysis
st.subheader("📋 Cluster Analysis")

cluster_summary = df.groupby("Cluster").agg(
    Age=("Age", "mean"),
    Annual_Income=("Annual Income (k$)", "mean"),
    Spending_Score=("Spending Score (1-100)", "mean"),
    Number_of_Customers=("CustomerID", "count")
).round(2)

st.dataframe(cluster_summary, use_container_width=True)


# Cluster distribution
st.subheader("👥 Customer Distribution")

distribution = df["Cluster"].value_counts().sort_index()

fig2 = px.bar(
    x=distribution.index.astype(str),
    y=distribution.values,
    labels={
        "x": "Cluster",
        "y": "Number of Customers"
    },
    title="Customers in Each Cluster",
    template="plotly_white"
)

st.plotly_chart(fig2, use_container_width=True)


# Dataset preview
with st.expander("🔍 View Customer Dataset"):
    st.dataframe(df, use_container_width=True)


# Download results
csv = df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Customer Segmentation Results",
    data=csv,
    file_name="customer_segments.csv",
    mime="text/csv"
)


st.divider()

st.markdown(
    """
    **Project:** Customer Segmentation using K-Means

    **Technology:** Python | Pandas | Scikit-learn | Streamlit | Plotly

    **Purpose:** Customer behavior analysis and business segmentation.
    """
)