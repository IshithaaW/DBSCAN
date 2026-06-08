import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.preprocessing import (
    LabelEncoder,
    StandardScaler
)

from sklearn.cluster import DBSCAN

from sklearn.metrics import (
    silhouette_score
)

# =====================================================
# PAGE CONFIG
# =====================================================

st.set_page_config(
    page_title="DBSCAN Clustering",
    layout="wide"
)

st.title(
    "Mall Customer Segmentation using DBSCAN"
)

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data():

    df = pd.read_csv(
        "data/Mall_Customers.csv"
    )

    return df


df = load_data()

st.subheader(
    "Dataset Preview"
)

st.dataframe(
    df.head()
)

# =====================================================
# ENCODE GENDER
# =====================================================

le = LabelEncoder()

df["Gender"] = le.fit_transform(
    df["Gender"]
)

# =====================================================
# FEATURE SELECTION
# =====================================================

X = df[[
    "Annual Income (k$)",
    "Spending Score (1-100)"
]]

# =====================================================
# SCALING
# =====================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(
    X
)

# =====================================================
# SIDEBAR SETTINGS
# =====================================================

st.sidebar.header(
    "DBSCAN Parameters"
)

eps = st.sidebar.slider(
    "Epsilon (eps)",
    min_value=0.1,
    max_value=2.0,
    value=0.5,
    step=0.1
)

min_samples = st.sidebar.slider(
    "Min Samples",
    min_value=2,
    max_value=20,
    value=5
)

# =====================================================
# DBSCAN MODEL
# =====================================================

dbscan = DBSCAN(
    eps=eps,
    min_samples=min_samples
)

labels = dbscan.fit_predict(
    X_scaled
)

df["Cluster"] = labels

# =====================================================
# CLUSTER INFO
# =====================================================

n_clusters = len(
    set(labels)
) - (
    1 if -1 in labels else 0
)

st.subheader(
    "Number of Clusters"
)

st.write(
    n_clusters
)

# =====================================================
# SILHOUETTE SCORE
# =====================================================

if n_clusters > 1:

    score = silhouette_score(
        X_scaled,
        labels
    )

    st.subheader(
        "Silhouette Score"
    )

    st.write(
        round(score,4)
    )

# =====================================================
# CLUSTERED DATA
# =====================================================

st.subheader(
    "Clustered Dataset"
)

st.dataframe(df)

# =====================================================
# VISUALIZATION
# =====================================================

st.subheader(
    "Cluster Visualization"
)

fig, ax = plt.subplots(
    figsize=(8,6)
)

ax.scatter(
    X.iloc[:,0],
    X.iloc[:,1],
    c=labels
)

ax.set_xlabel(
    "Annual Income"
)

ax.set_ylabel(
    "Spending Score"
)

ax.set_title(
    "DBSCAN Clustering"
)

st.pyplot(fig)

# =====================================================
# CLUSTER COUNTS
# =====================================================

st.subheader(
    "Customers per Cluster"
)

st.bar_chart(
    df["Cluster"].value_counts()
)