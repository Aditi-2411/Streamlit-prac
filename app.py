import streamlit as st
import pandas as pd
import seaborn as sns
import numpy as np
import matplotlib.pyplot as plt


from sklearn.preprocessing import StandardScaler
from sklearn.cluster import BisectingKMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score


# --------------------------------
# 1. Application Title
# --------------------------------


st.title("Mall Customer Segmentation")


st.write(
    "Customer Segmentation using Hierarchical "
    "and Divisive Clustering"
)


# --------------------------------
# 2. Load Dataset
# --------------------------------


df = pd.read_csv("Mall_Customers.csv")


st.subheader("Original Dataset")
st.dataframe(df.head())


# --------------------------------
# 3. Select Features
# --------------------------------


income_col = "Annual_Income_(k$)"
spending_col = "Spending_Score"


X = df[[income_col, spending_col]]


# --------------------------------
# 4. Feature Scaling
# --------------------------------


scaler = StandardScaler()


x_scaled = scaler.fit_transform(X)


# --------------------------------
# 5. Select Clustering Algorithm
# --------------------------------


algorithms = st.sidebar.selectbox(
    "Select Clustering Algorithm",
    [
        "Hierarchical Clustering",
        "Divisive Clustering"
    ]
)


n_clusters = st.sidebar.slider(
    "Number of Clusters",
    min_value=2,
    max_value=10,
    value=5
)


# --------------------------------
# 6. Apply Clustering
# --------------------------------


if algorithms == "Hierarchical Clustering":


    model = AgglomerativeClustering(
        n_clusters=n_clusters,
        linkage="ward"
    )


    labels = model.fit_predict(x_scaled)


else:


    model = BisectingKMeans(
        n_clusters=n_clusters,
        random_state=42
    )


    labels = model.fit_predict(x_scaled)


# --------------------------------
# 7. Add Cluster Column
# --------------------------------


result = df.copy()


result["Cluster"] = labels


st.subheader("Clustering Results")


st.dataframe(result.head(20))


# --------------------------------
# 8. Customer Segmentation Graph
# --------------------------------


st.subheader("Customer Segmentation Graph")


fig, ax = plt.subplots(figsize=(9, 5))


sns.scatterplot(
    data=result,
    x=income_col,
    y=spending_col,
    hue="Cluster",
    palette="Set1",
    s=100,
    ax=ax
)


ax.set_title("Mall Customer Segmentation")
ax.set_xlabel("Annual Income")
ax.set_ylabel("Spending Score")


st.pyplot(fig)


plt.close(fig)


# --------------------------------
# 9. Cluster Analysis
# --------------------------------


st.subheader("Cluster Analysis")


profile = result.groupby("Cluster").agg(
    Customer_Count=("CustomerID", "count"),
    Average_Age=("Age", "mean"),
    Average_Income=(income_col, "mean"),
    Average_Spending=(spending_col, "mean")
).round(2)


st.dataframe(profile)


# --------------------------------
# 10. Silhouette Score
# --------------------------------


st.subheader("Model Evaluation")


score = silhouette_score(
    x_scaled,
    labels
)


st.metric(
    "Silhouette Score",
    round(score, 3)
)


# --------------------------------
# 11. Predict New Customer
# --------------------------------


st.subheader("Predict New Customer")


income = st.number_input(
    "Annual Income (k$)",
    min_value=0.0,
    value=85.0
)


spending = st.number_input(
    "Spending Score",
    min_value=1.0,
    max_value=100.0,
    value=75.0
)


if st.button("Predict Customer Cluster"):


    new_customer = pd.DataFrame(
        [[income, spending]],
        columns=[income_col, spending_col]
    )


    new_scaled = scaler.transform(new_customer)


    # Calculate cluster centroids
    centroids = {}


    for cluster in np.unique(labels):


        centroids[cluster] = x_scaled[
            labels == cluster
        ].mean(axis=0)


    # Calculate distance from each centroid
    distances = {}


    for cluster, centroid in centroids.items():


        distances[cluster] = np.linalg.norm(
            new_scaled[0] - centroid
        )


    # Find nearest cluster
    prediction = min(
        distances,
        key=distances.get
    )


    st.success(
        f"Customer belongs to Cluster {prediction}"
    )


    st.write("Customer Details")
    st.dataframe(new_customer)


# --------------------------------
# 12. Download Clustered Dataset
# --------------------------------


st.subheader("Download Results")


csv = result.to_csv(index=False).encode("utf-8")


st.download_button(
    label="Download Clustered Dataset",
    data=csv,
    file_name="Mall_Clustering_Result.csv",
    mime="text/csv"
)