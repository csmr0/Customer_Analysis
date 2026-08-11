import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import OneHotEncoder, StandardScaler


st.set_page_config(
    page_title="Customer Intelligence Dashboard",
    page_icon="📊",
    layout="wide",
)

REQUIRED_COLUMNS = [
    "order_id",
    "order_date",
    "customer_id",
    "product_category",
    "region",
    "quantity",
    "unit_price",
    "discount",
    "payment_method",
    "delivery_days",
    "customer_rating",
    "revenue",
]

NUMERICAL_FEATURES = [
    "total_orders",
    "total_revenue",
    "average_order_value",
    "total_quantity",
    "average_unit_price",
    "average_discount",
    "average_delivery_days",
    "average_rating",
    "category_diversity",
    "payment_method_diversity",
]

CATEGORICAL_FEATURES = [
    "preferred_category",
    "preferred_payment_method",
    "primary_region",
]


def most_common(series: pd.Series):
    modes = series.mode()
    return modes.iloc[0] if not modes.empty else np.nan


def validate_and_clean(raw_df: pd.DataFrame):
    df = raw_df.copy()
    df.columns = df.columns.str.strip()

    missing_columns = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError("Missing required columns: " + ", ".join(missing_columns))

    df = df[REQUIRED_COLUMNS].copy()

    numeric_columns = [
        "order_id",
        "customer_id",
        "quantity",
        "unit_price",
        "discount",
        "delivery_days",
        "customer_rating",
        "revenue",
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")

    if df[REQUIRED_COLUMNS].isna().any().any():
        missing = df[REQUIRED_COLUMNS].isna().sum()
        missing = missing[missing > 0]
        details = ", ".join(f"{column}: {count}" for column, count in missing.items())
        raise ValueError("Missing or invalid values were found - " + details)

    duplicate_rows = int(df.duplicated().sum())
    if duplicate_rows:
        df = df.drop_duplicates().copy()

    duplicate_order_ids = int(df["order_id"].duplicated().sum())
    if duplicate_order_ids:
        raise ValueError(
            f"The file contains {duplicate_order_ids} duplicate order_id values. "
            "Each row must represent one unique order."
        )

    invalid_checks = {
        "non-positive quantities": df["quantity"] <= 0,
        "non-positive unit prices": df["unit_price"] <= 0,
        "discounts outside 0 to 1": ~df["discount"].between(0, 1),
        "negative delivery days": df["delivery_days"] < 0,
        "ratings outside 1 to 5": ~df["customer_rating"].between(1, 5),
        "negative revenue": df["revenue"] < 0,
    }

    invalid_messages = []
    for description, mask in invalid_checks.items():
        count = int(mask.sum())
        if count:
            invalid_messages.append(f"{description}: {count}")

    if invalid_messages:
        raise ValueError("Invalid numerical values were found - " + "; ".join(invalid_messages))

    for column in ["product_category", "region", "payment_method"]:
        df[column] = df[column].astype(str).str.strip().str.title()

    calculated_revenue = (
        df["quantity"] * df["unit_price"] * (1 - df["discount"])
    ).round(2)
    revenue_mismatches = int(((df["revenue"] - calculated_revenue).abs() > 0.02).sum())

    audit = {
        "duplicate_rows_removed": duplicate_rows,
        "revenue_mismatches": revenue_mismatches,
        "first_date": df["order_date"].min(),
        "last_date": df["order_date"].max(),
        "unique_dates": int(df["order_date"].nunique()),
        "future_orders": int((df["order_date"] > pd.Timestamp.today().normalize()).sum()),
    }
    return df, audit


def aggregate_customers(df: pd.DataFrame):
    customer_df = (
        df.groupby("customer_id")
        .agg(
            total_orders=("order_id", "nunique"),
            total_revenue=("revenue", "sum"),
            average_order_value=("revenue", "mean"),
            total_quantity=("quantity", "sum"),
            average_unit_price=("unit_price", "mean"),
            average_discount=("discount", "mean"),
            average_delivery_days=("delivery_days", "mean"),
            average_rating=("customer_rating", "mean"),
            category_diversity=("product_category", "nunique"),
            payment_method_diversity=("payment_method", "nunique"),
            preferred_category=("product_category", most_common),
            preferred_payment_method=("payment_method", most_common),
            primary_region=("region", most_common),
            first_order_date=("order_date", "min"),
            last_order_date=("order_date", "max"),
        )
        .reset_index()
    )

    round_columns = [
        "total_revenue",
        "average_order_value",
        "average_unit_price",
        "average_discount",
        "average_delivery_days",
        "average_rating",
    ]
    customer_df[round_columns] = customer_df[round_columns].round(2)
    return customer_df


def fit_analysis(customer_df: pd.DataFrame, n_clusters: int, contamination: float):
    model_features = NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    X = customer_df[model_features].copy()

    preprocessor = ColumnTransformer(
        transformers=[
            ("numerical", StandardScaler(), NUMERICAL_FEATURES),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                CATEGORICAL_FEATURES,
            ),
        ]
    )
    X_processed = preprocessor.fit_transform(X)

    pca_full = PCA().fit(X_processed)
    cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
    n_components_90 = int(np.argmax(cumulative_variance >= 0.90) + 1)
    pca_selected = PCA(n_components=n_components_90, random_state=42)
    X_pca = pca_selected.fit_transform(X_processed)

    pca_2d = PCA(n_components=2, random_state=42)
    X_pca_2d = pca_2d.fit_transform(X_processed)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=20)
    cluster_labels = kmeans.fit_predict(X_pca)

    isolation_forest = IsolationForest(
        n_estimators=300,
        contamination=contamination,
        random_state=42,
    )
    isolation_labels = isolation_forest.fit_predict(X_pca)

    lof_neighbors = min(20, max(2, len(customer_df) - 1))
    lof = LocalOutlierFactor(
        n_neighbors=lof_neighbors,
        contamination=contamination,
    )
    lof_labels = lof.fit_predict(X_pca)

    lof_novelty = LocalOutlierFactor(
        n_neighbors=lof_neighbors,
        contamination=contamination,
        novelty=True,
    ).fit(X_pca)

    results = customer_df.copy()
    results["cluster"] = cluster_labels

    if n_clusters == 2:
        cluster_order = (
            results.groupby("cluster")["total_revenue"].mean().sort_values().index.tolist()
        )
        segment_map = {
            cluster_order[0]: "Lower-Engagement Occasional Customers",
            cluster_order[1]: "High-Value Frequent Customers",
        }
    else:
        segment_map = {label: f"Customer Segment {label + 1}" for label in range(n_clusters)}

    results["segment_name"] = results["cluster"].map(segment_map)
    results["isolation_anomaly"] = (isolation_labels == -1).astype(int)
    results["isolation_anomaly_score"] = -isolation_forest.decision_function(X_pca)
    results["lof_anomaly"] = (lof_labels == -1).astype(int)
    results["lof_anomaly_score"] = -lof.negative_outlier_factor_
    results["anomaly_status"] = np.select(
        [
            (results["isolation_anomaly"] == 1) & (results["lof_anomaly"] == 1),
            (results["isolation_anomaly"] == 1) & (results["lof_anomaly"] == 0),
            (results["isolation_anomaly"] == 0) & (results["lof_anomaly"] == 1),
        ],
        ["Detected by Both", "Isolation Forest Only", "LOF Only"],
        default="Normal",
    )
    results["requires_investigation"] = (
        (results["isolation_anomaly"] == 1) | (results["lof_anomaly"] == 1)
    ).astype(int)
    results["PC1"] = X_pca_2d[:, 0]
    results["PC2"] = X_pca_2d[:, 1]

    numeric_z = pd.DataFrame(
        StandardScaler().fit_transform(results[NUMERICAL_FEATURES]),
        columns=NUMERICAL_FEATURES,
        index=results.index,
    ).abs()
    results["most_unusual_feature"] = numeric_z.idxmax(axis=1)
    results["maximum_absolute_z_score"] = numeric_z.max(axis=1)

    artifacts = {
        "preprocessor": preprocessor,
        "pca_full": pca_full,
        "pca_selected": pca_selected,
        "pca_2d": pca_2d,
        "kmeans": kmeans,
        "isolation_forest": isolation_forest,
        "lof": lof,
        "lof_novelty": lof_novelty,
        "segment_map": segment_map,
        "n_components_90": n_components_90,
        "X_processed_shape": X_processed.shape,
        "explained_variance": pca_full.explained_variance_ratio_,
        "cumulative_variance": cumulative_variance,
        "pca_2d_variance": pca_2d.explained_variance_ratio_,
        "X_pca": X_pca,
    }
    return results, artifacts


def save_artifacts(artifacts, results):
    model_dir = Path("models")
    data_dir = Path("data")
    model_dir.mkdir(exist_ok=True)
    data_dir.mkdir(exist_ok=True)

    for name in [
        "preprocessor",
        "pca_selected",
        "pca_2d",
        "kmeans",
        "isolation_forest",
        "lof_novelty",
    ]:
        joblib.dump(artifacts[name], model_dir / f"{name}.joblib")

    metadata = {
        "numerical_features": NUMERICAL_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "segment_map": artifacts["segment_map"],
        "n_components_90": artifacts["n_components_90"],
    }
    joblib.dump(metadata, model_dir / "metadata.joblib")
    results.to_csv(data_dir / "processed_customer_results.csv", index=False)


st.title("Customer Segmentation and Anomaly Detection")
st.caption(
    "Upload compatible transaction data, generate customer segments, identify unusual "
    "profiles, analyse a new customer, and download the results."
)

with st.sidebar:
    st.header("Analysis controls")
    n_clusters = st.slider("K-Means clusters", min_value=2, max_value=6, value=2)
    contamination = st.slider(
        "Expected anomaly proportion",
        min_value=0.01,
        max_value=0.15,
        value=0.05,
        step=0.01,
        help="An analytical assumption, not an estimate of fraud or misconduct.",
    )

uploaded_file = st.file_uploader("Upload a compatible transaction CSV", type=["csv"])

if uploaded_file is None:
    st.info("Upload the transaction CSV to begin the analysis.")
    with st.expander("Required CSV columns"):
        st.code(", ".join(REQUIRED_COLUMNS))
    st.stop()

try:
    raw_df = pd.read_csv(uploaded_file)
    clean_df, audit = validate_and_clean(raw_df)
    customer_df = aggregate_customers(clean_df)

    if len(customer_df) < max(20, n_clusters * 3):
        raise ValueError(
            "The uploaded file does not contain enough unique customers for reliable analysis."
        )

    results, artifacts = fit_analysis(customer_df, n_clusters, contamination)
except Exception as exc:
    st.error(f"The uploaded file could not be analysed: {exc}")
    st.stop()

tabs = st.tabs(
    [
        "Overview",
        "EDA",
        "PCA",
        "Clusters",
        "Anomalies",
        "New Customer",
        "Download",
    ]
)

with tabs[0]:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Transactions", f"{len(clean_df):,}")
    col2.metric("Customers", f"{len(results):,}")
    col3.metric("Original attributes", len(REQUIRED_COLUMNS))
    col4.metric("Engineered attributes", len(customer_df.columns))

    if audit["duplicate_rows_removed"]:
        st.warning(f'{audit["duplicate_rows_removed"]} exact duplicate rows were removed.')
    if audit["revenue_mismatches"]:
        st.warning(
            f'{audit["revenue_mismatches"]} revenue values differ from the calculated value.'
        )
    if audit["future_orders"]:
        st.warning(
            f'{audit["future_orders"]:,} orders are future-dated. Date-derived features are '
            "excluded from modelling."
        )

    st.subheader("Transaction preview")
    st.dataframe(clean_df.head(100), use_container_width=True)
    st.subheader("Customer summary statistics")
    st.dataframe(results[NUMERICAL_FEATURES].describe().T, use_container_width=True)

with tabs[1]:
    selected_feature = st.selectbox("Distribution feature", NUMERICAL_FEATURES)
    histogram = px.histogram(
        results,
        x=selected_feature,
        nbins=25,
        title=f"Distribution of {selected_feature.replace('_', ' ').title()}",
    )
    st.plotly_chart(histogram, use_container_width=True)

    correlation = results[NUMERICAL_FEATURES].corr()
    heatmap = px.imshow(
        correlation,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Customer Feature Correlation",
    )
    st.plotly_chart(heatmap, use_container_width=True)

    col1, col2, col3 = st.columns(3)
    for container, column, title in [
        (col1, "product_category", "Orders by Product Category"),
        (col2, "region", "Orders by Region"),
        (col3, "payment_method", "Orders by Payment Method"),
    ]:
        counts = clean_df[column].value_counts().rename_axis(column).reset_index(name="orders")
        container.plotly_chart(
            px.bar(counts, x=column, y="orders", title=title),
            use_container_width=True,
        )

with tabs[2]:
    variance = artifacts["explained_variance"]
    cumulative = artifacts["cumulative_variance"]
    components = np.arange(1, len(variance) + 1)
    scree = make_subplots(specs=[[{"secondary_y": True}]])
    scree.add_trace(
        go.Bar(x=components, y=variance, name="Individual variance"),
        secondary_y=False,
    )
    scree.add_trace(
        go.Scatter(x=components, y=cumulative, name="Cumulative variance"),
        secondary_y=True,
    )
    scree.add_trace(
        go.Scatter(
            x=[components.min(), components.max()],
            y=[0.90, 0.90],
            mode="lines",
            line={"dash": "dash", "color": "red"},
            name="90% threshold",
        ),
        secondary_y=True,
    )
    scree.update_layout(title="PCA Scree Plot", xaxis_title="Principal Component")
    st.plotly_chart(scree, use_container_width=True)
    st.success(
        f'{artifacts["n_components_90"]} components retain '
        f'{cumulative[artifacts["n_components_90"] - 1] * 100:.2f}% of the variance.'
    )

    pca_figure = px.scatter(
        results,
        x="PC1",
        y="PC2",
        hover_data=["customer_id"],
        title="Two-Dimensional PCA Visualisation",
        opacity=0.65,
    )
    st.plotly_chart(pca_figure, use_container_width=True)

with tabs[3]:
    X_pca = artifacts["X_pca"]
    labels = results["cluster"]
    metrics_col1, metrics_col2, metrics_col3 = st.columns(3)
    metrics_col1.metric("Silhouette", f"{silhouette_score(X_pca, labels):.4f}")
    metrics_col2.metric("Davies-Bouldin", f"{davies_bouldin_score(X_pca, labels):.4f}")
    metrics_col3.metric(
        "Calinski-Harabasz", f"{calinski_harabasz_score(X_pca, labels):.2f}"
    )

    cluster_figure = px.scatter(
        results,
        x="PC1",
        y="PC2",
        color="segment_name",
        hover_data=["customer_id", "total_orders", "total_revenue"],
        title="K-Means Customer Segments",
        opacity=0.7,
    )
    st.plotly_chart(cluster_figure, use_container_width=True)

    profile = results.groupby("segment_name")[NUMERICAL_FEATURES].mean().round(2)
    profile.insert(0, "customer_count", results.groupby("segment_name").size())
    st.subheader("Segment profiles")
    st.dataframe(profile, use_container_width=True)
    st.caption("Segment names are interpretations based on the available customer attributes.")

with tabs[4]:
    col1, col2, col3 = st.columns(3)
    col1.metric("Isolation Forest anomalies", int(results["isolation_anomaly"].sum()))
    col2.metric("LOF anomalies", int(results["lof_anomaly"].sum()))
    col3.metric(
        "Detected by both",
        int((results["anomaly_status"] == "Detected by Both").sum()),
    )

    anomaly_figure = px.scatter(
        results,
        x="PC1",
        y="PC2",
        color="anomaly_status",
        hover_data=[
            "customer_id",
            "most_unusual_feature",
            "maximum_absolute_z_score",
        ],
        title="Normal and Unusual Customer Profiles",
        opacity=0.75,
        color_discrete_map={
            "Normal": "#7aa6c2",
            "Detected by Both": "#d62728",
            "Isolation Forest Only": "#ff7f0e",
            "LOF Only": "#9467bd",
        },
    )
    st.plotly_chart(anomaly_figure, use_container_width=True)
    st.warning(
        "Anomalies are unusual records requiring investigation; they are not automatically "
        "classified as fraud or misconduct."
    )
    anomaly_table = results[results["requires_investigation"] == 1].sort_values(
        ["maximum_absolute_z_score", "isolation_anomaly_score"], ascending=False
    )
    st.dataframe(anomaly_table, use_container_width=True)

with tabs[5]:
    st.write("Enter an aggregated customer profile to assign a segment and anomaly indicators.")
    with st.form("new_customer_form"):
        input_values = {}
        left, right = st.columns(2)
        for index, feature in enumerate(NUMERICAL_FEATURES):
            default = float(results[feature].median())
            minimum = 0.0
            step = 1.0 if feature in {
                "total_orders",
                "total_quantity",
                "category_diversity",
                "payment_method_diversity",
            } else 0.01
            container = left if index % 2 == 0 else right
            input_values[feature] = container.number_input(
                feature.replace("_", " ").title(),
                min_value=minimum,
                value=default,
                step=step,
            )

        for feature in CATEGORICAL_FEATURES:
            input_values[feature] = st.selectbox(
                feature.replace("_", " ").title(),
                sorted(results[feature].dropna().unique().tolist()),
            )

        analyse_new = st.form_submit_button("Analyse customer")

    if analyse_new:
        new_customer = pd.DataFrame([input_values])
        new_processed = artifacts["preprocessor"].transform(new_customer)
        new_pca = artifacts["pca_selected"].transform(new_processed)
        cluster = int(artifacts["kmeans"].predict(new_pca)[0])
        isolation_prediction = int(artifacts["isolation_forest"].predict(new_pca)[0])
        isolation_score = float(
            -artifacts["isolation_forest"].decision_function(new_pca)[0]
        )
        lof_prediction = int(artifacts["lof_novelty"].predict(new_pca)[0])
        st.success(f'Segment: {artifacts["segment_map"][cluster]}')
        result_col1, result_col2 = st.columns(2)
        result_col1.metric(
            "Isolation Forest",
            "Requires investigation" if isolation_prediction == -1 else "Normal",
        )
        result_col2.metric(
            "Local Outlier Factor",
            "Requires investigation" if lof_prediction == -1 else "Normal",
        )
        st.write(f"Isolation Forest anomaly score: {isolation_score:.4f}")

with tabs[6]:
    csv_bytes = results.to_csv(index=False).encode("utf-8")
    st.download_button(
        "Download customer results as CSV",
        data=csv_bytes,
        file_name="customer_segmentation_anomaly_results.csv",
        mime="text/csv",
    )

    if st.button("Save processed data and fitted models locally"):
        try:
            save_artifacts(artifacts, results)
            st.success("Saved to the data and models folders.")
        except OSError as exc:
            st.error(f"The files could not be saved: {exc}")
