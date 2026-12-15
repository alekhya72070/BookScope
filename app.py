
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm
import time
from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="BookScope | Bookstore Intelligence",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --------------------------------------------------
# DESIGN / CSS
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

.stApp {
    background: #f4f7fb;
    color: #172b4d;
}

[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #10243a, #173c50);
}

[data-testid="stSidebar"] * {
    color: #ffffff;
}

.sidebar-title {
    font-size: 27px;
    font-weight: 800;
    color: #ffffff;
    padding: 12px 0 2px 0;
}

.sidebar-subtitle {
    color: #a9c6d2;
    font-size: 11px;
    letter-spacing: 2px;
    margin-bottom: 25px;
}

.upload-heading {
    color: #ffffff;
    font-size: 14px;
    font-weight: 700;
    margin-top: 20px;
    margin-bottom: 8px;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: #ffffff !important;
    border-radius: 12px !important;
    padding: 12px !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] * {
    color: #183b50 !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: #087e8b !important;
    border: none !important;
    color: #ffffff !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] button * {
    color: #ffffff !important;
}

[data-testid="stSidebar"] [data-testid="stFileUploader"] small {
    color: #526575 !important;
}

.main-title {
    font-size: 34px;
    font-weight: 800;
    color: #102f46;
    margin-bottom: 3px;
}

.main-subtitle {
    font-size: 14px;
    color: #718096;
    margin-bottom: 24px;
}

.hero {
    background: linear-gradient(120deg, #102f46, #087e8b);
    padding: 30px;
    border-radius: 18px;
    color: white;
    margin-bottom: 24px;
}

.hero h1 {
    color: white;
    font-size: 30px;
    margin-bottom: 8px;
}

.hero p {
    color: #d9edf2;
    font-size: 14px;
}

.metric-card {
    background: white;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #e5ebf2;
    box-shadow: 0 3px 12px rgba(20, 50, 70, 0.04);
}

.metric-label {
    font-size: 12px;
    color: #758398;
    font-weight: 600;
}

.metric-value {
    font-size: 28px;
    font-weight: 800;
    color: #123c53;
    margin-top: 7px;
}

.section-title {
    font-size: 21px;
    font-weight: 750;
    color: #173b50;
    margin-top: 18px;
    margin-bottom: 12px;
}

div[data-testid="stMetric"] {
    background: white;
    border: 1px solid #e5ebf2;
    padding: 15px;
    border-radius: 12px;
}

.stTabs [data-baseweb="tab"] {
    font-weight: 600;
}

.stButton button, .stDownloadButton button {
    background: #087e8b;
    color: white;
    border: none;
    border-radius: 8px;
    font-weight: 600;
}

.stButton button:hover, .stDownloadButton button:hover {
    background: #075e69;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

st.sidebar.markdown(
    '<div class="sidebar-title">📚 BookScope</div>'
    '<div class="sidebar-subtitle">BOOKSTORE INTELLIGENCE</div>',
    unsafe_allow_html=True
)

st.sidebar.markdown(
    '<div class="upload-heading">UPLOAD DATASET</div>',
    unsafe_allow_html=True
)

uploaded_file = st.sidebar.file_uploader(
    "Choose a CSV file",
    type=["csv"],
    label_visibility="collapsed"
)

if uploaded_file is not None:
    try:
        df = pd.read_csv(uploaded_file)
    except Exception as e:
        st.error(f"Unable to read the uploaded CSV: {e}")
        st.stop()
else:
    dataset_path = Path("Books data.csv")
    if dataset_path.exists():
        df = pd.read_csv(dataset_path)
    else:
        st.markdown("""
        <div class="hero">
            <h1>Welcome to BookScope</h1>
            <p>Upload your bookstore inventory CSV file from the sidebar to begin exploring your data.</p>
        </div>
        """, unsafe_allow_html=True)
        st.info("Please upload your CSV dataset to continue.")
        st.stop()

# --------------------------------------------------
# DATA PREPARATION
# --------------------------------------------------

df.columns = df.columns.astype(str).str.strip()

for col in df.select_dtypes(include="object").columns:
    df[col] = df[col].map(lambda x: x.strip() if isinstance(x, str) else x)

numeric_columns = [
    "Price (TK)",
    "Copies Left",
    "Book Length (Pages)",
    "Wished Users",
    "Ratings",
    "Reviews"
]

for col in numeric_columns:
    if col in df.columns:
        values = df[col].astype(str).str.replace(",", "", regex=False)
        values = values.str.replace(r"[^0-9.\-]", "", regex=True)
        df[col] = pd.to_numeric(values, errors="coerce")

required = ["Copies Left", "Price (TK)", "Book Length (Pages)"]
missing_required = [c for c in required if c not in df.columns]

if missing_required:
    st.error("Required columns missing: " + ", ".join(missing_required))
    st.stop()

# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

st.sidebar.markdown("---")
st.sidebar.markdown("### NAVIGATION")

page = st.sidebar.radio(
    "Select a section",
    [
        "Dashboard",
        "Data Explorer",
        "Data Preparation",
        "Statistical Insights",
        "Predictive Analytics",
        "Processing Center",
        "Reports & Findings"
    ],
    label_visibility="collapsed"
)

st.sidebar.markdown("---")
st.sidebar.caption("BookScope | Inventory Analytics")


# --------------------------------------------------
# COMMON FUNCTIONS
# --------------------------------------------------

def heading(title, subtitle=""):
    st.markdown(f'<div class="main-title">{title}</div>', unsafe_allow_html=True)
    if subtitle:
        st.markdown(
            f'<div class="main-subtitle">{subtitle}</div>',
            unsafe_allow_html=True
        )


def metric_card(label, value):
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
    </div>
    """, unsafe_allow_html=True)


def get_clean_numeric_data(data):
    return data.select_dtypes(include=np.number).copy()


def regression_data(data):
    model_data = data[
        ["Copies Left", "Price (TK)", "Book Length (Pages)"]
    ].dropna()
    X = model_data[["Price (TK)", "Book Length (Pages)"]]
    y = model_data["Copies Left"]
    return X, y, model_data


# --------------------------------------------------
# DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    heading("Dashboard", "A complete overview of bookstore inventory and availability.")

    st.markdown("""
    <div class="hero">
        <h1>Understand Your Bookstore Better.</h1>
        <p>Explore inventory patterns, book categories, stock availability and analytical insights through BookScope.</p>
    </div>
    """, unsafe_allow_html=True)

    total_records = len(df)
    total_attributes = len(df.columns)

    categories = (
        df["Category"].nunique()
        if "Category" in df.columns else 0
    )

    available = (
        df["Stock Status"].astype(str).str.lower().str.contains("in stock").sum()
        if "Stock Status" in df.columns else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        metric_card("TOTAL RECORDS", f"{total_records:,}")
    with c2:
        metric_card("DATA ATTRIBUTES", f"{total_attributes}")
    with c3:
        metric_card("BOOK CATEGORIES", f"{categories}")
    with c4:
        metric_card("AVAILABLE TITLES", f"{available}")

    st.markdown('<div class="section-title">Inventory Overview</div>', unsafe_allow_html=True)

    col1, col2 = st.columns(2)

    with col1:
        if "Category" in df.columns:
            category_data = df["Category"].fillna("Unknown").value_counts().reset_index()
            category_data.columns = ["Category", "Books"]

            fig = px.bar(
                category_data,
                x="Category",
                y="Books",
                title="Category Distribution",
                color="Books",
                color_continuous_scale="Teal"
            )
            fig.update_layout(
                template="plotly_white",
                xaxis_title="Book Category",
                yaxis_title="Number of Books",
                showlegend=False
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "Stock Status" in df.columns:
            stock_data = df["Stock Status"].fillna("Unknown").value_counts().reset_index()
            stock_data.columns = ["Stock Status", "Count"]

            fig = px.pie(
                stock_data,
                names="Stock Status",
                values="Count",
                hole=0.55,
                title="Stock Availability",
                color_discrete_sequence=["#087e8b", "#f2b84b", "#7b91a8"]
            )
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

    st.markdown('<div class="section-title">Inventory Preview</div>', unsafe_allow_html=True)
    st.dataframe(df.head(8), use_container_width=True, hide_index=True)


# --------------------------------------------------
# DATA EXPLORER
# --------------------------------------------------

elif page == "Data Explorer":

    heading("Data Explorer", "Explore records, attributes and bookstore inventory details.")

    tab1, tab2, tab3 = st.tabs([
        "Dataset Preview",
        "Column Information",
        "Category Analysis"
    ])

    with tab1:
        st.markdown("### Complete Dataset")
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Dataset",
            df.to_csv(index=False).encode("utf-8"),
            "bookscope_dataset.csv",
            "text/csv"
        )

    with tab2:
        info = pd.DataFrame({
            "Attribute": df.columns,
            "Data Type": [str(df[c].dtype) for c in df.columns],
            "Non-Null Values": [df[c].count() for c in df.columns],
            "Missing Values": [df[c].isna().sum() for c in df.columns],
            "Unique Values": [df[c].nunique(dropna=True) for c in df.columns]
        })
        st.dataframe(info, use_container_width=True, hide_index=True)

    with tab3:
        if "Category" in df.columns:
            cat = df.groupby("Category", dropna=False).size().reset_index(name="Book Count")
            cat["Category"] = cat["Category"].fillna("Unknown")
            st.dataframe(cat.sort_values("Book Count", ascending=False),
                         use_container_width=True, hide_index=True)

            fig = px.treemap(
                cat,
                path=["Category"],
                values="Book Count",
                title="Book Category Composition",
                color="Book Count",
                color_continuous_scale="Teal"
            )
            st.plotly_chart(fig, use_container_width=True)


# --------------------------------------------------
# DATA PREPARATION
# --------------------------------------------------

elif page == "Data Preparation":

    heading("Data Preparation", "Review data quality and prepare attributes for analysis.")

    tab1, tab2, tab3 = st.tabs([
        "Data Quality",
        "Missing Values",
        "Prepared Data"
    ])

    with tab1:
        st.markdown("### Dataset Structure")

        a, b, c = st.columns(3)
        a.metric("Rows", len(df))
        b.metric("Columns", len(df.columns))
        c.metric("Duplicate Rows", int(df.duplicated().sum()))

        st.markdown("### Data Types")
        dtype_table = pd.DataFrame({
            "Column": df.columns,
            "Type": [str(df[col].dtype) for col in df.columns]
        })
        st.dataframe(dtype_table, use_container_width=True, hide_index=True)

    with tab2:
        missing = df.isnull().sum().reset_index()
        missing.columns = ["Attribute", "Missing Values"]
        missing["Missing Percentage"] = (
            missing["Missing Values"] / max(len(df), 1) * 100
        ).round(2)

        st.dataframe(missing, use_container_width=True, hide_index=True)

        fig = px.bar(
            missing,
            x="Attribute",
            y="Missing Values",
            title="Missing Values by Attribute",
            color="Missing Values",
            color_continuous_scale="Teal"
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

    with tab3:
        prepared = df.copy()

        for col in prepared.select_dtypes(include="object").columns:
            prepared[col] = prepared[col].fillna("Unknown")

        for col in prepared.select_dtypes(include=np.number).columns:
            if prepared[col].notna().any():
                prepared[col] = prepared[col].fillna(prepared[col].median())

        st.success("A prepared copy is available for exploration. The uploaded source file is not modified.")
        st.dataframe(prepared, use_container_width=True, hide_index=True)

        st.download_button(
            "Download Prepared Dataset",
            prepared.to_csv(index=False).encode("utf-8"),
            "bookscope_prepared_data.csv",
            "text/csv"
        )


# --------------------------------------------------
# STATISTICAL INSIGHTS
# --------------------------------------------------

elif page == "Statistical Insights":

    heading("Statistical Insights", "Understand inventory characteristics, relationships and sampling behaviour.")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Descriptive Statistics",
        "Regression Analysis",
        "Sampling Analysis",
        "Hypothesis Testing"
    ])

    numeric_df = get_clean_numeric_data(df)

    with tab1:
        st.markdown("### Numerical Summary")

        if len(numeric_df.columns) > 0:
            st.dataframe(
                numeric_df.describe().T.round(3),
                use_container_width=True
            )

            selected_col = st.selectbox(
                "Select an attribute for distribution analysis",
                numeric_df.columns
            )

            fig = px.histogram(
                numeric_df,
                x=selected_col,
                nbins=15,
                title=f"Distribution of {selected_col}",
                color_discrete_sequence=["#087e8b"]
            )
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

            if "Price (TK)" in df.columns and "Book Length (Pages)" in df.columns:
                fig = px.scatter(
                    df,
                    x="Price (TK)",
                    y="Book Length (Pages)",
                    color="Category" if "Category" in df.columns else None,
                    title="Relationship Between Price and Book Length"
                )
                fig.update_layout(template="plotly_white")
                st.plotly_chart(fig, use_container_width=True)

    with tab2:
        st.markdown("### Regression Analysis")
        X, y, model_data = regression_data(df)

        if len(model_data) >= 4:
            X_const = sm.add_constant(X)
            model = sm.OLS(y, X_const).fit()

            predictions = model.predict(X_const)

            mae = mean_absolute_error(y, predictions)
            mse = mean_squared_error(y, predictions)
            rmse = np.sqrt(mse)

            m1, m2, m3 = st.columns(3)
            m1.metric("R-squared", f"{model.rsquared:.4f}")
            m2.metric("MAE", f"{mae:.3f}")
            m3.metric("RMSE", f"{rmse:.3f}")

            st.markdown("#### Regression Coefficients")
            coef_table = pd.DataFrame({
                "Variable": model.params.index,
                "Coefficient": model.params.values,
                "P-value": model.pvalues.values
            })
            st.dataframe(coef_table.round(6), use_container_width=True, hide_index=True)

            st.markdown("#### Actual vs Predicted Copies")
            plot_df = pd.DataFrame({
                "Actual Copies": y.values,
                "Predicted Copies": predictions.values
            })
            fig = px.scatter(
                plot_df,
                x="Actual Copies",
                y="Predicted Copies",
                title="Actual vs Predicted Values"
            )
            fig.add_trace(go.Scatter(
                x=[y.min(), y.max()],
                y=[y.min(), y.max()],
                mode="lines",
                name="Ideal Prediction"
            ))
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

            residuals = y.values - predictions.values
            residual_df = pd.DataFrame({
                "Predicted Copies": predictions.values,
                "Residual": residuals
            })
            fig = px.scatter(
                residual_df,
                x="Predicted Copies",
                y="Residual",
                title="Regression Residual Plot"
            )
            fig.add_hline(y=0, line_dash="dash")
            fig.update_layout(template="plotly_white")
            st.plotly_chart(fig, use_container_width=True)

            with st.expander("Full Regression Summary"):
                st.text(model.summary())

            st.caption("These regression metrics are calculated on the same records used to fit this descriptive OLS model; they are not independent test-set scores.")
        else:
            st.warning("Not enough complete records for regression analysis.")

    with tab3:
        st.markdown("### Sampling Analysis")
        st.write(
            "Compare different sample sizes to understand data coverage "
            "and the time required to create each sample."
        )

        sample_results = []
        sample_frames = {}

        for percentage in [25, 50, 75, 100]:
            start = time.perf_counter()

            sample_n = max(1, int(np.ceil(len(df) * percentage / 100)))
            sample_n = min(sample_n, len(df))

            sample = df.sample(
                n=sample_n,
                random_state=42
            )

            elapsed = time.perf_counter() - start
            sample_frames[percentage] = sample

            category_count = (
                sample["Category"].nunique()
                if "Category" in sample.columns else 0
            )

            sample_results.append({
                "Sample Size": f"{percentage}%",
                "Records": len(sample),
                "Categories Represented": category_count,
                "Sampling Time (seconds)": elapsed
            })

        sample_table = pd.DataFrame(sample_results)
        st.dataframe(
            sample_table.style.format({
                "Sampling Time (seconds)": "{:.6f}"
            }),
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            sample_table,
            x="Sample Size",
            y="Records",
            title="Records Across Different Sample Sizes",
            color="Records",
            color_continuous_scale="Teal"
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        fig = px.line(
            sample_table,
            x="Sample Size",
            y="Sampling Time (seconds)",
            markers=True,
            title="Sampling Time Comparison"
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        fig = px.bar(
            sample_table,
            x="Sample Size",
            y="Categories Represented",
            title="Category Coverage Across Sample Sizes",
            color="Categories Represented",
            color_continuous_scale="Teal"
        )
        fig.update_layout(template="plotly_white")
        st.plotly_chart(fig, use_container_width=True)

        chosen_sample = st.selectbox(
            "Preview a sample",
            [25, 50, 75, 100],
            format_func=lambda x: f"{x}% sample"
        )
        st.dataframe(
            sample_frames[chosen_sample],
            use_container_width=True,
            hide_index=True
        )

        st.caption("Samples are independently drawn with a fixed random seed. Timing measures sample creation only, not the full analysis pipeline.")

    with tab4:
        st.markdown("### Hypothesis Testing")

        X, y, model_data = regression_data(df)

        if len(model_data) >= 4:
            test_model = sm.OLS(y, sm.add_constant(X)).fit()

            alpha = 0.05
            p_value = float(test_model.f_pvalue)
            f_stat = float(test_model.fvalue)

            st.markdown("**Null Hypothesis (H0):** Price and book length have no significant linear relationship with available copies.")

            st.markdown("**Alternative Hypothesis (H1):** At least one predictor has a significant linear relationship with available copies.")

            h1, h2, h3 = st.columns(3)
            h1.metric("Significance Level", f"{alpha:.2f}")
            h2.metric("F-statistic", f"{f_stat:.4f}")
            h3.metric("P-value", f"{p_value:.4f}")

            if p_value < alpha:
                decision = "Reject H0"
                explanation = "The overall regression is statistically significant at the 5% level."
                st.success(decision + " — " + explanation)
            else:
                decision = "Fail to reject H0"
                explanation = "The overall regression is not statistically significant at the 5% level."
                st.warning(decision + " — " + explanation)

            result_table = pd.DataFrame({
                "Test Component": [
                    "Null Hypothesis",
                    "Alternative Hypothesis",
                    "Significance Level",
                    "F-statistic",
                    "P-value",
                    "Decision"
                ],
                "Result": [
                    "No significant linear relationship",
                    "At least one significant relationship",
                    alpha,
                    f_stat,
                    p_value,
                    decision
                ]
            })

            st.markdown("#### Hypothesis Test Results")
            st.dataframe(result_table, use_container_width=True, hide_index=True)

            st.download_button(
                "Download Hypothesis Test Results",
                result_table.to_csv(index=False).encode("utf-8"),
                "hypothesis_test_results.csv",
                "text/csv"
            )
        else:
            st.warning("Not enough complete records for hypothesis testing.")


# --------------------------------------------------
# PREDICTIVE ANALYTICS
# --------------------------------------------------

elif page == "Predictive Analytics":

    heading("Predictive Analytics", "Compare machine learning models for estimating available book copies.")

    X, y, model_data = regression_data(df)

    if len(model_data) < 10:
        st.warning("At least 10 complete records are recommended for this model comparison.")
    else:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.20,
            random_state=42
        )

        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Random Forest": RandomForestRegressor(
                n_estimators=100,
                random_state=42
            )
        }

        results = []
        predictions = {}

        for name, model in models.items():
            model.fit(X_train, y_train)
            pred = model.predict(X_test)
            predictions[name] = pred

            results.append({
                "Model": name,
                "MAE": mean_absolute_error(y_test, pred),
                "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                "R-squared": r2_score(y_test, pred)
            })

        results_df = pd.DataFrame(results)

        st.markdown("### Model Performance Comparison")
        st.dataframe(
            results_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            results_df,
            x="Model",
            y="MAE",
            color="Model",
            title="Mean Absolute Error Comparison"
        )
        fig.update_layout(template="plotly_white", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        fig = px.bar(
            results_df,
            x="Model",
            y="RMSE",
            color="Model",
            title="Root Mean Squared Error Comparison"
        )
        fig.update_layout(template="plotly_white", showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

        chosen_model = st.selectbox(
            "Select model for prediction details",
            list(models.keys())
        )

        selected_predictions = pd.DataFrame({
            "Actual Copies": y_test.values,
            "Predicted Copies": predictions[chosen_model]
        })

        st.markdown(f"### {chosen_model}: Actual vs Predicted")
        st.dataframe(
            selected_predictions.round(3),
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Model Comparison",
            results_df.to_csv(index=False).encode("utf-8"),
            "model_comparison.csv",
            "text/csv"
        )

        st.caption("Model scores are based on a single 80:20 train-test split. A small dataset can produce unstable estimates; predictions should be treated as experimental.")


# --------------------------------------------------
# PROCESSING CENTER
# --------------------------------------------------

elif page == "Processing Center":

    heading("Processing Center", "Run batch-style data operations and review processing summaries.")

    st.markdown("""
    <div class="hero">
        <h1>Data Processing Workspace</h1>
        <p>Review the dataset, apply basic transformations and inspect processing output.</p>
    </div>
    """, unsafe_allow_html=True)

    if st.button("Run Data Processing"):
        start = time.perf_counter()

        processed = df.copy()
        processed.columns = processed.columns.astype(str).str.strip()

        for col in processed.select_dtypes(include="object").columns:
            processed[col] = processed[col].map(
                lambda x: x.strip() if isinstance(x, str) else x
            )

        elapsed = time.perf_counter() - start

        st.success("Batch data processing completed.")

        c1, c2, c3 = st.columns(3)
        c1.metric("Processed Records", len(processed))
        c2.metric("Attributes", len(processed.columns))
        c3.metric("Processing Time", f"{elapsed:.6f} sec")

        st.markdown("### Processed Data Preview")
        st.dataframe(processed.head(10), use_container_width=True, hide_index=True)

        st.download_button(
            "Download Processed Data",
            processed.to_csv(index=False).encode("utf-8"),
            "bookscope_processed_data.csv",
            "text/csv"
        )

    st.info("This section performs local Pandas batch processing. It does not represent distributed PySpark processing or live streaming.")


# --------------------------------------------------
# REPORTS & FINDINGS
# --------------------------------------------------

elif page == "Reports & Findings":

    heading("Reports & Findings", "Review key observations and export analytical results.")

    st.markdown("### Dataset Summary")

    summary = pd.DataFrame({
        "Measure": [
            "Total Records",
            "Total Attributes",
            "Duplicate Records",
            "Missing Cells"
        ],
        "Value": [
            len(df),
            len(df.columns),
            int(df.duplicated().sum()),
            int(df.isna().sum().sum())
        ]
    })

    st.dataframe(summary, use_container_width=True, hide_index=True)

    st.markdown("### Key Findings")

    if "Category" in df.columns:
        top_category = df["Category"].mode(dropna=True)
        if not top_category.empty:
            st.write(
                f"- Most frequently represented category: **{top_category.iloc[0]}**."
            )

    if "Stock Status" in df.columns:
        stock_counts = df["Stock Status"].value_counts(dropna=True)
        if not stock_counts.empty:
            st.write(
                f"- Most common stock status: **{stock_counts.index[0]}** "
                f"({stock_counts.iloc[0]} records)."
            )

    if "Price (TK)" in df.columns:
        st.write(
            f"- Average book price: **{df['Price (TK)'].mean():.2f} TK**."
        )

    if "Copies Left" in df.columns:
        st.write(
            f"- Average copies left: **{df['Copies Left'].mean():.2f}**."
        )

    st.markdown("### Missing Value Report")

    missing_report = pd.DataFrame({
        "Attribute": df.columns,
        "Missing Values": [df[col].isna().sum() for col in df.columns],
        "Missing Percentage": [
            round(df[col].isna().mean() * 100, 2)
            for col in df.columns
        ]
    })

    st.dataframe(missing_report, use_container_width=True, hide_index=True)

    st.download_button(
        "Download Findings Report",
        missing_report.to_csv(index=False).encode("utf-8"),
        "bookscope_findings.csv",
        "text/csv"
    )

    st.markdown("""
    <div class="hero">
        <h1>BookScope</h1>
        <p>Turning bookstore inventory data into meaningful analytical insights.</p>
    </div>
    """, unsafe_allow_html=True)