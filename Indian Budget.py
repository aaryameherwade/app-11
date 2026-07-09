# ==========================================================
# 🇮🇳 AI Budget Prediction System
# Cell 1 - Imports & Streamlit Setup
# ==========================================================

# Install Streamlit if not already installed
!pip install streamlit -qq
!pip install reportlab -qq

import os
import io
import time
import warnings

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import (
    RandomForestRegressor,
    GradientBoostingRegressor,
    ExtraTreesRegressor,
    AdaBoostRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Table,
    TableStyle
)

from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet

warnings.filterwarnings("ignore")

# ==========================================================
# PAGE CONFIG
# ==========================================================

st.set_page_config(
    page_title="🇮🇳 AI Budget Prediction System",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================================
# SIMPLE CSS
# ==========================================================

st.markdown("""
<style>

.main{
    background:#F5F7FA;
}

.stButton>button{
    width:100%;
    border-radius:10px;
    height:45px;
    font-weight:bold;
}

.metric-card{
    padding:15px;
    border-radius:10px;
    background:white;
    box-shadow:0px 2px 8px rgba(0,0,0,0.1);
}

</style>
""", unsafe_allow_html=True)

# ==========================================================
# TITLE
# ==========================================================

st.title("🇮🇳 AI Budget Prediction System")

st.caption(
    "Machine Learning Based Prediction of India's Future Union Budget"
)
# ==========================================================
# Cell 2 - Sidebar & Dataset Loading
# ==========================================================

# Sidebar
st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(
    "Go To",
    [
        "🏠 Home",
        "📂 Dataset Explorer",
        "📊 Visualizations",
        "🤖 Machine Learning",
        "🔮 Prediction",
        "📈 Analytics",
        "📄 Reports",
        "ℹ️ About"
    ]
)

st.sidebar.markdown("---")

uploaded_file = st.sidebar.file_uploader(
    "📂 Upload Budget CSV",
    type=["csv"]
)

# Initialize df outside the conditional blocks
df = None

# ==========================================================
# LOAD DATA
# ==========================================================

@st.cache_data
def load_data(file):
    df_loaded = pd.read_csv(file)
    df_loaded.columns = df_loaded.columns.str.strip()

    # Auto detect columns
    year_col = None
    sector_col = None
    budget_col = None

    for col in df_loaded.columns:

        name = col.lower()

        if "year" in name:
            year_col = col

        elif "sector" in name or "ministry" in name:
            sector_col = col

        elif (
            "budget" in name
            or "allocation" in name
            or "amount" in name
        ):
            budget_col = col

    if year_col is None or sector_col is None or budget_col is None:
        raise ValueError(
            "CSV must contain Year, Sector and Budget Allocation columns."
        )

    df_loaded = df_loaded.rename(
        columns={
            year_col: "Year",
            sector_col: "Sector",
            budget_col: "Budget_Allocation"
        }
    )

    df_loaded["Year"] = df_loaded["Year"].astype(int)

    df_loaded["Budget_Allocation"] = pd.to_numeric(
        df_loaded["Budget_Allocation"],
        errors="coerce"
    )

    df_loaded.dropna(inplace=True)

    return df_loaded


# ==========================================================
# DEFAULT DATASET
# ==========================================================

if uploaded_file is not None:

    df = load_data(uploaded_file)

elif os.path.exists("budget.csv"):

    df = load_data("budget.csv")

else:

    st.warning("Upload a Budget CSV file from the sidebar.")
    st.stop() # Stop the app if no data is available

# ==========================================================
# QUICK STATS
# ==========================================================

# Only display quick stats if df is successfully loaded
if df is not None:
    st.sidebar.markdown("### 📊 Quick Statistics")

    st.sidebar.write(f"📅 Years : {df['Year'].nunique()}")

    st.sidebar.write(f"🏛️ Sectors : {df['Sector'].nunique()}")

    st.sidebar.write(f"📄 Records : {len(df)}")

    st.sidebar.write(
        f"💰 Total Budget : ₹ {df['Budget_Allocation'].sum():,.0f}"
    )

    st.sidebar.markdown("---")

    st.sidebar.success("Dataset Loaded Successfully ✅")

# ==========================================================
# 🏠 HOME PAGE
# ==========================================================

if page == "🏠 Home":

    if df is not None:
        st.header("🏠 Dashboard")

        latest_year = df["Year"].max()

        latest_data = df[df["Year"] == latest_year]

        total_budget = latest_data["Budget_Allocation"].sum()
        avg_budget = latest_data["Budget_Allocation"].mean()
        highest_budget = latest_data["Budget_Allocation"].max()
        lowest_budget = latest_data["Budget_Allocation"].min()

        # ===========================
        # METRICS
        # ===========================

        c1, c2, c3, c4 = st.columns(4)

        with c1:
            st.metric(
                "📅 Latest Year",
                latest_year
            )

        with c2:
            st.metric(
                "🏛️ Sectors",
                latest_data["Sector"].nunique()
            )

        with c3:
            st.metric(
                "💰 Total Budget",
                f"₹ {total_budget:,.0f}"
            )

        with c4:
            st.metric(
                "📊 Average Budget",
                f"₹ {avg_budget:,.0f}"
            )

        st.divider()

        c5, c6 = st.columns(2)

        with c5:
            st.metric(
                "📈 Highest Allocation",
                f"₹ {highest_budget:,.0f}"
            )

        with c6:
            st.metric(
                "📉 Lowest Allocation",
                f"₹ {lowest_budget:,.0f}"
            )

        st.divider()

        # ===========================
        # PIE CHART
        # ===========================

        st.subheader("🥧 Budget Allocation by Sector")

        fig_pie = px.pie(
            latest_data,
            names="Sector",
            values="Budget_Allocation",
            hole=0.45
        )

        fig_pie.update_layout(
            height=500
        )

        st.plotly_chart(
            fig_pie,
            use_container_width=True
        )

        # ===========================
        # TREND
        # ===========================

        st.subheader("📈 Budget Trend")

        yearly = (
            df.groupby("Year")["Budget_Allocation"]
            .sum()
            .reset_index()
        )

        fig_line = px.line(
            yearly,
            x="Year",
            y="Budget_Allocation",
            markers=True
        )

        fig_line.update_layout(
            height=500
        )

        st.plotly_chart(
            fig_line,
            use_container_width=True
        )

        # ===========================
        # TOP SECTORS
        # ===========================

        st.subheader("🏆 Top 10 Sectors")

        top10 = latest_data.sort_values(
            "Budget_Allocation",
            ascending=False
        ).head(10)

        fig_bar = px.bar(
            top10,
            x="Sector",
            y="Budget_Allocation",
            color="Budget_Allocation",
            text="Budget_Allocation"
        )

        fig_bar.update_layout(
            xaxis_tickangle=-45,
            height=550
        )

        st.plotly_chart(
            fig_bar,
            use_container_width=True
        )

        st.divider()

        st.subheader("📋 Latest Budget Dataset")

        st.dataframe(
            latest_data,
            use_container_width=True
        )

        st.success("✅ Dashboard Loaded Successfully")
# ==========================================================
# 📂 DATASET EXPLORER
# ==========================================================

elif page == "📂 Dataset Explorer":

    if df is not None:
        st.header("📂 Dataset Explorer")

        st.write("Explore and analyze the uploaded Union Budget dataset.")

        st.divider()

        # ========================== 
        # SEARCH & FILTER
        # ========================== 

        col1, col2 = st.columns(2)

        with col1:
            search = st.text_input(
                "🔍 Search Sector"
            )

        with col2:
            year = st.selectbox(
                "📅 Filter Year",
                ["All"] + sorted(df["Year"].unique().tolist())
            )

        filtered_df = df.copy()

        if search:
            filtered_df = filtered_df[
                filtered_df["Sector"].str.contains(
                    search,
                    case=False
                )
            ]

        if year != "All":
            filtered_df = filtered_df[
                filtered_df["Year"] == year
            ]

        st.subheader("📋 Dataset Preview")

        st.dataframe(
            filtered_df,
            use_container_width=True,
            height=500
        )

        st.divider()

        # ========================== 
        # DATASET INFORMATION
        # ========================== 

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Rows",
            filtered_df.shape[0]
        )

        c2.metric(
            "Columns",
            filtered_df.shape[1]
        )

        c3.metric(
            "Unique Sectors",
            filtered_df["Sector"].nunique()
        )

        st.divider()

        # ========================== 
        # MISSING VALUES
        # ========================== 

        st.subheader("❌ Missing Values")

        missing = filtered_df.isnull().sum()

        st.dataframe(
            missing.to_frame("Missing Values"),
            use_container_width=True
        )

        st.divider()

        # ========================== 
        # DUPLICATE VALUES
        # ========================== 

        duplicates = filtered_df.duplicated().sum()

        st.metric(
            "Duplicate Rows",
            duplicates
        )

        st.divider()

        # ========================== 
        # DATA TYPES
        # ========================== 

        st.subheader("📝 Data Types")

        dtype_df = pd.DataFrame({
            "Column": filtered_df.columns,
            "Data Type": filtered_df.dtypes.astype(str)
        })

        st.dataframe(
            dtype_df,
            use_container_width=True
        )

        st.divider()

        # ========================== 
        # SUMMARY
        # ========================== 

        st.subheader("📊 Summary Statistics")

        st.dataframe(
            filtered_df.describe(),
            use_container_width=True
        )

        st.divider()

        # ========================== 
        # DOWNLOAD CLEANED DATA
        # ========================== 

        csv = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇ Download Cleaned Dataset",
            csv,
            "clean_budget.csv",
            "text/csv"
        )

        st.success("✅ Dataset Explorer Loaded Successfully")
# ==========================================================
# 📊 VISUALIZATIONS
# ==========================================================

elif page == "📊 Visualizations":

    if df is not None:
        st.header("📊 Budget Visualizations")

        latest_year = df["Year"].max()
        latest_data = df[df["Year"] == latest_year]

        # ========================================== 
        # Yearly Budget Trend
        # ========================================== 

        st.subheader("📈 Yearly Budget Trend")

        yearly = df.groupby("Year")["Budget_Allocation"].sum().reset_index()

        fig = px.line(
            yearly,
            x="Year",
            y="Budget_Allocation",
            markers=True,
            title="Year-wise Budget Allocation"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # ========================================== 
        # Sector Comparison
        # ========================================== 

        st.subheader("🏛 Sector Comparison")

        fig = px.bar(
            latest_data.sort_values(
                "Budget_Allocation",
                ascending=False
            ),
            x="Sector",
            y="Budget_Allocation",
            color="Budget_Allocation",
            text="Budget_Allocation"
        )

        fig.update_layout(
            xaxis_tickangle=-45
        )

        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # ========================================== 
        # Pie Chart
        # ========================================== 

        st.subheader("🥧 Budget Share")

        fig = px.pie(
            latest_data,
            names="Sector",
            values="Budget_Allocation",
            hole=0.4
        )

        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # ========================================== 
        # Top 10 Sectors
        # ========================================== 

        st.subheader("🏆 Top 10 Sectors")

        top10 = latest_data.nlargest(
            10,
            "Budget_Allocation"
        )

        fig = px.bar(
            top10,
            x="Sector",
            y="Budget_Allocation",
            color="Budget_Allocation",
            text="Budget_Allocation"
        )

        fig.update_layout(
            xaxis_tickangle=-45
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.divider()

        # ========================================== 
        # Histogram
        # ========================================== 

        st.subheader("📉 Budget Distribution")

        fig = px.histogram(
            df,
            x="Budget_Allocation",
            nbins=20,
            color_discrete_sequence=["orange"]
        )

        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # ========================================== 
        # Box Plot
        # ========================================== 

        st.subheader("📦 Budget Box Plot")

        fig = px.box(
            df,
            y="Budget_Allocation",
            color="Year"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # ========================================== 
        # Area Chart
        # ========================================== 

        st.subheader("📊 Area Chart")

        fig = px.area(
            yearly,
            x="Year",
            y="Budget_Allocation"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.divider()

        # ========================================== 
        # Treemap
        # ========================================== 

        st.subheader("🌳 Treemap")

        fig = px.treemap(
            latest_data,
            path=["Sector"],
            values="Budget_Allocation",
            color="Budget_Allocation"
        )

        st.plotly_chart(fig, use_container_width=True)

        st.success("✅ Visualizations Loaded Successfully")
# ==========================================================
# 🤖 MACHINE LEARNING
# ==========================================================

elif page == "🤖 Machine Learning":

    if df is not None:
        st.header("🤖 Machine Learning Model")

        data = df.copy()

        encoder = LabelEncoder()
        data["Sector_Code"] = encoder.fit_transform(data["Sector"])

        X = data[["Year", "Sector_Code"]]
        y = data["Budget_Allocation"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        model = RandomForestRegressor(
            n_estimators=100,
            random_state=42
        )

        model.fit(X_train, y_train)

        prediction = model.predict(X_test)

        mae = mean_absolute_error(y_test, prediction)
        rmse = np.sqrt(mean_squared_error(y_test, prediction))
        r2 = r2_score(y_test, prediction)

        st.success("✅ Model Trained Successfully")

        col1, col2, col3 = st.columns(3)

        col1.metric("MAE", f"{mae:.2f}")
        col2.metric("RMSE", f"{rmse:.2f}")
        col3.metric("R² Score", f"{r2:.3f}")

        result = pd.DataFrame({
            "Actual": y_test.values,
            "Predicted": prediction
        })

        st.subheader("Prediction Results")

        st.dataframe(
            result.head(20),
            use_container_width=True
        )

        fig = px.scatter(
            result,
            x="Actual",
            y="Predicted",
            title="Actual vs Predicted Budget"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        joblib.dump(model, "saved_model.pkl")
        joblib.dump(encoder, "label_encoder.pkl")

        st.success("💾 Model Saved Successfully")
# ==========================================================
# 🔮 PREDICTION PAGE
# ==========================================================

elif page == "🔮 Prediction":

    if df is not None:
        st.header("🔮 Budget Prediction")

        if not os.path.exists("saved_model.pkl"):

            st.warning("Please train the model first.")

        else:

            model = joblib.load("saved_model.pkl")
            encoder = joblib.load("label_encoder.pkl")

            latest_year = int(df["Year"].max())

            future_year = st.number_input(
                "Select Future Year",
                min_value=latest_year + 1,
                value=latest_year + 1
            )

            if st.button("Predict Budget"):

                latest = df[df["Year"] == latest_year]

                result = []

                for sector in latest["Sector"]:

                    sector_code = encoder.transform([sector])[0]

                    pred = model.predict([[future_year, sector_code]])[0]

                    previous = latest.loc[
                        latest["Sector"] == sector,
                        "Budget_Allocation"
                    ].values[0]

                    growth = ((pred - previous) / previous) * 100

                    result.append({
                        "Sector": sector,
                        "Previous Budget": previous,
                        "Predicted Budget": round(pred,2),
                        "Growth %": round(growth,2)
                    })

                pred_df = pd.DataFrame(result)

                st.dataframe(
                    pred_df,
                    use_container_width=True
                )

                fig = px.bar(
                    pred_df,
                    x="Sector",
                    y="Predicted Budget",
                    color="Growth %"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                csv = pred_df.to_csv(index=False).encode()

                st.download_button(
                    "Download Prediction CSV",
                    csv,
                    "prediction.csv",
                    "text/csv"
                )
# ==========================================================
# 📈 ANALYTICS PAGE
# ==========================================================

elif page == "📈 Analytics":

    if df is not None:
        st.header("📈 Budget Analytics")

        latest_year = df["Year"].max()
        latest = df[df["Year"] == latest_year]

        total = latest["Budget_Allocation"].sum()
        average = latest["Budget_Allocation"].mean()

        highest = latest.loc[
            latest["Budget_Allocation"].idxmax()
        ]

        lowest = latest.loc[
            latest["Budget_Allocation"].idxmin()
        ]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Total Budget", f"₹ {total:,.0f}")
        c2.metric("Average Budget", f"₹ {average:,.0f}")
        c3.metric("Highest Sector", highest["Sector"])
        c4.metric("Lowest Sector", lowest["Sector"])

        st.divider()

        st.subheader("Top 10 Budget Sectors")

        top10 = latest.sort_values(
            "Budget_Allocation",
            ascending=False
        ).head(10)

        fig = px.bar(
            top10,
            x="Sector",
            y="Budget_Allocation",
            color="Budget_Allocation",
            text="Budget_Allocation"
        )

        fig.update_layout(
            xaxis_tickangle=-45
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.subheader("Budget Distribution")

        fig2 = px.pie(
            latest,
            names="Sector",
            values="Budget_Allocation",
            hole=0.4
        )

        st.plotly_chart(
            fig2,
            use_container_width=True
        )

        st.success("Analytics Completed Successfully ✅")
# ==========================================================
# 📄 REPORTS
# ==========================================================

elif page == "📄 Reports":

    if df is not None:
        st.header("📄 Budget Report")

        latest_year = df["Year"].max()

        latest = df[df["Year"] == latest_year]

        st.subheader("Latest Budget Summary")

        st.write("**Latest Year:**", latest_year)
        st.write("**Total Sectors:**", latest["Sector"].nunique())
        st.write("**Total Budget:** ₹ {:,.0f}".format(
            latest["Budget_Allocation"].sum()
        ))

        report = latest.to_csv(index=False).encode()

        st.download_button(
            "⬇ Download Budget Report (CSV)",
            report,
            file_name="Budget_Report.csv",
            mime="text/csv"
        )

        st.success("Report Ready Successfully ✅")

# The final lines of code outside the conditional blocks will also need df to be defined
# Since st.stop() is now used, these lines won't be reached if df is not defined.
# If they are meant to be part of prediction logic, they should be moved into the prediction block.
# For now, I will comment them out as they refer to `future_year` and `sector_code` which are not defined globally either.
# input_data = pd.DataFrame(
#     [[future_year, sector_code]],
#     columns=["Year", "Sector_Code"]
# )

# pred = model.predict(input_data)[0]
