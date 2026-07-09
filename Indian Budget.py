# ===========================================
# 🇮🇳 AI Budget Prediction System
# app.py (Part 1.1)
# ===========================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import matplotlib.pyplot as plt

from pathlib import Path
from sklearn.preprocessing import LabelEncoder
import joblib

# ------------------------------
# PAGE CONFIG
# ------------------------------

st.set_page_config(
    page_title="🇮🇳 AI Budget Prediction System",
    page_icon="🇮🇳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ------------------------------
# CUSTOM CSS
# ------------------------------

st.markdown("""
<style>

.main{
    background:#f5f7fb;
}

.metric-card{
    background:white;
    border-radius:15px;
    padding:20px;
    box-shadow:0px 4px 12px rgba(0,0,0,.08);
}

.title{
    font-size:38px;
    font-weight:bold;
    color:#0b5ed7;
}

.subtitle{
    color:gray;
    font-size:17px;
}

div[data-testid="stMetric"]{
    background:white;
    border-radius:15px;
    padding:15px;
    box-shadow:0px 3px 10px rgba(0,0,0,.08);
}

.block-container{
    padding-top:1rem;
}

section[data-testid="stSidebar"]{
    background:#001d3d;
    color:white;
}

hr{
    margin-top:20px;
    margin-bottom:20px;
}

</style>
""", unsafe_allow_html=True)

# ------------------------------
# APP TITLE
# ------------------------------

st.markdown(
    "<div class='title'>🇮🇳 AI Budget Prediction System</div>",
    unsafe_allow_html=True
)

st.markdown(
"""
Predict India's Future Union Budget Allocation using Machine Learning.
""")

st.divider()

# ------------------------------
# CACHE DATA
# ------------------------------

@st.cache_data
def load_data(file):

    df = pd.read_csv(file)

    cols = [c.lower().strip() for c in df.columns]
    df.columns = cols

    year_col = None
    sector_col = None
    budget_col = None

    for c in df.columns:

        if "year" in c:
            year_col = c

        elif "sector" in c or "ministry" in c:
            sector_col = c

        elif "budget" in c or "allocation" in c:
            budget_col = c

    if year_col is None:
        st.error("Year column not found.")
        st.stop()

    if sector_col is None:
        st.error("Sector column not found.")
        st.stop()

    if budget_col is None:
        st.error("Budget column not found.")
        st.stop()

    df = df.rename(columns={
        year_col:"Year",
        sector_col:"Sector",
        budget_col:"Budget_Allocation"
    })

    df["Year"] = df["Year"].astype(int)

    df["Budget_Allocation"] = pd.to_numeric(
        df["Budget_Allocation"],
        errors="coerce"
    )

    return df

# ------------------------------
# SIDEBAR
# ------------------------------

st.sidebar.title("🇮🇳 Navigation")

page = st.sidebar.radio(
    "",
    [
        "🏠 Home",
        "📂 Dataset Explorer",
        "📊 Visualizations",
        "🤖 Machine Learning",
        "🔮 Prediction",
        "📈 Analytics",
        "📄 Reports",
        "ℹ About"
    ]
)

st.sidebar.divider()

uploaded_file = st.sidebar.file_uploader(
    "Upload Budget CSV",
    type=["csv"]
)

theme = st.sidebar.selectbox(
    "Theme",
    ["Government Blue","Dark","Light"]
)

st.sidebar.divider()

# ------------------------------
# LOAD DATA
# ------------------------------

DEFAULT_FILE = "budget.csv"

if uploaded_file is not None:
    df = load_data(uploaded_file)

else:
    if Path(DEFAULT_FILE).exists():
        df = load_data(DEFAULT_FILE)
    else:
        st.warning("Upload a CSV file from the sidebar.")
        st.stop()

# ------------------------------
# QUICK STATS
# ------------------------------

total_budget = df["Budget_Allocation"].sum()

avg_budget = df["Budget_Allocation"].mean()

latest_year = df["Year"].max()

highest_budget = df["Budget_Allocation"].max()

lowest_budget = df["Budget_Allocation"].min()

sector_count = df["Sector"].nunique()

year_count = df["Year"].nunique()

st.sidebar.success("Dataset Loaded")

st.sidebar.metric(
    "Years",
    year_count
)

st.sidebar.metric(
    "Sectors",
    sector_count
)

st.sidebar.metric(
    "Latest Year",
    latest_year
)

st.sidebar.metric(
    "Total Budget",
    f"{total_budget:,.0f}"
)

# ------------------------------
# HELPER FUNCTIONS
# ------------------------------

def latest_budget():

    latest = df[df["Year"] == latest_year]

    return latest

def yearly_budget():

    return df.groupby("Year")["Budget_Allocation"].sum().reset_index()

def top_sectors():

    latest = latest_budget()

    return latest.sort_values(
        "Budget_Allocation",
        ascending=False
    )

def format_money(x):

    return f"₹ {x:,.0f} Cr"
  # ============================================================
# HOME PAGE
# ============================================================

if page == "🏠 Home":

    st.markdown("## 🏛 Government Budget Dashboard")

    st.write(
        "Interactive AI dashboard for analysing India's Union Budget."
    )

    st.divider()

    # -----------------------------
    # KPI CARDS
    # -----------------------------

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "📅 Years",
        year_count
    )

    c2.metric(
        "🏢 Sectors",
        sector_count
    )

    c3.metric(
        "📈 Latest Budget Year",
        latest_year
    )

    c4.metric(
        "💰 Total Budget",
        format_money(total_budget)
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Average Allocation",
        format_money(avg_budget)
    )

    c2.metric(
        "Highest Allocation",
        format_money(highest_budget)
    )

    c3.metric(
        "Lowest Allocation",
        format_money(lowest_budget)
    )

    latest_df = latest_budget()

    c4.metric(
        "Latest Records",
        len(latest_df)
    )

    st.divider()

    # -----------------------------
    # DATASET OVERVIEW
    # -----------------------------

    left, right = st.columns([2,1])

    with left:

        st.subheader("Latest Budget Dataset")

        st.dataframe(
            latest_df,
            use_container_width=True,
            height=350
        )

    with right:

        st.subheader("Dataset Information")

        st.info(f"""
**Rows:** {len(df)}

**Columns:** {len(df.columns)}

**Years:** {year_count}

**Sectors:** {sector_count}

**Latest Year:** {latest_year}
""")

    st.divider()

    # -----------------------------
    # PIE CHART
    # -----------------------------

    pie = px.pie(
        latest_df,
        names="Sector",
        values="Budget_Allocation",
        title="Latest Budget Allocation",
        hole=.45
    )

    pie.update_traces(textposition="inside")

    st.plotly_chart(
        pie,
        use_container_width=True
    )

    st.divider()

    # -----------------------------
    # YEARLY TREND
    # -----------------------------

    yearly = yearly_budget()

    fig = px.line(
        yearly,
        x="Year",
        y="Budget_Allocation",
        markers=True,
        title="Overall Budget Trend"
    )

    fig.update_layout(
        xaxis_title="Year",
        yaxis_title="Budget Allocation",
        hovermode="x unified"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # -----------------------------
    # TOP 10 SECTORS
    # -----------------------------

    st.subheader("Top 10 Budget Sectors")

    top10 = latest_df.sort_values(
        "Budget_Allocation",
        ascending=False
    ).head(10)

    bar = px.bar(
        top10,
        x="Budget_Allocation",
        y="Sector",
        orientation="h",
        text="Budget_Allocation",
        color="Budget_Allocation",
        title="Highest Funded Ministries"
    )

    bar.update_layout(
        yaxis=dict(autorange="reversed")
    )

    st.plotly_chart(
        bar,
        use_container_width=True
    )
      # ============================================================
    # BOTTOM 10 SECTORS
    # ============================================================

    st.divider()
    st.subheader("📉 Bottom 10 Budget Sectors")

    bottom10 = latest_df.sort_values(
        "Budget_Allocation",
        ascending=True
    ).head(10)

    fig_bottom = px.bar(
        bottom10,
        x="Budget_Allocation",
        y="Sector",
        orientation="h",
        text="Budget_Allocation",
        color="Budget_Allocation",
        color_continuous_scale="Reds"
    )

    fig_bottom.update_layout(
        yaxis=dict(autorange="reversed"),
        height=500
    )

    st.plotly_chart(fig_bottom, use_container_width=True)

    # ============================================================
    # AREA CHART
    # ============================================================

    st.divider()

    st.subheader("📊 Budget Growth Area Chart")

    yearly = (
        df.groupby("Year")["Budget_Allocation"]
        .sum()
        .reset_index()
    )

    fig_area = px.area(
        yearly,
        x="Year",
        y="Budget_Allocation",
        title="Total Budget Allocation Over Years"
    )

    st.plotly_chart(
        fig_area,
        use_container_width=True
    )

    # ============================================================
    # GROWTH RATE
    # ============================================================

    yearly["Growth %"] = (
        yearly["Budget_Allocation"]
        .pct_change()
        * 100
    ).fillna(0)

    st.subheader("📈 Yearly Growth Rate")

    growth = px.bar(
        yearly,
        x="Year",
        y="Growth %",
        text=yearly["Growth %"].round(2),
        color="Growth %"
    )

    growth.update_traces(
        textposition="outside"
    )

    st.plotly_chart(
        growth,
        use_container_width=True
    )

    # ============================================================
    # HISTOGRAM
    # ============================================================

    st.divider()

    st.subheader("📦 Budget Distribution")

    hist = px.histogram(
        df,
        x="Budget_Allocation",
        nbins=30,
        marginal="box",
        title="Distribution of Budget Allocation"
    )

    st.plotly_chart(
        hist,
        use_container_width=True
    )

    # ============================================================
    # BOXPLOT
    # ============================================================

    st.subheader("📦 Budget Box Plot")

    box = px.box(
        df,
        y="Budget_Allocation",
        points="all",
        color="Sector"
    )

    st.plotly_chart(
        box,
        use_container_width=True
    )

    # ============================================================
    # SUMMARY
    # ============================================================

    st.divider()

    with st.expander("📋 Dashboard Summary", expanded=True):

        highest_sector = latest_df.loc[
            latest_df["Budget_Allocation"].idxmax()
        ]

        lowest_sector = latest_df.loc[
            latest_df["Budget_Allocation"].idxmin()
        ]

        col1, col2 = st.columns(2)

        with col1:
            st.success(
                f"""
### Highest Funded Sector

**Sector:** {highest_sector['Sector']}

**Budget:** ₹ {highest_sector['Budget_Allocation']:,.0f} Crore
"""
            )

        with col2:
            st.error(
                f"""
### Lowest Funded Sector

**Sector:** {lowest_sector['Sector']}

**Budget:** ₹ {lowest_sector['Budget_Allocation']:,.0f} Crore
"""
            )

        st.info(f"""
### Dataset Overview

• Total Records : **{len(df)}**

• Number of Years : **{year_count}**

• Number of Sectors : **{sector_count}**

• Latest Budget Year : **{latest_year}**

• Average Allocation : **₹ {avg_budget:,.2f} Crore**

• Total Allocation : **₹ {total_budget:,.0f} Crore**
""")

    st.success("✅ Home Dashboard Loaded Successfully")
  # ============================================================
# DATASET EXPLORER
# ============================================================

elif page == "📂 Dataset Explorer":

    st.title("📂 Dataset Explorer")

    st.write("Explore, filter, analyze and download your budget dataset.")

    st.divider()

    # -----------------------------
    # SEARCH & FILTERS
    # -----------------------------

    col1, col2, col3 = st.columns(3)

    with col1:
        search = st.text_input(
            "🔍 Search Sector",
            ""
        )

    with col2:
        years = ["All"] + sorted(df["Year"].unique().tolist())

        selected_year = st.selectbox(
            "📅 Select Year",
            years
        )

    with col3:
        sectors = ["All"] + sorted(df["Sector"].unique().tolist())

        selected_sector = st.selectbox(
            "🏢 Select Sector",
            sectors
        )

    filtered_df = df.copy()

    if search:
        filtered_df = filtered_df[
            filtered_df["Sector"]
            .str.contains(search, case=False)
        ]

    if selected_year != "All":
        filtered_df = filtered_df[
            filtered_df["Year"] == selected_year
        ]

    if selected_sector != "All":
        filtered_df = filtered_df[
            filtered_df["Sector"] == selected_sector
        ]

    st.divider()

    # -----------------------------
    # SORTING
    # -----------------------------

    col1, col2 = st.columns(2)

    with col1:

        sort_column = st.selectbox(
            "Sort By",
            filtered_df.columns
        )

    with col2:

        ascending = st.checkbox(
            "Ascending",
            value=True
        )

    filtered_df = filtered_df.sort_values(
        by=sort_column,
        ascending=ascending
    )

    # -----------------------------
    # DATA PREVIEW
    # -----------------------------

    st.subheader("📋 Dataset Preview")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        height=450
    )

    st.success(f"Showing {len(filtered_df)} records")

    # -----------------------------
    # DOWNLOAD CSV
    # -----------------------------

    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇ Download Filtered CSV",
        csv,
        file_name="clean_budget_dataset.csv",
        mime="text/csv"
    )

    st.divider()

    # -----------------------------
    # DATA QUALITY
    # -----------------------------

    st.subheader("🧹 Data Quality")

    c1, c2, c3 = st.columns(3)

    with c1:
        st.metric(
            "Missing Values",
            int(df.isnull().sum().sum())
        )

    with c2:
        st.metric(
            "Duplicate Rows",
            int(df.duplicated().sum())
        )

    with c3:
        st.metric(
            "Total Records",
            len(df)
        )

    st.divider()

    # -----------------------------
    # DATA TYPES
    # -----------------------------

    st.subheader("📌 Data Types")

    dtype_df = pd.DataFrame({
        "Column": df.columns,
        "Data Type": df.dtypes.astype(str)
    })

    st.dataframe(
        dtype_df,
        use_container_width=True
    )

    # -----------------------------
    # SUMMARY STATISTICS
    # -----------------------------

    st.divider()

    st.subheader("📊 Summary Statistics")

    st.dataframe(
        df.describe(include="all"),
        use_container_width=True
    )

    # -----------------------------
    # CORRELATION MATRIX
    # -----------------------------

    st.divider()

    st.subheader("📈 Correlation Matrix")

    numeric_df = df.select_dtypes(include=np.number)

    if len(numeric_df.columns) > 1:

        corr = numeric_df.corr()

        heat = px.imshow(
            corr,
            text_auto=True,
            color_continuous_scale="Blues",
            aspect="auto"
        )

        st.plotly_chart(
            heat,
            use_container_width=True
        )

    else:
        st.info("Not enough numeric columns for correlation matrix.")

    # -----------------------------
    # COLUMN INFORMATION
    # -----------------------------

    st.divider()

    st.subheader("📑 Column Information")

    info = pd.DataFrame({
        "Column": df.columns,
        "Missing": df.isna().sum(),
        "Unique": df.nunique(),
        "Data Type": df.dtypes.astype(str)
    })

    st.dataframe(
        info,
        use_container_width=True
    )

    # -----------------------------
    # YEAR WISE RECORDS
    # -----------------------------

    st.divider()

    st.subheader("📅 Records Per Year")

    year_count_df = (
        df.groupby("Year")
        .size()
        .reset_index(name="Records")
    )

    year_chart = px.bar(
        year_count_df,
        x="Year",
        y="Records",
        color="Records",
        text="Records"
    )

    st.plotly_chart(
        year_chart,
        use_container_width=True
    )

    st.success("✅ Dataset Explorer Loaded Successfully")
  # ============================================================
# VISUALIZATIONS
# ============================================================

elif page == "📊 Visualizations":

    st.title("📊 Budget Visualizations")

    st.write("Interactive analysis of India's Union Budget.")

    st.divider()

    # -------------------------------------------------------
    # FILTERS
    # -------------------------------------------------------

    col1, col2 = st.columns(2)

    with col1:

        selected_sector = st.selectbox(
            "Select Sector",
            ["All"] + sorted(df["Sector"].unique().tolist()),
            key="viz_sector"
        )

    with col2:

        selected_year = st.selectbox(
            "Select Year",
            ["All"] + sorted(df["Year"].unique().tolist()),
            key="viz_year"
        )

    viz_df = df.copy()

    if selected_sector != "All":
        viz_df = viz_df[
            viz_df["Sector"] == selected_sector
        ]

    if selected_year != "All":
        viz_df = viz_df[
            viz_df["Year"] == selected_year
        ]

    st.success(f"Showing {len(viz_df)} records")

    st.divider()

    # -------------------------------------------------------
    # YEARLY BUDGET TREND
    # -------------------------------------------------------

    st.subheader("📈 Year vs Budget Allocation")

    yearly = (
        viz_df.groupby("Year")["Budget_Allocation"]
        .sum()
        .reset_index()
    )

    fig = px.line(
        yearly,
        x="Year",
        y="Budget_Allocation",
        markers=True,
        title="Yearly Budget Trend"
    )

    fig.update_layout(
        hovermode="x unified",
        xaxis_title="Year",
        yaxis_title="Budget Allocation"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # -------------------------------------------------------
    # SECTOR COMPARISON
    # -------------------------------------------------------

    st.subheader("🏢 Sector Comparison")

    sector_df = (
        viz_df.groupby("Sector")["Budget_Allocation"]
        .sum()
        .reset_index()
        .sort_values(
            "Budget_Allocation",
            ascending=False
        )
    )

    fig2 = px.bar(
        sector_df,
        x="Sector",
        y="Budget_Allocation",
        color="Budget_Allocation",
        text="Budget_Allocation"
    )

    fig2.update_layout(
        xaxis_tickangle=-45
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )
      # ============================================================
    # TOP 10 SECTORS
    # ============================================================

    st.divider()
    st.subheader("🏆 Top 10 Budget Sectors")

    top10 = (
        sector_df.sort_values(
            "Budget_Allocation",
            ascending=False
        )
        .head(10)
    )

    fig_top = px.bar(
        top10,
        x="Budget_Allocation",
        y="Sector",
        orientation="h",
        color="Budget_Allocation",
        text="Budget_Allocation",
        color_continuous_scale="Viridis",
        title="Top 10 Highest Budget Allocation"
    )

    fig_top.update_layout(
        yaxis=dict(autorange="reversed"),
        height=500
    )

    st.plotly_chart(
        fig_top,
        use_container_width=True
    )

    # ============================================================
    # BOTTOM 10 SECTORS
    # ============================================================

    st.divider()
    st.subheader("📉 Bottom 10 Budget Sectors")

    bottom10 = (
        sector_df.sort_values(
            "Budget_Allocation",
            ascending=True
        )
        .head(10)
    )

    fig_bottom = px.bar(
        bottom10,
        x="Budget_Allocation",
        y="Sector",
        orientation="h",
        color="Budget_Allocation",
        text="Budget_Allocation",
        color_continuous_scale="Reds",
        title="Lowest Budget Allocation"
    )

    fig_bottom.update_layout(
        yaxis=dict(autorange="reversed"),
        height=500
    )

    st.plotly_chart(
        fig_bottom,
        use_container_width=True
    )

    # ============================================================
    # STACKED BAR CHART
    # ============================================================

    st.divider()
    st.subheader("📚 Year-wise Sector Allocation")

    stacked = (
        viz_df.groupby(
            ["Year", "Sector"]
        )["Budget_Allocation"]
        .sum()
        .reset_index()
    )

    fig_stack = px.bar(
        stacked,
        x="Year",
        y="Budget_Allocation",
        color="Sector",
        title="Stacked Budget Allocation"
    )

    st.plotly_chart(
        fig_stack,
        use_container_width=True
    )

    # ============================================================
    # HORIZONTAL COMPARISON
    # ============================================================

    st.divider()
    st.subheader("📊 Horizontal Budget Comparison")

    fig_horizontal = px.bar(
        sector_df,
        x="Budget_Allocation",
        y="Sector",
        orientation="h",
        color="Budget_Allocation",
        color_continuous_scale="Blues"
    )

    st.plotly_chart(
        fig_horizontal,
        use_container_width=True
    )

    # ============================================================
    # CHART DATA DOWNLOAD
    # ============================================================

    st.divider()

    st.subheader("💾 Download Visualization Data")

    csv = sector_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="⬇ Download CSV",
        data=csv,
        file_name="sector_visualization.csv",
        mime="text/csv"
    )

    excel_buffer = io.BytesIO()

    with pd.ExcelWriter(
        excel_buffer,
        engine="openpyxl"
    ) as writer:

        sector_df.to_excel(
            writer,
            index=False,
            sheet_name="Visualization"
        )

    st.download_button(
        label="⬇ Download Excel",
        data=excel_buffer.getvalue(),
        file_name="sector_visualization.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
    )

    st.success("✅ Charts Generated Successfully")
      # ============================================================
    # PIE CHART
    # ============================================================

    st.divider()
    st.subheader("🥧 Budget Allocation Pie Chart")

    pie_df = (
        viz_df.groupby("Sector")["Budget_Allocation"]
        .sum()
        .reset_index()
        .sort_values("Budget_Allocation", ascending=False)
    )

    fig_pie = px.pie(
        pie_df,
        names="Sector",
        values="Budget_Allocation",
        hole=0.45,
        title="Sector-wise Budget Allocation"
    )

    fig_pie.update_traces(
        textposition="inside",
        textinfo="percent+label"
    )

    st.plotly_chart(
        fig_pie,
        use_container_width=True
    )

    # ============================================================
    # DONUT CHART
    # ============================================================

    st.divider()
    st.subheader("🍩 Budget Share")

    fig_donut = px.pie(
        pie_df,
        names="Sector",
        values="Budget_Allocation",
        hole=0.65,
        color_discrete_sequence=px.colors.qualitative.Set3
    )

    fig_donut.update_layout(
        annotations=[
            dict(
                text="Budget",
                x=0.5,
                y=0.5,
                font_size=20,
                showarrow=False
            )
        ]
    )

    st.plotly_chart(
        fig_donut,
        use_container_width=True
    )

    # ============================================================
    # TREEMAP
    # ============================================================

    st.divider()
    st.subheader("🌳 Budget Treemap")

    fig_tree = px.treemap(
        pie_df,
        path=["Sector"],
        values="Budget_Allocation",
        color="Budget_Allocation",
        color_continuous_scale="Viridis",
        title="Budget Allocation Treemap"
    )

    st.plotly_chart(
        fig_tree,
        use_container_width=True
    )

    # ============================================================
    # BUBBLE CHART
    # ============================================================

    st.divider()
    st.subheader("🫧 Bubble Chart")

    bubble_df = pie_df.copy()

    bubble_df["Size"] = (
        bubble_df["Budget_Allocation"]
        / bubble_df["Budget_Allocation"].max()
        * 100
    )

    fig_bubble = px.scatter(
        bubble_df,
        x="Sector",
        y="Budget_Allocation",
        size="Size",
        color="Budget_Allocation",
        hover_name="Sector",
        size_max=60,
        title="Budget Bubble Visualization"
    )

    fig_bubble.update_layout(
        xaxis_tickangle=-45,
        height=600
    )

    st.plotly_chart(
        fig_bubble,
        use_container_width=True
    )

    st.success("✅ Pie, Donut, Treemap & Bubble Charts Generated Successfully")
      # ============================================================
    # SUNBURST CHART
    # ============================================================

    st.divider()
    st.subheader("☀️ Budget Sunburst Chart")

    sunburst_df = viz_df.copy()

    fig_sun = px.sunburst(
        sunburst_df,
        path=["Year", "Sector"],
        values="Budget_Allocation",
        color="Budget_Allocation",
        color_continuous_scale="Viridis",
        title="Year → Sector Budget Distribution"
    )

    st.plotly_chart(
        fig_sun,
        use_container_width=True
    )

    # ============================================================
    # HEATMAP
    # ============================================================

    st.divider()
    st.subheader("🔥 Budget Heatmap")

    heat_df = (
        viz_df.pivot_table(
            index="Sector",
            columns="Year",
            values="Budget_Allocation",
            aggfunc="sum"
        )
        .fillna(0)
    )

    fig_heat = px.imshow(
        heat_df,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="Blues",
        title="Budget Allocation Heatmap"
    )

    st.plotly_chart(
        fig_heat,
        use_container_width=True
    )

    # ============================================================
    # SCATTER PLOT
    # ============================================================

    st.divider()
    st.subheader("📌 Budget Scatter Plot")

    scatter_df = viz_df.copy()

    scatter_df["Budget Rank"] = (
        scatter_df["Budget_Allocation"]
        .rank(ascending=False)
    )

    fig_scatter = px.scatter(
        scatter_df,
        x="Year",
        y="Budget_Allocation",
        color="Sector",
        size="Budget_Allocation",
        hover_name="Sector",
        title="Budget Allocation Scatter Plot"
    )

    st.plotly_chart(
        fig_scatter,
        use_container_width=True
    )

    # ============================================================
    # AREA CHART
    # ============================================================

    st.divider()
    st.subheader("📈 Budget Area Chart")

    area_df = (
        viz_df.groupby("Year")["Budget_Allocation"]
        .sum()
        .reset_index()
    )

    fig_area = px.area(
        area_df,
        x="Year",
        y="Budget_Allocation",
        title="Overall Budget Growth",
        markers=True
    )

    st.plotly_chart(
        fig_area,
        use_container_width=True
    )

    # ============================================================
    # INTERACTIVE DATA TABLE
    # ============================================================

    st.divider()
    st.subheader("📋 Visualization Data")

    st.dataframe(
        viz_df,
        use_container_width=True,
        height=400
    )

    csv = viz_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇ Download Visualization Dataset",
        data=csv,
        file_name="visualization_data.csv",
        mime="text/csv"
    )

    st.success("✅ Sunburst, Heatmap, Scatter & Area Charts Loaded Successfully")
  import time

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

import joblib
# ============================================================
# MACHINE LEARNING
# ============================================================

elif page == "🤖 Machine Learning":

    st.title("🤖 Machine Learning")

    st.write(
        "Train multiple regression models to predict future "
        "Union Budget allocation."
    )

    st.divider()

    # -------------------------------------------------------
    # DATA PREPROCESSING
    # -------------------------------------------------------

    ml_df = df.copy()

    ml_df = ml_df.dropna()

    ml_df = ml_df.drop_duplicates()

    encoder = LabelEncoder()

    ml_df["Sector_Code"] = encoder.fit_transform(
        ml_df["Sector"]
    )

    X = ml_df[
        [
            "Year",
            "Sector_Code"
        ]
    ]

    y = ml_df["Budget_Allocation"]

    st.success("Dataset Preprocessed Successfully")

    c1, c2, c3 = st.columns(3)

    c1.metric("Rows", len(ml_df))
    c2.metric("Features", len(X.columns))
    c3.metric("Target", "Budget Allocation")

    st.divider()

    # -------------------------------------------------------
    # TRAIN TEST SPLIT
    # -------------------------------------------------------

    test_size = st.slider(
        "Test Size",
        0.10,
        0.40,
        0.20,
        0.05
    )

    random_state = st.number_input(
        "Random State",
        value=42
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state
    )

    st.info(
        f"""
Training Samples : {len(X_train)}

Testing Samples : {len(X_test)}
"""
    )

    st.divider()

    # -------------------------------------------------------
    # MODEL SELECTION
    # -------------------------------------------------------

    models = {

        "Linear Regression":
            LinearRegression(),

        "Decision Tree":
            DecisionTreeRegressor(random_state=42),

        "Random Forest":
            RandomForestRegressor(
                n_estimators=100,
                random_state=42
            ),

        "Gradient Boosting":
            GradientBoostingRegressor(
                random_state=42
            ),

        "Extra Trees":
            ExtraTreesRegressor(
                n_estimators=100,
                random_state=42
            ),

        "AdaBoost":
            AdaBoostRegressor(
                random_state=42
            )

    }

    st.subheader("Available Models")

    st.write(list(models.keys()))

    train_button = st.button(
        "🚀 Train Models",
        use_container_width=True
    )
    # -------------------------------------------------------
    # TRAIN MODELS
    # -------------------------------------------------------

    if train_button:

        st.info("Training models... Please wait.")

        progress = st.progress(0)

        results = []

        trained_models = {}

        total_models = len(models)

        for index, (model_name, model) in enumerate(models.items()):

            start_train = time.time()

            model.fit(X_train, y_train)

            train_time = time.time() - start_train

            start_predict = time.time()

            predictions = model.predict(X_test)

            predict_time = time.time() - start_predict

            mae = mean_absolute_error(
                y_test,
                predictions
            )

            rmse = np.sqrt(
                mean_squared_error(
                    y_test,
                    predictions
                )
            )

            # MAPE
            y_true = np.array(y_test)

            y_pred = np.array(predictions)

            mape = np.mean(
                np.abs(
                    (y_true - y_pred) / y_true
                )
            ) * 100

            r2 = r2_score(
                y_test,
                predictions
            )

            results.append({

                "Model": model_name,

                "MAE": round(mae, 2),

                "RMSE": round(rmse, 2),

                "MAPE (%)": round(mape, 2),

                "R² Score": round(r2, 4),

                "Training Time (s)": round(
                    train_time,
                    4
                ),

                "Prediction Time (s)": round(
                    predict_time,
                    6
                )

            })

            trained_models[model_name] = model

            progress.progress(
                (index + 1) / total_models
            )

        progress.empty()

        st.success("✅ All models trained successfully.")

        results_df = pd.DataFrame(results)

        st.subheader("📊 Model Performance")

        st.dataframe(
            results_df,
            use_container_width=True,
            hide_index=True
        )

        st.divider()

        st.subheader("🏆 Model Ranking")

        ranking = results_df.sort_values(
            by="R² Score",
            ascending=False
        )

        st.dataframe(
            ranking,
            use_container_width=True,
            hide_index=True
        )
              # -------------------------------------------------------
        # SELECT BEST MODEL
        # -------------------------------------------------------

        st.divider()

        best_model_name = ranking.iloc[0]["Model"]

        best_model = trained_models[best_model_name]

        st.success(f"🏆 Best Model Selected: {best_model_name}")

        # -------------------------------------------------------
        # SAVE MODEL
        # -------------------------------------------------------

        joblib.dump(best_model, "saved_model.pkl")
        joblib.dump(encoder, "label_encoder.pkl")

        st.success("✅ Model saved as saved_model.pkl")

        # -------------------------------------------------------
        # LOAD MODEL
        # -------------------------------------------------------

        if st.button("📂 Load Saved Model"):

            try:

                loaded_model = joblib.load("saved_model.pkl")

                loaded_encoder = joblib.load("label_encoder.pkl")

                st.success("Saved model loaded successfully.")

            except Exception as e:

                st.error(f"Error : {e}")

        st.divider()

        # -------------------------------------------------------
        # ACTUAL VS PREDICTED
        # -------------------------------------------------------

        predictions = best_model.predict(X_test)

        compare = pd.DataFrame({

            "Actual": y_test.values,

            "Predicted": predictions

        })

        fig_compare = px.scatter(

            compare,

            x="Actual",

            y="Predicted",

            trendline="ols",

            title="Actual vs Predicted"

        )

        st.plotly_chart(
            fig_compare,
            use_container_width=True
        )

        # -------------------------------------------------------
        # RESIDUAL PLOT
        # -------------------------------------------------------

        residual = compare["Actual"] - compare["Predicted"]

        residual_df = pd.DataFrame({

            "Predicted": compare["Predicted"],

            "Residual": residual

        })

        fig_res = px.scatter(

            residual_df,

            x="Predicted",

            y="Residual",

            title="Residual Plot"

        )

        fig_res.add_hline(

            y=0,

            line_dash="dash",

            line_color="red"

        )

        st.plotly_chart(
            fig_res,
            use_container_width=True
        )

        # -------------------------------------------------------
        # FEATURE IMPORTANCE
        # -------------------------------------------------------

        if hasattr(best_model, "feature_importances_"):

            st.subheader("🌳 Feature Importance")

            importance = pd.DataFrame({

                "Feature": X.columns,

                "Importance": best_model.feature_importances_

            })

            importance = importance.sort_values(

                "Importance",

                ascending=False

            )

            fig_imp = px.bar(

                importance,

                x="Importance",

                y="Feature",

                orientation="h",

                color="Importance"

            )

            st.plotly_chart(

                fig_imp,

                use_container_width=True

            )

        else:

            st.info(
                "Feature importance is not available for this model."
            )

        st.divider()

        # -------------------------------------------------------
        # DOWNLOAD MODEL
        # -------------------------------------------------------

        with open("saved_model.pkl", "rb") as f:

            st.download_button(

                "⬇ Download Trained Model",

                data=f,

                file_name="saved_model.pkl",

                mime="application/octet-stream"

            )

        st.success("🎉 Machine Learning Pipeline Completed Successfully")
              # ============================================================
        # MODEL PERFORMANCE DASHBOARD
        # ============================================================

        st.divider()
        st.header("📊 Model Performance Dashboard")

        best_row = ranking.iloc[0]

        col1, col2, col3, col4 = st.columns(4)

        with col1:
            st.metric(
                "🏆 Best Model",
                best_row["Model"]
            )

        with col2:
            st.metric(
                "⭐ R² Score",
                round(best_row["R² Score"], 4)
            )

        with col3:
            st.metric(
                "📉 RMSE",
                round(best_row["RMSE"], 2)
            )

        with col4:
            st.metric(
                "📌 MAE",
                round(best_row["MAE"], 2)
            )

        st.divider()

        # ============================================================
        # R² SCORE COMPARISON
        # ============================================================

        st.subheader("⭐ R² Score Comparison")

        fig_r2 = px.bar(
            ranking,
            x="Model",
            y="R² Score",
            color="R² Score",
            text="R² Score",
            color_continuous_scale="Viridis"
        )

        fig_r2.update_traces(
            textposition="outside"
        )

        st.plotly_chart(
            fig_r2,
            use_container_width=True
        )

        # ============================================================
        # RMSE COMPARISON
        # ============================================================

        st.subheader("📉 RMSE Comparison")

        fig_rmse = px.bar(
            ranking,
            x="Model",
            y="RMSE",
            color="RMSE",
            text="RMSE",
            color_continuous_scale="Reds"
        )

        fig_rmse.update_traces(
            textposition="outside"
        )

        st.plotly_chart(
            fig_rmse,
            use_container_width=True
        )

        # ============================================================
        # MAE COMPARISON
        # ============================================================

        st.subheader("📌 MAE Comparison")

        fig_mae = px.bar(
            ranking,
            x="Model",
            y="MAE",
            color="MAE",
            text="MAE",
            color_continuous_scale="Blues"
        )

        fig_mae.update_traces(
            textposition="outside"
        )

        st.plotly_chart(
            fig_mae,
            use_container_width=True
        )

        # ============================================================
        # TRAINING TIME COMPARISON
        # ============================================================

        st.subheader("⏱ Training Time")

        fig_time = px.bar(
            ranking,
            x="Model",
            y="Training Time (s)",
            color="Training Time (s)",
            text="Training Time (s)"
        )

        fig_time.update_traces(
            textposition="outside"
        )

        st.plotly_chart(
            fig_time,
            use_container_width=True
        )

        st.success("✅ Model Performance Dashboard Loaded")
              # ============================================================
        # AUTO LOAD SAVED MODEL
        # ============================================================

        st.divider()
        st.subheader("💾 Saved Model Status")

        import os

        if os.path.exists("saved_model.pkl"):

            try:

                saved_model = joblib.load("saved_model.pkl")

                saved_encoder = joblib.load("label_encoder.pkl")

                st.success("✅ Saved model detected and loaded successfully.")

            except Exception as e:

                st.error(f"Unable to load saved model: {e}")

        else:

            st.warning("No saved model found.")

        # ============================================================
        # TRAINING SUMMARY
        # ============================================================

        st.divider()

        st.subheader("📋 Training Summary")

        summary = pd.DataFrame({

            "Parameter":[
                "Training Samples",
                "Testing Samples",
                "Features",
                "Models Trained",
                "Best Model"
            ],

            "Value":[
                len(X_train),
                len(X_test),
                len(X.columns),
                len(models),
                best_model_name
            ]

        })

        st.dataframe(
            summary,
            use_container_width=True,
            hide_index=True
        )

        # ============================================================
        # MODEL RECOMMENDATION
        # ============================================================

        st.divider()

        st.subheader("💡 AI Recommendation")

        recommendation = f"""
The best performing model is **{best_model_name}**
with an R² Score of **{best_row['R² Score']:.4f}**.

This model has been selected automatically and
saved for future budget prediction.

You can now proceed to the **Prediction** page
to forecast future Union Budget allocations.
"""

        st.info(recommendation)

        # ============================================================
        # DOWNLOAD PERFORMANCE REPORT
        # ============================================================

        st.divider()

        report_csv = ranking.to_csv(index=False).encode("utf-8")

        st.download_button(
            "⬇ Download Model Performance Report",
            data=report_csv,
            file_name="model_performance_report.csv",
            mime="text/csv"
        )

        # ============================================================
        # FINAL MESSAGE
        # ============================================================

        🎉 Machine Learning Completed Successfully!

✔ Data Preprocessed

✔ Multiple Models Trained

✔ Best Model Selected

✔ Model Saved using Joblib

✔ Performance Evaluated

✔ Ready for Future Prediction
"""
        )
# ============================================================
# PREDICTION PAGE
# ============================================================

elif page == "🔮 Prediction":

    st.title("🔮 AI Budget Prediction")

    st.write(
        "Predict future Union Budget allocation for every sector."
    )

    st.divider()

    import os

    # --------------------------------------------------------
    # CHECK MODEL
    # --------------------------------------------------------

    if not os.path.exists("saved_model.pkl"):

        st.error(
            "No trained model found.\n\n"
            "Please train the model first from the "
            "'Machine Learning' page."
        )

        st.stop()

    model = joblib.load("saved_model.pkl")
    encoder = joblib.load("label_encoder.pkl")

    # --------------------------------------------------------
    # FUTURE YEAR
    # --------------------------------------------------------

    latest_year = int(df["Year"].max())

    future_year = st.number_input(
        "Select Future Budget Year",
        min_value=latest_year + 1,
        max_value=2100,
        value=latest_year + 1,
        step=1
    )

    st.divider()

    if st.button(
        "🚀 Predict Budget",
        use_container_width=True
    ):

        latest_budget_df = (
            df.sort_values("Year")
            .groupby("Sector")
            .tail(1)
            .reset_index(drop=True)
        )

        prediction_rows = []

        progress = st.progress(0)

        sectors = latest_budget_df["Sector"].tolist()

        total = len(sectors)

        for i, sector in enumerate(sectors):

            try:

                sector_code = encoder.transform(
                    [sector]
                )[0]

            except Exception:

                continue

            previous_budget = float(
                latest_budget_df.loc[
                    latest_budget_df["Sector"] == sector,
                    "Budget_Allocation"
                ].values[0]
            )

            prediction = model.predict(
                [[future_year, sector_code]]
            )[0]

            prediction = max(prediction, 0)

            growth = (
                (
                    prediction - previous_budget
                ) / previous_budget
            ) * 100

            prediction_rows.append({

                "Sector": sector,

                "Previous Budget": round(
                    previous_budget,
                    2
                ),

                "Predicted Budget": round(
                    prediction,
                    2
                ),

                "Growth %": round(
                    growth,
                    2
                )

            })

            progress.progress(
                (i + 1) / total
            )

        progress.empty()

        prediction_df = pd.DataFrame(
            prediction_rows
        )

        prediction_df = prediction_df.sort_values(
            "Predicted Budget",
            ascending=False
        )

        st.success(
            f"Prediction completed for {future_year}."
        )

        st.session_state["prediction_df"] = prediction_df
                # ============================================================
        # PREDICTION RESULTS
        # ============================================================

        st.divider()

        st.subheader("📊 Prediction Results")

        prediction_df = st.session_state["prediction_df"]

        # -------------------------------------------------------
        # INDICATOR
        # -------------------------------------------------------

        prediction_df["Indicator"] = np.where(
            prediction_df["Growth %"] >= 0,
            "🟢 Increase",
            "🔴 Decrease"
        )

        # -------------------------------------------------------
        # SEARCH
        # -------------------------------------------------------

        search_sector = st.text_input(
            "🔍 Search Sector"
        )

        display_df = prediction_df.copy()

        if search_sector:

            display_df = display_df[
                display_df["Sector"]
                .str.contains(
                    search_sector,
                    case=False
                )
            ]

        # -------------------------------------------------------
        # SORT
        # -------------------------------------------------------

        sort_by = st.selectbox(

            "Sort By",

            [
                "Sector",
                "Previous Budget",
                "Predicted Budget",
                "Growth %"
            ]

        )

        ascending = st.checkbox(
            "Ascending",
            value=False
        )

        display_df = display_df.sort_values(
            by=sort_by,
            ascending=ascending
        )

        # -------------------------------------------------------
        # KPI CARDS
        # -------------------------------------------------------

        total_prediction = display_df[
            "Predicted Budget"
        ].sum()

        avg_prediction = display_df[
            "Predicted Budget"
        ].mean()

        highest_sector = display_df.iloc[0]

        lowest_sector = display_df.sort_values(
            "Predicted Budget"
        ).iloc[0]

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Predicted Total Budget",
            f"₹ {total_prediction:,.0f}"
        )

        c2.metric(
            "Average Budget",
            f"₹ {avg_prediction:,.0f}"
        )

        c3.metric(
            "Highest Sector",
            highest_sector["Sector"]
        )

        c4.metric(
            "Lowest Sector",
            lowest_sector["Sector"]
        )

        st.divider()

        # -------------------------------------------------------
        # TABLE
        # -------------------------------------------------------

        st.dataframe(

            display_df,

            use_container_width=True,

            height=600

        )

        st.success(

            f"{len(display_df)} sectors displayed."

        )

        # -------------------------------------------------------
        # BAR CHART
        # -------------------------------------------------------

        st.subheader("📈 Predicted Budget")

        fig_prediction = px.bar(

            display_df.head(15),

            x="Sector",

            y="Predicted Budget",

            color="Growth %",

            text="Predicted Budget",

            title="Top Predicted Budget Allocation"

        )

        fig_prediction.update_layout(

            xaxis_tickangle=-45

        )

        st.plotly_chart(

            fig_prediction,

            use_container_width=True

        )

        # -------------------------------------------------------
        # GROWTH CHART
        # -------------------------------------------------------

        st.subheader("📊 Growth Percentage")

        growth_fig = px.bar(

            display_df,

            x="Sector",

            y="Growth %",

            color="Growth %",

            text="Growth %"

        )

        growth_fig.update_layout(

            xaxis_tickangle=-45

        )

        st.plotly_chart(

            growth_fig,

            use_container_width=True

        )
                # ============================================================
        # DOWNLOAD SECTION
        # ============================================================

        st.divider()

        st.subheader("📥 Download Prediction Results")

        csv = display_df.to_csv(index=False).encode("utf-8")

        st.download_button(
            label="⬇ Download CSV",
            data=csv,
            file_name=f"Budget_Prediction_{future_year}.csv",
            mime="text/csv"
        )

        # -------------------------------------------------------
        # EXCEL DOWNLOAD
        # -------------------------------------------------------

        excel_buffer = io.BytesIO()

        with pd.ExcelWriter(
            excel_buffer,
            engine="openpyxl"
        ) as writer:

            display_df.to_excel(
                writer,
                sheet_name="Prediction",
                index=False
            )

        st.download_button(
            label="⬇ Download Excel",
            data=excel_buffer.getvalue(),
            file_name=f"Budget_Prediction_{future_year}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        st.divider()

        # ============================================================
        # PREDICTION PIE CHART
        # ============================================================

        st.subheader("🥧 Predicted Budget Share")

        pie_df = (
            display_df.sort_values(
                "Predicted Budget",
                ascending=False
            )
            .head(15)
        )

        fig_pie = px.pie(
            pie_df,
            names="Sector",
            values="Predicted Budget",
            hole=0.45,
            title=f"Predicted Budget Share ({future_year})"
        )

        fig_pie.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        st.plotly_chart(
            fig_pie,
            use_container_width=True
        )

        # ============================================================
        # TOP GROWING SECTORS
        # ============================================================

        st.subheader("🚀 Top Growing Sectors")

        top_growth = display_df.sort_values(
            "Growth %",
            ascending=False
        ).head(10)

        fig_growth = px.bar(
            top_growth,
            x="Growth %",
            y="Sector",
            orientation="h",
            text="Growth %",
            color="Growth %",
            color_continuous_scale="Greens",
            title="Top 10 Growth Predictions"
        )

        fig_growth.update_layout(
            yaxis=dict(autorange="reversed")
        )

        st.plotly_chart(
            fig_growth,
            use_container_width=True
        )

        st.success("✅ CSV, Excel & Prediction Charts Ready")
        from reportlab.platypus import SimpleDocTemplate, Table, TableStyle, Paragraph
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.enums import TA_CENTER
        # ============================================================
        # PDF REPORT GENERATION
        # ============================================================

        st.divider()

        st.subheader("📄 Generate Prediction PDF Report")

        pdf_buffer = io.BytesIO()

        doc = SimpleDocTemplate(pdf_buffer)

        styles = getSampleStyleSheet()

        title_style = styles["Heading1"]
        title_style.alignment = TA_CENTER

        elements = []

        elements.append(
            Paragraph(
                "AI Budget Prediction Report",
                title_style
            )
        )

        elements.append(
            Paragraph(
                f"Prediction Year : {future_year}",
                styles["Heading2"]
            )
        )

        elements.append(
            Paragraph(
                "<br/>",
                styles["Normal"]
            )
        )

        # --------------------------------------------------------
        # SUMMARY
        # --------------------------------------------------------

        total_budget = display_df["Predicted Budget"].sum()

        avg_budget = display_df["Predicted Budget"].mean()

        elements.append(
            Paragraph(
                f"<b>Total Predicted Budget :</b> ₹ {total_budget:,.2f}",
                styles["Normal"]
            )
        )

        elements.append(
            Paragraph(
                f"<b>Average Budget :</b> ₹ {avg_budget:,.2f}",
                styles["Normal"]
            )
        )

        elements.append(
            Paragraph(
                f"<b>Total Sectors :</b> {len(display_df)}",
                styles["Normal"]
            )
        )

        elements.append(
            Paragraph(
                "<br/>",
                styles["Normal"]
            )
        )

        # --------------------------------------------------------
        # TABLE
        # --------------------------------------------------------

        table_data = [[
            "Sector",
            "Previous",
            "Predicted",
            "Growth %"
        ]]

        for _, row in display_df.iterrows():

            table_data.append([

                str(row["Sector"]),

                f"{row['Previous Budget']:,.0f}",

                f"{row['Predicted Budget']:,.0f}",

                f"{row['Growth %']:.2f}%"

            ])

        table = Table(table_data)

        table.setStyle(

            TableStyle([

                ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),

                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),

                ("GRID", (0, 0), (-1, -1), 1, colors.grey),

                ("BACKGROUND", (0, 1), (-1, -1), colors.beige),

                ("ALIGN", (0, 0), (-1, -1), "CENTER"),

                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),

                ("BOTTOMPADDING", (0, 0), (-1, 0), 8)

            ])

        )

        elements.append(table)

        doc.build(elements)

        st.download_button(

            "📄 Download PDF Report",

            data=pdf_buffer.getvalue(),

            file_name=f"Budget_Report_{future_year}.pdf",

            mime="application/pdf"

        )

        st.success("✅ PDF Report Generated Successfully")
                # ============================================================
        # LOWEST GROWTH SECTORS
        # ============================================================

        st.divider()

        st.subheader("📉 Lowest Growth Sectors")

        low_growth = display_df.sort_values(
            "Growth %",
            ascending=True
        ).head(10)

        fig_low = px.bar(
            low_growth,
            x="Growth %",
            y="Sector",
            orientation="h",
            color="Growth %",
            text="Growth %",
            color_continuous_scale="Reds",
            title="Lowest Predicted Growth"
        )

        fig_low.update_layout(
            yaxis=dict(autorange="reversed")
        )

        st.plotly_chart(
            fig_low,
            use_container_width=True
        )

        # ============================================================
        # SUMMARY DASHBOARD
        # ============================================================

        st.divider()

        st.subheader("📊 Prediction Summary")

        highest = display_df.loc[
            display_df["Predicted Budget"].idxmax()
        ]

        lowest = display_df.loc[
            display_df["Predicted Budget"].idxmin()
        ]

        total_budget = display_df["Predicted Budget"].sum()
        average_budget = display_df["Predicted Budget"].mean()
        average_growth = display_df["Growth %"].mean()

        c1, c2, c3 = st.columns(3)

        with c1:
            st.metric(
                "💰 Total Predicted Budget",
                f"₹ {total_budget:,.0f}"
            )

        with c2:
            st.metric(
                "📈 Average Budget",
                f"₹ {average_budget:,.0f}"
            )

        with c3:
            st.metric(
                "🚀 Average Growth",
                f"{average_growth:.2f}%"
            )

        st.divider()

        c1, c2 = st.columns(2)

        with c1:
            st.success(f"""
### 🏆 Highest Predicted Budget

**Sector:** {highest['Sector']}

**Budget:** ₹ {highest['Predicted Budget']:,.0f}

**Growth:** {highest['Growth %']:.2f}%
""")

        with c2:
            st.warning(f"""
### 📉 Lowest Predicted Budget

**Sector:** {lowest['Sector']}

**Budget:** ₹ {lowest['Predicted Budget']:,.0f}

**Growth:** {lowest['Growth %']:.2f}%
""")

        st.divider()

        st.subheader("📝 AI Prediction Insights")

        positive = (display_df["Growth %"] > 0).sum()
        negative = (display_df["Growth %"] < 0).sum()

        st.info(f"""
### Forecast Summary

- 📅 Prediction Year: **{future_year}**
- 🏢 Total Sectors: **{len(display_df)}**
- 📈 Sectors with Positive Growth: **{positive}**
- 📉 Sectors with Negative Growth: **{negative}**
- 💰 Estimated Total Budget: **₹ {total_budget:,.0f}**
- 📊 Average Growth: **{average_growth:.2f}%**

The predictions are generated using the trained machine learning model based on historical Union Budget data.
""")

        st.success("🎉 Budget Prediction Completed Successfully!")
        # ============================================================
# ANALYTICS PAGE
# ============================================================

elif page == "📈 Analytics":

    st.title("📈 Budget Analytics")

    st.write("Analysis of India's Union Budget Dataset")

    st.divider()

    # -------------------------
    # KPI
    # -------------------------

    total_budget = df["Budget_Allocation"].sum()
    avg_budget = df["Budget_Allocation"].mean()
    max_budget = df["Budget_Allocation"].max()
    min_budget = df["Budget_Allocation"].min()

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Budget", f"₹ {total_budget:,.0f}")
    c2.metric("Average Budget", f"₹ {avg_budget:,.0f}")
    c3.metric("Highest Budget", f"₹ {max_budget:,.0f}")
    c4.metric("Lowest Budget", f"₹ {min_budget:,.0f}")

    st.divider()

    # -------------------------
    # Highest Sector
    # -------------------------

    latest = df[df["Year"] == df["Year"].max()]

    highest = latest.loc[
        latest["Budget_Allocation"].idxmax()
    ]

    lowest = latest.loc[
        latest["Budget_Allocation"].idxmin()
    ]

    col1, col2 = st.columns(2)

    with col1:
        st.success(f"""
### Highest Funded Sector

Sector : **{highest['Sector']}**

Budget : **₹ {highest['Budget_Allocation']:,.0f}**
""")

    with col2:
        st.error(f"""
### Lowest Funded Sector

Sector : **{lowest['Sector']}**

Budget : **₹ {lowest['Budget_Allocation']:,.0f}**
""")

    st.divider()

    # -------------------------
    # Yearly Budget
    # -------------------------

    yearly = df.groupby("Year")["Budget_Allocation"].sum().reset_index()

    fig = px.line(
        yearly,
        x="Year",
        y="Budget_Allocation",
        markers=True,
        title="Yearly Budget Trend"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # -------------------------
    # Top 10 Sectors
    # -------------------------

    top10 = latest.sort_values(
        "Budget_Allocation",
        ascending=False
    ).head(10)

    fig2 = px.bar(
        top10,
        x="Sector",
        y="Budget_Allocation",
        color="Budget_Allocation",
        text="Budget_Allocation",
        title="Top 10 Sectors"
    )

    st.plotly_chart(
        fig2,
        use_container_width=True
    )

    st.divider()

    # -------------------------
    # Budget Share
    # -------------------------

    fig3 = px.pie(
        latest,
        names="Sector",
        values="Budget_Allocation",
        hole=0.4,
        title="Budget Share"
    )

    st.plotly_chart(
        fig3,
        use_container_width=True
    )

    st.divider()

    st.subheader("Dataset Summary")

    st.dataframe(
        df.describe(),
        use_container_width=True
    )

    st.success("Analytics Completed Successfully ✅")
    # ============================================================
# REPORTS PAGE
# ============================================================

elif page == "📄 Reports":

    st.title("📄 Budget Report")

    st.write("Generate a simple PDF report of the dataset.")

    st.divider()

    if st.button("Generate PDF Report"):

        buffer = io.BytesIO()

        doc = SimpleDocTemplate(buffer)

        styles = getSampleStyleSheet()

        story = []

        story.append(
            Paragraph(
                "<b><font size=18>AI Budget Prediction Report</font></b>",
                styles["Title"]
            )
        )

        story.append(
            Paragraph("<br/>", styles["Normal"])
        )

        story.append(
            Paragraph(
                f"Latest Budget Year : {df['Year'].max()}",
                styles["Normal"]
            )
        )

        story.append(
            Paragraph(
                f"Total Records : {len(df)}",
                styles["Normal"]
            )
        )

        story.append(
            Paragraph(
                f"Total Sectors : {df['Sector'].nunique()}",
                styles["Normal"]
            )
        )

        story.append(
            Paragraph(
                f"Total Budget : ₹ {df['Budget_Allocation'].sum():,.0f}",
                styles["Normal"]
            )
        )

        story.append(
            Paragraph(
                f"Average Budget : ₹ {df['Budget_Allocation'].mean():,.0f}",
                styles["Normal"]
            )
        )

        story.append(
            Paragraph(
                "<br/><b>Top 5 Budget Sectors</b>",
                styles["Heading2"]
            )
        )

        top5 = (
            df[df["Year"] == df["Year"].max()]
            .sort_values(
                "Budget_Allocation",
                ascending=False
            )
            .head(5)
        )

        for _, row in top5.iterrows():

            story.append(

                Paragraph(

                    f"{row['Sector']} : ₹ {row['Budget_Allocation']:,.0f}",

                    styles["Normal"]

                )

            )

        doc.build(story)

        st.download_button(

            "📥 Download PDF",

            data=buffer.getvalue(),

            file_name="Budget_Report.pdf",

            mime="application/pdf"

        )

        st.success("PDF Report Generated Successfully!")
        # ============================================================
# ABOUT PAGE
# ============================================================

elif page == "ℹ About":

    st.title("ℹ About")

    st.write("""
## 🇮🇳 AI Budget Prediction System

This application predicts future Union Budget allocations using Machine Learning.

### Features

- Dataset Explorer
- Interactive Charts
- Machine Learning Models
- Budget Prediction
- Analytics Dashboard
- PDF Report Generation

### Technologies Used

- Python
- Streamlit
- Pandas
- NumPy
- Scikit-learn
- Plotly
- Joblib
- ReportLab

### Developed By

Data Science Student

### Version

1.0
""")

    st.success("Thank you for using AI Budget Prediction System 🇮🇳")
    
      
