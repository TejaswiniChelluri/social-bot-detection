from pathlib import Path
import plotly.io as pio
import pandas as pd
import plotly.express as px
import streamlit as st


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]

INTEGRATED_PATH = ROOT / "data/features/integrated_features.csv"
TEMPORAL_PATH = ROOT / "data/processed/complete_temporal_dataset.csv"
TWEET_SUMMARY_PATH = ROOT / "data/processed/tweet_count_summary.csv"
PROFILE_COMPARISON_PATH = ROOT / "data/processed/profile_class_comparison.csv"
COMMUNITY_COMPARISON_PATH = ROOT / "data/processed/community_class_comparison.csv"


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Social Bot Detection",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)
# --------------------------------------------------
# THEME SETTINGS
# --------------------------------------------------

if "theme" not in st.session_state:
    st.session_state.theme = "Light"

theme_col1, theme_col2 = st.columns([8, 1])

with theme_col2:
    selected_theme = st.selectbox(
        "Theme",
        ["Light", "Dark"],
        index=0 if st.session_state.theme == "Light" else 1,
        key="theme_selector"
    )

st.session_state.theme = selected_theme

IS_DARK = st.session_state.theme == "Dark"

if IS_DARK:
    BG_COLOR = "#101010"
    SIDEBAR_COLOR = "#181818"
    CARD_COLOR = "#202020"
    TEXT_COLOR = "#f5f5f5"
    MUTED_COLOR = "#b0b0b0"
    BORDER_COLOR = "#383838"
    PLOTLY_TEMPLATE = "plotly_dark"
else:
    BG_COLOR = "#ffffff"
    SIDEBAR_COLOR = "#f5f5f5"
    CARD_COLOR = "#ffffff"
    TEXT_COLOR = "#202020"
    MUTED_COLOR = "#666666"
    BORDER_COLOR = "#dddddd"
    PLOTLY_TEMPLATE = "plotly_white"

if selected_theme == "Dark":
    TEXT_COLOR = "#f5f5f5"
    PLOTLY_TEMPLATE = "plotly_dark"
else:
    TEXT_COLOR = "#202020"
    PLOTLY_TEMPLATE = "plotly_white"

# Apply the selected theme to all Plotly charts by default
pio.templates.default = PLOTLY_TEMPLATE

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown(f"""
<style>

    .stApp {{
        background-color: {BG_COLOR};
        color: {TEXT_COLOR};
    }}

    [data-testid="stHeader"] {{
        background-color: {BG_COLOR};
    }}

    [data-testid="stSidebar"] {{
        background-color: {SIDEBAR_COLOR};
    }}

    [data-testid="stSidebar"] * {{
        color: {TEXT_COLOR};
    }}

    .main-title {{
        font-size: 34px;
        font-weight: 750;
        color: {TEXT_COLOR};
        margin-bottom: 5px;
    }}

    .subtitle {{
        color: {MUTED_COLOR};
        font-size: 15px;
        margin-bottom: 25px;
    }}

    .section-title {{
        font-size: 22px;
        font-weight: 650;
        color: {TEXT_COLOR};
        margin-top: 20px;
    }}

    .info-box {{
        background-color: {CARD_COLOR};
        color: {TEXT_COLOR};
        padding: 18px;
        border-radius: 12px;
        border: 1px solid {BORDER_COLOR};
        margin-bottom: 15px;
    }}

    .info-box h4 {{
        color: {TEXT_COLOR};
    }}

    .info-box p {{
        color: {MUTED_COLOR} !important;
    }}

    div[data-testid="stMetric"] {{
        background-color: {CARD_COLOR};
        border: 1px solid {BORDER_COLOR};
        padding: 15px;
        border-radius: 12px;
    }}

    div[data-testid="stMetric"] label,
    div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
        color: {TEXT_COLOR};
    }}

    .stMarkdown, p, label, h1, h2, h3, h4 {{
        color: {TEXT_COLOR};
    }}

    div[data-testid="stDataFrame"] {{
        border: 1px solid {BORDER_COLOR};
        border-radius: 8px;
    }}

    hr {{
        border-color: {BORDER_COLOR};
    }}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_csv(path):
    if not path.exists():
        return None
    return pd.read_csv(path)


df = load_csv(INTEGRATED_PATH)
temporal_df = load_csv(TEMPORAL_PATH)
tweet_summary = load_csv(TWEET_SUMMARY_PATH)
profile_comparison = load_csv(PROFILE_COMPARISON_PATH)
community_comparison = load_csv(COMMUNITY_COMPARISON_PATH)


if df is None:
    st.error("Integrated dataset not found. Check data/features/integrated_features.csv")
    st.stop()


# --------------------------------------------------
# GENERAL INFORMATION
# --------------------------------------------------

TOTAL_ACCOUNTS = len(df)
GENUINE_COUNT = int((df["label"] == 0).sum())
BOT_COUNT = int((df["label"] == 1).sum())

TOTAL_FEATURES = 431
FINAL_MODEL_FEATURES = 430

GROUP_LABELS = {
    "E13": "Genuine",
    "TFP": "Genuine",
    "FSF": "Bot",
    "INT": "Bot",
    "TWT": "Bot"
}

GROUP_DESCRIPTIONS = {
    "E13": "Genuine user accounts",
    "TFP": "Genuine user accounts",
    "FSF": "Fake follower accounts",
    "INT": "Social bot accounts",
    "TWT": "Traditional Twitter bot accounts"
}

df["Account Type"] = df["label"].map({
    0: "Genuine",
    1: "Bot"
})


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.markdown("# 🤖 BotDetect")
st.sidebar.caption("Machine Learning Based Social Bot Detection")
st.sidebar.markdown("---")

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Dataset Explorer",
        "Feature Analysis",
        "Model Performance",
        "Bot Detection",
        "About Project"
    ]
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Project Information")
st.sidebar.write("Dataset: Cresci-2015")
st.sidebar.write("Model: XGBoost")
st.sidebar.write("Predictive features: 430")

st.sidebar.markdown("---")
st.sidebar.caption("Final Year Major Project")


# ==================================================
# PAGE 1: DASHBOARD
# ==================================================

if page == "Dashboard":

    st.markdown(
        '<div class="main-title">Social Bot Detection Dashboard</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Analyze social media accounts using profile, semantic, '
        'temporal and community-based features.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("## Dataset Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Accounts", f"{TOTAL_ACCOUNTS:,}")
    col2.metric("Genuine Accounts", f"{GENUINE_COUNT:,}")
    col3.metric("Bot Accounts", f"{BOT_COUNT:,}")
    col4.metric("Total Tweets", "2,827,757")

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.markdown("### Account Class Distribution")

        class_data = pd.DataFrame({
            "Account Type": ["Genuine", "Bot"],
            "Accounts": [GENUINE_COUNT, BOT_COUNT]
        })

        fig = px.pie(
            class_data,
            names="Account Type",
            values="Accounts",
            hole=0.55,
            color="Account Type",
            color_discrete_map={
                "Genuine": "#22c55e",
                "Bot": "#ef4444"
            }
        )

        fig.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT_COLOR),
            title_font=dict(color=TEXT_COLOR),
            legend=dict(font=dict(color=TEXT_COLOR))
)

        fig.update_xaxes(
            title_font=dict(color=TEXT_COLOR),
            tickfont=dict(color=TEXT_COLOR)
        )

        fig.update_yaxes(
            title_font=dict(color=TEXT_COLOR),
            tickfont=dict(color=TEXT_COLOR)
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.markdown("### Account Distribution by Group")

        group_data = (
            df.groupby(["group", "Account Type"])
            .size()
            .reset_index(name="Accounts")
        )

        fig = px.bar(
            group_data,
            x="group",
            y="Accounts",
            color="Account Type",
            barmode="group",
            color_discrete_map={
                "Genuine": "#22c55e",
                "Bot": "#ef4444"
            },
            text_auto=True
        )

        fig.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT_COLOR),
            title_font=dict(color=TEXT_COLOR),
            legend=dict(font=dict(color=TEXT_COLOR))
)

        fig.update_xaxes(
            title_font=dict(color=TEXT_COLOR),
            tickfont=dict(color=TEXT_COLOR)
        )

        fig.update_yaxes(
            title_font=dict(color=TEXT_COLOR),
            tickfont=dict(color=TEXT_COLOR)
        )

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.markdown("## Machine Learning Pipeline")

    pipeline = [
        ("01", "Dataset", "Cresci-2015"),
        ("02", "Feature Extraction", "Four feature categories"),
        ("03", "Feature Integration", "431 features"),
        ("04", "Model Training", "Random Forest and XGBoost"),
        ("05", "Final Model", "XGBoost with 430 features"),
        ("06", "Prediction", "Bot or Genuine")
    ]

    cols = st.columns(3)

    for i, (number, title, description) in enumerate(pipeline):
        with cols[i % 3]:
            st.markdown(
                f"""
                <div class="info-box">
                    <h3 style="color:{MUTED_COLOR};">{number}</h3>
                    <h4>{title}</h4>
                    <p style="color:#94a3b8;">{description}</p>
                </div>
                """,
                unsafe_allow_html=True
            )

    st.markdown("---")

    st.markdown("## Feature Summary")

    feature_cols = st.columns(4)

    feature_info = [
        ("25", "Profile Features"),
        ("386", "Semantic Features"),
        ("12", "Temporal Features"),
        ("8", "Community Features")
    ]

    for col, (count, name) in zip(feature_cols, feature_info):
        col.metric(name, count)

    st.info(
        "The original integrated dataset contains 431 predictive features. "
        "The final selected XGBoost model uses 430 features."
    )


# ==================================================
# PAGE 2: DATASET EXPLORER
# ==================================================

elif page == "Dataset Explorer":

    st.markdown(
        '<div class="main-title">Dataset Explorer</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">'
        'Explore the Cresci-2015 dataset, account groups and activity statistics.'
        '</div>',
        unsafe_allow_html=True
    )

    st.markdown("## Dataset Information")

    st.write(
        "The Cresci-2015 dataset contains genuine social media accounts "
        "and automated accounts collected for social bot detection research."
    )

    st.metric("Total Accounts", f"{TOTAL_ACCOUNTS:,}")

    st.markdown("---")

    st.markdown("## Account Group Statistics")

    group_data = (
        df.groupby(["group", "Account Type"])
        .size()
        .reset_index(name="Number of Accounts")
    )

    group_data["Description"] = group_data["group"].map(GROUP_DESCRIPTIONS)

    st.dataframe(
        group_data[
            ["group", "Description", "Account Type", "Number of Accounts"]
        ],
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        group_data,
        x="group",
        y="Number of Accounts",
        color="Account Type",
        text_auto=True,
        color_discrete_map={
            "Genuine": "#22c55e",
            "Bot": "#ef4444"
        }
    )

    fig.update_layout(
                template=PLOTLY_TEMPLATE,
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font=dict(color=TEXT_COLOR),
                title_font=dict(color=TEXT_COLOR),
                legend=dict(font=dict(color=TEXT_COLOR))
    )
    
    fig.update_xaxes(
                title_font=dict(color=TEXT_COLOR),
                tickfont=dict(color=TEXT_COLOR)
            )
    
    fig.update_yaxes(
                title_font=dict(color=TEXT_COLOR),
                tickfont=dict(color=TEXT_COLOR)
            )
    

    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")

    st.markdown("## Tweet Activity Statistics")

    if tweet_summary is not None:

        st.dataframe(
            tweet_summary,
            use_container_width=True,
            hide_index=True
        )

        fig = px.bar(
            tweet_summary,
            x="Group",
            y="Average Tweets",
            color="Label",
            text_auto=".0f",
            color_discrete_map={
                0: "#22c55e",
                1: "#ef4444"
            },
            title="Average Tweets per Account by Group"
        )

        fig.update_layout(
            template=PLOTLY_TEMPLATE,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color=TEXT_COLOR),
            title_font=dict(color=TEXT_COLOR),
            legend=dict(font=dict(color=TEXT_COLOR))
        )

        fig.update_xaxes(
            title_font=dict(color=TEXT_COLOR),
            tickfont=dict(color=TEXT_COLOR)
        )

        fig.update_yaxes(
            title_font=dict(color=TEXT_COLOR),
            tickfont=dict(color=TEXT_COLOR)
)

        st.plotly_chart(fig, use_container_width=True)

    else:
        st.warning("Tweet summary file not found.")

    st.markdown("---")

    st.markdown("## Account Search")

    search_id = st.text_input(
        "Enter an account ID from the Cresci-2015 dataset"
    )

    if search_id.strip():

        matching = df[
            df["user_id"].astype(str) == search_id.strip()
        ]

        if not matching.empty:

            account = matching.iloc[0]

            st.success("Account found in the dataset.")

            c1, c2, c3 = st.columns(3)

            c1.metric("Account ID", str(account["user_id"]))
            c2.metric("Dataset Group", str(account["group"]))
            c3.metric("Actual Dataset Label", str(account["Account Type"]))

            st.markdown("### Profile Information")

            profile_columns = [
                "profile__followers_count",
                "profile__friends_count",
                "profile__statuses_count",
                "profile__account_age_days",
                "profile__followers_friends_ratio",
                "profile__verified"
            ]

            available = [
                c for c in profile_columns if c in matching.columns
            ]

            st.dataframe(
                matching[available].T.rename(columns={account.name: "Value"}),
                use_container_width=True
            )

            if temporal_df is not None:

                temporal_account = temporal_df[
                    temporal_df["user_id"].astype(str)
                    == search_id.strip()
                ]

                if not temporal_account.empty:

                    st.markdown("### Temporal Activity")

                    st.dataframe(
                        temporal_account[
                            ["tweet_count", "mean_gap", "median_gap", "cv_gap", "TARI"]
                        ],
                        use_container_width=True,
                        hide_index=True
                    )

        else:
            st.warning("Account ID not found in the existing dataset.")

    st.markdown("---")

    st.markdown("## Dataset Preview")

    selected_group = st.selectbox(
        "Filter by account group",
        ["All Groups", "E13", "TFP", "FSF", "INT", "TWT"]
    )

    preview_df = df.copy()

    if selected_group != "All Groups":
        preview_df = preview_df[
            preview_df["group"] == selected_group
        ]

    display_columns = [
        "user_id",
        "group",
        "Account Type",
        "profile__followers_count",
        "profile__friends_count",
        "profile__statuses_count",
        "temporal__TARI",
        "community__degree"
    ]

    display_columns = [
        c for c in display_columns if c in preview_df.columns
    ]

    st.dataframe(
        preview_df[display_columns].head(100),
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Showing up to 100 accounts. The complete dataset contains "
        f"{len(preview_df):,} accounts for the selected filter."
    )


# ==================================================
# PAGE-3 - Feature Analysis
# ==================================================

elif page == "Feature Analysis":

    st.title("Feature Analysis")
    st.markdown(
        "Explore the different characteristics used by the "
        "Social Bot Detection model."
    )

    st.divider()

    # --------------------------------------------------
    # 1. FEATURE CATEGORIES
    # --------------------------------------------------

    st.subheader("1. Feature Categories")

    feature_groups = {
        "Profile": "profile__",
        "Semantic": "semantic__",
        "Temporal": "temporal__",
        "Community": "community__"
    }

    feature_counts = {}

    for group, prefix in feature_groups.items():
        count = len([
            col for col in df.columns
            if col.startswith(prefix)
        ])
        feature_counts[group] = count

    # Support feature columns without prefixes, if present.
    # The integrated dataset uses prefixed feature columns.

    total_features = sum(feature_counts.values())

    col1, col2, col3, col4, col5 = st.columns(5)

    col1.metric("Profile", feature_counts["Profile"])
    col2.metric("Semantic", feature_counts["Semantic"])
    col3.metric("Temporal", feature_counts["Temporal"])
    col4.metric("Community", feature_counts["Community"])
    col5.metric("Total", 430)

    feature_chart = pd.DataFrame({
        "Feature Category": list(feature_counts.keys()),
        "Number of Features": list(feature_counts.values())
    })

    fig = px.bar(
        feature_chart,
        x="Feature Category",
        y="Number of Features",
        color="Feature Category",
        text="Number of Features",
        title="Distribution of Extracted Features"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
        "The final prediction model uses 430 selected features. "
        "The integrated dataset also contains metadata columns."
    )

    st.divider()

    # --------------------------------------------------
    # 2. TEMPORAL FEATURE ANALYSIS
    # --------------------------------------------------

    st.subheader("2. Temporal Activity Analysis")

    if "TARI" in temporal_df.columns:

        tari_data = temporal_df[
            temporal_df["TARI"].notna()
        ].copy()

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Average TARI",
            f"{tari_data['TARI'].mean():.4f}"
        )

        col2.metric(
            "Minimum TARI",
            f"{tari_data['TARI'].min():.4f}"
        )

        col3.metric(
            "Maximum TARI",
            f"{tari_data['TARI'].max():.4f}"
        )

        fig = px.histogram(
            tari_data,
            x="TARI",
            nbins=40,
            title="Distribution of Temporal Activity Regularity Index",
            labels={"TARI": "TARI Score"},
            color_discrete_sequence=["#636EFA"]
        )

        st.plotly_chart(fig, use_container_width=True)

        st.markdown("""
        **Understanding TARI**

        - TARI measures the regularity of an account's posting intervals.
        - Higher values indicate more regular posting intervals.
        - Lower values indicate more variation in posting intervals.
        - It is calculated using the coefficient of variation of
          inter-tweet time gaps.
        """)

    else:
        st.warning("TARI column was not found in the temporal dataset.")

    st.divider()

    # --------------------------------------------------
    # 3. PROFILE FEATURE ANALYSIS
    # --------------------------------------------------

    st.subheader("3. Profile Feature Analysis")

    profile_columns = [
        col for col in df.columns
        if col.startswith("profile__")
    ]

    if profile_columns:

        profile_data = df[
            ["label"] + profile_columns
        ].copy()

        profile_data["Account Type"] = profile_data["label"].map({
            0: "Genuine",
            1: "Bot"
        })

        selected_profile = st.selectbox(
            "Select a profile feature",
            profile_columns,
            format_func=lambda x: x.replace("profile__", "")
        )

        profile_comparison_chart = px.box(
            profile_data,
            x="Account Type",
            y=selected_profile,
            color="Account Type",
            title=(
                "Genuine vs Bot Accounts: "
                + selected_profile.replace("profile__", "")
            ),
            points=False
        )

        st.plotly_chart(
            profile_comparison_chart,
            use_container_width=True
        )

    else:
        st.warning("Profile features were not found.")

    st.divider()

    # --------------------------------------------------
    # 4. COMMUNITY FEATURE ANALYSIS
    # --------------------------------------------------

    st.subheader("4. Community Structure Analysis")

    community_columns = [
        col for col in df.columns
        if col.startswith("community__")
    ]

    if community_columns:

        community_data = df[
            ["label"] + community_columns
        ].copy()

        community_data["Account Type"] = (
            community_data["label"].map({
                0: "Genuine",
                1: "Bot"
            })
        )

        selected_community = st.selectbox(
            "Select a community feature",
            community_columns,
            format_func=lambda x: x.replace("community__", "")
        )

        community_chart = px.box(
            community_data,
            x="Account Type",
            y=selected_community,
            color="Account Type",
            title=(
                "Community Feature Comparison: "
                + selected_community.replace("community__", "")
            ),
            points=False
        )

        st.plotly_chart(
            community_chart,
            use_container_width=True
        )

    else:
        st.warning("Community features were not found.")

    st.divider()

    # --------------------------------------------------
    # 5. FEATURE CORRELATION
    # --------------------------------------------------

    st.subheader("5. Features Associated with Bot Behaviour")

    numeric_features = df.select_dtypes(
        include=["number"]
    ).columns.tolist()

    excluded_columns = [
        "label",
        "community_id"
    ]

    numeric_features = [
        col for col in numeric_features
        if col not in excluded_columns
    ]

    if numeric_features:

        correlations = (
            df[numeric_features + ["label"]]
            .corr(numeric_only=True)["label"]
            .drop("label")
            .dropna()
        )

        correlations = (
            correlations.abs()
            .sort_values(ascending=False)
            .head(15)
            .reset_index()
        )

        correlations.columns = [
            "Feature",
            "Absolute Correlation"
        ]

        fig = px.bar(
            correlations,
            x="Absolute Correlation",
            y="Feature",
            orientation="h",
            title="Top 15 Features Associated with the Bot Label",
            color="Absolute Correlation"
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(fig, use_container_width=True)

        st.caption(
            "Correlation indicates statistical association, "
            "not causation or model feature importance."
        )

    st.divider()

    st.success(
        "Feature Analysis completed. "
        "Explore how profile, semantic, temporal and community "
        "characteristics contribute to the detection system."
    )
    # ==================================================
    # PAGE-4 - Model Performance
    # ==================================================
elif page == "Model Performance":

    import json
    import plotly.graph_objects as go

    st.title("Model Performance")
    st.markdown(
        "Evaluate the trained machine learning models, "
        "compare their performance and explore generalization "
        "across different bot and genuine account groups."
    )

    st.divider()

    metrics_dir = ROOT / "results" / "metrics"
    reports_dir = ROOT / "results" / "reports"

    # Load saved evaluation results
    model_comparison = pd.read_csv(
        metrics_dir / "model_comparison.csv"
    )

    final_evaluation = pd.read_csv(
        metrics_dir / "final_model_evaluation.csv"
    )

    test_predictions = pd.read_csv(
        metrics_dir / "test_predictions.csv"
    )

    group_evaluation = pd.read_csv(
        metrics_dir / "group_wise_evaluation.csv"
    )

    ablation_results = pd.read_csv(
    metrics_dir / "final_ablation_study_results.csv"
    )

    cross_group = pd.read_csv(
        metrics_dir / "final_cross_group_comparison.csv"
    )

    feature_importance = pd.read_csv(
        metrics_dir / "xgboost_feature_importance.csv"
    )

    with open(
        reports_dir / "final_model_selection_report.json"
    ) as file:
        selection_report = json.load(file)

    # --------------------------------------------------
    # 1. FINAL MODEL OVERVIEW
    # --------------------------------------------------

    st.subheader("1. Selected Model")

    st.success(
        "Selected Model: XGBoost without "
        "profile_use_background_image"
    )

    random_metrics = selection_report["random_split"]
    cross_metrics = selection_report["cross_group"]

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Selected Model Accuracy",
        f"{random_metrics['accuracy'] * 100:.2f}%"
    )

    c2.metric(
        "Selected Model F1-Score",
        f"{random_metrics['f1_score'] * 100:.2f}%"
    )

    c3.metric(
        "Selected Features",
        selection_report["selected_feature_count"]
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Precision",
        f"{random_metrics['precision'] * 100:.2f}%"
    )

    c2.metric(
        "Recall",
        f"{random_metrics['recall'] * 100:.2f}%"
    )

    c3.metric(
        "PR-AUC",
        f"{random_metrics['pr_auc']:.4f}"
    )

    st.caption(
        "These metrics are from the saved random-split evaluation. "
        "The final model was subsequently refitted on all 5,301 accounts."
    )

    st.divider()

    # --------------------------------------------------
    # 2. RANDOM FOREST VS XGBOOST
    # --------------------------------------------------

    st.subheader("2. Random Forest vs XGBoost")

    st.markdown(
        "Comparison of the two models using the same random test split."
    )

    display_metrics = model_comparison.copy()

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1-score",
        "ROC-AUC",
        "PR-AUC"
    ]

    formatted_metrics = display_metrics.copy()

    for col in metric_columns:
        formatted_metrics[col] = (
            formatted_metrics[col] * 100
        ).round(2).astype(str) + "%"

    st.dataframe(
        formatted_metrics,
        use_container_width=True,
        hide_index=True
    )

    selected_metric = st.selectbox(
        "Choose a metric to compare",
        metric_columns,
        index=3
    )

    fig = px.bar(
        display_metrics,
        x="Model",
        y=selected_metric,
        color="Model",
        text=display_metrics[selected_metric].map(
            lambda x: f"{x * 100:.2f}%"
        ),
        title=f"Random Forest vs XGBoost — {selected_metric}"
    )

    fig.update_layout(yaxis_range=[0, 1.05])

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # --------------------------------------------------
    # 3. CONFUSION MATRIX
    # --------------------------------------------------

    st.subheader("3. Confusion Matrix")

    st.markdown(
        "The following confusion matrix uses XGBoost predictions "
        "from the original random-split evaluation."
    )

    actual = test_predictions["label"]
    predicted = test_predictions["xgb_prediction"]

    confusion = pd.crosstab(
        actual,
        predicted
    ).reindex(
        index=[0, 1],
        columns=[0, 1],
        fill_value=0
    )

    fig = px.imshow(
        confusion.values,
        text_auto=True,
        x=["Predicted Genuine", "Predicted Bot"],
        y=["Actual Genuine", "Actual Bot"],
        color_continuous_scale="Blues",
        title="XGBoost Confusion Matrix"
    )

    fig.update_layout(
        xaxis_title="Predicted Class",
        yaxis_title="Actual Class"
    )

    st.plotly_chart(fig, use_container_width=True)

    tn = int(confusion.iloc[0, 0])
    fp = int(confusion.iloc[0, 1])
    fn = int(confusion.iloc[1, 0])
    tp = int(confusion.iloc[1, 1])

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("True Negatives", tn)
    c2.metric("False Positives", fp)
    c3.metric("False Negatives", fn)
    c4.metric("True Positives", tp)

    st.divider()

    # --------------------------------------------------
    # 4. GROUP-WISE EVALUATION
    # --------------------------------------------------

    st.subheader("4. Performance Across Account Groups")

    st.markdown(
        "Evaluate how the models performed on the five "
        "Cresci-2015 account groups."
    )

    group_chart = px.bar(
        group_evaluation,
        x="Group",
        y="Accuracy",
        color="Model",
        barmode="group",
        text=group_evaluation["Accuracy"].map(
            lambda x: f"{x * 100:.1f}%"
        ),
        title="Random-Split Accuracy by Account Group"
    )

    group_chart.update_layout(yaxis_range=[0, 1.05])

    st.plotly_chart(
        group_chart,
        use_container_width=True
    )

    st.dataframe(
        group_evaluation,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "These are group-wise results within the random test split, "
        "not leave-one-group-out results."
    )

    st.divider()

    # --------------------------------------------------
    # 5. CROSS-GROUP GENERALIZATION
    # --------------------------------------------------

    st.subheader("5. Cross-Group Generalization")

    st.markdown(
        "Each group is held out during training and evaluated "
        "separately. Since each Cresci-2015 group contains only "
        "one class, this metric represents group-class accuracy, "
        "not ordinary overall accuracy."
    )

    cross_selection = cross_group[
        cross_group["Model"].isin([
            "XGB_All_Features",
            "XGB_Without_Background"
        ])
    ].copy()

    cross_selection["Model"] = (
        cross_selection["Model"].map({
            "XGB_All_Features": "Original XGBoost",
            "XGB_Without_Background": "XGBoost Without Background Image"
        })
    )

    fig = px.bar(
        cross_selection,
        x="Held_Out_Group",
        y="Group_Class_Accuracy",
        color="Model",
        barmode="group",
        text=cross_selection["Group_Class_Accuracy"].map(
            lambda x: f"{x * 100:.1f}%"
        ),
        title="XGBoost Cross-Group Comparison"
    )

    fig.update_layout(yaxis_range=[0, 1.05])

    st.plotly_chart(fig, use_container_width=True)

    st.metric(
        "Selected Model — TWT Group Accuracy",
        f"{cross_metrics['twt_group_class_accuracy'] * 100:.2f}%",
        help="Leave-one-group-out evaluation on the TWT bot group."
    )

    st.write(
        f"Correct TWT predictions: "
        f"{cross_metrics['twt_correct']} / "
        f"{cross_metrics['twt_total']}"
    )

    st.dataframe(
        cross_selection,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------
    # 6. ABLATION STUDY
    # --------------------------------------------------

        # --------------------------------------------------
    # 6. FINAL FEATURE ABLATION STUDY
    # --------------------------------------------------

    st.subheader("6. Final Feature Ablation Study")

    st.markdown(
        "This experiment evaluates the contribution of the four "
        "feature categories by removing one category at a time "
        "and retraining the models."
    )

    st.info(
        "This is the updated ablation study using the final "
        "430 selected features."
    )

    # Feature category counts
    st.markdown("### Feature Category Distribution")

    category_data = pd.DataFrame({
        "Feature Category": [
            "Profile",
            "Semantic",
            "Temporal",
            "Community"
        ],
        "Features": [24, 386, 12, 8]
    })

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Profile", 24)
    c2.metric("Semantic", 386)
    c3.metric("Temporal", 12)
    c4.metric("Community", 8)

    st.caption(
        "Total: 430 predictive features. "
        "The selected final model excludes "
        "profile_use_background_image."
    )

    st.divider()

    # Model selection
    st.markdown("### Model Performance Across Experiments")

    ablation_model = st.selectbox(
        "Select model",
        ["XGBoost", "Random Forest"],
        key="final_ablation_model"
    )

    selected_ablation = ablation_results[
        ablation_results["Model"] == ablation_model
    ].copy()

    experiment_order = [
        "All Features",
        "Without Profile",
        "Without Semantic",
        "Without Temporal",
        "Without Community"
    ]

    selected_ablation["Experiment"] = pd.Categorical(
        selected_ablation["Experiment"],
        categories=experiment_order,
        ordered=True
    )

    selected_ablation = selected_ablation.sort_values(
        "Experiment"
    )

    # F1-score comparison
    fig = px.bar(
        selected_ablation,
        x="Experiment",
        y="F1 Score",
        color="Experiment",
        text=selected_ablation["F1 Score"].map(
            lambda x: f"{x * 100:.2f}%"
        ),
        title=f"{ablation_model} — Ablation F1-Score Comparison"
    )

    fig.update_layout(
        xaxis_tickangle=-25,
        yaxis_range=[0, 1.05],
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Display complete metrics
    st.markdown("### Detailed Experiment Results")

    st.dataframe(
        selected_ablation,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Feature category contribution
    st.markdown("### Feature Category Contribution")

    baseline = selected_ablation[
        selected_ablation["Experiment"] == "All Features"
    ]

    if not baseline.empty:

        baseline_f1 = baseline.iloc[0]["F1 Score"]

        removal_experiments = {
            "Profile": "Without Profile",
            "Semantic": "Without Semantic",
            "Temporal": "Without Temporal",
            "Community": "Without Community"
        }

        contribution_rows = []

        for category, experiment_name in removal_experiments.items():

            row = selected_ablation[
                selected_ablation["Experiment"] == experiment_name
            ]

            if not row.empty:

                removed_f1 = row.iloc[0]["F1 Score"]

                change = (removed_f1 - baseline_f1) * 100

                contribution_rows.append({
                    "Removed Category": category,
                    "F1 Score Without Category": removed_f1,
                    "F1 Change vs Baseline (percentage points)": change,
                    "Interpretation": (
                        "Performance improved"
                        if change > 0.0001
                        else "Performance decreased"
                        if change < -0.0001
                        else "No meaningful change"
                    )
                })

        contribution_df = pd.DataFrame(contribution_rows)

        st.dataframe(
            contribution_df.round(4),
            use_container_width=True,
            hide_index=True
        )

        st.caption(
            "A negative F1 change means removing that category "
            "reduced performance. A positive change means the "
            "model performed better without that category."
        )

    st.divider()

    # Accuracy comparison
    st.markdown("### Accuracy Comparison")

    fig = px.bar(
        selected_ablation,
        x="Experiment",
        y="Accuracy",
        color="Experiment",
        text=selected_ablation["Accuracy"].map(
            lambda x: f"{x * 100:.2f}%"
        ),
        title=f"{ablation_model} — Accuracy Across Experiments"
    )

    fig.update_layout(
        xaxis_tickangle=-25,
        yaxis_range=[0, 1.05],
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.success(
        "Final 430-feature ablation study results loaded successfully."
    )

    # --------------------------------------------------
    # 7. FEATURE IMPORTANCE
    # --------------------------------------------------

    st.subheader("7. XGBoost Feature Importance")

    st.markdown(
        "Explore the features that influenced the original "
        "XGBoost model."
    )

    top_features = feature_importance.sort_values(
        "Importance",
        ascending=False
    ).head(15)

    fig = px.bar(
        top_features.sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        title="Top 15 Features — Original XGBoost Model"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.caption(
    "This feature-importance file belongs to the original XGBoost "
    "model trained with all 431 original features. The final selected "
    "model uses 430 features after removing "
    "profile_use_background_image."
)

    st.divider()

    # --------------------------------------------------
    # 8. FINAL MODEL SUMMARY
    # --------------------------------------------------

    st.subheader("8. Final Model Selection Summary")

    st.write(
        "**Selected model:**",
        selection_report["selected_model"]
    )

    st.write(
        "**Feature count:**",
        selection_report["selected_feature_count"]
    )

    st.write(
        "**Removed feature:**",
        selection_report["removed_feature"]
    )

    st.write(
        "**Selection reason:**",
        selection_report["selection_reason"]
    )

    st.subheader("Important Project Limitations")

    for limitation in selection_report["limitations"]:
        st.warning(limitation)

    # ==================================================
    # PAGE-5 - Bot Detection
    # ==================================================
elif page == "Bot Detection":

    import json
    import joblib

    st.title("Social Bot Detection")
    st.markdown(
        "Use the trained XGBoost model to classify social media "
        "accounts as Bot or Genuine."
    )

    st.divider()

    # Load final model and selected feature list
    MODEL_PATH = ROOT / "models" / "final_xgboost_without_background.pkl"
    FEATURE_PATH = ROOT / "models" / "final_model_features.json"

    @st.cache_resource
    def get_detection_model():
        return joblib.load(MODEL_PATH)

    @st.cache_data
    def get_required_features():
        with open(FEATURE_PATH, "r") as file:
            return json.load(file)

    model = get_detection_model()
    required_features = get_required_features()

    st.success("Final XGBoost model loaded successfully.")

    st.metric("Features Required by Model", len(required_features))

    # --------------------------------------------------
    # OPTION 1: EXISTING DATASET ACCOUNT
    # --------------------------------------------------

    st.header("1. Test an Existing Dataset Account")

    st.write(
        "Enter an account ID from the Cresci-2015 dataset "
        "to retrieve its extracted features and predict its class."
    )

    account_id = st.text_input(
        "Enter Account ID",
        placeholder="Example: 3610511"
    )

    if st.button("Detect Account", key="existing_account"):

        if not account_id.strip():
            st.warning("Please enter an account ID.")

        else:
            matching_accounts = df[
                df["user_id"].astype(str) == account_id.strip()
            ]

            if matching_accounts.empty:
                st.error(
                    "Account ID not found in the Cresci-2015 dataset. "
                    "Please enter an existing account ID."
                )

            else:
                account = matching_accounts.iloc[[0]]

                missing = [
                    col for col in required_features
                    if col not in account.columns
                ]

                if missing:
                    st.error(
                        f"Required features missing: {missing[:10]}"
                    )

                else:
                    X_account = account[required_features].copy()

                    prediction = model.predict(X_account)[0]
                    probabilities = model.predict_proba(X_account)[0]

                    bot_probability = float(probabilities[1])
                    genuine_probability = float(probabilities[0])

                    predicted_label = (
                        "Bot" if prediction == 1 else "Genuine"
                    )

                    st.divider()
                    st.subheader("Detection Result")

                    if prediction == 1:
                        st.error("Prediction: BOT ACCOUNT")
                    else:
                        st.success("Prediction: GENUINE ACCOUNT")

                    c1, c2 = st.columns(2)

                    c1.metric(
                        "Bot Probability",
                        f"{bot_probability * 100:.2f}%"
                    )

                    c2.metric(
                        "Genuine Probability",
                        f"{genuine_probability * 100:.2f}%"
                    )

                    st.progress(bot_probability)

                    st.write(
                        "**Account ID:**",
                        str(account.iloc[0]["user_id"])
                    )

                    st.write(
                        "**Dataset Group:**",
                        str(account.iloc[0]["group"])
                    )

                    actual_label = int(account.iloc[0]["label"])

                    actual_class = (
                        "Bot" if actual_label == 1 else "Genuine"
                    )

                    st.write(
                        "**Actual Dataset Class:**",
                        actual_class
                    )

                    st.write(
                        "**Predicted Class:**",
                        predicted_label
                    )

                    if prediction == actual_label:
                        st.success(
                            "Prediction matches the dataset label."
                        )
                    else:
                        st.warning(
                            "Prediction differs from the dataset label."
                        )

                    st.warning(
                        "This is an in-sample demonstration: the final "
                        "model was trained using all 5,301 dataset "
                        "accounts, including this account. This result "
                        "is not an independent test evaluation."
                    )

    st.divider()

    # --------------------------------------------------
    # OPTION 2: UPLOAD FEATURE CSV
    # --------------------------------------------------

    st.header("2. Predict Accounts Using CSV Upload")

    st.write(
        "Upload a CSV containing the extracted features required "
        "by the final XGBoost model."
    )

    st.info(
        "Your CSV must contain all 430 selected model features. "
        "It may also contain a user_id column. Extra metadata "
        "columns are allowed."
    )

    uploaded_file = st.file_uploader(
        "Upload Account Feature CSV",
        type=["csv"],
        key="bot_detection_upload"
    )

    if uploaded_file is not None:

        try:
            uploaded_df = pd.read_csv(uploaded_file)

            st.write("Uploaded Dataset Preview")

            st.dataframe(
                uploaded_df.head(10),
                use_container_width=True
            )

            st.write(
                f"Uploaded accounts: {len(uploaded_df)}"
            )

            missing_features = [
                col for col in required_features
                if col not in uploaded_df.columns
            ]

            if missing_features:

                st.error(
                    f"Your CSV is missing {len(missing_features)} "
                    "required model features."
                )

                st.write("Missing features (first 20):")

                st.write(missing_features[:20])

            elif st.button(
                "Predict Uploaded Accounts",
                key="uploaded_account_prediction"
            ):

                X_uploaded = uploaded_df[
                    required_features
                ].copy()

                predictions = model.predict(X_uploaded)

                probabilities = model.predict_proba(
                    X_uploaded
                )[:, 1]

                results = pd.DataFrame({
                    "Prediction": [
                        "Bot" if value == 1 else "Genuine"
                        for value in predictions
                    ],
                    "Bot_Probability": probabilities,
                    "Genuine_Probability": 1 - probabilities
                })

                if "user_id" in uploaded_df.columns:
                    results.insert(
                        0,
                        "user_id",
                        uploaded_df["user_id"].values
                    )

                st.divider()

                st.subheader("Prediction Results")

                total = len(results)
                bot_count = int(
                    (results["Prediction"] == "Bot").sum()
                )
                genuine_count = total - bot_count

                c1, c2, c3 = st.columns(3)

                c1.metric("Total Accounts", total)
                c2.metric("Bots Detected", bot_count)
                c3.metric("Genuine Accounts", genuine_count)

                st.dataframe(
                    results,
                    use_container_width=True,
                    hide_index=True
                )

                prediction_counts = (
                    results["Prediction"]
                    .value_counts()
                    .reset_index()
                )

                prediction_counts.columns = [
                    "Account Type",
                    "Count"
                ]

                fig = px.pie(
                    prediction_counts,
                    names="Account Type",
                    values="Count",
                    title="Uploaded Account Detection Summary",
                    hole=0.4
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

                csv_data = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    label="Download Prediction Results",
                    data=csv_data,
                    file_name="bot_detection_predictions.csv",
                    mime="text/csv"
                )

        except Exception as error:
            st.error(f"Unable to process the uploaded CSV: {error}")

    st.divider()
    
    # ==================================================
    # PAGE-6 - About Project
    # ==================================================

    st.subheader("How This Detection System Works")

    st.markdown("""
    1. Account features are extracted from the input dataset.
    2. The final model receives the selected 430 features.
    3. XGBoost analyses the feature values.
    4. The model predicts Bot (1) or Genuine (0).
    5. Prediction probabilities are displayed.

    **Final Model:** XGBoost without
    `profile_use_background_image`.

    **Training Dataset:** Cresci-2015.
    """)

elif page == "About Project":

    st.title("About the Project")

    st.markdown(
        "Learn about the problem, methodology, dataset, "
        "technologies and contributions of our social bot "
        "detection system."
    )

    st.divider()

    # --------------------------------------------------
    # 1. PROJECT OVERVIEW
    # --------------------------------------------------

    st.header("1. Project Overview")

    st.markdown("""
    ### Resource-Efficient Social Bot Detection Using
    ### Community Structure and Temporal Activity Regularity

    Social media platforms contain both genuine human users
    and automated accounts known as social bots.

    These bots can spread misleading information, manipulate
    engagement and influence online discussions.

    This project develops a machine learning-based system
    that identifies automated social media accounts by
    analysing multiple behavioural characteristics.

    The system combines:

    - Profile metadata
    - Semantic tweet representations
    - Community structure
    - Temporal posting behaviour
    """)

    c1, c2, c3 = st.columns(3)

    c1.metric("Dataset Accounts", "5,301")
    c2.metric("Predictive Features", "431")
    c3.metric("Final Model Features", "430")

    st.divider()

    # --------------------------------------------------
    # 2. PROBLEM STATEMENT
    # --------------------------------------------------

    st.header("2. Problem Statement")

    st.markdown("""
    Traditional social bot detection approaches often depend
    on individual account characteristics or isolated
    behavioural patterns.

    However, social bots can imitate genuine users by
    maintaining realistic profiles and posting behaviour.

    Therefore, analysing only one type of information may
    not be sufficient.

    **Our objective is to combine profile, semantic,
    community and temporal information to improve
    social bot classification.**
    """)

    st.divider()

    # --------------------------------------------------
    # 3. PROJECT OBJECTIVES
    # --------------------------------------------------

    st.header("3. Project Objectives")

    objectives = [
        "Analyse genuine and automated accounts using Cresci-2015.",
        "Extract profile-based behavioural characteristics.",
        "Generate semantic representations of tweets using MiniLM.",
        "Identify account communities using Louvain detection.",
        "Analyse posting regularity using temporal features and TARI.",
        "Combine different feature categories into an integrated dataset.",
        "Train and compare Random Forest and XGBoost classifiers.",
        "Evaluate model performance and cross-group generalization."
    ]

    for i, objective in enumerate(objectives, 1):
        st.markdown(f"**{i}.** {objective}")

    st.divider()

    # --------------------------------------------------
    # 4. DATASET
    # --------------------------------------------------

    st.header("4. Dataset Description")

    st.markdown("""
    **Dataset:** Cresci-2015 (The Fake Project)

    The dataset contains genuine Twitter accounts and
    different categories of automated accounts.
    """)

    dataset_info = pd.DataFrame({
        "Group": ["E13", "TFP", "FSF", "INT", "TWT"],
        "Account Type": [
            "Genuine",
            "Genuine",
            "Bot",
            "Bot",
            "Bot"
        ],
        "Label": [0, 0, 1, 1, 1]
    })

    st.dataframe(
        dataset_info,
        use_container_width=True,
        hide_index=True
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Total Accounts", "5,301")
    c2.metric("Genuine Accounts", "1,950")
    c3.metric("Bot Accounts", "3,351")

    st.write("Total tweets analysed: **2,827,757**")

    st.caption(
        "Label 0 represents genuine accounts; label 1 represents bots."
    )

    st.divider()

    # --------------------------------------------------
    # 5. SYSTEM ARCHITECTURE
    # --------------------------------------------------

    st.header("5. System Architecture and Workflow")

    st.markdown("""
    The proposed system follows a multimodal feature
    extraction and machine learning classification pipeline.
    """)

    workflow = [
        ("Cresci-2015 Dataset",
         "User profiles, tweets, followers and friends"),

        ("Profile Feature Extraction",
         "25 profile characteristics"),

        ("Semantic Feature Extraction",
         "MiniLM-based 384-dimensional tweet embeddings"),

        ("Community Feature Extraction",
         "NetworkX graph construction and Louvain detection"),

        ("Temporal Feature Extraction",
         "12 activity features, including TARI"),

        ("Feature Integration",
         "Combined predictive feature representation"),

        ("Model Training",
         "Random Forest and XGBoost"),

        ("Model Evaluation",
         "Performance, ablation and cross-group experiments"),

        ("Bot Detection",
         "Bot or Genuine classification")
    ]

    for i, (heading, description) in enumerate(workflow):

        st.markdown(
            f"""
            <div style="
                border: 1px solid #64748b;
                border-radius: 10px;
                padding: 13px;
                margin-bottom: 5px;
                text-align: center;
            ">
                <h4 style="margin: 0;">{heading}</h4>
                <p style="margin: 5px 0 0 0;">
                    {description}
                </p>
            </div>
            """,
            unsafe_allow_html=True
        )

        if i != len(workflow) - 1:
            st.markdown(
                "<div style='text-align:center;font-size:22px;'>↓</div>",
                unsafe_allow_html=True
            )

    st.divider()

    # --------------------------------------------------
    # 6. FEATURE EXTRACTION
    # --------------------------------------------------

    st.header("6. Feature Extraction Methodology")

    feature_details = {
        "Profile Features": {
            "count": 25,
            "description": (
                "Account metadata such as followers, friends, "
                "statuses, account age, profile description "
                "and account configuration."
            )
        },
        "Semantic Features": {
            "count": 386,
            "description": (
                "384-dimensional MiniLM tweet embeddings and "
                "two indicators describing semantic text availability."
            )
        },
        "Temporal Features": {
            "count": 12,
            "description": (
                "Posting intervals, mean and median gaps, "
                "standard deviation, coefficient of variation "
                "and Temporal Activity Regularity Index."
            )
        },
        "Community Features": {
            "count": 8,
            "description": (
                "Graph-based characteristics such as degree, "
                "community size, internal degree, external degree, "
                "clustering coefficient and community density."
            )
        }
    }

    for category, details in feature_details.items():

        with st.expander(
            f"{category} — {details['count']} features"
        ):
            st.write(details["description"])

    st.info(
        "Total: 431 predictive features in the integrated dataset. "
        "The final selected model uses 430 after removing "
        "profile_use_background_image."
    )

    st.divider()

    # --------------------------------------------------
    # 7. TARI CONTRIBUTION
    # --------------------------------------------------

    st.header("7. Proposed Temporal Feature — TARI")

    st.markdown("""
    The Temporal Activity Regularity Index (TARI) is used
    to represent the regularity of an account's posting activity.

    It is calculated using the coefficient of variation
    of consecutive tweet time intervals.
    """)

    st.latex(
        r"CV = \\frac{\\sigma_{gap}}{\\mu_{gap}}"
    )

    st.latex(
        r"TARI = \\frac{1}{1 + CV}"
    )

    st.markdown("""
    **Interpretation:**

    - Values closer to 1 indicate more regular posting intervals.
    - Lower values indicate greater variation in posting intervals.
    - Accounts without sufficient tweet intervals are treated as missing.

    TARI is a proposed temporal feature in this project.
    Its individual contribution should be established through
    controlled feature ablation experiments.
    """)

    st.divider()

    # --------------------------------------------------
    # 8. MACHINE LEARNING MODELS
    # --------------------------------------------------

    st.header("8. Machine Learning Models")

    model_info = pd.DataFrame({
        "Model": ["Random Forest", "XGBoost"],
        "Purpose": [
            "Baseline ensemble classification",
            "Gradient-boosted tree classification"
        ],
        "Role": [
            "Performance comparison",
            "Final selected model family"
        ]
    })

    st.dataframe(
        model_info,
        use_container_width=True,
        hide_index=True
    )

    st.markdown("""
    **Final selected configuration:**

    XGBoost without `profile_use_background_image`.

    - Selected features: 430
    - Random-split accuracy: 99.25%
    - Random-split F1-score: 99.40%
    - TWT cross-group class accuracy: 87.46%
    """)

    st.caption(
        "Random-split metrics are from the saved test evaluation. "
        "Cross-group accuracy comes from the separate leave-one-group-out "
        "experiment."
    )

    st.divider()

    # --------------------------------------------------
    # 9. TECHNOLOGIES
    # --------------------------------------------------

    st.header("9. Technologies Used")

    technologies = {
        "Programming Language": "Python",
        "Data Processing": "Pandas, NumPy",
        "Machine Learning": "Scikit-learn, XGBoost",
        "Semantic Processing": "Sentence-Transformers, MiniLM",
        "Graph Analysis": "NetworkX, Louvain",
        "Visualisation": "Matplotlib, Seaborn, Plotly",
        "Frontend": "Streamlit",
        "Development Environment": "Ubuntu, Jupyter Notebook, VS Code"
    }

    tech_df = pd.DataFrame(
        list(technologies.items()),
        columns=["Category", "Technologies"]
    )

    st.dataframe(
        tech_df,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # --------------------------------------------------
    # 10. PROJECT CONTRIBUTIONS
    # --------------------------------------------------

    st.header("10. Key Project Contributions")

    contributions = [
        "Integration of profile, semantic, community and temporal features.",
        "Use of MiniLM for lightweight semantic tweet representations.",
        "Community structure extraction using Louvain and NetworkX.",
        "Introduction of TARI as a temporal activity regularity feature.",
        "Comparison of Random Forest and XGBoost classifiers.",
        "Feature sensitivity analysis to investigate campaign-specific patterns.",
        "Cross-group evaluation to examine generalization limitations.",
        "Interactive frontend for dataset exploration and bot prediction."
    ]

    for item in contributions:
        st.markdown(f"- {item}")

    st.divider()

    # --------------------------------------------------
    # 11. LIMITATIONS
    # --------------------------------------------------

    st.header("11. Limitations")

    limitations = [
        "The experiments use the Cresci-2015 dataset.",
        "Labels are associated with predefined dataset groups.",
        "Cross-group evaluation does not establish generalization to completely unseen datasets.",
        "The current prediction interface requires pre-extracted features.",
        "The system does not automatically retrieve live Twitter/X account information.",
        "The current graph component uses engineered graph features rather than GCN training."
    ]

    for item in limitations:
        st.warning(item)

    st.divider()

    # --------------------------------------------------
    # 12. FUTURE ENHANCEMENTS
    # --------------------------------------------------

    st.header("12. Future Enhancements")

    future_work = [
        "Automated extraction of features from new account data.",
        "Evaluation on additional social bot datasets.",
        "Graph neural network integration.",
        "Incremental detection of emerging bot campaigns.",
        "More extensive temporal behaviour analysis.",
        "Real-time social bot monitoring where permitted data access is available."
    ]

    for item in future_work:
        st.markdown(f"- {item}")

    st.divider()

    # --------------------------------------------------
    # FINAL MESSAGE
    # --------------------------------------------------

    st.success(
        "End of project overview. "
        "Explore the other pages to examine the dataset, "
        "features, model evaluation and bot detection results."
    )