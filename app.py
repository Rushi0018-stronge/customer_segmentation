import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(page_title="Customer Segmentation", layout="wide", page_icon="👥")

@st.cache_resource
def load_artifacts():
    km      = joblib.load('models/kmeans_model.pkl')
    scaler  = joblib.load('models/scaler.pkl')
    relabel = joblib.load('models/relabel_map.pkl')
    log_cols     = joblib.load('models/log_cols.pkl')
    feature_names = joblib.load('models/feature_names.pkl')
    return km, scaler, relabel, log_cols, feature_names

@st.cache_data
def load_data():
    df      = pd.read_csv('marketing_campaign_clustered.csv')
    profile = pd.read_csv('cluster_profile.csv', index_col=0)
    return df, profile

km, scaler, relabel, log_cols, feature_names = load_artifacts()
df, profile = load_data()

SEGMENT_NAMES = {0: "Premium Loyalists", 1: "Family Deal-Hunters", 2: "Budget Low-Engagement"}
SEGMENT_COLORS = {0: "#2E86AB", 1: "#E4572E", 2: "#2CA58D"}
SEGMENT_ICONS  = {0: "💎", 1: "👨‍👩‍👧", 2: "💰"}

st.title("👥 Customer Segmentation Dashboard")
st.caption("K-Means Clustering · 3 Segments · 2,236 Customers")

tab1, tab2, tab3 = st.tabs(["📊 Segment Overview", "🔍 Cluster Profiles", "🎯 Predict My Segment"])

# ── Tab 1: Overview ──────────────────────────────────────────────────────────
with tab1:
    st.subheader("How are customers distributed?")

    col1, col2, col3 = st.columns(3)
    for idx, (cid, name) in enumerate(SEGMENT_NAMES.items()):
        size  = int((df['Cluster'] == cid).sum())
        share = round(size / len(df) * 100, 1)
        rev   = float(profile.loc['Share of revenue (%)', str(cid)])
        col = [col1, col2, col3][idx]
        with col:
            st.markdown(f"### {SEGMENT_ICONS[cid]} {name}")
            st.metric("Customers", f"{size:,}", f"{share}% of total")
            st.metric("Revenue share", f"{rev}%")

    st.divider()

    col_a, col_b = st.columns(2)

    with col_a:
        sizes = [int((df['Cluster'] == c).sum()) for c in SEGMENT_NAMES]
        fig_pie = px.pie(
            names=[f"{SEGMENT_ICONS[c]} {n}" for c, n in SEGMENT_NAMES.items()],
            values=sizes,
            color_discrete_sequence=list(SEGMENT_COLORS.values()),
            title="Customer Distribution"
        )
        fig_pie.update_traces(textposition='inside', textinfo='percent+label')
        st.plotly_chart(fig_pie, use_container_width=True)

    with col_b:
        rev_vals = [float(profile.loc['Share of revenue (%)', str(c)]) for c in SEGMENT_NAMES]
        fig_rev = px.bar(
            x=[f"{SEGMENT_ICONS[c]} {n}" for c, n in SEGMENT_NAMES.items()],
            y=rev_vals,
            color=[f"{SEGMENT_ICONS[c]} {n}" for c, n in SEGMENT_NAMES.items()],
            color_discrete_sequence=list(SEGMENT_COLORS.values()),
            title="Revenue Share per Segment (%)",
            labels={'x': 'Segment', 'y': '% of Revenue'}
        )
        fig_rev.update_layout(showlegend=False)
        st.plotly_chart(fig_rev, use_container_width=True)

    st.info("💡 **Key insight:** 32% of customers (Premium Loyalists) generate **65.5% of total revenue**.")

# ── Tab 2: Cluster Profiles ──────────────────────────────────────────────────
with tab2:
    st.subheader("What does each segment look like?")

    metrics = {
        'Income':              'Avg Income ($)',
        'Total_Spent':         'Avg Total Spend ($)',
        'MntWines':            'Avg Wine Spend ($)',
        'MntMeatProducts':     'Avg Meat Spend ($)',
        'NumDealsPurchases':   'Avg Deal Purchases',
        'NumCatalogPurchases': 'Avg Catalog Purchases',
        'NumStorePurchases':   'Avg Store Purchases',
        'NumWebVisitsMonth':   'Avg Web Visits/Month',
        'Children':            'Avg Children',
        'Age':                 'Avg Age',
    }

    selected_metric = st.selectbox("Select metric to compare across segments:", list(metrics.values()))
    raw_col = [k for k, v in metrics.items() if v == selected_metric][0]

    vals = df.groupby('Cluster')[raw_col].mean().round(1)
    fig_compare = px.bar(
        x=[f"{SEGMENT_ICONS[c]} {SEGMENT_NAMES[c]}" for c in vals.index],
        y=vals.values,
        color=[f"{SEGMENT_ICONS[c]} {SEGMENT_NAMES[c]}" for c in vals.index],
        color_discrete_sequence=list(SEGMENT_COLORS.values()),
        title=f"{selected_metric} by Segment",
        labels={'x': 'Segment', 'y': selected_metric}
    )
    fig_compare.update_layout(showlegend=False)
    st.plotly_chart(fig_compare, use_container_width=True)

    st.divider()
    st.subheader("Full Profile Table")

    display_rows = ['Income', 'Age', 'Children', 'Total_Spent',
                    'MntWines', 'MntMeatProducts', 'NumDealsPurchases',
                    'NumCatalogPurchases', 'NumStorePurchases',
                    'NumWebVisitsMonth', 'Campaign response rate']

    display_profile = profile.T[[r for r in display_rows if r in profile.T.columns]].copy()
    display_profile.index = [f"{SEGMENT_ICONS[int(i)]} {SEGMENT_NAMES[int(i)]}" for i in display_profile.index]
    display_profile.columns = [metrics.get(c, c) for c in display_profile.columns]
    st.dataframe(display_profile.style.format("{:.1f}"), use_container_width=True)

    st.divider()
    st.subheader("Business Actions per Segment")

    col1, col2, col3 = st.columns(3)
    with col1:
        st.markdown("### 💎 Premium Loyalists")
        st.success("✅ Early access to new products\n\n✅ Premium/luxury catalogs\n\n✅ Loyalty rewards")
        st.error("❌ Don't send discount coupons — they buy at full price")

    with col2:
        st.markdown("### 👨‍👩‍👧 Family Deal-Hunters")
        st.success("✅ Family bundle offers\n\n✅ Multi-buy promotions\n\n✅ Web/app personalisation")
        st.warning("⚠️ Moderate response rate (16.3%) — test before scaling")

    with col3:
        st.markdown("### 💰 Budget Low-Engagement")
        st.success("✅ Email/SMS with entry-level offers\n\n✅ Reactivation campaigns")
        st.error("❌ Avoid expensive catalog mailings — lowest response (7.5%)")

# ── Tab 3: Predict Segment ────────────────────────────────────────────────────
with tab3:
    st.subheader("Which segment does a customer belong to?")
    st.write("Fill in the key details and the model will predict the segment.")

    col_l, col_r = st.columns(2)

    with col_l:
        income       = st.number_input("Annual Income ($)",      min_value=0,   max_value=200000, value=55000, step=1000)
        age          = st.number_input("Age",                    min_value=18,  max_value=100,    value=40)
        children     = st.number_input("Number of Children",     min_value=0,   max_value=5,      value=1)
        wine_spend   = st.number_input("Wine Spend (last 2 yrs, $)", min_value=0, max_value=2000, value=200, step=10)

    with col_r:
        meat_spend   = st.number_input("Meat Spend (last 2 yrs, $)", min_value=0, max_value=2000, value=100, step=10)
        web_visits   = st.number_input("Web Visits per Month",   min_value=0,   max_value=20,     value=5)
        catalog_purch = st.number_input("Catalog Purchases",     min_value=0,   max_value=20,     value=2)
        education    = st.selectbox("Education",
                                    ['Basic', '2n Cycle', 'Graduation', 'Master', 'PhD'],
                                    index=2)

    if st.button("🔍 Predict Segment", type="primary"):
        edu_map = {'Basic': 0, '2n Cycle': 1, 'Graduation': 2, 'Master': 3, 'PhD': 4}

        # Use original df medians for the numeric columns (these exist in the csv)
        num_only = ['Income', 'Age', 'Children', 'Recency',
                    'MntWines', 'MntFruits', 'MntMeatProducts', 'MntFishProducts',
                    'MntSweetProducts', 'MntGoldProds',
                    'NumDealsPurchases', 'NumWebPurchases', 'NumCatalogPurchases',
                    'NumStorePurchases', 'NumWebVisitsMonth', 'Customer_Tenure_Days']
        defaults = df[num_only].median().to_dict()

        # Apply log transform to skewed columns (same as training)
        for c in log_cols:
            if c in defaults:
                defaults[c] = np.log1p(defaults[c])

        row = defaults.copy()
        row['Income']              = income
        row['Age']                 = age
        row['Children']            = children
        row['MntWines']            = np.log1p(wine_spend)
        row['MntMeatProducts']     = np.log1p(meat_spend)
        row['NumWebVisitsMonth']   = web_visits
        row['NumCatalogPurchases'] = np.log1p(catalog_purch)
        row['Education_Num']       = edu_map[education]

        # One-hot: default to 0 for all marital status dummies
        for col in ['MS_Married', 'MS_Single', 'MS_Together', 'MS_Widow']:
            row[col] = 0

        X_input = pd.DataFrame([row])[feature_names]
        X_scaled_input = scaler.transform(X_input)
        raw_pred = km.predict(X_scaled_input)[0]
        cluster_id = relabel[raw_pred]

        name  = SEGMENT_NAMES[cluster_id]
        icon  = SEGMENT_ICONS[cluster_id]
        color = SEGMENT_COLORS[cluster_id]

        st.markdown(f"## {icon} Predicted Segment: **{name}**")

        avg_income = float(profile.loc['Income', str(cluster_id)])
        avg_spend  = float(profile.loc['Total_Spent', str(cluster_id)])
        rev_share  = float(profile.loc['Share of revenue (%)', str(cluster_id)])

        c1, c2, c3 = st.columns(3)
        c1.metric("Avg Income in this segment",  f"${avg_income:,.0f}")
        c2.metric("Avg Total Spend",             f"${avg_spend:,.0f}")
        c3.metric("Segment Revenue Share",       f"{rev_share}%")

        if cluster_id == 0:
            st.success("**Recommended action:** Send premium catalog, offer early product access. Avoid discount promotions.")
        elif cluster_id == 1:
            st.info("**Recommended action:** Target with family bundle offers and multi-buy deals via web/app.")
        else:
            st.warning("**Recommended action:** Use low-cost email/SMS with entry-level promotions. Reactivation campaigns.")
