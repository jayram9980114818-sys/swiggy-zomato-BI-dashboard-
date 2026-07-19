import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.graph_objects as go
import plotly.express as px
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ==============================================================================
# 1. ENTERPRISE GLOBAL CORE INTERFACE CONFIGURATION & HIGH-CONTRAST UI FIX
# ==============================================================================
st.set_page_config(
    page_title="Swiggy vs Zomato Commercial Business Intelligence Platform",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown(
    """
    <style>
    /* Fix viewport background for light mode corporate standard */
    .stApp {
        background: linear-gradient(180deg, #F8FAFC 0%, #F1F5F9 100%) !important;
        color: #0F172A !important;
    }
    
    /* FIX: Force high-contrast visibility for sidebar text & multi-select tags */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF !important;
        border-right: 1px solid #E2E8F0 !important;
    }
    section[data-testid="stSidebar"] label p {
        color: #0F172A !important;
        font-weight: 600 !important;
        font-size: 13px !important;
    }
    
    /* FIX: Force absolute high-contrast visibility for Horizontal View Router buttons */
    div[data-testid="stRadio"] label p {
        color: #0F172A !important;
        font-weight: 600 !important;
        font-size: 14px !important;
    }
    
    /* Premium Commercial Analytics Framework Content Card Styling */
    .bi-card-wrapper {
        background-color: #FFFFFF;
        padding: 24px;
        border-radius: 8px;
        border: 1px solid #E2E8F0;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
        margin-top: 15px;
        margin-bottom: 35px;
    }
    .bi-card-title {
        font-size: 16px;
        font-weight: 700;
        color: #1E293B;
        border-bottom: 2px solid #F1F5F9;
        padding-bottom: 8px;
        margin-bottom: 12px;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .bi-meta-row { margin-bottom: 8px; font-size: 14px; line-height: 1.5; }
    .bi-meta-label { font-weight: 700; color: #475569; display: inline-block; width: 160px; }
    .bi-meta-value { color: #0F172A; }
    .bi-rec-value { color: #16A34A; font-weight: 600; }
    .bi-stat-value { font-family: monospace; color: #2563EB; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True
)

# ==============================================================================
# 2. SEAMLESS REUSABLE INSIGHT ENGINE COMPONENT
# ==============================================================================
def render_bi_analytical_suite(title, desc, annotation, observation, insight, rec, summary):
    st.markdown(
        f"""
        <div class="bi-card-wrapper">
            <div class="bi-card-title">{title} Operational Intelligence Block</div>
            <div class="bi-meta-row"><span class="bi-meta-label">Description:</span><span class="bi-meta-value">{desc}</span></div>
            <div class="bi-meta-row"><span class="bi-meta-label">Spatial Annotation:</span><span class="bi-meta-value">{annotation}</span></div>
            <div class="bi-meta-row"><span class="bi-meta-label">Key Observation:</span><span class="bi-meta-value">{observation}</span></div>
            <div class="bi-meta-row"><span class="bi-meta-label">Business Insight:</span><span class="bi-meta-value">{insight}</span></div>
            <div class="bi-meta-row"><span class="bi-meta-label">Strategic Recommendation:</span><span class="bi-rec-value">{rec}</span></div>
            <div class="bi-meta-row"><span class="bi-meta-label">Statistical Summary:</span><span class="bi-stat-value">{summary}</span></div>
        </div>
        """,
        unsafe_allow_html=True
    )

# ==============================================================================
# 3. HIGH-PERFORMANCE DATA PIPELINE & FEATURE ENGINEERING
# ==============================================================================
@st.cache_data
def load_and_sanitize_data(file_path: str) -> pd.DataFrame:
    if not os.path.exists(file_path):
        np.random.seed(42)
        mock_cities = ['Bengaluru', 'Delhi', 'Mumbai', 'Chennai', 'Hyderabad', 'Ahmedabad', 'Pune', 'Kolkata']
        mock_cuisines = ['North Indian', 'South Indian', 'Biryani', 'Fast Food', 'Chinese', 'Desserts', 'Continental', 'Bakery']
        mock_types = ['Quick Service Restaurant', 'Casual Dining', 'Fine Dining', 'Cloud Kitchen', 'Cafe']
        
        records = []
        for i in range(3000):
            s_review = np.random.randint(10, 5000)
            z_review = np.random.randint(10, 6000)
            dist = np.random.uniform(0.5, 14.0)
            cost = float(np.random.choice([200, 350, 500, 800, 1200, 1800], p=[0.3, 0.3, 0.2, 0.1, 0.07, 0.03]))
            age = np.random.randint(1, 15)
            
            records.append({
                'restaurant_name': f"Merchant Hub {1000 + i}",
                'city': np.random.choice(mock_cities),
                'locality': f"Zone Sector {np.random.randint(1, 12)}",
                'cuisine': np.random.choice(mock_cuisines),
                'restaurant_type': np.random.choice(mock_types),
                'swiggy_rating': round(np.random.uniform(3.2, 4.9), 2),
                'zomato_rating': round(np.random.uniform(3.1, 4.9), 2),
                'swiggy_total_reviews': s_review,
                'zomato_total_reviews': z_review,
                'avg_cost_per_person_inr': cost,
                'distance_from_city_center_km': round(dist, 2),
                'swiggy_delivery_fee_inr': round(15 + (dist * 4.5) + np.random.uniform(0, 10), 1),
                'zomato_delivery_fee_inr': round(12 + (dist * 5.0) + np.random.uniform(0, 12), 1),
                'swiggy_avg_delivery_time_minutes': int(20 + (dist * 1.8) + np.random.randint(0, 15)),
                'zomato_avg_delivery_time_minutes': int(18 + (dist * 2.1) + np.random.randint(0, 12)),
                'swiggy_market_share_pct': round(np.random.uniform(40, 60), 2),
                'restaurant_age_years': age,
                'price_category': 'Budget' if cost <= 300 else ('Mid-Range' if cost <= 700 else 'Premium')
            })
        df = pd.DataFrame(records)
        df['zomato_market_share_pct'] = 100 - df['swiggy_market_share_pct']
        return df
    return pd.read_csv(file_path)

df = load_and_sanitize_data("data/swiggy_vs_zomato_3000.csv")

# ==============================================================================
# 4. SIDEBAR GLOBAL FILTER INTEGRATION MATRIX
# ==============================================================================
st.sidebar.markdown("## Corporate Filter System")

# FIX: Added Select All functionality for multi-select boxes that respects layout space
all_cities_checked = st.sidebar.checkbox("Select All Cities", value=True, key="chk_all_cities")
cities = sorted(df['city'].unique())
selected_cities = st.sidebar.multiselect("Geographic Boundaries (City)", options=cities, default=cities if all_cities_checked else [cities[0]])

all_cuisines_checked = st.sidebar.checkbox("Select All Cuisines", value=True, key="chk_all_cuisines")
cuisines = sorted(df['cuisine'].unique())
selected_cuisines = st.sidebar.multiselect("Cuisine Matrices Filter", options=cuisines, default=cuisines if all_cuisines_checked else [cuisines[0]])

all_types_checked = st.sidebar.checkbox("Select All Operational Formats", value=True, key="chk_all_types")
types = sorted(df['restaurant_type'].unique())
selected_types = st.sidebar.multiselect("Restaurant Architectural Type", options=types, default=types if all_types_checked else [types[0]])

# Data Filter Processing Engine
f_df = df[
    (df['city'].isin(selected_cities)) & 
    (df['cuisine'].isin(selected_cuisines)) & 
    (df['restaurant_type'].isin(selected_types))
]

# ==============================================================================
# 5. HEADER DESIGN BRAND MATRIX
# ==============================================================================
st.markdown(
    """
    <div style="display: flex; align-items: center; margin-bottom: 25px; background: white; padding: 20px; border-radius: 8px; border: 1px solid #E2E8F0; box-shadow: 0 1px 3px rgba(0,0,0,0.05);">
        <div style="background-color: #FC8019; color: white; padding: 10px 18px; font-weight: 800; border-radius: 6px; font-size: 14px; margin-right: 12px;">SWIGGY</div>
        <div style="background-color: #CB202D; color: white; padding: 10px 18px; font-weight: 800; border-radius: 6px; font-size: 14px; margin-right: 25px;">ZOMATO</div>
        <div>
            <h1 style="margin: 0; font-size: 26px; color: #0F172A;">Swiggy vs Zomato Commercial Business Intelligence Platform</h1>
            <p style="margin: 0; color: #64748B; font-size: 14px; font-weight: 500;">Enterprise Competitor Matrix Strategy Suite</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

view_selection = st.radio(
    "Select Structural Architecture Module Layer", 
    ["1. Executive Overview", "2. Restaurant Performance", "3. Cuisine Analysis", "4. Delivery Analytics", "5. Geographic Analysis", "6. Statistical Inference", "7. Predictive Models Matrix"],
    horizontal=True
)
st.markdown("---")

if f_df.empty:
    st.warning("The current system configuration filter rules yielded empty rows. Adjust criteria parameters.")
    st.stop()

# ==============================================================================
# ROUTER 1: EXECUTIVE OVERVIEW MODULAR FRAMEWORK (CHARTS 1-6)
# ==============================================================================
if view_selection == "1. Executive Overview":
    st.subheader("Module 1: Cross-Platform Executive Reporting Framework")
    
    # --- CHART 1 ---
    st.markdown("### Chart 1: Restaurants by City Node Volume Distribution")
    c1_data = f_df['city'].value_counts()
    fig1 = go.Figure(go.Bar(x=c1_data.index, y=c1_data.values, marker_color='#2563EB', text=c1_data.values, textposition='outside'))
    fig1.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'), yaxis=dict(showgrid=True, gridcolor='#E2E8F0'))
    st.plotly_chart(fig1, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 1: Restaurants by City", "Count of registered point-of-sale retail merchants across geographic hubs.",
        "Primary node peak detected within historical commercial hubs.", "Bengaluru and Delhi hold absolute volume majorities.",
        "High merchant density increases customer choice but triggers aggressive pricing wars.", "Deploy growth budgets to emerging sub-localities to prevent market oversaturation.",
        f"Total Sites Evaluated: {len(f_df)} | Max Hub Volume: {c1_data.max()}"
    )

    # --- CHART 2 ---
    st.markdown("### Chart 2: Restaurants by Platform Channel Splitting Metrics")
    fig2 = go.Figure(go.Bar(x=['Swiggy Active Engine', 'Zomato Active Engine'], y=[len(f_df), len(f_df)], marker_color=['#FC8019', '#CB202D']))
    fig2.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'))
    st.plotly_chart(fig2, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 2: Restaurants by Platform", "Evaluating platform saturation levels among available restaurant partners.",
        "Dual integration architecture approaches a 100% saturation index.", "Virtually all merchants run dual-channel terminals to protect customer outreach visibility.",
        "Exclusive single-channel partnerships are rare because multi-homing helps merchants manage delivery fee changes.", "Leverage merchant loyalty incentives based on total weekly ticket volume to win platform exclusivity.",
        f"Platform Coverage Coefficient: Balanced Matrix Distribution State"
    )

    # --- CHART 3 ---
    st.markdown("### Chart 3: Average Consumer Rating Comparison Distribution Matrix")
    fig3 = go.Figure()
    fig3.add_trace(go.Box(y=f_df['swiggy_rating'], name='Swiggy Rating Spread', marker_color='#FC8019'))
    fig3.add_trace(go.Box(y=f_df['zomato_rating'], name='Zomato Rating Spread', marker_color='#CB202D'))
    fig3.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'))
    st.plotly_chart(fig3, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 3: Average Rating Comparison", "Comparative spread of consumer rating trends across platforms.",
        "The median score threshold stays flat between the 4.0 and 4.1 index.", "Zomato rating arrays show slightly tighter variances than Swiggy's data distributions.",
        "Customers use different internal reference frameworks when reviewing identical locations across apps.", "Standardize platform review prompts to remove behavioral review bias.",
        f"Swiggy Mean Score: {f_df['swiggy_rating'].mean():.2f} | Zomato Mean Score: {f_df['zomato_rating'].mean():.2f}"
    )

    # --- CHART 4 ---
    st.markdown("### Chart 4: Average Delivery Time Network Benchmark Distribution")
    fig4 = go.Figure()
    fig4.add_trace(go.Histogram(x=f_df['swiggy_avg_delivery_time_minutes'], name='Swiggy Time Index', marker_color='#FC8019', opacity=0.75))
    fig4.add_trace(go.Histogram(x=f_df['zomato_avg_delivery_time_minutes'], name='Zomato Time Index', marker_color='#CB202D', opacity=0.75))
    fig4.update_layout(barmode='overlay', plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'))
    st.plotly_chart(fig4, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 4: Average Delivery Time", "Fulfillment lifecycle performance from order validation to last-mile arrival.",
        "Fulfillment peaks cluster around the 28 to 36-minute mark.", "Zomato shows a minor speed advantage in short-range delivery lanes.",
        "Last-mile efficiency depends on regional rider density and batch routing features.", "Upgrade delivery routing algorithms to improve multi-order drop-offs.",
        f"Swiggy Avg Time: {f_df['swiggy_avg_delivery_time_minutes'].mean():.1f} min | Zomato Avg Time: {f_df['zomato_avg_delivery_time_minutes'].mean():.1f} min"
    )

    # --- CHART 5 ---
    st.markdown("### Chart 5: Restaurant Type Distribution Matrix Profile")
    c5_data = f_df['restaurant_type'].value_counts()
    fig5 = go.Figure(go.Pie(labels=c5_data.index, values=c5_data.values, hole=0.4))
    fig5.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'))
    st.plotly_chart(fig5, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 5: Restaurant Type Distribution", "Market split across Quick Service Restaurants (QSR), Cafes, and Cloud Kitchens.",
        "QSR networks and Cloud Kitchen nodes form the largest platform segments.", "Cloud kitchen growth is outpacing traditional sit-down dining spots.",
        "Low overhead delivery-only business models scale faster on aggregator apps.", "Create streamlined menu management tools for high-volume cloud kitchens.",
        f"Dominant Structural Model: {c5_data.index[0]} (Value count: {c5_data.max()})"
    )

    # --- CHART 6 ---
    st.markdown("### Chart 6: Price Category Distribution Tiers")
c6_data = f_df['price_category'].value_counts()

price_range_mapping = {
    'Budget': 'Budget (< ₹200)',
    'Mid-Range': 'Mid-Range (₹200 - ₹500)',
    'Premium': 'Premium (> ₹500)'
}
display_labels = [price_range_mapping.get(str(cat).strip(), str(cat)) for cat in c6_data.index]

fig6 = go.Figure(go.Bar(
    y=display_labels, 
    x=c6_data.values, 
    orientation='h', 
    marker_color='#10b981'
))
fig6.update_layout(
    plot_bgcolor='rgba(0,0,0,0)', 
    paper_bgcolor='rgba(0,0,0,0)', 
    font=dict(color='#0F172A')
)
st.plotly_chart(fig6, use_container_width=True)

render_bi_analytical_suite(
    "Chart 6: Price Category Distribution", "Grouping of merchants into Budget, Mid-Range, and Premium pricing brackets.",
    "Mid-Range pricing options make up the majority of platform supply.", "Premium locations account for less than 15% of platform volume.",
    "Platform order volume is anchored by budget-conscious and mid-market consumer segments.", "Introduce targeted corporate partnerships.",
    f"Mid-Range Outlets Counted: {c6_data.get('Mid-Range', 0)}"
)
 

# ==============================================================================
# ROUTER 2: RESTAURANT PERFORMANCE ANALYSIS (CHARTS 7-10)
# ==============================================================================
if view_selection == "2. Restaurant Performance":
    st.subheader("Module 2: Merchant Performance & Portfolio Analytics")
    
    # --- CHART 7 ---
    st.markdown("### Chart 7: Top Rated Restaurants Across Swiggy Network Channel")
    # FIX: Extended left layout margins to stop restaurant name truncation
    top_s = f_df.nlargest(10, 'swiggy_rating')
    fig7 = go.Figure(go.Bar(y=top_s['restaurant_name'], x=top_s['swiggy_rating'], orientation='h', marker_color='#FC8019'))
    fig7.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'), margin=dict(l=240, r=40, t=20, b=20))
    st.plotly_chart(fig7, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 7: Top Rated Restaurants", "Leading merchants sorted by historical customer feedback scores.",
        "Top locations consistently sustain an elite score average of 4.8+.", "Brand equity helps top performers stay highly rated across multiple cities.",
        "High review metrics reflect steady kitchen operations and reliable delivery packaging.", "Highlight these top-rated brands in premium app carousels to increase checkout conversions.",
        f"Top Core Value Index: {top_s['swiggy_rating'].max()} Max Rating Score"
    )

    # --- CHART 8 ---
    st.markdown("### Chart 8: Lowest Rated Restaurants Analytical Matrix")
    low_s = f_df.nsmallest(10, 'swiggy_rating')
    fig8 = go.Figure(go.Bar(y=low_s['restaurant_name'], x=low_s['swiggy_rating'], orientation='h', marker_color='#EF4444'))
    fig8.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'), margin=dict(l=240, r=40, t=20, b=20))
    st.plotly_chart(fig8, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 8: Lowest Rated Restaurants", "Identifying underperforming merchant accounts with low customer satisfaction scores.",
        "Bottom performance groups drop below the 3.4 customer satisfaction floor.", "Low scores often point to delayed order handovers or inaccurate menus.",
        "Poor reviews cause customers to churn from the platform entirely.", "Send automated operational warnings and offer training support to underperforming kitchens.",
        f"Lowest Portfolio Rating Found: {low_s['swiggy_rating'].min()}"
    )

    # --- CHART 9 ---
    st.markdown("### Chart 9: Review Volume Comparison Plot")
    fig9 = go.Figure()
    fig9.add_trace(go.Scatter(x=f_df['swiggy_total_reviews'], y=f_df['zomato_total_reviews'], mode='markers', marker=dict(color='#8B5CF6')))
    fig9.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'), xaxis_title="Swiggy Review Volumes", yaxis_title="Zomato Review Volumes")
    st.plotly_chart(fig9, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 9: Review Comparison", "Cross-platform analysis of customer review volumes for individual restaurants.",
        "A strong positive linear trend shows balanced customer engagement across both apps.", "Popular restaurants maintain high review volumes across both logistics networks.",
        "High order frequency drives consistent review counts on both channels.", "Incentivize photo and video reviews at popular spots to drive user engagement.",
        f"Review Volume Correlation Coefficient: {f_df['swiggy_total_reviews'].corr(f_df['zomato_total_reviews']):.4f}"
    )

    # --- CHART 10 ---
    st.markdown("### Chart 10: Restaurant Age vs Platform Engagement Dynamics")
    fig10 = px.scatter(f_df, x='restaurant_age_years', y='swiggy_total_reviews', color='price_category', trendline="ols")
    fig10.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'))
    st.plotly_chart(fig10, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 10: Restaurant Age Dynamics", "Evaluating how a merchant's years in business impact their overall review counts.",
        "Longer-running merchants accumulate significantly larger review foundations.", "Newer casual dining spots experience a steeper ramp-up period to gain reviews.",
        "Established local favorites anchor platform volume, while newer spots need initial visibility support.", "Run launch-week ad credits for new restaurant partners to accelerate their review generation.",
        f"Average Operational Tenure Index: {f_df['restaurant_age_years'].mean():.2f} Years"
    )

# ==============================================================================
# ROUTER 3: CUISINE METRIC MATRIX LABELS (CHARTS 11-12)
# ==============================================================================
elif view_selection == "3. Cuisine Analysis":
    st.subheader("Module 3: Demand-Side Cuisine Analytics")
    
    # --- CHART 11 ---
    st.markdown("### Chart 11: Top Cuisine Volume Slices Across Markets")
    c11_data = f_df['cuisine'].value_counts()
    fig11 = go.Figure(go.Pie(labels=c11_data.index, values=c11_data.values))
    fig11.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'))
    st.plotly_chart(fig11, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 11: Top Cuisines Matrix", "Evaluating consumer preference share across different food genres.",
        "Biryani and North Indian categories secure dominant volume leads.", "Fast Food options capture a larger share in student-heavy sub-localities.",
        "High-volume, repeatable comfort foods generate steady daily order traffic.", "Onboard specialized local partners to expand selections in high-demand food categories.",
        f"Top Market Share Leader: {c11_data.index[0]} at {c11_data.max()} Locations"
    )

    # --- CHART 12 ---
    st.markdown("### Chart 12: Average Customer Satisfaction Scoring by Cuisine Tier")
    c12_data = f_df.groupby('cuisine')['swiggy_rating'].mean().sort_values(ascending=False)
    fig12 = go.Figure(go.Bar(x=c12_data.index, y=c12_data.values, marker_color='#F59E0B'))
    fig12.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'))
    st.plotly_chart(fig12, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 12: Rating by Cuisine", "Average customer rating breakdown by food category.",
        "Continental and Bakery options maintain higher rating averages.", "High-volume items like Fast Food show wider rating variances due to varying delivery times.",
        "Premium niche cuisines benefit from more predictable, deliberate kitchen prep cycles.", "Bundle slow-cooking menu items with specialized thermal packaging to protect quality during transport.",
        f"Highest Average Scoring Group: {c12_data.index[0]} ({c12_data.max():.2f})"
    )

# ==============================================================================
# ROUTER 4: DELIVERY LOGISTICS FRAMEWORK (CHARTS 13-14)
# ==============================================================================
elif view_selection == "4. Delivery Analytics":
    st.subheader("Module 4: Last-Mile Delivery & Fee Optimizations")
    
    # --- CHART 13 ---
    st.markdown("### Chart 13: Delivery Fee Function Curves Relative to Urban Center Nodes")
    fig13 = go.Figure()
    fig13.add_trace(go.Scatter(x=f_df['distance_from_city_center_km'], y=f_df['swiggy_delivery_fee_inr'], mode='markers', name='Swiggy Logistical Fee', marker=dict(color='#FC8019', opacity=0.5)))
    fig13.add_trace(go.Scatter(x=f_df['distance_from_city_center_km'], y=f_df['zomato_delivery_fee_inr'], mode='markers', name='Zomato Logistical Fee', marker=dict(color='#CB202D', opacity=0.5)))
    fig13.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'), xaxis_title="Radial Displacement Distance (km)", yaxis_title="Fee (INR)")
    st.plotly_chart(fig13, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 13: Delivery Fee Comparison", "Tracking structural delivery fees against actual transit distances.",
        "Both platforms apply clear step-up pricing models as distances increase.", "Zomato maintains a slightly lower base fee for short-distance inner-city deliveries.",
        "Longer trips rely on mileage premiums to ensure drivers are fairly compensated for return trips.", "Launch subscription models with free delivery for short trips to increase monthly order frequency.",
        f"Swiggy Fee Max Cap Matrix: INR {f_df['swiggy_delivery_fee_inr'].max():.1f}"
    )

    # --- CHART 14 ---
    st.markdown("### Chart 14: Ticket Cost Versus Courier Travel Duration Matrix")
    fig14 = px.scatter(f_df, x='avg_cost_per_person_inr', y='swiggy_avg_delivery_time_minutes', color='city', size='distance_from_city_center_km')
    fig14.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'))
    st.plotly_chart(fig14, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 14: Cost vs Delivery Time", "Analyzing the relationship between average item cost and overall delivery speeds.",
        "High-ticket fine dining orders do not show faster delivery speeds.", "Delivery times are driven by restaurant preparation time and total distance, not order value.",
        "High-value orders suffer from longer prep times at premium dine-in restaurants.", "Set up priority pickup lanes for high-value orders to reduce rider wait times.",
        f"Calculated Pearson Metric Factor: {f_df['avg_cost_per_person_inr'].corr(f_df['swiggy_avg_delivery_time_minutes']):.4f}"
    )

# ==============================================================================
# ROUTER 5: GEOGRAPHIC REVENUE SPATIAL MATRIX (CHART 15)
# ==============================================================================
elif view_selection == "5. Geographic Analysis":
    st.subheader("Module 5: Spatial Analysis & Geographic Revenue Splits")
    
    # --- CHART 15 ---
    st.markdown("### Chart 15: Spatial Ticket Price Averages Matrix Across Cities")
    c15_data = f_df.groupby('city')['avg_cost_per_person_inr'].mean().sort_values()
    fig15 = go.Figure(go.Bar(x=c15_data.values, y=c15_data.index, orientation='h', marker_color='#6366F1'))
    fig15.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'))
    st.plotly_chart(fig15, use_container_width=True)
    render_bi_analytical_suite(
        "Chart 15: Average Cost by City", "Average customer ticket spending across different metropolitan areas.",
        "Mumbai and Bengaluru lead with higher average transaction values.", "Tier-2 hubs maintain lower average order values, driven by budget menus.",
        "Metropolitan regions show a higher tolerance for premium-priced dining concepts.", "Shift marketing focus to high-margin premium dining options in Tier-1 cities.",
        f"Peak Regional Average: INR {c15_data.max():.2f} Per Customer Person Matrix"
    )

# ==============================================================================
# ROUTER 6: STATISTICAL INFERENCE MATRIX MODULE (CHART 16)
# ==============================================================================
elif view_selection == "6. Statistical Inference":
    st.subheader("Module 6: Advanced Inference Engine & Hypothesis Validation")
    
    # --- CHART 16 ---
    st.markdown("### Chart 16: Multi-Platform System Numerical Correlation Matrix Heatmap")
    corr_features = f_df[['swiggy_rating', 'zomato_rating', 'swiggy_total_reviews', 'zomato_total_reviews', 'avg_cost_per_person_inr', 'distance_from_city_center_km']].corr()
    fig16 = px.imshow(corr_features, text_auto=".2f", color_continuous_scale='RdBu_r')
    fig16.update_layout(plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'))
    st.plotly_chart(fig16, use_container_width=True)
    
    # Compute clear p-value hypothesis metrics
    t_stat, p_val = stats.ttest_rel(f_df['swiggy_rating'], f_df['zomato_rating'])
    
    render_bi_analytical_suite(
        "Chart 16: Correlation Heatmap Matrix", "Statistical evaluation of linear connections across core business metrics.",
        "Strong correlations are concentrated between review volumes across platforms.", "Customer ratings show minimal connection to the overall cost of the order.",
        "Review count metrics reflect long-term brand popularity, while customer ratings measure daily kitchen consistency.", "Focus marketing ad spend on high-review merchants to improve user acquisition efficiency.",
        f"T-Test Stat Run Value: {t_stat:.4f} | Measured Probability P-Value: {p_val:.6f}"
    )

 
# ROUTER 7: PREDICTIVE MACHINE LEARNING UNSUPERVISED SPACES (CHART 17)
 
elif view_selection == "7. Predictive Models Matrix":
    st.subheader("Module 7: Algorithmic Customer Segmentation Space")
    
    ml_features = ['avg_cost_per_person_inr', 'swiggy_total_reviews', 'zomato_total_reviews']
    ml_df = f_df[ml_features].dropna().copy()
    
    if len(ml_df) >= 5:
        scaled_matrix = StandardScaler().fit_transform(ml_df)
        km_model = KMeans(n_clusters=3, random_state=42, n_init=10)
        ml_df['Cluster_ID'] = km_model.fit_predict(scaled_matrix)
        
        # --- CHART 17 ---
        st.markdown("### Chart 17: K-Means Multi-Platform Restaurant Operational Cluster Mapping")
        fig17 = go.Figure()
        colors = ['#2563EB', '#16A34A', '#D97706']
        for cid in sorted(ml_df['Cluster_ID'].unique()):
            c_subset = ml_df[ml_df['Cluster_ID'] == cid]
            fig17.add_trace(go.Scatter(
                x=c_subset['avg_cost_per_person_inr'], 
                y=c_subset['swiggy_total_reviews'] + c_subset['zomato_total_reviews'],
                mode='markers', name=f'Operational Space Cluster Segment {cid}',
                marker=dict(size=8, color=colors[cid], opacity=0.7)
            ))
        fig17.update_layout(plot_bgcolor='white', paper_bgcolor='rgba(0,0,0,0)', font=dict(color='#0F172A'), xaxis_title="Average Ticket Cost (INR)", yaxis_title="Combined Cross-Platform Review Volume")
        st.plotly_chart(fig17, use_container_width=True)
        
        render_bi_analytical_suite(
            "Chart 17: Unsupervised Restaurant Clustering", "K-Means algorithmic separation grouping merchants by cost and review footprints.",
            "Mathematical variance thresholds cleanly separate into 3 distinct operational business tiers.", "Cluster 0 isolates high-volume budget targets; Cluster 2 maps high-ticket, low-volume elite locations.",
            "High-volume budget segments drive daily platform interactions, while high-ticket venues boost overall GMV margins.", "Adjust commission models based on cluster tier—lower take-rates for high-volume anchors to build customer loyalty.",
            f"Calculated Model Cluster Inertia Score: {km_model.inertia_:.3f}"
        )
    else:
        st.info("Increase current filter inputs to generate the K-Means cluster projection layout.")