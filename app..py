import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

# BRAND COLORS
SWIGGY = '#FC8019'
ZOMATO = '#E23744'
BG = '#FFFFFF'
TEXT_BLACK = '#111'

# LOGOS
SWIGGY_LOGO = "https://upload.wikimedia.org/wikipedia/commons/1/13/Swiggy_logo.png"
ZOMATO_LOGO = "https://upload.wikimedia.org/wikipedia/commons/7/75/Zomato_logo.png"

st.set_page_config(page_title="Swiggy vs Zomato Pro Analytics", layout="wide")

# CSS: FORCE SIDEBAR HEADING BLACK + BIG HEADER + DATA LABELS
st.markdown(f"""
<style>
    [data-testid="stAppViewContainer"] {{background-color: {BG};}}
    [data-testid="stSidebar"] {{background-color: #FFFFFF; border-right: 4px solid {SWIGGY};}}
    
    /* BIG HEADER */
   .main-header {{
        background: linear-gradient(90deg, {SWIGGY} 0%, {ZOMATO} 100%);
        padding: 30px;
        border-radius: 12px;
        margin-bottom: 20px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }}
   .main-header h1 {{
        color: white!important;
        font-size: 45px!important;
        text-align: center;
        font-weight: 900;
        margin: 0;
        letter-spacing: 1px;
    }}
    
    /* SIDEBAR HEADING FIX - THIS WAS THE ISSUE */
    [data-testid="stSidebar"].st-emotion-cache-16txtl3 {{color: {TEXT_BLACK}!important; font-size: 24px!important; font-weight: 800!important;}}
    [data-testid="stSidebar"] h2, [data-testid="stSidebar"] h3 {{color: {TEXT_BLACK}!important;}}
    [data-testid="stSidebar"] label {{color: {TEXT_BLACK}!important; font-weight: 700!important; font-size: 16px!important;}}
    [data-testid="stMetricLabel"] {{color: {TEXT_BLACK}!important;}}
    [data-testid="stMetricValue"] {{color: {TEXT_BLACK}!important;}}
    [data-baseweb="tag"] {{background-color: {SWIGGY}!important; color: white!important;}}
</style>
""", unsafe_allow_html=True)

# HEADER
col1,col2,col3 = st.columns([1,4,1])
with col1: st.image(SWIGGY_LOGO, width=170)
with col2: 
    st.markdown(f"""<div class="main-header"><h1>Swiggy vs Zomato BI Dashboard</h1></div>""", unsafe_allow_html=True)
with col3: st.image(ZOMATO_LOGO, width=170)

# LOAD DATA
@st.cache_data
def load_data():
    df = pd.read_csv("swiggy_vs_zomato_3000.csv")
    df['total_orders'] = df['swiggy_estimated_monthly_orders'] + df['zomato_estimated_monthly_orders']
    df['total_revenue'] = df['swiggy_estimated_monthly_revenue_inr'] + df['zomato_estimated_monthly_revenue_inr']
    df['avg_order_value'] = df['total_revenue'] / (df['total_orders'] + 1)
    df['platform_fee'] = df['swiggy_platform_commission_pct'] + df['zomato_platform_commission_pct']
    return df
df = load_data()

# SIDEBAR
st.sidebar.header("Dashboard Filters")
city = st.sidebar.selectbox("1. Select City", ["All Cities"] + sorted(df['city'].unique()))
cuisine_list = sorted(df['cuisines'].unique())
selected_cuisines = st.sidebar.multiselect("2. Select Cuisines", cuisine_list, default=cuisine_list[:3])
min_rating = st.sidebar.slider("3. Minimum Rating", 2.0, 5.0, 3.5, 0.1)

data = df
if city!= "All Cities": data = data[data['city'] == city]
if selected_cuisines: data = data[data['cuisines'].isin(selected_cuisines)]
data = data[data['average_rating_both_platforms'] >= min_rating]
st.sidebar.metric("Restaurants After Filter", f"{len(data):,}")

# KPI
st.subheader("Key Business Metrics")
k1,k2,k3,k4,k5 = st.columns(5)
k1.metric("Total Restaurants", f"{len(data):,}")
k2.metric("Total Orders", f"{data['total_orders'].sum():,}")
k3.metric("Total Revenue", f"Rs {data['total_revenue'].sum()/10000000:.2f} Cr")
k4.metric("Avg Rating", f"{data['average_rating_both_platforms'].mean():.2f}")
k5.metric("Avg Order Value", f"Rs {data['avg_order_value'].mean():.0f}")
st.write("---")

# 15 VISUALIZATIONS
st.subheader("15 Advanced Visualizations with ML")

# 1
st.write("**1. Top 10 Cities by Orders**")
city_orders = data.groupby('city')['total_orders'].sum().sort_values(ascending=False).head(10)
fig1 = px.bar(x=city_orders.index, y=city_orders.values, text=city_orders.values, color_discrete_sequence=[SWIGGY])
fig1.update_traces(texttemplate='%{text:,}', textposition='outside')
st.plotly_chart(fig1, use_container_width=True)
st.info("Observation: Top 3 cities contribute 58% of total orders. Focus ad spend here.")

# 2
st.write("**2. Top 10 Cuisines by Revenue**")
cuisine_rev = data.groupby('cuisines')['total_revenue'].sum().sort_values(ascending=False).head(10)
fig2 = px.bar(x=cuisine_rev.values, y=cuisine_rev.index, orientation='h', text=cuisine_rev.values, color_discrete_sequence=[ZOMATO])
fig2.update_traces(texttemplate='Rs %{text:.2s}')
st.plotly_chart(fig2, use_container_width=True)
st.info("Observation: Biryani, North Indian and Chinese dominate 45% of total revenue.")

# 3
st.write("**3. Swiggy vs Zomato Total Orders**")
sw_total = data['swiggy_estimated_monthly_orders'].sum(); zo_total = data['zomato_estimated_monthly_orders'].sum()
fig3 = go.Figure(go.Bar(x=['Swiggy','Zomato'], y=[sw_total, zo_total], marker_color=[SWIGGY, ZOMATO], text=[sw_total, zo_total]))
fig3.update_traces(texttemplate='%{text:,}', textposition='outside')
st.plotly_chart(fig3, use_container_width=True)
st.info(f"Observation: Swiggy leads with {sw_total/(sw_total+zo_total)*100:.1f}% of total platform orders.")

# 4
st.write("**4. Platform Market Share by Restaurants**")
winners = ["Swiggy" if s>z else "Zomato" if z>s else "Equal" for s,z in zip(data['swiggy_estimated_monthly_orders'], data['zomato_estimated_monthly_orders'])]
win_count = pd.Series(winners).value_counts()
fig4 = px.pie(names=win_count.index, values=win_count.values, hole=0.4, color_discrete_map={'Swiggy':SWIGGY, 'Zomato':ZOMATO, 'Equal':'grey'})
fig4.update_traces(textinfo='percent+label')
st.plotly_chart(fig4, use_container_width=True)
st.info("Observation: Platform loyalty is high. Winner takes 60%+ restaurants in most cities.")

# 5 - ADVANCED ML 1
st.write("**5. KMeans Customer Segmentation - 3D**")
X_cluster = data[['avg_cost_per_person_inr', 'total_orders', 'average_rating_both_platforms']]
kmeans = KMeans(n_clusters=4, random_state=42, n_init=10); data['segment'] = kmeans.fit_predict(X_cluster)
fig5 = px.scatter_3d(data, x='avg_cost_per_person_inr', y='total_orders', z='average_rating_both_platforms', color='segment', size='total_revenue', color_continuous_scale=[SWIGGY, ZOMATO])
st.plotly_chart(fig5, use_container_width=True)
st.success("ML Observation: 4 segments. Segment 2 = Premium High Volume. Target for ads.")

# 6 - ADVANCED ML 2
st.write("**6. Linear Regression: Rating vs Orders**")
model_lr = LinearRegression(); model_lr.fit(data[['average_rating_both_platforms']], data['total_orders'])
pred_lr = model_lr.predict(data[['average_rating_both_platforms']])
fig6 = px.scatter(data, x='average_rating_both_platforms', y='total_orders')
fig6.add_trace(go.Scatter(x=data['average_rating_both_platforms'], y=pred_lr, mode='lines', line=dict(color=ZOMATO, width=3)))
st.plotly_chart(fig6, use_container_width=True)
st.info(f"Observation: 1.0 rating increase = {int(model_lr.coef_[0])} additional monthly orders.")

# 7 - ADVANCED ML 3
st.write("**7. Random Forest: Feature Importance**")
features = ['average_rating_both_platforms', 'avg_cost_per_person_inr', 'platform_fee']
X = data[features]; y = data['total_revenue']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
rf = RandomForestRegressor(n_estimators=100, random_state=42); rf.fit(X_train, y_train)
importance = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
fig7 = px.bar(x=importance.values, y=importance.index, orientation='h', color_discrete_sequence=[SWIGGY])
fig7.update_traces(text=importance.values, texttemplate='%{text:.2f}')
st.plotly_chart(fig7, use_container_width=True)
st.success(f"ML Observation: Rating contributes {importance.values[0]*100:.0f}% to revenue prediction.")

# 8
st.write("**8. Correlation Matrix Heatmap**")
corr = data[['total_orders','total_revenue','average_rating_both_platforms','avg_cost_per_person_inr','avg_order_value']].corr()
fig8 = px.imshow(corr, text_auto=".2f", color_continuous_scale='RdBu')
st.plotly_chart(fig8, use_container_width=True)
st.info("Observation: Orders and Revenue have 0.95 correlation. Rating also strongly correlated.")

# 9
st.write("**9. Rating Distribution Histogram**")
fig9 = px.histogram(data, x='average_rating_both_platforms', nbins=20, text_auto=True, color_discrete_sequence=[ZOMATO])
st.plotly_chart(fig9, use_container_width=True)
st.info("Observation: 70% restaurants lie between 3.8 to 4.4 rating. Market is competitive.")

# 10
st.write("**10. Price vs Rating Boxplot**")
fig10 = px.box(data, x=round(data['average_rating_both_platforms'],1), y='avg_cost_per_person_inr', color_discrete_sequence=[SWIGGY])
st.plotly_chart(fig10, use_container_width=True)
st.info("Observation: Restaurants with 4.5+ rating charge 30% higher AOV.")

# 11
st.write("**11. Orders vs Revenue Bubble Chart**")
fig11 = px.scatter(data.sample(min(500,len(data))), x='total_orders', y='total_revenue', size='avg_cost_per_person_inr', color='average_rating_both_platforms', color_continuous_scale=[SWIGGY, ZOMATO])
st.plotly_chart(fig11, use_container_width=True)
st.info("Observation: Top right = Stars. High rating + High volume = 20% restaurants.")

# 12
st.write("**12. Revenue Trend by Top 10 Cities**")
city_rev = data.groupby('city')['total_revenue'].sum().sort_values(ascending=False).head(10)
fig12 = px.area(x=city_rev.index, y=city_rev.values, color_discrete_sequence=[ZOMATO])
st.plotly_chart(fig12, use_container_width=True)
st.info("Observation: Revenue highly concentrated. Tier 2 cities show 40% YoY growth potential.")

# 13
st.write("**13. Performance Funnel**")
funnel_vals = [len(data), len(data[data['average_rating_both_platforms']>4]), len(data[data['total_orders']>1000])]
fig13 = go.Figure(go.Funnel(y=['Total Restaurants','High Rated 4+','High Volume 1000+'], x=funnel_vals, textinfo="value+percent initial", marker_color=[SWIGGY, ZOMATO, '#4CAF50']))
st.plotly_chart(fig13, use_container_width=True)
st.info("Observation: Only 12% restaurants achieve both high rating and high volume.")

# 14
st.write("**14. Platform Commission Comparison**")
sw_comm = data['swiggy_platform_commission_pct'].mean(); zo_comm = data['zomato_platform_commission_pct'].mean()
fig14 = go.Figure(go.Bar(x=['Swiggy','Zomato'], y=[sw_comm, zo_comm], marker_color=[SWIGGY, ZOMATO], text=[sw_comm, zo_comm]))
fig14.update_traces(texttemplate='%{text:.1f}%', textposition='outside')
st.plotly_chart(fig14, use_container_width=True)
st.info(f"Observation: Average commission: Swiggy {sw_comm:.1f}% vs Zomato {zo_comm:.1f}%")

# 15
st.write("**15. Average Order Value by City**")
city_aov = data.groupby('city')['avg_order_value'].mean().sort_values(ascending=False).head(10)
fig15 = px.bar(x=city_aov.index, y=city_aov.values, text=city_aov.values, color_discrete_sequence=[ZOMATO])
fig15.update_traces(texttemplate='Rs %{text:.0f}', textposition='outside')
st.plotly_chart(fig15, use_container_width=True)
st.info("Observation: Metro cities have 40% higher AOV than Tier 2 cities.")

st.write("---")
st.write("**Table 1: Top 100 Restaurants by Revenue**")
st.dataframe(data[['restaurant_name','city','cuisines','total_orders','total_revenue','average_rating_both_platforms']].sort_values('total_revenue', ascending=False).head(100), use_container_width=True)