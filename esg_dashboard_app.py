import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from sklearn.preprocessing import MinMaxScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
import warnings
warnings.filterwarnings("ignore")

st.set_page_config(page_title="ESG Meteor", page_icon="🌍", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=DM+Mono:wght@400;500&display=swap');

/* ── Reset & Base ── */
html, body, [class*="css"] { font-family: 'Inter', sans-serif !important; }

/* ── Main area: light background ── */
.main { background: #F4F6F9 !important; }
.main .block-container {
    background: #F4F6F9 !important;
    padding: 0 !important;
    max-width: 100% !important;
}

/* ── Sidebar: dark ── */
section[data-testid="stSidebar"] {
    background: #2B2B30 !important;
    border-right: none !important;
    width: 220px !important;
    min-width: 220px !important;
}
section[data-testid="stSidebar"] > div:first-child {
    background: #2B2B30 !important;
    padding: 0 !important;
}

/* ── Sidebar brand block ── */
.sb-brand {
    background: #27A376;
    padding: 20px 16px 18px;
    display: flex; align-items: center; gap: 10px;
}
.sb-brand-icon { font-size: 22px; }
.sb-brand-name { font-size: 1.05rem; font-weight: 700; color: #fff; letter-spacing: -0.02em; }
.sb-brand-sub  { font-size: 0.62rem; color: rgba(255,255,255,0.7); text-transform: uppercase; letter-spacing: 0.07em; }

/* ── Sidebar nav items ── */
.sb-section { padding: 18px 12px 4px; font-size: 0.62rem; font-weight: 600;
               color: #666; text-transform: uppercase; letter-spacing: 0.1em; }

div[data-testid="stRadio"] > div { gap: 2px !important; }
div[data-testid="stRadio"] label {
    color: #A0A0A8 !important;
    font-size: 0.82rem !important;
    font-weight: 500 !important;
    padding: 8px 14px !important;
    border-radius: 8px !important;
    margin: 1px 6px !important;
    transition: background 0.15s !important;
}
div[data-testid="stRadio"] label:hover { background: rgba(255,255,255,0.06) !important; color: #fff !important; }
div[data-testid="stRadio"] label[data-baseweb="radio"] span:first-child { display: none !important; }

.sb-divider { border-top: 1px solid #3A3A40; margin: 12px 14px; }

.sb-filter-label { font-size: 0.68rem; font-weight: 600; color: #666;
                   text-transform: uppercase; letter-spacing: 0.08em;
                   padding: 0 14px; margin-bottom: 4px; }

div[data-testid="stSidebar"] .stSelectbox > div > div {
    background: #333338 !important; border-color: #3A3A40 !important;
    color: #fff !important; font-size: 0.82rem !important;
}
div[data-testid="stSidebar"] .stSlider { padding: 0 14px; }
div[data-testid="stSidebar"] .stSlider label { color: #A0A0A8 !important; font-size: 0.78rem !important; }

/* ── Page header banner ── */
.page-header {
    background: linear-gradient(135deg, #27A376 0%, #1E8A62 100%);
    padding: 22px 32px 20px;
    margin-bottom: 24px;
}
.page-header-title { font-size: 1.45rem; font-weight: 700; color: #fff; letter-spacing: -0.03em; margin: 0; }
.page-header-sub   { font-size: 0.8rem; color: rgba(255,255,255,0.75); margin-top: 3px; }
.page-header-badge {
    display: inline-block; background: rgba(255,255,255,0.2);
    border: 1px solid rgba(255,255,255,0.3);
    color: #fff; font-size: 0.7rem; font-weight: 600;
    padding: 3px 10px; border-radius: 20px; margin-top: 8px;
    text-transform: uppercase; letter-spacing: 0.05em;
}

/* ── Content padding wrapper ── */
.content-pad { padding: 0 28px 28px; }

/* ── White metric cards ── */
.kpi-card {
    background: #fff;
    border-radius: 12px;
    padding: 18px 20px 16px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.07), 0 4px 12px rgba(0,0,0,0.04);
    border: 1px solid #E8ECF0;
    margin-bottom: 16px;
    position: relative; overflow: hidden;
}
.kpi-card-accent {
    position: absolute; top: 0; left: 0;
    width: 100%; height: 3px;
}
.kpi-val {
    font-size: 2rem; font-weight: 700; line-height: 1;
    letter-spacing: -0.04em; font-family: 'DM Mono', monospace;
    margin-top: 6px;
}
.kpi-label {
    font-size: 0.68rem; font-weight: 600; color: #8892A4;
    text-transform: uppercase; letter-spacing: 0.08em; margin-top: 8px;
}
.kpi-badge {
    display: inline-flex; align-items: center; gap: 4px;
    font-size: 0.65rem; font-weight: 600; padding: 2px 8px;
    border-radius: 20px; margin-top: 8px;
}
.kpi-badge-green  { background: #E8F8F2; color: #27A376; }
.kpi-badge-yellow { background: #FEF9E7; color: #D97706; }
.kpi-badge-red    { background: #FEF0F0; color: #DC2626; }

/* ── White chart cards ── */
.chart-card {
    background: #fff;
    border-radius: 12px;
    padding: 18px 18px 10px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.07), 0 4px 12px rgba(0,0,0,0.04);
    border: 1px solid #E8ECF0;
    margin-bottom: 16px;
}
.chart-card-title {
    font-size: 0.72rem; font-weight: 700; color: #4A5568;
    text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 12px;
    display: flex; align-items: center; justify-content: space-between;
}

/* ── Section label ── */
.section-label {
    font-size: 0.68rem; font-weight: 700; color: #8892A4;
    text-transform: uppercase; letter-spacing: 0.1em;
    margin: 20px 0 10px; padding-left: 2px;
}

/* ── Risk items ── */
.risk-row {
    background: #fff; border-radius: 10px; padding: 12px 16px;
    border: 1px solid #E8ECF0; margin-bottom: 8px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    display: flex; align-items: flex-start; gap: 12px;
}
.risk-row-high   { border-left: 3px solid #EF4444; }
.risk-row-medium { border-left: 3px solid #F59E0B; }
.risk-row-low    { border-left: 3px solid #27A376; }
.risk-name       { font-size: 0.82rem; font-weight: 600; color: #1A202C; }
.risk-desc       { font-size: 0.75rem; color: #718096; margin-top: 2px; }
.risk-chip {
    font-size: 0.6rem; font-weight: 700; padding: 2px 7px;
    border-radius: 10px; text-transform: uppercase; letter-spacing: 0.05em;
}
.chip-high   { background: #FEE2E2; color: #DC2626; }
.chip-medium { background: #FEF3C7; color: #D97706; }
.chip-low    { background: #D1FAE5; color: #059669; }

/* ── Streamlit metric override ── */
[data-testid="stMetric"] {
    background: #fff; border: 1px solid #E8ECF0; border-radius: 10px;
    padding: 14px 16px;
    box-shadow: 0 1px 3px rgba(0,0,0,0.05);
}
[data-testid="stMetric"] label { color: #8892A4 !important; font-size: 0.68rem !important; font-weight: 600 !important; text-transform: uppercase !important; letter-spacing: 0.07em !important; }
[data-testid="stMetric"] [data-testid="stMetricValue"] { color: #1A202C !important; font-family: 'DM Mono', monospace !important; font-size: 1.4rem !important; }

/* ── Info box ── */
.stInfo { background: #E8F8F2 !important; border: 1px solid #A7E3CE !important;
          color: #1E6B4F !important; border-radius: 10px !important; }

/* ── Scrollbar ── */
::-webkit-scrollbar { width: 4px; }
::-webkit-scrollbar-track { background: #F4F6F9; }
::-webkit-scrollbar-thumb { background: #CBD5E0; border-radius: 4px; }
</style>
""", unsafe_allow_html=True)


# ── Chart template (light) ─────────────────────────────────────────────────
CHART = dict(
    paper_bgcolor="rgba(0,0,0,0)",
    plot_bgcolor="rgba(0,0,0,0)",
    font=dict(color="#718096", family="Inter", size=11),
    xaxis=dict(gridcolor="#EDF2F7", linecolor="#E2E8F0", tickfont=dict(size=10, color="#A0AEC0")),
    yaxis=dict(gridcolor="#EDF2F7", linecolor="#E2E8F0", tickfont=dict(size=10, color="#A0AEC0")),
    legend=dict(bgcolor="rgba(255,255,255,0.9)", bordercolor="#E2E8F0", borderwidth=1, font=dict(size=11)),
    margin=dict(t=10, b=20, l=10, r=10),
)

def hex_to_rgba(hex_color, alpha=0.07):
    h = hex_color.lstrip('#')
    r, g, b = int(h[0:2],16), int(h[2:4],16), int(h[4:6],16)
    return f"rgba({r},{g},{b},{alpha})"

def score_color(s):
    return "#27A376" if s >= 80 else "#F59E0B" if s >= 65 else "#EF4444"

def score_label(s):
    return "Excellent" if s >= 80 else "Good" if s >= 65 else "Needs Work" if s >= 50 else "Critical"

def score_badge(s):
    cls = "kpi-badge-green" if s >= 80 else "kpi-badge-yellow" if s >= 65 else "kpi-badge-red"
    return f'<span class="kpi-badge {cls}">● {score_label(s)}</span>'

def make_gauge(value, title, color=None):
    color = color or score_color(value)
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=value,
        title={"text": title, "font": {"size": 12, "color": "#A0AEC0"}},
        number={"font": {"size": 30, "color": color, "family": "DM Mono"}},
        gauge={
            "axis": {"range": [0,100], "tickwidth": 1, "tickcolor": "#E2E8F0",
                     "tickfont": {"color": "#A0AEC0", "size": 9}},
            "bar": {"color": color, "thickness": 0.2},
            "bgcolor": "#F7FAFC", "bordercolor": "#E2E8F0",
            "steps": [
                {"range": [0,50],   "color": "rgba(239,68,68,0.06)"},
                {"range": [50,65],  "color": "rgba(245,158,11,0.06)"},
                {"range": [65,80],  "color": "rgba(245,158,11,0.06)"},
                {"range": [80,100], "color": "rgba(39,163,118,0.06)"},
            ],
            "threshold": {"line": {"color": color, "width": 2}, "thickness": 0.75, "value": value},
        }
    ))
    fig.update_layout(height=190, margin=dict(t=35,b=5,l=15,r=15), paper_bgcolor="rgba(0,0,0,0)")
    return fig

def kpi_card(val, label, color, badge=None):
    accent_color = color
    badge_html = score_badge(float(val)) if badge else ""
    return f"""<div class="kpi-card">
        <div class="kpi-card-accent" style="background:{accent_color}"></div>
        <div class="kpi-val" style="color:{accent_color}">{val}</div>
        <div class="kpi-label">{label}</div>
        {badge_html}
    </div>"""

def chart_wrap(title, content_html=""):
    return f'<div class="chart-card"><div class="chart-card-title">{title}</div>{content_html}</div>'


# ── Data ───────────────────────────────────────────────────────────────────
@st.cache_data
def generate_esg_data():
    np.random.seed(42)
    months = pd.date_range("2022-01-01", "2024-12-01", freq="MS")
    companies = {
        "GreenTech Corp":     {"sector": "Technology",    "size": "Large"},
        "EcoManufacture Ltd": {"sector": "Manufacturing", "size": "Large"},
        "SustainFinance":     {"sector": "Finance",       "size": "Medium"},
        "CleanEnergy Inc":    {"sector": "Energy",        "size": "Large"},
        "RetailGreen Co":     {"sector": "Retail",        "size": "Medium"},
    }
    records = []
    for company, meta in companies.items():
        base_env = np.random.uniform(60,90); base_soc = np.random.uniform(55,85)
        base_gov = np.random.uniform(65,95); trend = np.random.uniform(0.02,0.15)
        for i, month in enumerate(months):
            imp = i * trend
            env = min(100, base_env + imp + np.random.normal(0,2))
            soc = min(100, base_soc + imp*0.8 + np.random.normal(0,2))
            gov = min(100, base_gov + imp*0.5 + np.random.normal(0,1.5))
            esg = env*0.4 + soc*0.35 + gov*0.25
            records.append({
                "Company":company,"Sector":meta["sector"],"Size":meta["size"],"Month":month,
                "Carbon_Emissions_kt":   max(10,500-env*4+np.random.normal(0,10)),
                "Energy_Consumption_GWh":max(5,300-env*2+np.random.normal(0,8)),
                "Water_Usage_ML":        max(1,200-env*1.5+np.random.normal(0,5)),
                "Waste_Generated_kt":    max(1,100-env*0.8+np.random.normal(0,4)),
                "Renewable_Energy_Pct":  min(100,env*0.8+np.random.normal(0,3)),
                "Env_Score":round(env,1),
                "Female_Employees_Pct":  min(60,25+soc*0.3+np.random.normal(0,2)),
                "Safety_Incidents":      max(0,int(50-soc*0.4+np.random.normal(0,3))),
                "Employee_Satisfaction": min(100,soc*0.9+np.random.normal(0,3)),
                "Community_Investment_M":max(0.1,soc*0.05+np.random.normal(0,0.5)),
                "Training_Hours":        max(10,soc*0.6+np.random.normal(0,5)),
                "Soc_Score":round(soc,1),
                "Board_Diversity_Pct":   min(60,20+gov*0.35+np.random.normal(0,2)),
                "Executive_Pay_Ratio":   max(10,200-gov*1.5+np.random.normal(0,5)),
                "Compliance_Score":      min(100,gov*0.95+np.random.normal(0,2)),
                "Transparency_Index":    min(100,gov*0.9+np.random.normal(0,2)),
                "Ethics_Violations":     max(0,int(20-gov*0.15+np.random.normal(0,1))),
                "Gov_Score":round(gov,1),
                "ESG_Score":round(esg,1),
            })
    return pd.DataFrame(records)

@st.cache_data
def get_benchmarks():
    return {
        "Technology":    {"env":72,"soc":75,"gov":80,"esg":75.4},
        "Manufacturing": {"env":58,"soc":65,"gov":70,"esg":63.8},
        "Finance":       {"env":68,"soc":72,"gov":85,"esg":73.9},
        "Energy":        {"env":55,"soc":68,"gov":75,"esg":64.8},
        "Retail":        {"env":62,"soc":70,"gov":72,"esg":67.2},
    }

df = generate_esg_data()
benchmarks = get_benchmarks()


# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""<div class="sb-brand">
        <div class="sb-brand-icon">🌍</div>
        <div><div class="sb-brand-name">ESG Meteor</div>
        <div class="sb-brand-sub">Analytics</div></div>
    </div>""", unsafe_allow_html=True)

    st.markdown('<div class="sb-section">Menu</div>', unsafe_allow_html=True)
    page = st.radio("", [
        "📊  Overview",
        "🌍  Environmental",
        "👥  Social",
        "🏛️  Governance",
        "📈  Benchmarking",
        "⚠️   Risk Assessment",
    ], label_visibility="collapsed")

    st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div class="sb-section">Filters</div>', unsafe_allow_html=True)
    selected_company = st.selectbox("Company", df["Company"].unique(), label_visibility="collapsed")
    year_range = st.slider("", 2022, 2024, (2022, 2024), label_visibility="collapsed")

    st.markdown('<div class="sb-divider"></div>', unsafe_allow_html=True)
    st.markdown('<p style="font-size:0.62rem;color:#555;text-align:center;padding:4px">ESG Meteor v1.0</p>',
                unsafe_allow_html=True)


# ── Filter ─────────────────────────────────────────────────────────────────
co_df = df[
    (df["Company"] == selected_company) &
    (df["Month"].dt.year >= year_range[0]) &
    (df["Month"].dt.year <= year_range[1])
].copy()
latest = co_df.sort_values("Month").iloc[-1]
sector = latest["Sector"]
bench  = benchmarks[sector]


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "📊  Overview":
    st.markdown(f"""<div class="page-header">
        <div class="page-header-title">Executive Overview</div>
        <div class="page-header-sub">{selected_company} · {sector} Sector · {latest['Month'].strftime('%B %Y')}</div>
        <span class="page-header-badge">ESG Score: {latest['ESG_Score']:.1f}</span>
    </div>""", unsafe_allow_html=True)

    with st.container():
        st.markdown('<div style="padding:0 28px">', unsafe_allow_html=True)

        # KPI row
        c1, c2, c3, c4 = st.columns(4)
        for col, (label, val) in zip([c1,c2,c3,c4], [
            ("Overall ESG", latest["ESG_Score"]),
            ("Environmental", latest["Env_Score"]),
            ("Social", latest["Soc_Score"]),
            ("Governance", latest["Gov_Score"]),
        ]):
            col.markdown(kpi_card(val, label, score_color(val), badge=True), unsafe_allow_html=True)

        # Gauges row
        st.markdown('<div class="section-label">Score Gauges</div>', unsafe_allow_html=True)
        g1, g2, g3, g4 = st.columns(4)
        for col, (val, title) in zip([g1,g2,g3,g4], [
            (latest["ESG_Score"],"Overall ESG"),
            (latest["Env_Score"],"Environmental"),
            (latest["Soc_Score"],"Social"),
            (latest["Gov_Score"],"Governance"),
        ]):
            with col:
                st.markdown('<div class="chart-card" style="padding-bottom:4px">', unsafe_allow_html=True)
                st.plotly_chart(make_gauge(val, title), use_container_width=True)
                st.markdown('</div>', unsafe_allow_html=True)

        # Trend + Radar
        st.markdown('<div class="section-label">Trends & Composition</div>', unsafe_allow_html=True)
        col1, col2 = st.columns([3,2])

        with col1:
            st.markdown('<div class="chart-card"><div class="chart-card-title">ESG Score Trend</div>', unsafe_allow_html=True)
            fig = go.Figure()
            for col_name, color, label in [
                ("ESG_Score","#27A376","Overall ESG"),
                ("Env_Score","#10B981","Environmental"),
                ("Soc_Score","#3B82F6","Social"),
                ("Gov_Score","#F59E0B","Governance"),
            ]:
                fig.add_trace(go.Scatter(
                    x=co_df["Month"], y=co_df[col_name], name=label,
                    line=dict(color=color, width=2),
                    fill="tozeroy" if col_name=="ESG_Score" else "none",
                    fillcolor=hex_to_rgba("#27A376",0.06) if col_name=="ESG_Score" else None,
                ))
            fig.update_layout(**CHART, height=260, yaxis_range=[40,100])
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="chart-card"><div class="chart-card-title">ESG Radar</div>', unsafe_allow_html=True)
            cats = ["Environmental","Social","Governance","Renewable","Compliance","Diversity"]
            vals_co = [latest["Env_Score"],latest["Soc_Score"],latest["Gov_Score"],
                       latest["Renewable_Energy_Pct"],latest["Compliance_Score"],latest["Board_Diversity_Pct"]*1.5]
            vals_bn = [bench["env"],bench["soc"],bench["gov"],
                       bench["env"]*0.85,bench["gov"]*0.95,bench["soc"]*0.6]
            fig = go.Figure()
            for vals, name, color in [(vals_co,selected_company,"#27A376"),(vals_bn,f"{sector} Avg","#CBD5E0")]:
                fig.add_trace(go.Scatterpolar(
                    r=vals+[vals[0]], theta=cats+[cats[0]], fill="toself", name=name,
                    line=dict(color=color,width=2), fillcolor=hex_to_rgba(color,0.07),
                ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)", font=dict(color="#718096",family="Inter",size=10),
                polar=dict(bgcolor="rgba(0,0,0,0)",
                           radialaxis=dict(visible=True,range=[0,100],gridcolor="#EDF2F7",tickfont=dict(size=8,color="#A0AEC0")),
                           angularaxis=dict(gridcolor="#EDF2F7",tickfont=dict(size=9))),
                height=260, margin=dict(t=10,b=10,l=20,r=20), showlegend=True,
                legend=dict(bgcolor="rgba(255,255,255,0.9)",bordercolor="#E2E8F0",borderwidth=1,font=dict(size=10)),
            )
            st.plotly_chart(fig, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

        # Bottom KPI strip
        st.markdown('<div class="section-label">Key Metrics</div>', unsafe_allow_html=True)
        cols = st.columns(6)
        for col, (label, val) in zip(cols, [
            ("Carbon kt",     f"{latest['Carbon_Emissions_kt']:.0f}"),
            ("Renewable %",   f"{latest['Renewable_Energy_Pct']:.1f}%"),
            ("Female %",      f"{latest['Female_Employees_Pct']:.1f}%"),
            ("Board Div %",   f"{latest['Board_Diversity_Pct']:.1f}%"),
            ("Safety Inc.",   f"{int(latest['Safety_Incidents'])}"),
            ("Compliance",    f"{latest['Compliance_Score']:.1f}"),
        ]):
            col.metric(label, val)

        st.markdown('</div>', unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — ENVIRONMENTAL
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🌍  Environmental":
    st.markdown(f"""<div class="page-header">
        <div class="page-header-title">Environmental Analytics</div>
        <div class="page-header-sub">{selected_company} · Emissions, energy, water & waste</div>
        <span class="page-header-badge">Env Score: {latest['Env_Score']:.1f}</span>
    </div>""", unsafe_allow_html=True)

    with st.container():
        st.markdown('<div style="padding:0 28px">', unsafe_allow_html=True)

        c1,c2,c3,c4,c5 = st.columns(5)
        for col,(label,val,color) in zip([c1,c2,c3,c4,c5],[
            ("Env Score",        f"{latest['Env_Score']:.0f}",                 score_color(latest['Env_Score'])),
            ("Carbon kt",        f"{latest['Carbon_Emissions_kt']:.0f}",        "#3B82F6"),
            ("Energy GWh",       f"{latest['Energy_Consumption_GWh']:.0f}",     "#F59E0B"),
            ("Water ML",         f"{latest['Water_Usage_ML']:.0f}",             "#06B6D4"),
            ("Renewable %",      f"{latest['Renewable_Energy_Pct']:.1f}%",      "#27A376"),
        ]):
            col.markdown(kpi_card(val,label,color), unsafe_allow_html=True)

        col1, col2 = st.columns(2)
        with col1:
            st.markdown('<div class="chart-card"><div class="chart-card-title">Carbon Emissions Trend</div>', unsafe_allow_html=True)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=co_df["Month"],y=co_df["Carbon_Emissions_kt"],
                fill="tozeroy",fillcolor=hex_to_rgba("#3B82F6",0.08),
                line=dict(color="#3B82F6",width=2),name="CO₂ kt"))
            fig.update_layout(**CHART,height=250,yaxis_title="kt CO₂e")
            st.plotly_chart(fig,use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="chart-card"><div class="chart-card-title">Energy Mix</div>', unsafe_allow_html=True)
            r = latest["Renewable_Energy_Pct"]
            fig = go.Figure(go.Pie(
                labels=["Renewable","Non-Renewable"], values=[r,100-r], hole=0.62,
                marker_colors=["#27A376","#EF4444"],
                textinfo="label+percent", textfont=dict(size=11,color="#4A5568"),
            ))
            fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",font=dict(color="#718096",family="Inter"),
                height=250,margin=dict(t=10,b=10,l=10,r=10),showlegend=False,
                annotations=[dict(text=f"{r:.0f}%<br>Renewable",x=0.5,y=0.5,showarrow=False,
                                  font=dict(size=16,color="#27A376"))])
            st.plotly_chart(fig,use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)

        c1,c2,c3 = st.columns(3)
        for col,(metric,color,unit) in zip([c1,c2,c3],[
            ("Water_Usage_ML","#06B6D4","ML"),
            ("Waste_Generated_kt","#F59E0B","kt"),
            ("Energy_Consumption_GWh","#8B5CF6","GWh"),
        ]):
            with col:
                label = metric.replace("_"," ").replace(" ML","").replace(" kt","").replace(" GWh","")
                st.markdown(f'<div class="chart-card"><div class="chart-card-title">{label}</div>',unsafe_allow_html=True)
                fig = px.area(co_df,x="Month",y=metric,color_discrete_sequence=[color])
                fig.update_traces(fillcolor=hex_to_rgba(color,0.08),line_width=2)
                fig.update_layout(**CHART,height=190,yaxis_title=unit,showlegend=False)
                st.plotly_chart(fig,use_container_width=True)
                st.markdown('</div>',unsafe_allow_html=True)

        st.markdown('<div class="chart-card"><div class="chart-card-title">Carbon Emissions Heatmap (Monthly)</div>',unsafe_allow_html=True)
        hm = co_df.copy(); hm["Year"]=hm["Month"].dt.year; hm["Mo"]=hm["Month"].dt.strftime("%b")
        pivot = hm.pivot_table(index="Year",columns="Mo",values="Carbon_Emissions_kt",aggfunc="mean")
        mo = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        pivot = pivot.reindex(columns=[m for m in mo if m in pivot.columns])
        fig = px.imshow(pivot,color_continuous_scale="RdYlGn_r",labels=dict(color="kt"),aspect="auto")
        fig.update_layout(**{k:v for k,v in CHART.items() if k not in("xaxis","yaxis")},height=150,margin=dict(t=5,b=5,l=10,r=10))
        st.plotly_chart(fig,use_container_width=True)
        st.markdown('</div>',unsafe_allow_html=True)

        st.markdown('</div>',unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — SOCIAL
# ══════════════════════════════════════════════════════════════════════════════
elif page == "👥  Social":
    st.markdown(f"""<div class="page-header">
        <div class="page-header-title">Social Analytics</div>
        <div class="page-header-sub">{selected_company} · Diversity, safety & community</div>
        <span class="page-header-badge">Social Score: {latest['Soc_Score']:.1f}</span>
    </div>""", unsafe_allow_html=True)

    with st.container():
        st.markdown('<div style="padding:0 28px">',unsafe_allow_html=True)

        c1,c2,c3,c4,c5 = st.columns(5)
        for col,(label,val,color) in zip([c1,c2,c3,c4,c5],[
            ("Social Score",      f"{latest['Soc_Score']:.0f}",              score_color(latest['Soc_Score'])),
            ("Female %",          f"{latest['Female_Employees_Pct']:.1f}%",  "#EC4899"),
            ("Safety Incidents",  f"{int(latest['Safety_Incidents'])}",       "#EF4444"),
            ("Satisfaction",      f"{latest['Employee_Satisfaction']:.1f}",  "#3B82F6"),
            ("Community $M",      f"${latest['Community_Investment_M']:.1f}","#27A376"),
        ]):
            col.markdown(kpi_card(val,label,color),unsafe_allow_html=True)

        col1,col2 = st.columns(2)
        with col1:
            st.markdown('<div class="chart-card"><div class="chart-card-title">Workforce Gender Split</div>',unsafe_allow_html=True)
            co_df["Male_Pct"] = 100 - co_df["Female_Employees_Pct"]
            fig = go.Figure()
            fig.add_trace(go.Bar(name="Female",x=co_df["Month"],y=co_df["Female_Employees_Pct"],marker_color="#EC4899"))
            fig.add_trace(go.Bar(name="Male",x=co_df["Month"],y=co_df["Male_Pct"],marker_color="#3B82F6"))
            fig.update_layout(**CHART,barmode="stack",height=250,yaxis_title="% Workforce")
            st.plotly_chart(fig,use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)

        with col2:
            st.markdown('<div class="chart-card"><div class="chart-card-title">Employee Satisfaction</div>',unsafe_allow_html=True)
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=co_df["Month"],y=co_df["Employee_Satisfaction"],
                line=dict(color="#3B82F6",width=2),fill="tozeroy",fillcolor=hex_to_rgba("#3B82F6",0.07)))
            fig.add_hline(y=70,line_dash="dash",line_color="#F59E0B",annotation_text="Target 70",annotation_position="right")
            fig.update_layout(**CHART,height=250,yaxis_range=[40,100])
            st.plotly_chart(fig,use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)

        c1,c2,c3 = st.columns(3)
        with c1:
            st.markdown('<div class="chart-card"><div class="chart-card-title">Safety Incidents</div>',unsafe_allow_html=True)
            fig = px.bar(co_df,x="Month",y="Safety_Incidents",color="Safety_Incidents",
                color_continuous_scale=["#27A376","#F59E0B","#EF4444"])
            fig.update_layout(**CHART,height=210,showlegend=False,coloraxis_showscale=False)
            st.plotly_chart(fig,use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="chart-card"><div class="chart-card-title">Community Investment</div>',unsafe_allow_html=True)
            fig = px.area(co_df,x="Month",y="Community_Investment_M",color_discrete_sequence=["#27A376"])
            fig.update_traces(fillcolor=hex_to_rgba("#27A376",0.08),line_width=2)
            fig.update_layout(**CHART,height=210,showlegend=False)
            st.plotly_chart(fig,use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="chart-card"><div class="chart-card-title">Training Hours</div>',unsafe_allow_html=True)
            fig = px.area(co_df,x="Month",y="Training_Hours",color_discrete_sequence=["#F59E0B"])
            fig.update_traces(fillcolor=hex_to_rgba("#F59E0B",0.08),line_width=2)
            fig.update_layout(**CHART,height=210,showlegend=False)
            st.plotly_chart(fig,use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)

        st.markdown('<div class="chart-card"><div class="chart-card-title">Social Score Trajectory</div>',unsafe_allow_html=True)
        co_df["Soc_Roll"]=co_df["Soc_Score"].rolling(3).mean()
        fig=go.Figure()
        fig.add_trace(go.Scatter(x=co_df["Month"],y=co_df["Soc_Score"],mode="markers",name="Monthly",marker=dict(color="#3B82F6",size=5)))
        fig.add_trace(go.Scatter(x=co_df["Month"],y=co_df["Soc_Roll"],name="3M Avg",line=dict(color="#EC4899",width=2)))
        fig.add_hline(y=bench["soc"],line_dash="dot",line_color="#CBD5E0",annotation_text=f"{sector} Benchmark: {bench['soc']}",annotation_position="right")
        fig.update_layout(**CHART,height=250)
        st.plotly_chart(fig,use_container_width=True)
        st.markdown('</div>',unsafe_allow_html=True)

        st.markdown('</div>',unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — GOVERNANCE
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🏛️  Governance":
    st.markdown(f"""<div class="page-header">
        <div class="page-header-title">Governance Analytics</div>
        <div class="page-header-sub">{selected_company} · Board, compliance & ethics</div>
        <span class="page-header-badge">Gov Score: {latest['Gov_Score']:.1f}</span>
    </div>""", unsafe_allow_html=True)

    with st.container():
        st.markdown('<div style="padding:0 28px">',unsafe_allow_html=True)

        c1,c2,c3,c4,c5 = st.columns(5)
        for col,(label,val,color) in zip([c1,c2,c3,c4,c5],[
            ("Gov Score",       f"{latest['Gov_Score']:.0f}",            score_color(latest['Gov_Score'])),
            ("Board Diversity", f"{latest['Board_Diversity_Pct']:.1f}%", "#F59E0B"),
            ("Compliance",      f"{latest['Compliance_Score']:.1f}",     "#27A376"),
            ("Transparency",    f"{latest['Transparency_Index']:.1f}",   "#3B82F6"),
            ("Pay Ratio",       f"{latest['Executive_Pay_Ratio']:.0f}x", "#8B5CF6"),
        ]):
            col.markdown(kpi_card(val,label,color),unsafe_allow_html=True)

        col1,col2 = st.columns(2)
        with col1:
            st.markdown('<div class="chart-card"><div class="chart-card-title">Compliance & Transparency</div>',unsafe_allow_html=True)
            fig=go.Figure()
            fig.add_trace(go.Scatter(x=co_df["Month"],y=co_df["Compliance_Score"],name="Compliance",line=dict(color="#27A376",width=2)))
            fig.add_trace(go.Scatter(x=co_df["Month"],y=co_df["Transparency_Index"],name="Transparency",line=dict(color="#3B82F6",width=2)))
            fig.update_layout(**CHART,height=250,yaxis_range=[50,100])
            st.plotly_chart(fig,use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="chart-card"><div class="chart-card-title">Board Diversity</div>',unsafe_allow_html=True)
            fig=go.Figure()
            fig.add_trace(go.Bar(x=co_df["Month"],y=co_df["Board_Diversity_Pct"],
                marker=dict(color=co_df["Board_Diversity_Pct"],colorscale=[[0,"#EF4444"],[0.5,"#F59E0B"],[1,"#27A376"]])))
            fig.add_hline(y=30,line_dash="dash",line_color="#CBD5E0",annotation_text="30% Target",annotation_position="right")
            fig.update_layout(**CHART,height=250)
            st.plotly_chart(fig,use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)

        c1,c2,c3=st.columns(3)
        with c1:
            st.markdown('<div class="chart-card"><div class="chart-card-title">Ethics Violations</div>',unsafe_allow_html=True)
            fig=px.bar(co_df,x="Month",y="Ethics_Violations",color="Ethics_Violations",color_continuous_scale=["#27A376","#EF4444"])
            fig.update_layout(**CHART,height=210,showlegend=False,coloraxis_showscale=False)
            st.plotly_chart(fig,use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)
        with c2:
            st.markdown('<div class="chart-card"><div class="chart-card-title">Executive Pay Ratio</div>',unsafe_allow_html=True)
            fig=px.area(co_df,x="Month",y="Executive_Pay_Ratio",color_discrete_sequence=["#8B5CF6"])
            fig.update_traces(fillcolor=hex_to_rgba("#8B5CF6",0.08),line_width=2)
            fig.update_layout(**CHART,height=210,showlegend=False)
            st.plotly_chart(fig,use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)
        with c3:
            st.markdown('<div class="chart-card" style="padding-bottom:4px"><div class="chart-card-title">Governance Score</div>',unsafe_allow_html=True)
            st.plotly_chart(make_gauge(latest["Gov_Score"],"Governance"),use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)

        st.markdown('<div class="chart-card"><div class="chart-card-title">Governance Pillar Breakdown</div>',unsafe_allow_html=True)
        pillars=["Board Diversity","Pay Fairness","Compliance","Transparency","Ethics"]
        pay_s=max(0,100-latest["Executive_Pay_Ratio"]*0.4)
        eth_s=max(0,100-latest["Ethics_Violations"]*5)
        vals=[latest["Board_Diversity_Pct"]*1.5,pay_s,latest["Compliance_Score"],latest["Transparency_Index"],eth_s]
        fig=go.Figure(go.Bar(x=pillars,y=vals,
            marker=dict(color=["#F59E0B","#8B5CF6","#27A376","#3B82F6","#10B981"],opacity=0.9),
            text=[f"{v:.0f}" for v in vals],textposition="outside"))
        fig.add_hline(y=bench["gov"],line_dash="dot",line_color="#CBD5E0",annotation_text=f"{sector} Avg: {bench['gov']}")
        fig.update_layout(**CHART,height=250,yaxis_range=[0,115])
        st.plotly_chart(fig,use_container_width=True)
        st.markdown('</div>',unsafe_allow_html=True)

        st.markdown('</div>',unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 5 — BENCHMARKING
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈  Benchmarking":
    st.markdown("""<div class="page-header">
        <div class="page-header-title">Industry Benchmarking</div>
        <div class="page-header-sub">Comparing all companies against sector averages</div>
    </div>""", unsafe_allow_html=True)

    with st.container():
        st.markdown('<div style="padding:0 28px">',unsafe_allow_html=True)

        latest_all = df.groupby("Company").last().reset_index()
        latest_all["Sector"] = latest_all["Company"].map(
            {c: df[df["Company"]==c]["Sector"].iloc[0] for c in df["Company"].unique()})

        col1,col2=st.columns(2)
        with col1:
            st.markdown('<div class="chart-card"><div class="chart-card-title">ESG Score Ranking</div>',unsafe_allow_html=True)
            fig=px.bar(latest_all.sort_values("ESG_Score",ascending=True),
                x="ESG_Score",y="Company",orientation="h",color="ESG_Score",
                color_continuous_scale=["#EF4444","#F59E0B","#27A376"],
                text="ESG_Score",range_color=[50,95])
            fig.update_traces(texttemplate="%{text:.1f}",textposition="outside")
            fig.update_layout(**CHART,height=280,coloraxis_showscale=False)
            st.plotly_chart(fig,use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)
        with col2:
            st.markdown('<div class="chart-card"><div class="chart-card-title">E · S · G by Company</div>',unsafe_allow_html=True)
            fig=go.Figure()
            for col_n,color in [("Env_Score","#27A376"),("Soc_Score","#3B82F6"),("Gov_Score","#F59E0B")]:
                fig.add_trace(go.Bar(name=col_n.replace("_Score",""),x=latest_all["Company"],
                    y=latest_all[col_n],marker_color=color,opacity=0.9))
            fig.update_layout(**CHART,barmode="group",height=280)
            st.plotly_chart(fig,use_container_width=True)
            st.markdown('</div>',unsafe_allow_html=True)

        st.markdown('<div class="chart-card"><div class="chart-card-title">Environmental vs Social Score (bubble = ESG)</div>',unsafe_allow_html=True)
        bench_df=pd.DataFrame([{"Sector":s,"Env":v["env"],"Soc":v["soc"]} for s,v in benchmarks.items()])
        co_plot=latest_all[["Company","Sector","Env_Score","Soc_Score","ESG_Score"]].copy()
        co_plot.columns=["Company","Sector","Env","Soc","ESG"]
        fig=px.scatter(co_plot,x="Env",y="Soc",size="ESG",color="Sector",
            hover_name="Company",text="Company",size_max=40,height=360,
            color_discrete_sequence=["#27A376","#3B82F6","#F59E0B","#EC4899","#8B5CF6"])
        for _,row in bench_df.iterrows():
            fig.add_trace(go.Scatter(x=[row["Env"]],y=[row["Soc"]],mode="markers+text",
                marker=dict(symbol="diamond",size=12,color="#CBD5E0"),
                text=[f"{row['Sector']} Avg"],textposition="top center",showlegend=False))
        fig.update_layout(**CHART,xaxis_title="Environmental Score",yaxis_title="Social Score")
        st.plotly_chart(fig,use_container_width=True)
        st.markdown('</div>',unsafe_allow_html=True)

        st.markdown('<div class="chart-card"><div class="chart-card-title">ML Cluster Segmentation (K-Means)</div>',unsafe_allow_html=True)
        X=latest_all[["Env_Score","Soc_Score","Gov_Score"]].values
        scaler=MinMaxScaler(); Xs=scaler.fit_transform(X)
        km=KMeans(n_clusters=3,random_state=42,n_init=10); latest_all["Cluster"]=km.fit_predict(Xs)
        order=np.argsort([scaler.inverse_transform([c])[0].mean() for c in km.cluster_centers_])[::-1]
        cmap={orig:["Leaders","Mid-Tier","Laggards"][i] for i,orig in enumerate(order)}
        latest_all["Segment"]=latest_all["Cluster"].map(cmap)
        fig=px.scatter_3d(latest_all,x="Env_Score",y="Soc_Score",z="Gov_Score",
            color="Segment",text="Company",size_max=15,height=400,
            color_discrete_map={"Leaders":"#27A376","Mid-Tier":"#F59E0B","Laggards":"#EF4444"})
        fig.update_layout(paper_bgcolor="rgba(0,0,0,0)",font=dict(color="#718096",family="Inter"),
            scene=dict(xaxis=dict(backgroundcolor="#F7FAFC",gridcolor="#E2E8F0",title="Environmental"),
                       yaxis=dict(backgroundcolor="#F7FAFC",gridcolor="#E2E8F0",title="Social"),
                       zaxis=dict(backgroundcolor="#F7FAFC",gridcolor="#E2E8F0",title="Governance")))
        st.plotly_chart(fig,use_container_width=True)
        st.markdown('</div>',unsafe_allow_html=True)
        st.info("🤖 K-Means clustering on E, S, G scores reveals natural performance tiers.")

        st.markdown('</div>',unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 6 — RISK
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚠️   Risk Assessment":
    st.markdown(f"""<div class="page-header">
        <div class="page-header-title">ESG Risk Assessment</div>
        <div class="page-header-sub">{selected_company} · Identifying sustainability risk areas</div>
    </div>""", unsafe_allow_html=True)

    with st.container():
        st.markdown('<div style="padding:0 28px">',unsafe_allow_html=True)

        risks=[]
        if latest["Carbon_Emissions_kt"]>300:
            risks.append(("HIGH","Carbon Footprint",f"Emissions at {latest['Carbon_Emissions_kt']:.0f} kt — above sector norms."))
        if latest["Renewable_Energy_Pct"]<40:
            risks.append(("HIGH","Low Renewable Adoption",f"Only {latest['Renewable_Energy_Pct']:.1f}% renewable — transition risk elevated."))
        if latest["Gov_Score"]<65:
            risks.append(("HIGH","Governance Weakness",f"Gov score {latest['Gov_Score']:.0f} — below threshold of 65."))
        if latest["Compliance_Score"]<75:
            risks.append(("HIGH","Regulatory Compliance",f"Compliance {latest['Compliance_Score']:.1f} — high regulatory exposure."))
        if latest["Board_Diversity_Pct"]<25:
            risks.append(("MEDIUM","Low Board Diversity",f"Board diversity {latest['Board_Diversity_Pct']:.1f}% — below 30% target."))
        if latest["Safety_Incidents"]>20:
            risks.append(("MEDIUM","Workplace Safety",f"{int(latest['Safety_Incidents'])} incidents — above threshold."))
        if latest["Ethics_Violations"]>5:
            risks.append(("MEDIUM","Ethics Violations",f"{int(latest['Ethics_Violations'])} violations — requires investigation."))
        if latest["Female_Employees_Pct"]<35:
            risks.append(("LOW","Gender Representation",f"Female workforce {latest['Female_Employees_Pct']:.1f}% — improving but below 40%."))
        if latest["Env_Score"]>=75 and latest["Soc_Score"]>=70:
            risks.append(("LOW","ESG Trajectory","Environmental & Social scores healthy. Maintain momentum."))

        high=sum(1 for r in risks if r[0]=="HIGH")
        med=sum(1 for r in risks if r[0]=="MEDIUM")
        low=sum(1 for r in risks if r[0]=="LOW")

        c1,c2,c3,c4=st.columns(4)
        c1.markdown(kpi_card(high,"High Risks","#EF4444"),unsafe_allow_html=True)
        c2.markdown(kpi_card(med,"Medium Risks","#F59E0B"),unsafe_allow_html=True)
        c3.markdown(kpi_card(low,"Low / Positive","#27A376"),unsafe_allow_html=True)
        c4.markdown(kpi_card(f"{latest['ESG_Score']:.0f}","Overall ESG",score_color(latest['ESG_Score']),badge=True),unsafe_allow_html=True)

        st.markdown('<div class="section-label">Risk Register</div>',unsafe_allow_html=True)
        for level,name,desc in sorted(risks,key=lambda x:["HIGH","MEDIUM","LOW"].index(x[0])):
            row_cls={"HIGH":"risk-row-high","MEDIUM":"risk-row-medium","LOW":"risk-row-low"}[level]
            chip_cls={"HIGH":"chip-high","MEDIUM":"chip-medium","LOW":"chip-low"}[level]
            st.markdown(f"""<div class="risk-row {row_cls}">
                <span class="risk-chip {chip_cls}">{level}</span>
                <div><div class="risk-name">{name}</div><div class="risk-desc">{desc}</div></div>
            </div>""",unsafe_allow_html=True)

        st.markdown('<div class="section-label">Risk Matrix</div>',unsafe_allow_html=True)
        st.markdown('<div class="chart-card"><div class="chart-card-title">Likelihood vs Impact</div>',unsafe_allow_html=True)
        rm=pd.DataFrame({
            "Category":["Carbon","Energy","Water","Diversity","Safety","Compliance","Ethics","Governance"],
            "Likelihood":[0.8,0.6,0.4,0.5,0.4,0.3,0.2,0.5],
            "Impact":    [0.9,0.7,0.5,0.6,0.8,0.9,0.7,0.8],
        })
        rm["Risk"]=rm["Likelihood"]*rm["Impact"]
        fig=px.scatter(rm,x="Likelihood",y="Impact",size="Risk",color="Risk",text="Category",size_max=50,
            color_continuous_scale=["#27A376","#F59E0B","#EF4444"],range_color=[0,1])
        fig.update_traces(textposition="top center")
        fig.add_vrect(x0=0.5,x1=1,fillcolor="#EF4444",opacity=0.03)
        fig.add_hrect(y0=0.5,y1=1,fillcolor="#EF4444",opacity=0.03)
        fig.update_layout(**CHART,height=340,xaxis_title="Likelihood",yaxis_title="Impact",coloraxis_showscale=False)
        st.plotly_chart(fig,use_container_width=True)
        st.markdown('</div>',unsafe_allow_html=True)

        st.markdown('<div class="chart-card"><div class="chart-card-title">ESG Score Forecast — Next 6 Months</div>',unsafe_allow_html=True)
        Xt=np.arange(len(co_df)).reshape(-1,1)
        fd=pd.date_range(co_df["Month"].iloc[-1]+pd.DateOffset(months=1),periods=6,freq="MS")
        fs=np.arange(len(co_df),len(co_df)+6).reshape(-1,1)
        fig=go.Figure()
        for cn,color,lbl in [("ESG_Score","#27A376","Overall ESG"),("Env_Score","#10B981","Environmental")]:
            reg=LinearRegression().fit(Xt,co_df[cn])
            fc=np.clip(reg.predict(fs),0,100)
            fig.add_trace(go.Scatter(x=co_df["Month"],y=co_df[cn],name=lbl,line=dict(color=color,width=2)))
            fig.add_trace(go.Scatter(x=list(fd),y=fc,name=f"{lbl} Forecast",
                line=dict(color=color,width=2,dash="dash"),mode="lines+markers",marker=dict(size=5)))
        fig.update_layout(**CHART,height=260,yaxis_range=[40,100])
        st.plotly_chart(fig,use_container_width=True)
        st.markdown('</div>',unsafe_allow_html=True)

        st.info("📈 Linear regression forecast for 6-month ESG trajectory. Upgrade to XGBoost for non-linear forecasting.")
        st.markdown('</div>',unsafe_allow_html=True)