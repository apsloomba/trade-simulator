# trade_simulator_app.py
import streamlit as st
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from sklearn.linear_model import LinearRegression, LogisticRegression

# ── Page Config ──
st.set_page_config(
    page_title="Cross-Border Trade Simulator",
    page_icon="🌐",
    layout="wide",
)

# ── Custom CSS ──
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    div[data-testid="stMetric"] {
        background: linear-gradient(135deg, #667eea11, #764ba211);
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 12px 16px;
    }
    div[data-testid="stMetric"] label { font-size: 0.85rem; }
    .stTabs [data-baseweb="tab-list"] { gap: 8px; }
    .stTabs [data-baseweb="tab"] {
        padding: 8px 20px;
        border-radius: 8px 8px 0 0;
    }
</style>
""", unsafe_allow_html=True)

# ═══════════════════════════════════════════
# 1. DATA & MODEL SETUP (cached)
# ═══════════════════════════════════════════
@st.cache_resource
def build_models():
    np.random.seed(42)
    N = 1000
    data = pd.DataFrame({
        "price": np.random.uniform(5, 20, N),
        "gdp_importer": np.random.uniform(500, 20000, N),
        "distance": np.random.uniform(500, 12000, N),
        "tariff": np.random.uniform(0, 1.25, N),
        "institutional_quality": np.random.choice([0.0, 1.0], size=N),
        "exchange_volatility": np.random.uniform(0.01, 0.3, N),
    })
    data["quantity"] = (
        200 - 3 * data["price"] + 0.01 * data["gdp_importer"]
        - 0.002 * data["distance"] - 50 * data["tariff"]
        + 40 * data["institutional_quality"]
        + np.random.normal(0, 10, N)
    ).clip(lower=0)
    risk_score = (
        -1.5 * data["institutional_quality"]
        + 3.0 * data["exchange_volatility"]
        + 0.8 * data["tariff"]
        + np.random.normal(0, 0.5, N)
    )
    data["default"] = (risk_score > 0).astype(int)

    demand_model = LinearRegression().fit(
        data[["price", "gdp_importer", "distance", "tariff", "institutional_quality"]],
        data["quantity"],
    )
    risk_model = LogisticRegression(max_iter=1000).fit(
        data[["tariff", "institutional_quality", "exchange_volatility"]],
        data["default"],
    )
    return demand_model, risk_model, data

demand_model, risk_model, training_data = build_models()

# ═══════════════════════════════════════════
# 2. Q-LEARNING
# ═══════════════════════════════════════════
STATES = [(0, 0), (0, 1), (1, 0), (1, 1)]
STATE_LABELS = ["Low Tariff / Weak Inst.", "Low Tariff / Strong Inst.",
                "High Tariff / Weak Inst.", "High Tariff / Strong Inst."]
ACTIONS = [0, 1, 2]
PRICE_MAP = {0: 8, 1: 12, 2: 16}
ALPHA, GAMMA, EPSILON = 0.1, 0.9, 0.2

if "Q" not in st.session_state:
    st.session_state.Q = np.zeros((len(STATES), len(ACTIONS)))
if "history" not in st.session_state:
    st.session_state.history = []
if "trade_count" not in st.session_state:
    st.session_state.trade_count = 0


def get_state(tariff, inst_quality):
    return STATES.index((int(tariff > 0.6), int(inst_quality > 0.5)))


def simulate_trade(price, gdp, distance, tariff, inst_quality, exch_vol):
    expected_qty = max(0.0, float(
        demand_model.predict(np.array([[price, gdp, distance, tariff, inst_quality]]))[0]
    ))
    default_prob = float(
        risk_model.predict_proba(np.array([[tariff, inst_quality, exch_vol]]))[0, 1]
    )
    default = np.random.rand() < default_prob
    if default:
        return {"quantity": 0.0, "profit": -50.0, "default": True, "default_prob": round(default_prob, 3)}
    unit_cost = 6 + tariff * price
    profit = (price - unit_cost) * expected_qty
    return {
        "quantity": round(expected_qty, 1),
        "profit": round(float(profit), 1),
        "default": False,
        "default_prob": round(default_prob, 3),
    }


def monte_carlo(n_runs, price, gdp, distance, tariff, inst_quality, exch_vol):
    profits, qtys, defaults = [], [], 0
    for _ in range(int(n_runs)):
        r = simulate_trade(price, gdp, distance, tariff, inst_quality, exch_vol)
        defaults += int(r["default"])
        profits.append(r["profit"])
        qtys.append(r["quantity"])
    return {
        "default_rate": defaults / n_runs,
        "avg_profit": float(np.mean(profits)),
        "avg_quantity": float(np.mean(qtys)),
        "profits": profits,
        "quantities": qtys,
    }


def train_q_learning(Q_table, n_episodes):
    for _ in range(int(n_episodes)):
        t = float(np.random.uniform(0.0, 1.25))
        iq = float(np.random.choice([0.0, 1.0]))
        g, d, v = (
            float(np.random.uniform(500, 20000)),
            float(np.random.uniform(500, 12000)),
            float(np.random.uniform(0.01, 0.3)),
        )
        s = get_state(t, iq)
        a = int(np.random.choice(ACTIONS)) if np.random.rand() < EPSILON else int(np.argmax(Q_table[s]))
        out = simulate_trade(PRICE_MAP[a], g, d, t, iq, v)
        s2 = get_state(float(np.random.uniform(0.0, 1.25)), float(np.random.choice([0.0, 1.0])))
        Q_table[s, a] += ALPHA * (out["profit"] + GAMMA * np.max(Q_table[s2]) - Q_table[s, a])
    return Q_table


# ═══════════════════════════════════════════
# 3. SIDEBAR
# ═══════════════════════════════════════════
with st.sidebar:
    st.markdown("## ⚙️ Trade Parameters")
    st.markdown("---")

    price = st.slider("Export Price (USD/unit)", 5.0, 20.0, 12.0, 0.5)
    band = "🟢 Low" if price < 9 else ("🟡 Medium" if price < 14 else "🔴 High")
    st.caption(f"Price band: **{band}**")

    tariff_pct = st.slider("Tariff Rate", 0.0, 125.0, 10.0, 1.0, format="%.0f%%",
                        help="Applied as a percentage on goods value")
    tariff = tariff_pct / 100.0
    st.caption(f"Effective tariff: **{tariff_pct:.1f}%**")

    inst_label = st.selectbox("Institutional Quality", ["Weak (0)", "Strong (1)"])
    inst_quality = 1.0 if "Strong" in inst_label else 0.0

    gdp = st.slider("Importer GDP (USD M)", 500, 20000, 8000, 500)
    distance = st.slider("Distance (km)", 500, 12000, 6000, 500)
    exch_vol = st.slider("FX Volatility", 0.01, 0.30, 0.15, 0.01)

    st.markdown("---")
    st.markdown("## 🤖 RL Agent")
    train_episodes = st.number_input("Training episodes", 100, 50000, 3000, 500)
    col_train, col_reset = st.columns(2)
    with col_train:
        if st.button("🚀 Train", use_container_width=True):
            st.session_state.Q = train_q_learning(st.session_state.Q.copy(), train_episodes)
            st.success("Done!")
    with col_reset:
        if st.button("🔄 Reset", use_container_width=True):
            st.session_state.Q = np.zeros((len(STATES), len(ACTIONS)))
            st.info("Reset!")

    mc_runs = st.number_input("Monte Carlo runs", 50, 2000, 200, 50)


# ═══════════════════════════════════════════
# 4. MAIN CONTENT
# ═══════════════════════════════════════════

# ── Header ──
st.markdown("# 🌐 Cross-Border Trade Simulator")
st.markdown("*An interactive RL-powered lab for International Business*")
st.markdown("---")

# ── Single trade outcome ──
result = simulate_trade(price, gdp, distance, tariff, inst_quality, exch_vol)

col1, col2, col3, col4 = st.columns(4)
col1.metric("📦 Quantity Traded", f"{result['quantity']:,.1f} units")
col2.metric("💰 Profit", f"${result['profit']:,.1f}",
            delta="Loss" if result['profit'] < 0 else "Gain",
            delta_color="inverse" if result['profit'] < 0 else "normal")
col3.metric("⚠️ Default Probability", f"{result['default_prob']*100:.1f}%")
col4.metric("🚨 Default Occurred", "YES" if result['default'] else "NO")

# Save to history
st.session_state.trade_count += 1
st.session_state.history.append({
    "trade": st.session_state.trade_count,
    "price": price, "tariff": tariff, "inst_quality": inst_quality,
    "gdp": gdp, "distance": distance, "fx_vol": exch_vol,
    "profit": result["profit"], "quantity": result["quantity"],
    "default": result["default"],
})

st.markdown("---")

# ── Tabs ──
tab1, tab2, tab3, tab4 = st.tabs([
    "📊 Monte Carlo Analysis",
    "🤖 RL Agent & Q-Table",
    "📈 Sensitivity Analysis",
    "📜 Trade History",
])

# ──────── TAB 1: Monte Carlo ────────
with tab1:
    mc = monte_carlo(mc_runs, price, gdp, distance, tariff, inst_quality, exch_vol)

    mc1, mc2, mc3 = st.columns(3)
    mc1.metric("Avg Profit", f"${mc['avg_profit']:.1f}")
    mc2.metric("Avg Quantity", f"{mc['avg_quantity']:.1f}")
    mc3.metric("Default Rate", f"{mc['default_rate']*100:.1f}%")

    left, right = st.columns(2)
    with left:
        fig_profit = go.Figure()
        fig_profit.add_trace(go.Histogram(
            x=mc["profits"], nbinsx=40,
            marker_color="#667eea", opacity=0.85,
            name="Profit",
        ))
        fig_profit.add_vline(x=mc["avg_profit"], line_dash="dash", line_color="#e74c3c",
                             annotation_text=f"Mean: ${mc['avg_profit']:.0f}")
        fig_profit.update_layout(
            title="Profit Distribution",
            xaxis_title="Profit ($)", yaxis_title="Frequency",
            template="plotly_white", height=380,
            margin=dict(t=50, b=40),
        )
        st.plotly_chart(fig_profit, use_container_width=True)

    with right:
        fig_qty = go.Figure()
        fig_qty.add_trace(go.Histogram(
            x=mc["quantities"], nbinsx=40,
            marker_color="#2ecc71", opacity=0.85,
            name="Quantity",
        ))
        fig_qty.add_vline(x=mc["avg_quantity"], line_dash="dash", line_color="#e74c3c",
                          annotation_text=f"Mean: {mc['avg_quantity']:.0f}")
        fig_qty.update_layout(
            title="Quantity Distribution",
            xaxis_title="Quantity", yaxis_title="Frequency",
            template="plotly_white", height=380,
            margin=dict(t=50, b=40),
        )
        st.plotly_chart(fig_qty, use_container_width=True)

# ──────── TAB 2: RL Agent ────────
with tab2:
    state = get_state(tariff, inst_quality)
    Q = st.session_state.Q
    rl_action = int(np.argmax(Q[state]))

    r1, r2 = st.columns([1, 2])
    with r1:
        st.markdown("### Current State")
        st.info(f"**{STATE_LABELS[state]}**")
        suggested_price = PRICE_MAP[rl_action]
        st.metric("RL Suggested Price", f"${suggested_price}/unit")
        st.caption(f"State index: {STATES[state]}  |  Best action: {'Low' if rl_action==0 else 'Medium' if rl_action==1 else 'High'}")

    with r2:
        st.markdown("### Q-Table (Learned Values)")
        q_df = pd.DataFrame(
            Q,
            index=STATE_LABELS,
            columns=["Low ($8)", "Medium ($12)", "High ($16)"],
        )
        # Heatmap
        fig_q = go.Figure(data=go.Heatmap(
            z=Q,
            x=["Low ($8)", "Medium ($12)", "High ($16)"],
            y=STATE_LABELS,
            colorscale="RdYlGn",
            text=np.round(Q, 1),
            texttemplate="%{text}",
            textfont={"size": 14},
            hovertemplate="State: %{y}<br>Action: %{x}<br>Q-value: %{z:.1f}<extra></extra>",
        ))
        fig_q.update_layout(
            height=280,
            template="plotly_white",
            margin=dict(t=20, b=20, l=10, r=10),
            yaxis=dict(autorange="reversed"),
        )
        st.plotly_chart(fig_q, use_container_width=True)

# ──────── TAB 3: Sensitivity ────────
with tab3:
    st.markdown("### How do key variables affect profit?")
    st.caption("Each curve sweeps one variable while holding others at your current sidebar values.")

    s1, s2 = st.columns(2)

    with s1:
        prices_range = np.linspace(5, 20, 30)
        profits_by_price = []
        for p in prices_range:
            mc_p = monte_carlo(100, p, gdp, distance, tariff, inst_quality, exch_vol)
            profits_by_price.append(mc_p["avg_profit"])
        fig_sp = go.Figure()
        fig_sp.add_trace(go.Scatter(
            x=prices_range, y=profits_by_price,
            mode="lines+markers", line=dict(color="#667eea", width=3),
            marker=dict(size=5),
        ))
        fig_sp.add_vline(x=price, line_dash="dot", line_color="#e74c3c",
                         annotation_text="Your price")
        fig_sp.update_layout(
            title="Profit vs. Export Price",
            xaxis_title="Price ($/unit)", yaxis_title="Avg Profit ($)",
            template="plotly_white", height=350,
        )
        st.plotly_chart(fig_sp, use_container_width=True)

    with s2:
        tariff_range = np.linspace(0, 1.25, 30)
        profits_by_tariff = []
        for t in tariff_range:
            mc_t = monte_carlo(100, price, gdp, distance, t, inst_quality, exch_vol)
            profits_by_tariff.append(mc_t["avg_profit"])
        fig_st = go.Figure()
        fig_st.add_trace(go.Scatter(
            x=tariff_range * 100, y=profits_by_tariff,
            mode="lines+markers", line=dict(color="#e67e22", width=3),
            marker=dict(size=5),
        ))
        fig_st.add_vline(x=tariff * 100, line_dash="dot", line_color="#e74c3c",
                         annotation_text="Your tariff")
        fig_st.update_layout(
            title="Profit vs. Tariff Rate",
            xaxis_title="Tariff (%)", yaxis_title="Avg Profit ($)",
            template="plotly_white", height=350,
        )
        st.plotly_chart(fig_st, use_container_width=True)

    s3, s4 = st.columns(2)
    with s3:
        vol_range = np.linspace(0.01, 0.30, 25)
        profits_by_vol = []
        for v in vol_range:
            mc_v = monte_carlo(100, price, gdp, distance, tariff, inst_quality, v)
            profits_by_vol.append(mc_v["avg_profit"])
        fig_sv = go.Figure()
        fig_sv.add_trace(go.Scatter(
            x=vol_range, y=profits_by_vol,
            mode="lines+markers", line=dict(color="#e74c3c", width=3),
            marker=dict(size=5),
        ))
        fig_sv.add_vline(x=exch_vol, line_dash="dot", line_color="#333",
                         annotation_text="Your FX vol")
        fig_sv.update_layout(
            title="Profit vs. FX Volatility",
            xaxis_title="Exchange Rate Volatility", yaxis_title="Avg Profit ($)",
            template="plotly_white", height=350,
        )
        st.plotly_chart(fig_sv, use_container_width=True)

    with s4:
        gdp_range = np.linspace(500, 20000, 25)
        profits_by_gdp = []
        for g in gdp_range:
            mc_g = monte_carlo(100, price, g, distance, tariff, inst_quality, exch_vol)
            profits_by_gdp.append(mc_g["avg_profit"])
        fig_sg = go.Figure()
        fig_sg.add_trace(go.Scatter(
            x=gdp_range, y=profits_by_gdp,
            mode="lines+markers", line=dict(color="#2ecc71", width=3),
            marker=dict(size=5),
        ))
        fig_sg.add_vline(x=gdp, line_dash="dot", line_color="#333",
                         annotation_text="Your GDP")
        fig_sg.update_layout(
            title="Profit vs. Importer GDP",
            xaxis_title="GDP (USD M)", yaxis_title="Avg Profit ($)",
            template="plotly_white", height=350,
        )
        st.plotly_chart(fig_sg, use_container_width=True)

# ──────── TAB 4: Trade History ────────
with tab4:
    if st.session_state.history:
        hist_df = pd.DataFrame(st.session_state.history)

        h1, h2 = st.columns(2)
        with h1:
            fig_hp = go.Figure()
            colors = ["#e74c3c" if p < 0 else "#2ecc71" for p in hist_df["profit"]]
            fig_hp.add_trace(go.Bar(
                x=hist_df["trade"], y=hist_df["profit"],
                marker_color=colors, name="Profit",
            ))
            fig_hp.update_layout(
                title="Profit per Trade",
                xaxis_title="Trade #", yaxis_title="Profit ($)",
                template="plotly_white", height=350,
            )
            st.plotly_chart(fig_hp, use_container_width=True)

        with h2:
            fig_cum = go.Figure()
            fig_cum.add_trace(go.Scatter(
                x=hist_df["trade"], y=hist_df["profit"].cumsum(),
                mode="lines+markers", fill="tozeroy",
                line=dict(color="#667eea", width=3),
                name="Cumulative Profit",
            ))
            fig_cum.update_layout(
                title="Cumulative Profit",
                xaxis_title="Trade #", yaxis_title="Cumulative Profit ($)",
                template="plotly_white", height=350,
            )
            st.plotly_chart(fig_cum, use_container_width=True)

        with st.expander("📋 Full Trade Log"):
            st.dataframe(hist_df, use_container_width=True, hide_index=True)

        if st.button("🗑️ Clear History"):
            st.session_state.history = []
            st.session_state.trade_count = 0
            st.rerun()
    else:
        st.info("No trades recorded yet. Adjust parameters in the sidebar to simulate trades.")

# ── Footer ──
st.markdown("---")
st.caption("Built with Streamlit · scikit-learn · Q-Learning · Plotly | Cross-Border Trade Simulator for International Business")
