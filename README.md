
# 🌐 Cross-Border Trade Simulator

An interactive, RL-powered lab for exploring international trade decisions. Adjust tariffs, prices, FX volatility, and institutional quality — then watch how profit, demand, and default risk respond in real time.

Built with **Streamlit**, **scikit-learn**, **Q-Learning**, and **Plotly**.

---

## ✨ Features

- **Live trade simulation** — instant feedback on quantity traded, profit, and default probability as you move the sliders.
- **Monte Carlo analysis** — run hundreds of randomized trades to see profit and quantity distributions.
- **Reinforcement Learning agent** — a tabular Q-Learning agent learns the best pricing action for each market regime (tariff × institutional quality).
- **Sensitivity analysis** — sweep one variable at a time (price, tariff, FX volatility, GDP) to visualize how profit responds.
- **Trade history log** — every interaction is recorded; view per-trade profit bars and cumulative PnL.

## 🧠 Models under the hood

| Model | Purpose | Inputs |
|-------|---------|--------|
| `LinearRegression` | Predicts expected trade quantity | price, importer GDP, distance, tariff, institutional quality |
| `LogisticRegression` | Predicts probability of default | tariff, institutional quality, FX volatility |
| Q-Learning (tabular) | Learns optimal export price per state | state = (tariff band, institutional quality) |

Training data is synthetically generated (`N=1000`) with a fixed seed for reproducibility.

## 🚀 Getting started

### 1. Clone the repo

```bash
git clone https://github.com/<your-username>/trade-simulator.git
cd trade-simulator
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the app

```bash
streamlit run trade_simulator_app.py
```

The app will open at `http://localhost:8501`.

## 📦 Requirements

- Python 3.10+
- `streamlit`, `numpy`, `pandas`, `scikit-learn`, `plotly` (see [requirements.txt](requirements.txt))

## 🖥️ Usage

1. **Adjust parameters** in the left sidebar — price, tariff, GDP, distance, FX volatility, institutional quality.
2. **Watch the top metrics** update instantly with the simulated trade outcome.
3. **Explore the tabs**:
   - **Monte Carlo Analysis** — profit & quantity distributions over many runs
   - **RL Agent & Q-Table** — current learned policy, heatmap of Q-values
   - **Sensitivity Analysis** — how profit responds to each variable
   - **Trade History** — per-trade and cumulative PnL
4. **Train the RL agent** using the "🚀 Train" button in the sidebar (default: 3000 episodes).

## 📁 Project structure

```
trade-simulator/
├── trade_simulator_app.py    # Main Streamlit application
├── requirements.txt          # Python dependencies
├── INSTRUCTION_MANUAL.docx   # Detailed usage guide
└── README.md                 # This file
```

## 🎓 Context

This project was built as an educational tool for **International Business** coursework — demonstrating how classical ML (regression) and RL (Q-Learning) can be combined in a single decision-support dashboard. It's not intended for real trade forecasting.

## 📜 License

MIT
