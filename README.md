# 🌍 ESG Meteor — Analytics Dashboard

A professional ESG (Environmental, Social & Governance) analytics dashboard built with Python, Streamlit, and Plotly. Tracks sustainability metrics across multiple companies with ML-powered insights and risk assessment.

![ESG Meteor Dashboard](https://img.shields.io/badge/Built%20With-Streamlit-FF4B4B?style=flat&logo=streamlit)
![Python](https://img.shields.io/badge/Python-3.8+-3776AB?style=flat&logo=python&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-27A376?style=flat)

---

## ✨ Features

- **📊 Executive Overview** — KPI cards, score gauges, ESG trend lines, and radar chart vs sector benchmarks
- **🌍 Environmental** — Carbon emissions, energy mix, water usage, waste tracking, and heatmaps
- **👥 Social** — Workforce diversity, safety incidents, employee satisfaction, community investment
- **🏛️ Governance** — Board diversity, compliance scores, ethics violations, pay ratio tracking
- **📈 Benchmarking** — Cross-company comparisons and K-Means ML clustering into performance tiers
- **⚠️ Risk Assessment** — Automated risk register, risk matrix, and 6-month ESG score forecast

---

## 🖥️ Preview

> Dark sidebar · Light content area · Green accent theme inspired by ESG Meteor

---

## 🚀 Getting Started

### Prerequisites
- Python 3.8 or higher

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/YOUR_USERNAME/esg-dashboard.git
   cd esg-dashboard
   ```

2. **Install dependencies**
   ```bash
   pip install streamlit plotly scikit-learn pandas numpy
   ```

3. **Run the app**
   ```bash
   python -m streamlit run esg_dashboard.py
   ```

4. Open your browser at `http://localhost:8501`

---

## 📁 Project Structure

```
esg-dashboard/
│
├── esg_dashboard.py   # Main application file
└── README.md          # Project documentation
```

---

## 🛠️ Tech Stack

| Tool | Purpose |
|------|---------|
| [Streamlit](https://streamlit.io) | Web app framework |
| [Plotly](https://plotly.com/python) | Interactive charts |
| [Pandas](https://pandas.pydata.org) | Data manipulation |
| [Scikit-learn](https://scikit-learn.org) | K-Means clustering & forecasting |
| [NumPy](https://numpy.org) | Numerical computation |

---

## ☁️ Deploy on Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account and select this repo
4. Set the main file path to `esg_dashboard.py`
5. Click **Deploy**

---

## 📄 License

This project is licensed under the MIT License.
