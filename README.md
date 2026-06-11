# ESG Meteor

ESG analytics dashboard for tracking Environmental, Social, and Governance metrics across companies. Built with Streamlit and Plotly.

---

## What it does

Six pages, each focused on a different part of ESG reporting:

- **Overview** — high-level scores, trend lines, radar chart vs sector average
- **Environmental** — emissions, energy mix, water, waste
- **Social** — gender split, safety incidents, satisfaction, community spend
- **Governance** — board diversity, compliance, ethics, pay ratio
- **Benchmarking** — cross-company comparison + K-Means clustering
- **Risk Assessment** — risk register, likelihood/impact matrix, 6-month forecast

Data is synthetic but modeled to be realistic — improving trends, sector-specific baselines, noise included.

---

## Running locally

```bash
pip install streamlit plotly scikit-learn pandas numpy
python -m streamlit run esg_dashboard.py
```

Then open `http://localhost:8501`.

---

## Stack

- Streamlit
- Plotly
- Pandas / NumPy
- Scikit-learn (K-Means + linear regression)

---

## Deploy

Easiest way is [Streamlit Cloud](https://share.streamlit.io) — connect your GitHub repo, point it at `esg_dashboard.py`, done.
