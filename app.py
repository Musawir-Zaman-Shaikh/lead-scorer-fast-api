import pandas as pd
import requests
import streamlit as st

API_BASE_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Smart Lead & Outreach Agent",
    page_icon="🤖",
    layout="wide",
)

st.title("Smart Lead & Outreach Priority Agent")
st.caption("Powered by the self-contained B2B ML pipeline (Logistic + KNN + RF + Gradient Boosting)")


def check_backend() -> dict | None:
    try:
        res = requests.get(f"{API_BASE_URL}/", timeout=3)
        if res.status_code == 200:
            return res.json()
    except requests.RequestException:
        return None
    return None


health = check_backend()

with st.sidebar:
    st.header("Agent Control Panel")
    if health:
        st.success(f"Backend Online ({health.get('dataset_rows', 800)} training rows)")
    else:
        st.error("Backend Offline — start `backend.py` first.")

    agent_mode = st.radio(
        "Select Agent Option",
        [
            "Lead Scoring & Routing Agent",
            "Teach Agent (Learn New Lead)",
            "Model Benchmarks & Weights",
            "Built-in Dataset Explorer",
        ],
    )

    st.divider()
    if st.button("Reset Agent to Initial 800 Rows", use_container_width=True):
        try:
            r = requests.post(f"{API_BASE_URL}/reset", timeout=10)
            if r.status_code == 200:
                st.success("Agent reset to initial 800-row in-code dataset.")
                st.rerun()
        except requests.RequestException as exc:
            st.error(f"Reset failed: {exc}")

if not health:
    st.warning(
        "The FastAPI backend is not reachable at `http://127.0.0.1:8000`. "
        "Run `uvicorn backend:app --reload` in another terminal, then refresh this page."
    )
    st.stop()


# ---------------------------------------------------------
# 1. Lead Scoring & Routing Agent
# ---------------------------------------------------------
if agent_mode == "Lead Scoring & Routing Agent":
    st.subheader("Agent Lead Scoring & Outreach Mechanism")

    col_left, col_right = st.columns([1, 1.3], gap="large")

    with col_left:
        st.markdown("#### Lead Profile Inputs")
        company_size = st.slider("Company Size (employees)", 5, 300, 120)
        website_visits = st.slider("Website Visits", 0, 20, 11)
        email_opens = st.slider("Email Opens", 0, 10, 6)
        response_hours = st.slider("Response Time (hours)", 0.5, 96.0, 12.0, step=0.5)
        industry_fit = st.slider("Industry Fit (1 = Poor, 5 = Ideal)", 1, 5, 4)
        scope_complexity = st.slider("Scope Complexity (1 = Simple, 4 = Enterprise)", 1, 4, 3)

        st.markdown("#### Agent Scoring Strategy")
        strategy = st.selectbox(
            "Mechanism Mode",
            [
                "Balanced Agent (50% Logistic / 50% KNN)",
                "Linear-First Agent (80% Logistic / 20% KNN)",
                "Similarity-First Agent (20% Logistic / 80% KNN)",
                "Custom Blend",
            ],
        )
        if strategy == "Balanced Agent (50% Logistic / 50% KNN)":
            logistic_weight = 0.5
        elif strategy == "Linear-First Agent (80% Logistic / 20% KNN)":
            logistic_weight = 0.8
        elif strategy == "Similarity-First Agent (20% Logistic / 80% KNN)":
            logistic_weight = 0.2
        else:
            logistic_weight = st.slider("Logistic Regression Weight", 0.0, 1.0, 0.5, step=0.05)

        run_agent = st.button("Run Lead Agent", type="primary", use_container_width=True)

    with col_right:
        payload = {
            "company_size": company_size,
            "website_visits": website_visits,
            "email_opens": email_opens,
            "response_hours": response_hours,
            "industry_fit": industry_fit,
            "scope_complexity": scope_complexity,
            "logistic_weight": logistic_weight,
        }

        if run_agent or "last_prediction" not in st.session_state:
            resp = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=10)
            resp.raise_for_status()
            st.session_state["last_prediction"] = resp.json()

        result = st.session_state["last_prediction"]

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Blended Agent Score", f"{result['blended_score']}%")
        m2.metric("Logistic Prob", f"{result['logistic_prob']}%")
        m3.metric("KNN (k=7) Prob", f"{result['knn_prob']}%")
        m4.metric("Est. Deal Value", f"${result['deal_value']:,.0f}")

        tier = result["tier"]
        if tier.startswith("Tier 1"):
            st.success(f"**{tier}** — Recommended Action: {result['playbook']}")
        elif tier.startswith("Tier 2"):
            st.info(f"**{tier}** — Recommended Action: {result['playbook']}")
        else:
            st.warning(f"**{tier}** — Recommended Action: {result['playbook']}")

        st.markdown("#### Secondary Ensemble Model Cross-Check")
        extra = result["extra_predictions"]
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Random Forest Prob", f"{extra['random_forest_prob']}%")
        e2.metric("Gradient Boost Prob", f"{extra['gradient_boosting_prob']}%")
        e3.metric("RF Deal Forecast", f"${extra['random_forest_deal']:,.0f}")
        e4.metric("GB Deal Forecast", f"${extra['gradient_boosting_deal']:,.0f}")

        st.markdown("#### 7 Nearest Historical Leads (KNN Memory)")
        neighbors_df = pd.DataFrame(result["nearest_leads"])
        st.dataframe(neighbors_df, use_container_width=True)


# ---------------------------------------------------------
# 2. Teach Agent (Learn from New Lead)
# ---------------------------------------------------------
elif agent_mode == "Teach Agent (Learn New Lead)":
    st.subheader("Teach the Agent from a New Lead Outcome")
    st.write(
        "Submit a completed lead with its actual conversion result and deal value. "
        "The backend appends it to the in-memory dataset and retrains all 7 models immediately."
    )

    with st.form("learn_form"):
        c1, c2 = st.columns(2)
        with c1:
            l_company = st.number_input("Company Size", min_value=5, max_value=300, value=180)
            l_visits = st.number_input("Website Visits", min_value=0, max_value=20, value=14)
            l_opens = st.number_input("Email Opens", min_value=0, max_value=10, value=8)
            l_hours = st.number_input("Response Hours", min_value=0.5, max_value=96.0, value=6.0, step=0.5)
        with c2:
            l_fit = st.number_input("Industry Fit (1-5)", min_value=1, max_value=5, value=5)
            l_scope = st.number_input("Scope Complexity (1-4)", min_value=1, max_value=4, value=3)
            l_converted = st.selectbox("Did the Lead Convert?", options=[1, 0], format_func=lambda x: "Yes (1)" if x == 1 else "No (0)")
            l_deal = st.number_input("Actual Deal Value ($)", min_value=2500.0, max_value=500000.0, value=48000.0, step=500.0)

        submitted = st.form_submit_button("Train Agent with This Lead", type="primary")

    if submitted:
        learn_payload = {
            "company_size": int(l_company),
            "website_visits": int(l_visits),
            "email_opens": int(l_opens),
            "response_hours": float(l_hours),
            "industry_fit": int(l_fit),
            "scope_complexity": int(l_scope),
            "converted": int(l_converted),
            "deal_value": float(l_deal),
        }
        r = requests.post(f"{API_BASE_URL}/learn", json=learn_payload, timeout=15)
        r.raise_for_status()
        res = r.json()
        st.success(f"Agent retrained! Total dataset rows: {res['total_rows']}")
        st.write("Updated Classification Benchmarks:")
        st.dataframe(pd.DataFrame(res["classification_benchmarks"]), use_container_width=True)


# ---------------------------------------------------------
# 3. Model Benchmarks & Feature Weights
# ---------------------------------------------------------
elif agent_mode == "Model Benchmarks & Weights":
    st.subheader("Agent Model Benchmarks & Feature Importance")
    metrics = requests.get(f"{API_BASE_URL}/metrics", timeout=10).json()

    summary = metrics["dataset_summary"]
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Total Rows", summary["rows"])
    s2.metric("Train Rows (80%)", summary["train_rows"])
    s3.metric("Test Rows (20%)", summary["test_rows"])
    s4.metric("Features", summary["features"])

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("#### Classification Benchmarks")
        st.dataframe(pd.DataFrame(metrics["classification_benchmarks"]), use_container_width=True)
    with c2:
        st.markdown("#### Regression Benchmarks")
        st.dataframe(pd.DataFrame(metrics["regression_benchmarks"]), use_container_width=True)

    st.markdown("#### Logistic Regression Feature Weights")
    weights_df = pd.DataFrame(metrics["weights"]).set_index("feature")
    st.bar_chart(weights_df["weight"])


# ---------------------------------------------------------
# 4. Built-in Dataset Explorer
# ---------------------------------------------------------
elif agent_mode == "Built-in Dataset Explorer":
    st.subheader("Self-Contained Dataset Explorer")
    limit = st.slider("Rows to display", 10, 200, 50, step=10)
    offset = st.number_input("Offset", min_value=0, value=0, step=10)

    data = requests.get(
        f"{API_BASE_URL}/dataset",
        params={"limit": limit, "offset": offset},
        timeout=10,
    ).json()

    st.write(f"Showing rows {data['offset']} to {data['offset'] + len(data['rows'])} of {data['total']} total rows.")
    st.dataframe(pd.DataFrame(data["rows"]), use_container_width=True)

    csv_resp = requests.get(f"{API_BASE_URL}/dataset/csv", timeout=10)
    if csv_resp.status_code == 200:
        st.download_button(
            label="Optional: Download Dataset as CSV",
            data=csv_resp.content,
            file_name="leads.csv",
            mime="text/csv",
        )