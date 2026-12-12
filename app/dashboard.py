
import streamlit as st
import requests
import json

API_URL = "http://127.0.0.1:8000"

st.set_page_config(
    page_title="Enterprise Intelligence",
    page_icon="🧠",
    layout="wide"
)

st.markdown("""
<style>
.main {background-color: #f7f9fc;}
.block-container {padding-top: 2rem;}
h1 {color: #183153;}
</style>
""", unsafe_allow_html=True)

st.title("🧠 Enterprise Intelligence")
st.caption("Autonomous AI Knowledge & Workflow Agent")

def api_get(endpoint):
    try:
        r = requests.get(API_URL + endpoint, timeout=10)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        return {"error": str(e)}

def api_post(endpoint, payload):
    try:
        r = requests.post(
            API_URL + endpoint, json=payload, timeout=60
        )
        try:
            data = r.json()
        except Exception:
            data = {"response": r.text}
        return r.status_code, data
    except Exception as e:
        return 0, {"error": str(e)}

# Sidebar
st.sidebar.title("Navigation")
page = st.sidebar.radio(
    "Select dashboard",
    ["Overview", "AI Assistant", "Employee Analytics", "System Health"]
)

# API status
health = api_get("/health")
tools = api_get("/tools")

if page == "Overview":
    st.header("Project Overview")

    c1, c2, c3 = st.columns(3)
    c1.metric("Validated Stages", "10 / 10")
    c2.metric("Stage 8 Tests", "14 / 14")
    c3.metric(
        "Backend API",
        "Online" if "error" not in health else "Offline"
    )

    st.subheader("Project Capabilities")
    st.markdown("""
    - Document ingestion and processing
    - Semantic search with FAISS
    - Retrieval-Augmented Generation (RAG)
    - Hybrid search and Cross-Encoder reranking
    - AI agent tool routing
    - SQL employee analytics
    - FastAPI backend
    - Evaluation and security checks
    """)

    st.success("All 10 development stages passed initial validation. Production deployment remains a future improvement.")

elif page == "AI Assistant":
    st.header("Ask Enterprise AI")
    question = st.text_area(
        "Enter your company-related question",
        placeholder="Example: What is the employee leave policy?"
    )

    if st.button("Ask AI", type="primary"):
        if len(question.strip()) < 3:
            st.warning("Please enter a longer question.")
        else:
            with st.spinner("Searching company knowledge..."):
                status, result = api_post(
                    "/ask", {"question": question}
                )

            if status == 200:
                st.subheader("AI Answer")
                answer = result.get(
                    "answer", result.get("response", str(result))
                )
                st.write(answer)

                sources = result.get("citations", result.get("sources", []))
                if sources:
                    st.subheader("Sources")
                    for source in sources:
                        st.write(source)
            else:
                st.error(f"Request failed: {result}")

elif page == "Employee Analytics":
    st.header("Employee Analytics")

    questions = {
        "Total employees": "How many employees are there?",
        "Department summary": "Show employee department summary",
        "Average salary": "What is the average salary?",
        "Largest department": "Which is the largest department?"
    }

    choice = st.selectbox("Choose an analysis", list(questions.keys()))

    if st.button("Run Analytics", type="primary"):
        with st.spinner("Running approved analytics query..."):
            status, result = api_post(
                "/analytics",
                {"question": questions[choice]}
            )

        if status == 200:
            st.json(result)
        else:
            st.error(f"Analytics failed: {result}")

elif page == "System Health":
    st.header("System Health")

    st.subheader("FastAPI Health")
    if "error" not in health:
        st.success("Backend API is responding")
        st.json(health)
    else:
        st.error(health["error"])

    st.subheader("Registered Agent Tools")
    if "error" not in tools:
        st.json(tools)
    else:
        st.warning(tools["error"])

    if st.button("Refresh Status"):
        st.rerun()

st.divider()
st.caption("Enterprise Intelligence | Portfolio Prototype")
