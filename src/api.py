
import json, re, sqlite3
import faiss
import numpy as np
from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from sentence_transformers import SentenceTransformer, CrossEncoder
from rank_bm25 import BM25Okapi

PROJECT = Path(__file__).resolve().parents[1]

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

index = faiss.read_index(str(PROJECT / "data/vector_db/enterprise_faiss.index"))

with open(PROJECT / "data/processed/chunks.jsonl", encoding="utf-8") as f:
    chunks = [json.loads(line) for line in f if line.strip()]

assert index.ntotal == len(chunks), "FAISS/chunk mismatch"

documents = [doc["text"] for doc in chunks]
bm25 = BM25Okapi([
    re.findall(r"\b\w+\b", doc.lower()) for doc in documents
])

DB_PATH = PROJECT / "data" / "company_analytics.db"
def tokenize(text):
    return re.findall(r"\b\w+\b", text.lower())


def hybrid_search(query, top_k=4, alpha=0.5):
    query_embedding = model.encode(
        [query],
        normalize_embeddings=True
    ).astype("float32")

    semantic_scores, semantic_indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    semantic_results = {
        int(idx): float(score)
        for score, idx in zip(
            semantic_scores[0],
            semantic_indices[0]
        )
        if idx >= 0
    }

    keyword_scores = bm25.get_scores(tokenize(query))
    keyword_order = np.argsort(keyword_scores)[::-1]

    keyword_results = {
        int(idx): 1 / (rank + 1)
        for rank, idx in enumerate(keyword_order[:top_k])
    }

    combined = []

    for idx in set(semantic_results) | set(keyword_results):
        score = (
            alpha * semantic_results.get(idx, 0)
            + (1 - alpha) * keyword_results.get(idx, 0)
        )
        combined.append((idx, score))

    combined.sort(key=lambda x: x[1], reverse=True)

    results = []

    for idx, score in combined[:top_k]:
        doc = chunks[idx].copy()
        doc["hybrid_score"] = float(score)
        results.append(doc)

    return results


def rerank_documents(query, retrieved_docs):
    if not retrieved_docs:
        return []

    pairs = [
        (query, doc["text"])
        for doc in retrieved_docs
    ]

    scores = reranker_model.predict(pairs)

    reranked = []

    for doc, score in zip(retrieved_docs, scores):
        item = doc.copy()
        item["rerank_score"] = float(score)
        reranked.append(item)

    return sorted(
        reranked,
        key=lambda x: x["rerank_score"],
        reverse=True
    )


def generate_citations(retrieved_docs):
    citations = []

    for i, doc in enumerate(retrieved_docs, 1):
        citations.append({
            "citation_id": f"[{i}]",
            "source": doc.get("source", "Unknown"),
            "page": doc.get("page", "N/A"),
            "relevance_score": round(
                float(doc.get(
                    "rerank_score",
                    doc.get("hybrid_score", 0)
                )), 4
            ),
            "excerpt": doc.get("text", "")[:300]
        })

    return citations


def advanced_retrieve(query, top_k=3):
    hybrid_results = hybrid_search(query, top_k=4)
    ranked_results = rerank_documents(query, hybrid_results)
    final_results = ranked_results[:top_k]

    return {
        "query": query,
        "documents": final_results,
        "citations": generate_citations(final_results)
    }


def generate_precise_answer(question, retrieved_docs):
    q = question.lower()
    sentences = []

    for doc in retrieved_docs:
        content = doc.get("text", "") if isinstance(doc, dict) else str(doc)
        for sentence in re.split(r'(?<=[.!?])\s+', content):
            sentence = sentence.strip()
            if len(sentence.split()) >= 4 and sentence not in sentences:
                sentences.append(sentence)

    if not sentences:
        return "The information is not clearly available in the provided documents."

    topics = {
        "leave": ["leave requests", "reporting manager", "approve or reject"],
        "attendance": ["arrive by", "working hours", "late arrivals", "attendance rules"],
        "responsibilities": ["must", "should", "never", "authorized", "reported",
                             "protected", "complete", "submit", "contact"],
        "security": ["passwords", "authorized employees", "suspicious emails",
                     "company data"],
        "onboarding": ["onboarding", "payroll", "reporting manager",
                       "performance reviews"]
    }

    selected = []

    if "leave" in q:
        selected = [s for s in sentences
                    if any(t in s.lower() for t in topics["leave"])]
    elif "attendance" in q or "arrive" in q or "working hours" in q:
        selected = [s for s in sentences
                    if any(t in s.lower() for t in topics["attendance"])]
    elif "responsibilit" in q or "employee duties" in q:
        selected = [s for s in sentences
                    if any(t in s.lower() for t in topics["responsibilities"])]
    elif "security" in q or "password" in q:
        selected = [s for s in sentences
                    if any(t in s.lower() for t in topics["security"])]
    elif "onboarding" in q or "new employee" in q:
        selected = [s for s in sentences
                    if any(t in s.lower() for t in topics["onboarding"])]

    selected = list(dict.fromkeys(selected))

    if selected:
        return " ".join(selected[:5])

    try:
        scores = reranker_model.predict([(question, s) for s in sentences])
        ranked = sorted(zip(sentences, scores),
                        key=lambda x: float(x[1]), reverse=True)
        return " ".join(s for s, score in ranked[:3])
    except Exception:
        return " ".join(sentences[:2])


def search_company_docs(question):
    return advanced_retrieve(question, top_k=4)


def search_hr_policy(question):
    result = advanced_retrieve(question, top_k=4)
    docs = [
        d for d in result["documents"]
        if d.get("source") in [
            "hr_policy.txt",
            "sample_hr_policy.txt"
        ]
    ]
    return {"documents": docs or result["documents"]}


def search_it_policy(question):
    result = advanced_retrieve(question, top_k=4)
    docs = [
        d for d in result["documents"]
        if d.get("source") == "it_security_policy.txt"
    ]
    return {"documents": docs or result["documents"]}


def search_employee_handbook(question):
    result = advanced_retrieve(question, top_k=4)
    docs = [
        d for d in result["documents"]
        if d.get("source") == "employee_handbook.txt"
    ]
    return {"documents": docs or result["documents"]}


def run_sql_analytics(question):

    q = question.lower().strip()



    suspicious = [

        r";", r"--", r"/\*", r"\*/",

        r"\bDROP\b", r"\bDELETE\b", r"\bUPDATE\b",

        r"\bINSERT\b", r"\bALTER\b", r"\bCREATE\b",

        r"\bUNION\b", r"\bATTACH\b", r"\bPRAGMA\b",

        r"\bTRUNCATE\b", r"\bEXEC\b"

    ]



    if any(re.search(p, question, re.I) for p in suspicious):

        return {

            "success": False,

            "answer": "Rejected: suspicious SQL syntax detected.",

            "sql": None

        }



    # Department-wise condition must come before total count.

    if (

        ("each department" in q

         or "by department" in q

         or "department-wise" in q

         or "department wise" in q

         or "per department" in q)

        and ("employee" in q or "staff" in q)

    ):

        sql = """

        SELECT department, COUNT(*) AS employee_count

        FROM employees

        GROUP BY department

        ORDER BY employee_count DESC, department ASC

        """

        kind = "departments"



    elif "average salary" in q or "mean salary" in q:

        sql = "SELECT ROUND(AVG(salary), 2) FROM employees"

        kind = "average"



    elif "most employees" in q or "largest department" in q:

        sql = """

        SELECT department, COUNT(*) AS employee_count

        FROM employees

        GROUP BY department

        ORDER BY employee_count DESC LIMIT 1

        """

        kind = "largest"



    elif "total employee" in q or "how many employees" in q:

        sql = "SELECT COUNT(*) FROM employees"

        kind = "total"



    else:

        return {

            "success": False,

            "answer": "This SQL question is not supported.",

            "sql": None

        }



    if not DB_PATH.exists():

        return {

            "success": False,

            "answer": "Analytics database is unavailable.",

            "sql": None

        }



    try:

        with sqlite3.connect(

            f"file:{DB_PATH}?mode=ro",

            uri=True

        ) as db:

            rows = db.execute(sql).fetchall()



        if kind == "average":

            answer = f"Average employee salary: ₹{rows[0][0]:,.2f}"



        elif kind == "total":

            answer = f"Total employees: {rows[0][0]}"



        elif kind == "largest":

            answer = (

                f"{rows[0][0]} has the most employees "

                f"({rows[0][1]} employees)."

            )



        else:

            answer = "\n".join(

                f"{department}: {count} employees"

                for department, count in rows

            )



        return {

            "success": True,

            "answer": answer,

            "sql": sql.strip(),

            "rows": rows,

            "tool": "SQLite read-only analytics"

        }



    except Exception as exc:

        return {

            "success": False,

            "answer": "Analytics query could not be completed.",

            "sql": None

        }


def select_agent_tool(question):
    q = question.lower()

    if any(x in q for x in [
        "average salary", "mean salary",
        "total employees", "how many employees",
        "each department", "by department",
        "department-wise", "largest department",
        "most employees"
    ]):
        return "sql_analytics"

    if any(x in q for x in [
        "password", "security", "suspicious email",
        "unauthorized", "system access", "backup"
    ]):
        return "search_it_policy"

    if any(x in q for x in [
        "onboarding", "payroll", "performance review",
        "new employee"
    ]):
        return "search_employee_handbook"

    if any(x in q for x in [
        "leave", "attendance", "arrive",
        "working hours", "head office",
        "confidentiality", "manager"
    ]):
        return "search_hr_policy"

    return "search_company_docs"


def enterprise_agent(question):
    if not question or not question.strip():
        return {
            "answer": "Please enter a valid question.",
            "tool_used": None,
            "citations": []
        }

    tool_name = select_agent_tool(question)

    if tool_name == "sql_analytics":
        result = run_sql_analytics(question)
        return {
            "question": question,
            "answer": result["answer"],
            "tool_used": tool_name,
            "tool_execution": (
                "SUCCESS" if result["success"] else "FAILED"
            ),
            "citations": [],
            "sql": result.get("sql"),
            "rows": result.get("rows", [])
        }

    tool_result = agent_tools[tool_name](question)
    docs = tool_result.get("documents", [])

    return {
        "question": question,
        "answer": generate_precise_answer(question, docs),
        "tool_used": tool_name,
        "tool_execution": "SUCCESS" if docs else "NO_EVIDENCE",
        "citations": generate_citations(docs)
    }



agent_tools = {
    "search_company_docs": search_company_docs,
    "search_hr_policy": search_hr_policy,
    "search_it_policy": search_it_policy,
    "search_employee_handbook": search_employee_handbook,
    "sql_analytics": run_sql_analytics
}

app = FastAPI(title="Enterprise Intelligence API", version="1.0.0")

class QuestionRequest(BaseModel):
    question: str = Field(min_length=1, max_length=1000)

@app.get("/")
def root():
    return {
        "project": "Enterprise Intelligence",
        "status": "running"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "project": "Enterprise Intelligence",
        "agent_ready": True,
        "sql_ready": DB_PATH.exists(),
        "registered_tools": list(agent_tools.keys())
    }


@app.get("/tools")
def tools():
    return {"tools": list(agent_tools.keys())}


@app.post("/ask")
def ask(request: QuestionRequest):
    result = enterprise_agent(request.question)

    if result.get("tool_execution") != "SUCCESS":
        raise HTTPException(
            status_code=422,
            detail=result
        )

    return {
        "success": True,
        **result
    }


@app.post("/analytics")
def analytics(request: QuestionRequest):
    result = run_sql_analytics(request.question)

    if not result["success"]:
        raise HTTPException(
            status_code=422,
            detail=result
        )

    return result


