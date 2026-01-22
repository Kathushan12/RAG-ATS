from typing import List
import re

COMMON_SKILLS = [
    "python","java","javascript","typescript","react","next.js","node","fastapi","django","flask",
    "sql","postgres","mongodb","redis","docker","kubernetes","aws","gcp","azure",
    "machine learning","deep learning","nlp","llm","rag","vector database","faiss","qdrant","chroma",
    "pandas","numpy","scikit-learn","pytorch","tensorflow",
    "git","ci/cd","rest","grpc"
]

def extract_keywords(text: str) -> List[str]:
    t = text.lower()
    found = set()
    for kw in COMMON_SKILLS:
        if kw in t:
            found.add(kw)
    extra = re.findall(r"\b[A-Z][A-Za-z0-9\+\#\.\-]{2,}\b", text)
    for e in extra:
        if len(e) <= 20:
            found.add(e.lower())
    return sorted(found)

def extract_requirements(job_text: str) -> List[str]:
    lines = [ln.strip() for ln in job_text.split("\n") if ln.strip()]
    req = []
    for ln in lines:
        if ln.startswith(("-", "•", "*")) and len(ln) > 10:
            req.append(ln.lstrip("-•* ").strip())
    if not req:
        sentences = re.split(r"(?<=[.!?])\s+", job_text.strip())
        req = [s.strip() for s in sentences if 20 <= len(s.strip()) <= 180][:12]
    return req[:15]

def score_overall(requirement_scores: List[float]) -> float:
    if not requirement_scores:
        return 0.0
    return float(sum(requirement_scores) / len(requirement_scores))
