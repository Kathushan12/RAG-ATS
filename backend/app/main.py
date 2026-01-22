import os
import uuid
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import settings
from app.schemas import (
    UploadResumeResponse,
    ParseJobRequest,
    ParseJobResponse,
    AnalyzeRequest,
    AnalyzeResponse,
    RequirementMatch,
    Evidence,
)
from app.services.parsing import (
    extract_text_from_pdf, extract_text_from_docx, extract_text_from_txt, fetch_text_from_url
)
from app.services.chunking import chunk_text, naive_extract_sections
from app.services.embeddings import Embedder
from app.services.vectorstore import HybridVectorStore, Chunk
from app.services.matching import extract_keywords, extract_requirements, score_overall
from app.services.bullets import template_bullets, alignment_scores
from app.services.llm import LLM

app = FastAPI(title=settings.app_name)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[o.strip() for o in settings.cors_allow_origins.split(",")],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

os.makedirs(settings.storage_dir, exist_ok=True)

RESUMES: dict[str, dict] = {}
JOBS: dict[str, dict] = {}

embedder = Embedder(settings.embedding_model)
llm = LLM(settings.ollama_base_url, settings.ollama_model)

# ✅ NEW: Root route to avoid 404 noise
@app.get("/")
def root():
    return {"ok": True, "message": "Backend is running. Use /docs or /api/health"}

@app.get("/api/health")
def health():
    return {"ok": True, "app": settings.app_name}

@app.post("/api/resume/upload", response_model=UploadResumeResponse)
async def upload_resume(file: UploadFile = File(...)):
    filename = file.filename or "resume"
    content = await file.read()
    if not content:
        raise HTTPException(400, "Empty file")

    ext = (filename.split(".")[-1] or "").lower()
    try:
        if ext == "pdf":
            text = extract_text_from_pdf(content)
        elif ext == "docx":
            text = extract_text_from_docx(content)
        elif ext in ("txt", "md"):
            text = extract_text_from_txt(content)
        else:
            text = extract_text_from_txt(content)
    except Exception as e:
        raise HTTPException(400, f"Could not parse file: {e}")

    if len(text) < 50:
        raise HTTPException(400, "Extracted text too short. Try PDF/DOCX/TXT.")

    resume_id = str(uuid.uuid4())
    structured = {
        "sections": naive_extract_sections(text),
        "keywords": extract_keywords(text),
    }
    RESUMES[resume_id] = {"filename": filename, "text": text, "structured": structured}
    return UploadResumeResponse(
        resume_id=resume_id,
        filename=filename,
        extracted_text=text,
        structured=structured
    )

@app.post("/api/job/parse", response_model=ParseJobResponse)
def parse_job(req: ParseJobRequest):
    if not req.job_text and not req.job_url:
        raise HTTPException(400, "Provide job_text or job_url")

    source = "text"
    if req.job_url:
        source = "url"
        try:
            text = fetch_text_from_url(req.job_url)
        except Exception as e:
            raise HTTPException(400, f"Could not fetch job url. Paste job text instead. Error: {e}")
    else:
        text = req.job_text or ""

    if len(text) < 80:
        raise HTTPException(400, "Job text too short. Paste the full job description.")

    job_id = str(uuid.uuid4())
    structured = {
        "requirements": extract_requirements(text),
        "keywords": extract_keywords(text),
    }
    JOBS[job_id] = {"source": source, "text": text, "structured": structured}
    return ParseJobResponse(
        job_id=job_id,
        source=source,
        extracted_text=text,
        structured=structured
    )

@app.post("/api/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    if req.resume_id not in RESUMES:
        raise HTTPException(404, "resume_id not found")
    if req.job_id not in JOBS:
        raise HTTPException(404, "job_id not found")

    resume = RESUMES[req.resume_id]
    job = JOBS[req.job_id]

    resume_text = resume["text"]
    job_text = job["text"]  # (kept for completeness)
    portfolio_text = (req.portfolio_text or "").strip()

    resume_kws = set(resume["structured"]["keywords"])
    job_kws = set(job["structured"]["keywords"])
    matched = sorted(resume_kws.intersection(job_kws))
    missing = sorted(job_kws.difference(resume_kws))

    store = HybridVectorStore()
    all_chunks: list[Chunk] = []

    resume_chunks = chunk_text(resume_text)
    all_chunks.extend([
        Chunk(chunk_id=f"resume_{i}", text=c, source="resume", meta={"resume_id": req.resume_id})
        for i, c in enumerate(resume_chunks)
    ])

    if portfolio_text:
        port_chunks = chunk_text(portfolio_text)
        all_chunks.extend([
            Chunk(chunk_id=f"portfolio_{i}", text=c, source="portfolio", meta={})
            for i, c in enumerate(port_chunks)
        ])

    vecs = embedder.embed([c.text for c in all_chunks])
    store.add(all_chunks, vecs)

    requirements = job["structured"]["requirements"]
    requirement_matches = []
    requirement_scores = []

    for r in requirements:
        qv = embedder.embed([r])[0]
        hits = store.search(r, qv, top_k=req.top_k)

        evidence = [
            Evidence(chunk_id=h[0].chunk_id, text=h[0].text[:600], score=h[1])
            for h in hits
        ]

        best = float(max([e.score for e in evidence], default=0.0))
        match_score = max(0.0, min(1.0, best))
        requirement_scores.append(match_score)

        ev_snips = [e.text for e in evidence[:2]]
        bullets = None

        prompt = f"""
You are an ATS resume writer.
Write 3 concise resume bullets that match this requirement:
REQUIREMENT: {r}

Use these evidence hints from the candidate's resume/portfolio (do not quote directly, but reflect the facts):
EVIDENCE:
- {ev_snips[0] if len(ev_snips)>0 else ""}
- {ev_snips[1] if len(ev_snips)>1 else ""}

Rules:
- Each bullet starts with a strong action verb.
- Include tech keywords when relevant.
- Prefer numbers/impact where reasonable (use conservative phrasing if unknown).
- Keep each bullet <= 26 words.
Return bullets as plain lines, no numbering.
""".strip()

        llm_out = llm.generate(prompt)
        if llm_out:
            lines = [ln.strip("-•* \t") for ln in llm_out.split("\n") if ln.strip()]
            bullets = [ln for ln in lines if 8 <= len(ln) <= 160][:4]

        if not bullets:
            bullets = template_bullets(r, ev_snips)

        align = alignment_scores(embedder, r, bullets)

        requirement_matches.append(
            RequirementMatch(
                requirement=r,
                match_score=match_score,
                evidence=evidence,
                suggested_bullets=bullets,
                bullet_alignment_scores=align
            )
        )

    overall = score_overall(requirement_scores)
    notes = []
    if missing:
        notes.append("Add missing keywords only if you genuinely have those skills/projects.")
    notes.append("Evidence is retrieved from uploaded resume + optional portfolio text (RAG).")

    return AnalyzeResponse(
        overall_match_score=overall,
        missing_keywords=missing[:25],
        matched_keywords=matched[:25],
        requirement_matches=requirement_matches,
        notes=notes
    )
