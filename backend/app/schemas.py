from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any

class UploadResumeResponse(BaseModel):
    resume_id: str
    filename: str
    extracted_text: str
    structured: Dict[str, Any]

class ParseJobRequest(BaseModel):
    job_text: Optional[str] = None
    job_url: Optional[str] = None

class ParseJobResponse(BaseModel):
    job_id: str
    source: str
    extracted_text: str
    structured: Dict[str, Any]

class AnalyzeRequest(BaseModel):
    resume_id: str
    job_id: str
    portfolio_text: Optional[str] = None
    top_k: int = 5

class Evidence(BaseModel):
    chunk_id: str
    text: str
    score: float

class RequirementMatch(BaseModel):
    requirement: str
    match_score: float = Field(ge=0, le=1)
    evidence: List[Evidence]
    suggested_bullets: List[str]
    bullet_alignment_scores: List[float]

class AnalyzeResponse(BaseModel):
    overall_match_score: float = Field(ge=0, le=1)
    missing_keywords: List[str]
    matched_keywords: List[str]
    requirement_matches: List[RequirementMatch]
    notes: List[str]
