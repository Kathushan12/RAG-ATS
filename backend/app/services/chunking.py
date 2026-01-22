import re
from typing import List, Dict

def clean_text(text: str) -> str:
    text = text.replace("\u00a0", " ")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def chunk_text(text: str, max_chars: int = 900, overlap: int = 150) -> List[str]:
    text = clean_text(text)
    if not text:
        return []

    paras = [p.strip() for p in text.split("\n") if p.strip()]
    chunks = []
    current = ""

    for p in paras:
        if len(current) + len(p) + 1 <= max_chars:
            current = (current + "\n" + p).strip()
        else:
            if current:
                chunks.append(current)
            current = p

    if current:
        chunks.append(current)

    if overlap <= 0 or len(chunks) <= 1:
        return chunks

    overlapped = []
    for i, c in enumerate(chunks):
        if i == 0:
            overlapped.append(c)
        else:
            prev = overlapped[-1]
            tail = prev[-overlap:] if len(prev) > overlap else prev
            overlapped.append((tail + "\n" + c).strip())

    return overlapped

def naive_extract_sections(text: str) -> Dict[str, str]:
    t = clean_text(text)
    headings = ["summary", "experience", "projects", "skills", "education", "certifications"]
    lines = [ln.strip() for ln in t.split("\n")]

    sections: Dict[str, str] = {}
    current = "other"
    buf: list[str] = []

    def flush():
        nonlocal buf, current
        if buf:
            sections[current] = "\n".join(buf).strip()
            buf = []

    for ln in lines:
        low = re.sub(r"[^a-z ]", "", ln.lower()).strip()
        if low in headings:
            flush()
            current = low
        else:
            buf.append(ln)
    flush()
    return sections
