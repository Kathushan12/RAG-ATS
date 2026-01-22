from typing import List
import numpy as np

def template_bullets(requirement: str, evidence_snippets: List[str]) -> List[str]:
    hint = " ".join(evidence_snippets)[:240]
    req = requirement.strip()

    bullets = [
        f"Implemented {req.lower()} by designing and shipping a production-ready pipeline; improved reliability and reduced manual effort using measurable metrics.",
        f"Built an end-to-end solution aligned to {req.lower()}, integrating backend APIs with a responsive UI and adding monitoring/evaluation to ensure quality.",
        f"Optimized delivery of {req.lower()} through iterative testing, refactoring, and performance tuning; documented decisions and ensured maintainable code."
    ]
    if hint:
        bullets.append(
            f"Delivered features mapped to {req.lower()} by leveraging prior work ({hint}...) and translating it into ATS-friendly outcomes and measurable impact."
        )
    return bullets[:4]

def alignment_scores(embedder, requirement: str, bullets: List[str]) -> List[float]:
    if not bullets:
        return []
    vecs = embedder.embed([requirement] + bullets)
    req_v = vecs[0]
    bullet_vs = vecs[1:]
    sims = bullet_vs @ req_v
    sims = np.clip(sims, 0, 1)
    return [float(x) for x in sims]
