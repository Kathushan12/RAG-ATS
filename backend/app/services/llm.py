from typing import Optional
import requests

class LLM:
    def __init__(self, base_url: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.model = model

    def generate(self, prompt: str) -> Optional[str]:
        try:
            r = requests.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False},
                timeout=60,
            )
            r.raise_for_status()
            data = r.json()
            return (data.get("response") or "").strip() or None
        except Exception:
            return None
