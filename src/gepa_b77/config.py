"""
Env config, model factory, and skill loader.
"""

import os
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

ROOT = Path(__file__).resolve().parents[2]
SKILLS_DIR = ROOT / "skills"
RUNS_DIR = ROOT / "runs"

PROVIDERS = {
    "openai": ("openai", "OPENAI_MODEL", "gpt-5.6"),
    "gemini": ("google_genai", "GEMINI_MODEL", "gemini-3.8-flash"),
}


def env_int(key: str, default: int) -> int:
    return int(os.getenv(key, default))


def get_llm(role: str = "task"):
    """role='task' uses PROVIDER; role='critic' uses CRITIC_PROVIDER (falls back to PROVIDER)."""
    # Here purpose is to use different family of models to challenge each other going after pareto
    provider = (os.getenv("CRITIC_PROVIDER") if role == "critic" else None) or os.getenv("PROVIDER", "openai")
    lc_provider, model_var, default = PROVIDERS[provider]
    model = os.getenv(model_var, default)
    return init_chat_model(model, model_provider=lc_provider), f"{provider}:{model}"


def load_skill(name: str) -> tuple[dict, str]:
    """Return (frontmatter, body) of skills/<name>/SKILL.md."""
    text = (SKILLS_DIR / name / "SKILL.md").read_text(encoding="utf-8")
    meta = {}
    if text.startswith("---"):
        _, fm, text = text.split("---", 2)
        meta = {k.strip(): v.strip() for k, v in (l.split(":", 1) for l in fm.strip().splitlines() if ":" in l)}
    return meta, text.strip()


def render_skill(meta: dict, body: str) -> str:
    fm = "\n".join(f"{k}: {v}" for k, v in meta.items())
    return f"---\n{fm}\n---\n{body.strip()}\n"
