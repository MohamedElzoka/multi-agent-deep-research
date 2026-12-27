"""Configuration read from the environment (and an optional .env file).

No third-party dependency is used for .env parsing, so the app starts with only
the packages in requirements.txt installed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load_dotenv(path: Path | None = None) -> None:
    """Load KEY=VALUE lines from .env without overriding real environment vars."""
    env_path = path or ROOT / ".env"
    if not env_path.exists():
        return
    for raw in env_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def _bool(name: str, default: bool = False) -> bool:
    return os.environ.get(name, str(default)).strip().lower() in {"1", "true", "yes", "on"}


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def _float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


@dataclass
class Config:
    """Everything a run needs, resolved once at start-up."""

    # Language model
    llm_provider: str = "offline"  # openai | offline
    llm_model: str = "gpt-4o-mini"
    openai_api_key: str = ""
    openai_base_url: str = ""

    # Search
    search_backend: str = "bing,wikipedia"  # comma-separated chain: tavily | bing | wikipedia
    tavily_api_key: str = ""
    max_tasks: int = 4
    results_per_task: int = 5
    pages_per_task: int = 3
    search_timeout: float = 20.0
    fetch_timeout: float = 15.0
    search_retries: int = 1

    # Delivery
    email_mode: str = "draft"  # draft | smtp | simulated
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_starttls: bool = True
    report_from: str = "research-agent@example.com"
    report_to: str = ""

    # Server
    host: str = "127.0.0.1"
    port: int = 8000
    runs_dir: Path = field(default_factory=lambda: ROOT / "runs")

    @classmethod
    def from_env(cls, **overrides) -> "Config":
        load_dotenv()
        api_key = os.environ.get("OPENAI_API_KEY", "").strip()
        provider = os.environ.get("LLM_PROVIDER", "").strip().lower()
        if not provider:
            provider = "openai" if api_key else "offline"
        tavily_key = os.environ.get("TAVILY_API_KEY", "").strip()
        backend = os.environ.get("SEARCH_BACKEND", "").strip().lower()
        if not backend:
            backend = "tavily,bing,wikipedia" if tavily_key else "bing,wikipedia"
        cfg = cls(
            llm_provider=provider,
            llm_model=os.environ.get("LLM_MODEL", "gpt-4o-mini").strip() or "gpt-4o-mini",
            openai_api_key=api_key,
            openai_base_url=os.environ.get("OPENAI_BASE_URL", "").strip(),
            search_backend=backend,
            tavily_api_key=tavily_key,
            max_tasks=max(1, min(8, _int("MAX_SEARCH_TASKS", 4))),
            results_per_task=max(1, min(10, _int("RESULTS_PER_TASK", 5))),
            pages_per_task=max(0, min(5, _int("PAGES_PER_TASK", 3))),
            search_timeout=_float("SEARCH_TIMEOUT", 20.0),
            fetch_timeout=_float("FETCH_TIMEOUT", 15.0),
            search_retries=max(0, min(3, _int("SEARCH_RETRIES", 1))),
            email_mode=os.environ.get("EMAIL_MODE", "draft").strip().lower() or "draft",
            smtp_host=os.environ.get("SMTP_HOST", "").strip(),
            smtp_port=_int("SMTP_PORT", 587),
            smtp_user=os.environ.get("SMTP_USER", "").strip(),
            smtp_password=os.environ.get("SMTP_PASSWORD", ""),
            smtp_starttls=_bool("SMTP_STARTTLS", True),
            report_from=os.environ.get("REPORT_FROM", "research-agent@example.com").strip(),
            report_to=os.environ.get("REPORT_TO", "").strip(),
            host=os.environ.get("HOST", "127.0.0.1").strip(),
            port=_int("PORT", 8000),
            runs_dir=Path(os.environ.get("RUNS_DIR", str(ROOT / "runs"))),
        )
        for key, value in overrides.items():
            setattr(cfg, key, value)
        return cfg

    def describe(self) -> dict:
        """A secret-free description of this configuration, for the trace."""
        return {
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model if self.llm_provider == "openai" else "rule-based (no model)",
            "search_backend": self.search_backend,
            "max_tasks": self.max_tasks,
            "results_per_task": self.results_per_task,
            "pages_per_task": self.pages_per_task,
            "email_mode": self.email_mode,
            "smtp_configured": bool(self.smtp_host and self.smtp_user),
        }


# Rough list prices per million tokens. Used only to put a cost estimate in the
# trace; the provider's own billing is the source of truth.
PRICES = {
    "gpt-4o-mini": (0.15, 0.60),
    "gpt-4o": (2.50, 10.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    price_in, price_out = PRICES.get(model, (0.0, 0.0))
    return round(
        prompt_tokens / 1_000_000 * price_in + completion_tokens / 1_000_000 * price_out,
        6,
    )
