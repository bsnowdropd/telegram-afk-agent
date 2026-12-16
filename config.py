from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path


def load_dotenv(env_path: Path) -> None:
    """Load simple KEY=VALUE pairs from a .env file into os.environ if unset."""
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key, value)


def _parse_bool(value: str | None, default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _parse_int_set(value: str | None) -> set[int]:
    if not value:
        return set()
    result: set[int] = set()
    for part in value.split(","):
        item = part.strip()
        if item and item.lstrip("-").isdigit():
            result.add(int(item))
    return result


@dataclass
class AgentConfig:
    ollama_url: str
    ollama_model: str
    work_dir: Path
    state_file: Path
    num_ctx: int
    keep_alive: str
    force_cpu: bool
    max_context_chars: int
    cooldown_sec: int
    request_timeout_sec: int
    auto_afk_minutes: int
    tg_api_id: int
    tg_api_hash: str
    tg_session_path: Path
    allowed_chats: set[int]
    dry_run: bool

    @classmethod
    def from_env(cls, base_dir: Path | None = None) -> "AgentConfig":
        root = base_dir or Path(__file__).resolve().parent
        load_dotenv(root / ".env")
        raw_api_id = os.getenv("TG_API_ID", "0").strip()
        api_id = int(raw_api_id) if raw_api_id.isdigit() else 0
        session_name = os.getenv("TG_SESSION_NAME", "afk_agent_session").strip()
        return cls(
            ollama_url=os.getenv("OLLAMA_URL", "http://localhost:11434").rstrip("/"),
            ollama_model=os.getenv("OLLAMA_MODEL", "qwen2.5:latest"),
            work_dir=Path(os.getenv("WORK_DIR", ".")).expanduser().resolve(),
            state_file=Path(
                os.getenv("STATE_FILE", str(root / "state.json"))
            ).expanduser(),
            num_ctx=int(os.getenv("NUM_CTX", "1536")),
            keep_alive=os.getenv("KEEP_ALIVE", "0"),
            force_cpu=_parse_bool(os.getenv("FORCE_CPU"), default=False),
            max_context_chars=int(os.getenv("MAX_CONTEXT_CHARS", "1200")),
            cooldown_sec=int(os.getenv("COOLDOWN_SEC", "1800")),
            request_timeout_sec=int(os.getenv("REQUEST_TIMEOUT_SEC", "60")),
            auto_afk_minutes=int(os.getenv("AUTO_AFK_MINUTES", "0")),
            tg_api_id=api_id,
            tg_api_hash=os.getenv("TG_API_HASH", "").strip(),
            tg_session_path=(root / session_name),
            allowed_chats=_parse_int_set(os.getenv("ALLOWED_CHATS")),
            dry_run=_parse_bool(os.getenv("DRY_RUN"), default=False),
        )
