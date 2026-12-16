from __future__ import annotations

import json
import os
import re
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

IGNORED_DIRS = {".git", ".venv", "venv", "node_modules", "__pycache__", ".pytest_cache", "dist", "build"}
TEXT_EXTS = {".md", ".txt", ".py", ".ts", ".tsx", ".js", ".jsx", ".json", ".yml", ".yaml", ".toml", ".sh", ".env"}
SMALL_ACKS = {
    "ок", "окей", "ok", "okay", "спс", "спасибо", "дякую", "понял", "принял",
    "ага", "угу", "да", "нет", "ладно", "хорошо", "супер", "топ", "норм", "👍", "👌", "+",
}
QUESTION_HINTS = (
    "?", "как", "что", "где", "когда", "почему", "зачем", "какой", "какая", "какие",
    "сколько", "можно", "подскажи", "скажи", "сделан", "готов", "статус", "прогресс",
    "работает", "упал", "ошибк", "порт", "ветк", "деплой", "релиз", "задач", "фікс",
    "шо", "коли", "чому", "скільки", "працює", "status", "progress", "how", "what", "why", "where",
)
STOP_WORDS = {
    "привет", "здравствуйте", "добрый", "день", "вечер", "утро", "как", "что", "где",
    "когда", "почему", "зачем", "можно", "подскажи", "скажи", "там", "тут", "это",
    "про", "для", "или", "если", "сейчас", "пожалуйста", "проект", "проекту", "дела",
    "the", "and", "for", "with", "what", "how", "where", "when", "why",
}


def compress_text(text: str, max_chars: int) -> str:
    """Collapse redundant whitespace/lines and truncate to max_chars."""
    lines = [" ".join(line.split()) for line in text.splitlines() if line.strip()]
    compact = "\n".join(lines)
    if len(compact) <= max_chars:
        return compact
    if max_chars <= 3:
        return compact[:max_chars]
    return compact[: max_chars - 3].rstrip() + "..."


def is_question_or_project_message(text: str, is_group: bool = False) -> bool:
    """Filter out trivial acknowledgements and unrelated chatter in group chats."""
    cleaned = " ".join(text.strip().lower().split())
    if not cleaned or len(cleaned) < 4:
        return False
    if cleaned.rstrip("!.,)") in SMALL_ACKS:
        return False
    if "?" in cleaned:
        return True
    if any(hint in cleaned for hint in QUESTION_HINTS):
        return True
    # In private DMs, longer non-trivial messages may still be implicit questions.
    return (not is_group) and len(cleaned) >= 18


def search_project_snippets(project_dir: Path, query: str, max_chars: int = 700) -> str:
    """Find up to 3 compact relevant snippets in project files matching keywords from query."""
    if not query or not project_dir.is_dir():
        return ""

    tokens = [
        t for t in re.findall(r"[a-zA-Zа-яА-ЯёЁіІїЇєЄ0-9_.-]{3,}", query.lower())
        if t not in STOP_WORDS
    ]
    if not tokens:
        return ""

    hits: list[tuple[int, str]] = []
    scanned = 0
    for root, dirs, files in os.walk(project_dir):
        dirs[:] = [d for d in dirs if d not in IGNORED_DIRS and not d.startswith(".")]
        for fname in files:
            fpath = Path(root) / fname
            if fpath.suffix.lower() not in TEXT_EXTS and not fname.startswith(".env"):
                continue
            try:
                if fpath.stat().st_size > 120_000:
                    continue
                content = fpath.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue

            scanned += 1
            if scanned > 120:
                break
            rel = str(fpath.relative_to(project_dir))
            for idx, line in enumerate(content.splitlines(), start=1):
                low = line.lower()
                score = sum(1 for tok in tokens if tok in low)
                if score > 0:
                    snippet = f"{rel}:{idx}: {' '.join(line.split())[:160]}"
                    hits.append((score, snippet))
        if scanned > 120:
            break

    if not hits:
        return ""
    hits.sort(key=lambda item: item[0], reverse=True)
    top = [line for _, line in hits[:3]]
    return compress_text("Фрагменты из проекта:\n" + "\n".join(top), max_chars)


def _collect_git_summary(work_dir: Path) -> str | None:
    try:
        inside = subprocess.run(
            ["git", "-C", str(work_dir), "rev-parse", "--is-inside-work-tree"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if inside.returncode != 0 or inside.stdout.strip() != "true":
            return None

        branch = subprocess.check_output(
            ["git", "-C", str(work_dir), "rev-parse", "--abbrev-ref", "HEAD"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        log = subprocess.check_output(
            ["git", "-C", str(work_dir), "log", "-n", "5", "--oneline"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(work_dir), "status", "--short"],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
        parts = [f"Проект (git, ветка {branch}): {work_dir.name}"]
        if log:
            parts.append(f"Коммиты:\n{log}")
        parts.append(f"Изменения:\n{status or 'нет'}")
        return "\n".join(parts)
    except Exception:
        return None


def _collect_recent_files_summary(work_dir: Path, max_files: int = 8) -> str:
    if not work_dir.exists():
        return f"Директория не найдена: {work_dir}"

    cutoff = time.time() - 24 * 3600
    recent: list[tuple[float, str]] = []
    for root, dirs, files in os.walk(work_dir):
        dirs[:] = [d for d in dirs if d not in IGNORED_DIRS and not d.startswith(".")]
        for fname in files:
            fpath = Path(root) / fname
            try:
                mtime = fpath.stat().st_mtime
            except OSError:
                continue
            if mtime >= cutoff:
                rel = fpath.relative_to(work_dir)
                recent.append((mtime, str(rel)))

    recent.sort(reverse=True)
    if not recent:
        return f"Директория {work_dir.name}: за последние 24ч изменений не найдено."

    top = [f"- {path}" for _, path in recent[:max_files]]
    return f"Директория {work_dir.name}, недавние файлы:\n" + "\n".join(top)


@dataclass
class RamContextStore:
    """In-memory compressed context and per-user reply state with optional disk backup."""

    work_dir: Path
    max_context_chars: int = 1200
    is_afk: bool = False
    afk_reason: str = "отошёл по делам"
    work_summary: str = ""
    summary_updated_at: float = 0.0
    last_replied: dict[str, float] = field(default_factory=dict)
    user_notes: dict[str, str] = field(default_factory=dict)
    allowed_chats: dict[int, str] = field(default_factory=dict)
    chat_project_dirs: dict[int, Path] = field(default_factory=dict)
    summary_cache: dict[str, tuple[float, str]] = field(default_factory=dict)
    project_notes: str = ""
    missed_digest: list[dict[str, str]] = field(default_factory=list)
    auto_afk_enabled: bool = False
    last_owner_activity: float = field(default_factory=time.time)

    def get_project_dir(self, chat_id: int | None = None) -> Path:
        if chat_id is not None and chat_id in self.chat_project_dirs:
            return self.chat_project_dirs[chat_id]
        return self.work_dir

    def refresh_work_summary(self, target_dir: Path | None = None) -> str:
        project_dir = target_dir or self.work_dir
        raw = _collect_git_summary(project_dir)
        if raw is None:
            raw = _collect_recent_files_summary(project_dir)
        compressed = compress_text(raw, self.max_context_chars)
        now = time.time()
        self.summary_cache[str(project_dir)] = (now, compressed)
        if project_dir == self.work_dir:
            self.work_summary = compressed
            self.summary_updated_at = now
        return compressed

    def get_work_summary(self, max_age_sec: int = 120, chat_id: int | None = None) -> str:
        project_dir = self.get_project_dir(chat_id)
        cached = self.summary_cache.get(str(project_dir))
        if cached and (time.time() - cached[0]) <= max_age_sec:
            return cached[1]
        return self.refresh_work_summary(project_dir)

    def _read_afk_notes_file(self, project_dir: Path) -> str:
        notes_file = project_dir / "AFK_NOTES.md"
        if not notes_file.is_file():
            return ""
        try:
            return compress_text(notes_file.read_text(encoding="utf-8"), 400)
        except OSError:
            return ""

    def can_reply(self, sender: str, cooldown_sec: int, now: float | None = None) -> bool:
        ts = now if now is not None else time.time()
        return (ts - self.last_replied.get(sender, 0.0)) >= cooldown_sec

    def record_reply(self, sender: str, reply_text: str, now: float | None = None) -> None:
        ts = now if now is not None else time.time()
        self.last_replied[sender] = ts
        self.user_notes[sender] = compress_text(reply_text, 220)

    def add_digest_entry(self, chat_label: str, sender: str, question: str, reply: str) -> None:
        self.missed_digest.append(
            {
                "chat": chat_label,
                "sender": sender,
                "question": compress_text(question, 140),
                "reply": compress_text(reply, 180),
            }
        )
        if len(self.missed_digest) > 30:
            self.missed_digest = self.missed_digest[-30:]

    def pop_digest_text(self) -> str:
        if not self.missed_digest:
            return ""
        lines = ["📋 Пока тебя не было, бот ответил:"]
        for idx, item in enumerate(self.missed_digest, start=1):
            lines.append(
                f"{idx}. [{item['chat']}] {item['sender']}: «{item['question']}»\n"
                f"   → {item['reply']}"
            )
        self.missed_digest.clear()
        return "\n".join(lines)

    def build_prompt_context(
        self, sender: str, chat_id: int | None = None, query: str = ""
    ) -> str:
        project_dir = self.get_project_dir(chat_id)
        parts = [self.get_work_summary(chat_id=chat_id)]

        notes = self.project_notes or self._read_afk_notes_file(project_dir)
        if notes:
            parts.append(f"Заметки владельца:\n{notes}")

        if query:
            snippets = search_project_snippets(project_dir, query, max_chars=650)
            if snippets:
                parts.append(snippets)

        prev = self.user_notes.get(sender)
        if prev:
            parts.append(f"Предыдущий ответ ({sender}): {prev}")

        return compress_text("\n\n".join(parts), self.max_context_chars + 700)

    def is_chat_allowed(self, chat_id: int, env_allowed: set[int] | None = None) -> bool:
        if chat_id in self.allowed_chats:
            return True
        if env_allowed and chat_id in env_allowed:
            return True
        return False

    def save_to_file(self, path: Path) -> None:
        payload = {
            "work_dir": str(self.work_dir),
            "is_afk": self.is_afk,
            "afk_reason": self.afk_reason,
            "auto_afk_enabled": self.auto_afk_enabled,
            "work_summary": self.work_summary,
            "summary_updated_at": self.summary_updated_at,
            "project_notes": self.project_notes,
            "last_replied": self.last_replied,
            "user_notes": self.user_notes,
            "missed_digest": self.missed_digest,
            "allowed_chats": {str(k): v for k, v in self.allowed_chats.items()},
            "chat_project_dirs": {str(k): str(v) for k, v in self.chat_project_dirs.items()},
        }
        path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    def load_from_file(self, path: Path) -> bool:
        if not path.is_file():
            return False
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("work_dir"):
            self.work_dir = Path(str(data["work_dir"])).expanduser()
        self.is_afk = bool(data.get("is_afk", self.is_afk))
        self.afk_reason = str(data.get("afk_reason", self.afk_reason))
        self.auto_afk_enabled = bool(data.get("auto_afk_enabled", self.auto_afk_enabled))
        self.work_summary = str(data.get("work_summary", self.work_summary))
        self.summary_updated_at = float(data.get("summary_updated_at", self.summary_updated_at))
        self.project_notes = str(data.get("project_notes", self.project_notes))
        self.last_replied = {
            str(k): float(v) for k, v in data.get("last_replied", {}).items()
        }
        self.user_notes = {
            str(k): str(v) for k, v in data.get("user_notes", {}).items()
        }
        self.missed_digest = list(data.get("missed_digest", []))
        self.allowed_chats = {
            int(k): str(v) for k, v in data.get("allowed_chats", {}).items()
        }
        self.chat_project_dirs = {
            int(k): Path(str(v)).expanduser()
            for k, v in data.get("chat_project_dirs", {}).items()
        }
        return True
