from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from config import AgentConfig


def format_auto_reply(reply_body: str, afk_reason: str = "") -> str:
    """Wrap LLM output with an explicit, guaranteed auto-reply notice."""
    header = "🤖 [Автоответ] Сейчас не могу ответить лично."
    footer = "Скоро буду в сети, ожидайте."
    body = reply_body.strip()
    if not body:
        return f"{header}\n\n{footer}"
    return f"{header}\n\n{body}\n\n{footer}"


class OllamaClient:
    """Lightweight Ollama HTTP client with VRAM/CPU control and explicit unload."""

    def __init__(self, config: AgentConfig) -> None:
        self.config = config

    def _post_json(self, path: str, payload: dict[str, Any], timeout: int) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            f"{self.config.ollama_url}{path}",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def _get_json(self, path: str, timeout: int = 5) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.config.ollama_url}{path}", method="GET")
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    def build_generate_payload(self, user_msg: str, work_context: str, afk_reason: str) -> dict[str, Any]:
        prompt = (
            f"Ты — автоответчик по проекту вместо владельца аккаунта (сейчас он {afk_reason}).\n"
            f"КОНТЕКСТ ПРОЕКТА:\n{work_context}\n\n"
            f"ВОПРОС КОЛЛЕГИ: «{user_msg}»\n"
            "ПРАВИЛА:\n"
            "1. Отвечай кратко от первого лица (1–3 предложения) на языке вопроса.\n"
            "2. Если спрашивают о прогрессе или проделанной работе — кратко перескажи факты из коммитов, изменений и заметок выше.\n"
            "3. Если задан конкретный вопрос и ответ есть в фрагментах выше — ответь строго по ним.\n"
            "4. ЗАПРЕЩЕНО выдумывать числа, пароли, серверы или технологии, которых нет в контексте. Если точных данных в контексте нет — честно напиши, что посмотришь и ответишь, как вернёшься.\n"
            "5. Не пиши шапку «Автоответ» и «Скоро буду в сети» — они добавятся автоматически."
        )
        options: dict[str, Any] = {
            "temperature": 0.15,
            "num_ctx": self.config.num_ctx,
        }
        if self.config.force_cpu:
            options["num_gpu"] = 0

        keep_alive: int | str = (
            int(self.config.keep_alive)
            if self.config.keep_alive.lstrip("-").isdigit()
            else self.config.keep_alive
        )
        return {
            "model": self.config.ollama_model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": keep_alive,
            "options": options,
        }

    def generate_reply(self, user_msg: str, work_context: str, afk_reason: str) -> tuple[str, float]:
        """Return (reply_text, elapsed_seconds)."""
        payload = self.build_generate_payload(user_msg, work_context, afk_reason)
        data = self._post_json("/api/generate", payload, timeout=self.config.request_timeout_sec)
        reply = str(data.get("response", "")).strip()
        total_ns = int(data.get("total_duration", 0))
        return reply, round(total_ns / 1e9, 2)

    def unload_model(self) -> bool:
        """Immediately unload the active model from GPU/RAM via keep_alive=0."""
        payload = {
            "model": self.config.ollama_model,
            "prompt": "",
            "stream": False,
            "keep_alive": 0,
        }
        try:
            self._post_json("/api/generate", payload, timeout=10)
            return True
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            return False

    def get_running_models(self) -> list[dict[str, Any]]:
        """Query Ollama /api/ps to inspect models currently resident in VRAM/RAM."""
        data = self._get_json("/api/ps", timeout=5)
        return list(data.get("models", []))
