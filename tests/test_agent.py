from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import AgentConfig
from context_manager import (
    RamContextStore,
    compress_text,
    is_question_or_project_message,
    search_project_snippets,
)
from llm_client import OllamaClient, format_auto_reply


class TestContextCompression(unittest.TestCase):
    def test_compress_text_strips_whitespace_and_truncates(self) -> None:
        raw = "  line   one  \n\n   line\t\ttwo   \n  line three  "
        self.assertEqual(compress_text(raw, 100), "line one\nline two\nline three")
        short = compress_text(raw, 15)
        self.assertLessEqual(len(short), 15)
        self.assertTrue(short.endswith("..."))


class TestRamContextStore(unittest.TestCase):
    def test_cooldown_and_state_persistence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            sample_file = tmp_path / "work.py"
            sample_file.write_text("print('hi')\n", encoding="utf-8")

            store = RamContextStore(work_dir=tmp_path, max_context_chars=500)
            summary = store.refresh_work_summary()
            self.assertIn("work.py", summary)

            self.assertTrue(store.can_reply("Alex", cooldown_sec=60, now=1000.0))
            store.record_reply("Alex", "Скоро вернусь и посмотрю.", now=1000.0)
            self.assertFalse(store.can_reply("Alex", cooldown_sec=60, now=1030.0))
            self.assertTrue(store.can_reply("Alex", cooldown_sec=60, now=1061.0))

            prompt_ctx = store.build_prompt_context("Alex")
            self.assertIn("Предыдущий ответ (Alex):", prompt_ctx)

            state_file = tmp_path / "state.json"
            store.is_afk = True
            store.afk_reason = "на тренировке"
            store.save_to_file(state_file)

            restored = RamContextStore(work_dir=tmp_path)
            self.assertTrue(restored.load_from_file(state_file))
            self.assertTrue(restored.is_afk)
            self.assertEqual(restored.afk_reason, "на тренировке")
            self.assertIn("Alex", restored.user_notes)

    def test_allowed_chats_and_per_chat_project_dir(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            proj_a = root / "proj_a"
            proj_b = root / "proj_b"
            proj_a.mkdir()
            proj_b.mkdir()
            (proj_a / "alpha.py").write_text("x = 1\n", encoding="utf-8")
            (proj_b / "beta.py").write_text("y = 2\n", encoding="utf-8")

            store = RamContextStore(work_dir=proj_a)
            store.allowed_chats = {101: "Иван", -202: "Команда"}
            store.chat_project_dirs = {-202: proj_b}

            self.assertTrue(store.is_chat_allowed(101))
            self.assertTrue(store.is_chat_allowed(-999, env_allowed={-999}))
            self.assertFalse(store.is_chat_allowed(303))

            ctx_a = store.build_prompt_context("u1", chat_id=101)
            ctx_b = store.build_prompt_context("u2", chat_id=-202)
            self.assertIn("alpha.py", ctx_a)
            self.assertIn("beta.py", ctx_b)

            state_file = root / "state.json"
            store.save_to_file(state_file)
            restored = RamContextStore(work_dir=root)
            self.assertTrue(restored.load_from_file(state_file))
            self.assertEqual(restored.allowed_chats, {101: "Иван", -202: "Команда"})
            self.assertEqual(restored.chat_project_dirs[-202], proj_b)


class TestOllamaPayload(unittest.TestCase):
    def test_payload_respects_cpu_mode_and_num_ctx(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / ".env").write_text(
                "OLLAMA_MODEL=qwen2.5:latest\nNUM_CTX=1536\nKEEP_ALIVE=0\nFORCE_CPU=true\n"
                "TG_API_ID=123456\nTG_API_HASH=abc123\nALLOWED_CHATS=111,-100222\nDRY_RUN=true\n",
                encoding="utf-8",
            )
            cfg = AgentConfig.from_env(base_dir=root)
            self.assertEqual(cfg.tg_api_id, 123456)
            self.assertEqual(cfg.tg_api_hash, "abc123")
            self.assertEqual(cfg.allowed_chats, {111, -100222})
            self.assertTrue(cfg.dry_run)

            client = OllamaClient(cfg)
            payload = client.build_generate_payload("Как прогресс?", "Коммиты: fix bug", "в зале")

            self.assertEqual(payload["model"], "qwen2.5:latest")
            self.assertEqual(payload["keep_alive"], 0)
            self.assertEqual(payload["options"]["num_ctx"], 1536)
            self.assertEqual(payload["options"]["num_gpu"], 0)


class TestSmartAfkFeatures(unittest.TestCase):
    def test_question_filter(self) -> None:
        self.assertFalse(is_question_or_project_message("ок", is_group=False))
        self.assertFalse(is_question_or_project_message("спс!", is_group=True))
        self.assertFalse(is_question_or_project_message("пошли на обед", is_group=True))
        self.assertTrue(is_question_or_project_message("Что по проекту сделано?", is_group=True))
        self.assertTrue(is_question_or_project_message("Подскажи статус деплоя", is_group=True))

    def test_project_snippets_notes_and_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "server.py").write_text("WEBHOOK_PORT = 8080\n", encoding="utf-8")

            snippets = search_project_snippets(root, "Какой webhook port используется?")
            self.assertIn("server.py:1", snippets)
            self.assertIn("8080", snippets)

            store = RamContextStore(work_dir=root)
            store.project_notes = "Релиз завтра в 12:00"
            ctx = store.build_prompt_context("u1", query="Какой webhook port?")
            self.assertIn("Релиз завтра", ctx)
            self.assertIn("8080", ctx)

            store.add_digest_entry("Команда", "Иван", "Какой порт?", "Порт 8080")
            digest = store.pop_digest_text()
            self.assertIn("Иван", digest)
            self.assertIn("Порт 8080", digest)
            self.assertEqual(store.pop_digest_text(), "")

    def test_format_auto_reply_always_includes_notice(self) -> None:
        msg = format_auto_reply("Сделал фикс авторизации.", "на тренировке")
        self.assertIn("[Автоответ]", msg)
        self.assertIn("Сейчас не могу ответить лично.", msg)
        self.assertNotIn("на тренировке", msg)
        self.assertIn("Сделал фикс авторизации.", msg)
        self.assertIn("Скоро буду в сети, ожидайте.", msg)


if __name__ == "__main__":
    unittest.main()
