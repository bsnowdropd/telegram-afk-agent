from __future__ import annotations

import readline  # noqa: F401 - enables line editing and history in input()
import sys
from pathlib import Path

from config import AgentConfig
from context_manager import RamContextStore, is_question_or_project_message
from llm_client import OllamaClient, format_auto_reply

HELP_TEXT = """Команды консоли:
  /afk [причина]     Включить AFK-режим (например: /afk на тренировке)
  /back              Выключить AFK-режим и выгрузить модель из VRAM
  /msg <имя> <текст> Симулировать входящее сообщение от коллеги
  <просто текст>     То же самое, от имени "Коллега"
  /note <текст|clear> Задать/очистить заметку по проекту в RAM
  /context           Показать текущий сжатый контекст в RAM
  /refresh           Обновить контекст из рабочей директории
  /workdir <путь>    Сменить рабочую директорию
  /mode gpu|cpu      Переключить инференс: GPU или только CPU+RAM (num_gpu=0)
  /keepalive <знач>  Задать keep_alive (например: 0, 60s, -1)
  /vram              Показать модели, загруженные сейчас в Ollama (/api/ps)
  /unload            Принудительно выгрузить модель из памяти
  /save | /load      Сохранить или загрузить state.json
  /status            Показать текущие настройки и статус
  /exit              Выход (с выгрузкой модели и сохранением state.json)
"""


def _format_bytes(num_bytes: int) -> str:
    return f"{num_bytes / (1024 ** 3):.2f} GiB"


def _print_status(cfg: AgentConfig, store: RamContextStore) -> None:
    mode = "CPU+RAM (num_gpu=0, GPU свободна)" if cfg.force_cpu else "GPU"
    afk_state = f"ВКЛ ({store.afk_reason})" if store.is_afk else "ВЫКЛ"
    print(
        f"Статус: AFK={afk_state} | Модель={cfg.ollama_model} | Режим={mode} | "
        f"keep_alive={cfg.keep_alive} | num_ctx={cfg.num_ctx} | work_dir={store.work_dir}"
    )


def _print_vram(client: OllamaClient) -> None:
    try:
        models = client.get_running_models()
    except Exception as exc:
        print(f"Ошибка запроса /api/ps: {exc}")
        return
    if not models:
        print("Ollama: в памяти (VRAM/RAM) сейчас нет загруженных моделей.")
        return
    for item in models:
        name = item.get("name", "?")
        size = _format_bytes(int(item.get("size", 0)))
        vram = _format_bytes(int(item.get("size_vram", 0)))
        print(f"  - {name}: всего={size}, в VRAM={vram}")


def _handle_incoming(
    sender: str,
    text: str,
    cfg: AgentConfig,
    store: RamContextStore,
    client: OllamaClient,
) -> None:
    if not store.is_afk:
        print("[бот молчит: AFK выключен. Включи через /afk <причина>]")
        return

    if not is_question_or_project_message(text, is_group=False):
        print("[пропущено: сообщение не похоже на вопрос по проекту]")
        return

    if not store.can_reply(sender, cfg.cooldown_sec):
        print(f"[cooldown: собеседнику {sender} уже отвечали недавно]")
        return

    ctx = store.build_prompt_context(sender, query=text)
    print(f"[генерация ответа для {sender} | контекст={len(ctx)} симв. | cpu_only={cfg.force_cpu}]...")
    try:
        raw_reply, elapsed = client.generate_reply(text, ctx, store.afk_reason)
    except Exception as exc:
        print(f"[ошибка Ollama: {exc}]")
        raw_reply = "Я уточню детали по проекту и вернусь с ответом, как только буду на связи."
        elapsed = 0.0

    full_reply = format_auto_reply(raw_reply, store.afk_reason)
    print(f"({elapsed}с)\n{full_reply}")
    store.record_reply(sender, raw_reply or full_reply)


def main() -> int:
    cfg = AgentConfig.from_env()
    store = RamContextStore(work_dir=cfg.work_dir, max_context_chars=cfg.max_context_chars)
    loaded = store.load_from_file(cfg.state_file)
    store.refresh_work_summary()
    client = OllamaClient(cfg)

    print("=== Telegram AFK-агент (пробная консольная версия) ===")
    if loaded:
        print(f"Загружено состояние из {cfg.state_file.name}")
    _print_status(cfg, store)
    print("Введи /help для списка команд.\n")

    while True:
        try:
            raw = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            raw = "/exit"

        if not raw:
            continue

        if raw in {"/exit", "/quit"}:
            client.unload_model()
            store.save_to_file(cfg.state_file)
            print("Модель выгружена, состояние сохранено. Пока!")
            return 0

        if raw == "/help":
            print(HELP_TEXT)
            continue

        if raw == "/status":
            _print_status(cfg, store)
            continue

        if raw == "/vram":
            _print_vram(client)
            continue

        if raw == "/unload":
            ok = client.unload_model()
            print("Модель выгружена из памяти." if ok else "Не удалось связаться с Ollama.")
            continue

        if raw == "/context":
            summary = store.get_work_summary()
            print(f"--- Сжатый контекст в RAM ({len(summary)} симв.) ---\n{summary}\n---")
            continue

        if raw == "/refresh":
            summary = store.refresh_work_summary()
            print(f"Контекст обновлён ({len(summary)} симв.).")
            continue

        if raw == "/save":
            store.save_to_file(cfg.state_file)
            print(f"Сохранено в {cfg.state_file}")
            continue

        if raw == "/load":
            ok = store.load_from_file(cfg.state_file)
            print("Состояние загружено." if ok else "Файл состояния не найден.")
            continue

        if raw.startswith("/afk"):
            reason = raw[4:].strip() or "отошёл по делам"
            store.is_afk = True
            store.afk_reason = reason
            print(f"🤖 AFK включён: {reason}")
            continue

        if raw == "/back":
            store.is_afk = False
            unloaded = client.unload_model()
            suffix = " Модель выгружена из VRAM." if unloaded else ""
            print(f"✅ AFK выключен.{suffix}")
            continue

        if raw.startswith("/note"):
            note = raw[5:].strip()
            if note.lower() == "clear":
                store.project_notes = ""
                print("Заметка очищена.")
            elif not note:
                print(f"Текущая заметка: {store.project_notes or 'пусто'}")
            else:
                store.project_notes = note
                print(f"Заметка сохранена в RAM: {note}")
            continue

        if raw.startswith("/workdir "):
            new_dir = Path(raw.split(" ", 1)[1].strip()).expanduser()
            if not new_dir.is_dir():
                print(f"Папка не найдена: {new_dir}")
                continue
            store.work_dir = new_dir
            summary = store.refresh_work_summary()
            print(f"WORK_DIR -> {new_dir} ({len(summary)} симв.)")
            continue

        if raw.startswith("/mode "):
            mode = raw.split(" ", 1)[1].strip().lower()
            if mode == "cpu":
                cfg.force_cpu = True
                client.unload_model()
                print("Режим: CPU+RAM (num_gpu=0). GPU полностью свободна.")
            elif mode == "gpu":
                cfg.force_cpu = False
                print("Режим: GPU (RTX) с keep_alive=" + cfg.keep_alive)
            else:
                print("Используй: /mode gpu или /mode cpu")
            continue

        if raw.startswith("/keepalive "):
            cfg.keep_alive = raw.split(" ", 1)[1].strip()
            print(f"keep_alive -> {cfg.keep_alive}")
            continue

        if raw.startswith("/msg "):
            parts = raw[5:].strip().split(" ", 1)
            if len(parts) < 2:
                print("Формат: /msg <имя> <сообщение>")
                continue
            _handle_incoming(parts[0], parts[1], cfg, store, client)
            continue

        if raw.startswith("/"):
            print("Неизвестная команда. Введи /help.")
            continue

        _handle_incoming("Коллега", raw, cfg, store, client)


if __name__ == "__main__":
    sys.exit(main())
