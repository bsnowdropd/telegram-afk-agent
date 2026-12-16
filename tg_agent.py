from __future__ import annotations

import argparse
import asyncio
import sys
import time
from pathlib import Path

from telethon import TelegramClient, events

from config import AgentConfig
from context_manager import RamContextStore, is_question_or_project_message
from llm_client import OllamaClient, format_auto_reply


def _dialog_kind(dialog) -> str:
    if dialog.is_user:
        return "Личка"
    if dialog.is_group:
        return "Группа"
    if dialog.is_channel:
        return "Канал"
    return "Чат"


async def run_setup(
    tg: TelegramClient, cfg: AgentConfig, store: RamContextStore
) -> None:
    """Interactive console wizard to select allowed Telegram chats and project path(s)."""
    print("\n=== Настройка чатов Telegram и пути к проекту ===")
    dialogs = []
    async for d in tg.iter_dialogs(limit=40):
        dialogs.append(d)

    if not dialogs:
        print("Диалоги не найдены.")
        return

    print("Последние чаты:")
    for idx, d in enumerate(dialogs, start=1):
        mark = "*" if d.id in store.allowed_chats else " "
        print(f"  {idx:2d}. [{mark}] [{_dialog_kind(d)}] {d.name} (id={d.id})")

    raw_nums = input(
        "\nВведи номера чатов через запятую (откуда ждать вопросы, Enter = оставить текущие): "
    ).strip()
    if raw_nums:
        selected: dict[int, str] = {}
        for part in raw_nums.split(","):
            token = part.strip()
            if not token.isdigit():
                continue
            pos = int(token)
            if 1 <= pos <= len(dialogs):
                d = dialogs[pos - 1]
                selected[int(d.id)] = d.name or str(d.id)
        if selected:
            store.allowed_chats = selected
            print(f"Выбрано чатов: {len(selected)}")

    raw_proj = input(
        f"\nПуть к проекту по умолчанию [{store.work_dir}]: "
    ).strip()
    if raw_proj:
        candidate = Path(raw_proj).expanduser()
        if candidate.is_dir():
            store.work_dir = candidate
        else:
            print(f"Папка не найдена ({candidate}), оставляю {store.work_dir}")

    if store.allowed_chats:
        per_chat = input(
            "Задать отдельный путь к проекту для конкретных чатов? (y/N): "
        ).strip().lower()
        if per_chat in {"y", "yes", "д", "да"}:
            for cid, title in store.allowed_chats.items():
                current = store.chat_project_dirs.get(cid, store.work_dir)
                ans = input(f"  Проект для «{title}» [{current}]: ").strip()
                if ans:
                    p = Path(ans).expanduser()
                    if p.is_dir():
                        store.chat_project_dirs[cid] = p
                    else:
                        print(f"    Папка не найдена ({p}), оставляю по умолчанию.")

    store.refresh_work_summary()
    store.save_to_file(cfg.state_file)
    print(f"\nНастройки сохранены в {cfg.state_file}")


async def _disable_afk_and_notify(
    tg: TelegramClient,
    cfg: AgentConfig,
    store: RamContextStore,
    ollama: OllamaClient,
) -> bool:
    store.is_afk = False
    store.auto_afk_enabled = False
    unloaded = await asyncio.to_thread(ollama.unload_model)
    digest = store.pop_digest_text()
    store.save_to_file(cfg.state_file)
    if digest:
        await tg.send_message("me", digest)
    return unloaded


def register_handlers(
    tg: TelegramClient,
    cfg: AgentConfig,
    store: RamContextStore,
    ollama: OllamaClient,
) -> None:
    @tg.on(events.NewMessage(outgoing=True, pattern=r"^/afk(?:\s+(.*))?$"))
    async def on_afk(event) -> None:
        reason = (event.pattern_match.group(1) or "").strip() or "нет доступа ответить"
        store.is_afk = True
        store.auto_afk_enabled = False
        store.afk_reason = reason
        store.save_to_file(cfg.state_file)
        await event.edit(f"🤖 Автопилот включён ({reason}).")

    @tg.on(events.NewMessage(outgoing=True, pattern=r"^/back$"))
    async def on_back(event) -> None:
        unloaded = await _disable_afk_and_notify(tg, cfg, store, ollama)
        suffix = " Модель выгружена из VRAM." if unloaded else ""
        await event.edit(f"✅ Автопилот выключен.{suffix}")

    @tg.on(events.NewMessage(outgoing=True, pattern=r"^/project\s+(.+)$"))
    async def on_project(event) -> None:
        raw_path = event.pattern_match.group(1).strip()
        new_dir = Path(raw_path).expanduser()
        if not new_dir.is_dir():
            await event.edit(f"❌ Папка не найдена: `{new_dir}`")
            return
        store.work_dir = new_dir
        summary = store.refresh_work_summary(new_dir)
        store.save_to_file(cfg.state_file)
        await event.edit(f"📁 Проект обновлён: `{new_dir}` ({len(summary)} симв. в RAM)")

    @tg.on(events.NewMessage(outgoing=True, pattern=r"^/note(?:\s+(.*))?$"))
    async def on_note(event) -> None:
        note = (event.pattern_match.group(1) or "").strip()
        if note.lower() == "clear":
            store.project_notes = ""
            store.save_to_file(cfg.state_file)
            await event.edit("🗑 Заметка по проекту очищена.")
            return
        if not note:
            await event.edit(f"📝 Текущая заметка: {store.project_notes or 'пусто'}")
            return
        store.project_notes = note
        store.save_to_file(cfg.state_file)
        await event.edit(f"📝 Заметка сохранена в RAM: {note}")

    @tg.on(events.NewMessage(outgoing=True, pattern=r"^/autoafk(?:\s+(\d+))?$"))
    async def on_autoafk(event) -> None:
        val = event.pattern_match.group(1)
        if val is None:
            await event.edit(f"⏱ Авто-AFK: {cfg.auto_afk_minutes} мин. (0 = выкл)")
            return
        cfg.auto_afk_minutes = int(val)
        await event.edit(f"⏱ Авто-AFK установлен на {cfg.auto_afk_minutes} мин.")

    @tg.on(events.NewMessage(outgoing=True, pattern=r"^/status$"))
    async def on_status(event) -> None:
        chats = ", ".join(store.allowed_chats.values()) or "из ALLOWED_CHATS"
        mode = "CPU+RAM" if cfg.force_cpu else "GPU"
        afk_txt = f"ВКЛ ({store.afk_reason})" if store.is_afk else "ВЫКЛ"
        await event.edit(
            f"AFK: {afk_txt} | Авто-AFK: {cfg.auto_afk_minutes} мин.\n"
            f"Проект: `{store.work_dir}`\n"
            f"Заметка: {store.project_notes or 'нет'}\n"
            f"Чаты: {chats}\n"
            f"Режим LLM: {cfg.ollama_model} ({mode}, keep_alive={cfg.keep_alive}, num_ctx={cfg.num_ctx})"
        )

    @tg.on(events.NewMessage(outgoing=True))
    async def on_owner_activity(event) -> None:
        raw = (event.raw_text or "").strip()
        if raw.startswith(("/afk", "/back", "/project", "/note", "/autoafk", "/status")):
            return
        store.last_owner_activity = time.time()
        if store.is_afk and store.auto_afk_enabled:
            await _disable_afk_and_notify(tg, cfg, store, ollama)
            print("[auto-back] Зафиксирована активность владельца, AFK выключен.")

    @tg.on(events.NewMessage(incoming=True))
    async def on_incoming(event) -> None:
        if not store.is_afk:
            return
        text = (event.raw_text or "").strip()
        if not text:
            return
        chat_id = int(event.chat_id)
        if not store.is_chat_allowed(chat_id, cfg.allowed_chats):
            return

        if not is_question_or_project_message(text, is_group=bool(event.is_group)):
            return

        sender_key = f"tg:{chat_id}:{event.sender_id}"
        if not store.can_reply(sender_key, cfg.cooldown_sec):
            return

        sender = await event.get_sender()
        sender_name = getattr(sender, "first_name", None) or getattr(sender, "title", None) or str(event.sender_id)
        chat_label = store.allowed_chats.get(chat_id, str(chat_id))
        ctx = store.build_prompt_context(sender_key, chat_id=chat_id, query=text)

        print(f"[входящее] {chat_label} / {sender_name}: {text[:80]}")
        try:
            raw_reply, elapsed = await asyncio.to_thread(
                ollama.generate_reply, text, ctx, store.afk_reason
            )
        except Exception as exc:
            print(f"[ошибка Ollama: {exc}]")
            raw_reply = "Я уточню детали по проекту и вернусь с ответом, как только буду на связи."
            elapsed = 0.0

        reply_text = format_auto_reply(raw_reply, store.afk_reason)

        if cfg.dry_run:
            print(f"[DRY_RUN | {elapsed}с] ответ в «{chat_label}»:\n{reply_text}")
            return

        await asyncio.sleep(2)
        await event.reply(reply_text)
        store.record_reply(sender_key, raw_reply or reply_text)
        store.add_digest_entry(chat_label, sender_name, text, raw_reply or reply_text)
        store.save_to_file(cfg.state_file)
        print(f"[отправлено | {elapsed}с] в «{chat_label}»: {reply_text}")


async def _auto_afk_loop(cfg: AgentConfig, store: RamContextStore) -> None:
    while True:
        await asyncio.sleep(30)
        if cfg.auto_afk_minutes <= 0 or store.is_afk:
            continue
        idle_sec = time.time() - store.last_owner_activity
        if idle_sec >= cfg.auto_afk_minutes * 60:
            store.is_afk = True
            store.auto_afk_enabled = True
            store.afk_reason = "сейчас нет доступа ответить"
            store.save_to_file(cfg.state_file)
            print(f"[auto-afk] Включён автоматически после {cfg.auto_afk_minutes} мин. простоя.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Telegram AFK Agent (Telethon + Ollama)")
    parser.add_argument("--setup", action="store_true", help="Выбрать чаты и путь к проекту")
    parser.add_argument("--project", type=str, help="Указать путь к проекту при запуске")
    parser.add_argument("--dry-run", action="store_true", help="Не отправлять ответы, только печатать в консоль")
    return parser.parse_args()


async def async_main() -> int:
    args = parse_args()
    cfg = AgentConfig.from_env()
    if args.dry_run:
        cfg.dry_run = True

    if not cfg.tg_api_id or not cfg.tg_api_hash:
        print(
            "Не заданы TG_API_ID и TG_API_HASH.\n"
            "1. Получи их на https://my.telegram.org (API development tools).\n"
            "2. Скопируй .env.example в .env и впиши TG_API_ID и TG_API_HASH."
        )
        return 1

    store = RamContextStore(work_dir=cfg.work_dir, max_context_chars=cfg.max_context_chars)
    store.load_from_file(cfg.state_file)

    if args.project:
        p = Path(args.project).expanduser()
        if not p.is_dir():
            print(f"Папка проекта не найдена: {p}")
            return 1
        store.work_dir = p

    store.refresh_work_summary()
    ollama = OllamaClient(cfg)
    tg = TelegramClient(str(cfg.tg_session_path), cfg.tg_api_id, cfg.tg_api_hash)

    await tg.start()
    auto_task: asyncio.Task | None = None
    try:
        if args.setup or (not store.allowed_chats and not cfg.allowed_chats):
            await run_setup(tg, cfg, store)
            if args.setup:
                return 0

        register_handlers(tg, cfg, store, ollama)
        auto_task = asyncio.create_task(_auto_afk_loop(cfg, store))
        print("=== Telegram AFK-агент запущен ===")
        print(f"Проект: {store.work_dir}")
        print(f"Чаты: {list(store.allowed_chats.values()) or list(cfg.allowed_chats)}")
        print(f"Режим: {'DRY_RUN (без отправки) | ' if cfg.dry_run else ''}keep_alive={cfg.keep_alive}, force_cpu={cfg.force_cpu}, auto_afk={cfg.auto_afk_minutes}м")
        print("Управление в Telegram (например, в Избранном): /afk <причина>, /back, /project <путь>, /note <текст>, /autoafk <мин>, /status")
        await tg.run_until_disconnected()
    finally:
        if auto_task is not None:
            auto_task.cancel()
        ollama.unload_model()
        store.save_to_file(cfg.state_file)
        await tg.disconnect()
    return 0


def main() -> int:
    try:
        return asyncio.run(async_main())
    except KeyboardInterrupt:
        print("\nОстановлено пользователем.")
        return 0


if __name__ == "__main__":
    sys.exit(main())
