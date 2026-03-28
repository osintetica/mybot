"""
Бот с FSM: собирает имя/фамилию/username → записывает в БД.
Все дальнейшие сообщения озвучивает через OpenAI TTS.

Установка: pip install aiogram aiosqlite openai
"""
import asyncio
import logging
import os
import aiosqlite
from openai import AsyncOpenAI
from aiogram import Bot, Dispatcher, Router, F
from aiogram.types import Message, BufferedInputFile
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.fsm.storage.memory import MemoryStorage
from dotenv import load_dotenv
import os
load_dotenv()

# ── конфиг ────────────────────────────────────────────────────────────────────

BOT_TOKEN   = os.getenv("TELEGRAM_BOT_TOKEN")
OPENAI_KEY  = os.getenv("OPENAI_API_KEY")
DB_PATH     = os.getenv("DB_PATH", "users.db")

# Голоса OpenAI TTS: alloy, echo, fable, onyx, nova, shimmer
TTS_VOICE   = "alloy"
# Модели: tts-1 (быстрее, дешевле) / tts-1-hd (лучше качество)
TTS_MODEL   = "tts-1"

logging.basicConfig(level=logging.INFO)

# ── инициализация ─────────────────────────────────────────────────────────────

bot           = Bot(token=BOT_TOKEN)
dp            = Dispatcher(storage=MemoryStorage())
router        = Router()
openai_client = AsyncOpenAI(api_key=OPENAI_KEY)
dp.include_router(router)

# ── FSM-состояния ─────────────────────────────────────────────────────────────

class Registration(StatesGroup):
    waiting_first_name = State()
    waiting_last_name  = State()

# ── база данных ───────────────────────────────────────────────────────────────

async def init_db() -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id    INTEGER PRIMARY KEY,
                username   TEXT,
                first_name TEXT,
                last_name  TEXT
            )
        """)
        await db.commit()


async def save_user(user_id: int, username: str, first_name: str, last_name: str) -> None:
    async with aiosqlite.connect(DB_PATH) as db:
        await db.execute("""
            INSERT INTO users (user_id, username, first_name, last_name)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(user_id) DO UPDATE
            SET username=excluded.username,
                first_name=excluded.first_name,
                last_name=excluded.last_name
        """, (user_id, username, first_name, last_name))
        await db.commit()


async def is_registered(user_id: int) -> bool:
    async with aiosqlite.connect(DB_PATH) as db:
        cursor = await db.execute(
            "SELECT 1 FROM users WHERE user_id = ?", (user_id,)
        )
        return await cursor.fetchone() is not None

# ── TTS ───────────────────────────────────────────────────────────────────────

async def text_to_voice(text: str) -> bytes:
    """Конвертируем текст в MP3 через OpenAI TTS. Возвращаем байты."""
    response = await openai_client.audio.speech.create(
        model=TTS_MODEL,
        voice=TTS_VOICE,
        input=text,
        response_format="mp3"
    )
    return response.content  # готовые байты MP3

# ── FSM: регистрация ──────────────────────────────────────────────────────────

@router.message(Command("start"))
async def cmd_start(m: Message, state: FSMContext):
    if await is_registered(m.from_user.id):
        await m.answer(
            "Вы уже зарегистрированы!\n"
            "Напишите любое сообщение — я его озвучу 🔊"
        )
        return

    await m.answer("Привет! Давайте познакомимся.\n\nВведите ваше имя:")
    await state.set_state(Registration.waiting_first_name)


@router.message(Registration.waiting_first_name)
async def on_first_name(m: Message, state: FSMContext):
    await state.update_data(first_name=m.text)
    await m.answer("Отлично! Теперь введите фамилию:")
    await state.set_state(Registration.waiting_last_name)
@router.message(Registration.waiting_last_name)
async def on_last_name(m: Message, state: FSMContext):
    data       = await state.get_data()
    first_name = data["first_name"]
    last_name  = m.text
    username   = m.from_user.username or ""

    await save_user(m.from_user.id, username, first_name, last_name)
    await state.clear()  # сбрасываем FSM — регистрация завершена

    await m.answer(
        f"✅ Записал:\n"
        f"Имя: {first_name}\n"
        f"Фамилия: {last_name}\n"
        f"Username: @{username or 'не задан'}\n\n"
        "Теперь пишите любые сообщения — я буду их озвучивать 🔊"
    )

# ── TTS: озвучка сообщений ────────────────────────────────────────────────────

@router.message(F.text)
async def on_text(m: Message):
    if not await is_registered(m.from_user.id):
        await m.answer("Сначала пройдите регистрацию — /start")
        return

    voice_bytes = await text_to_voice(m.text)

    await m.answer_voice(
        voice=BufferedInputFile(voice_bytes, filename="voice.mp3")
    )

# ── запуск ────────────────────────────────────────────────────────────────────

async def main():
    await init_db()
    await dp.start_polling(bot)

asyncio.run(main())