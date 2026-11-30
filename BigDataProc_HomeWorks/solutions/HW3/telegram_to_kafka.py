"""Telegram-to-Kafka producer for HW3.

Выполнил студент группы ИУ6-54Б Гайсин М.В.
"""

import asyncio
import json
import os
import sys
from pathlib import Path

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", line_buffering=True)

from kafka import KafkaProducer
from telethon import TelegramClient, events
from telethon.tl.functions.channels import JoinChannelRequest

SCRIPT_DIR = Path(__file__).resolve().parent
CHANNELS_FILE = SCRIPT_DIR.parents[1] / "Ссылки на каналы для ДЗ №3" / "Ссылки.txt"
CHANNELS = [
    line.strip() for line in CHANNELS_FILE.read_text(encoding="utf-8-sig").splitlines()
    if line.strip()
]
SESSION_DIR = Path.home() / ".bigdata-homework"
SESSION_DIR.mkdir(parents=True, exist_ok=True)

try:
    API_ID = int(os.environ["TELEGRAM_API_ID"])
    API_HASH = os.environ["TELEGRAM_API_HASH"]
except (KeyError, ValueError) as exc:
    raise SystemExit("Set TELEGRAM_API_ID and TELEGRAM_API_HASH before starting the producer.") from exc
KAFKA_BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC = os.environ.get("TELEGRAM_TOPIC", "telegram_messages")

client = TelegramClient(str(SESSION_DIR / "telegram_hw3"), API_ID, API_HASH)
producer = KafkaProducer(
    bootstrap_servers=KAFKA_BOOTSTRAP,
    value_serializer=lambda v: json.dumps(v, ensure_ascii=False).encode("utf-8"),
)

async def send_message(event):
    sender = await event.get_sender()
    entity = await event.get_chat()
    username = getattr(sender, "username", None) or getattr(sender, "first_name", "unknown")
    channel_name = getattr(entity, "title", None) or getattr(entity, "username", "unknown")
    producer.send(TOPIC, {
        "channel_id": getattr(entity, "id", None),
        "channel_name": channel_name,
        "username": username,
        "text": event.raw_text or "",
        "event_time": event.date.isoformat(),
    })

async def main():
    await client.start()
    try:
        entities = []
        for channel in CHANNELS:
            try:
                entity = await client.get_entity(channel)
            except Exception as exc:
                print("Channel lookup failed:", channel, exc)
                continue
            entities.append(entity)
            try:
                await client(JoinChannelRequest(entity))
            except Exception as exc:
                print("Join warning:", channel, exc)
        if not entities:
            raise RuntimeError("No Telegram channels could be resolved; check the channel links and account access.")

        client.add_event_handler(send_message, events.NewMessage(chats=entities))
        print(f"Listening to {len(entities)} channels; new messages are sent to Kafka.")
        await client.run_until_disconnected()
    finally:
        try:
            producer.flush()
        finally:
            producer.close()
            await client.disconnect()

if __name__ == "__main__":
    asyncio.run(main())
