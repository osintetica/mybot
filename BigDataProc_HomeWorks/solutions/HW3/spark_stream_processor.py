"""Spark Structured Streaming consumer and HW3 aggregations.

Выполнил студент группы ИУ6-54Б Гайсин М.В.
"""

import os, re, sys, time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR.parent / "common"))
from spark_env import get_spark

from pyspark.sql import functions as F, types as T

BOOTSTRAP = os.environ.get("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC = os.environ.get("TELEGRAM_TOPIC", "telegram_messages")
OUTPUT_DIR = str(SCRIPT_DIR / "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)
duration_minutes = int(os.environ.get("STREAM_DURATION_MINUTES", "30"))
if duration_minutes < 30:
    raise ValueError("STREAM_DURATION_MINUTES must be at least 30 to satisfy the assignment.")

schema = T.StructType([
    T.StructField("channel_id", T.LongType()),
    T.StructField("channel_name", T.StringType()),
    T.StructField("username", T.StringType()),
    T.StructField("text", T.StringType()),
    T.StructField("event_time", T.StringType()),
])

import pyspark

spark = get_spark(
    "hw3-telegram-streaming",
    packages=[f"org.apache.spark:spark-sql-kafka-0-10_2.13:{pyspark.__version__}"],
)

raw = (spark.readStream.format("kafka")
       .option("kafka.bootstrap.servers", BOOTSTRAP)
       .option("subscribe", TOPIC)
       .option("startingOffsets", "earliest")
       .load())

messages = (raw.select(F.from_json(F.col("value").cast("string"), schema).alias("m"))
            .select("m.*")
            .withColumn("ts", F.to_timestamp("event_time")))

# Задание 1: количество сообщений каждого пользователя за окна 1 мин и 10 мин.
counts_1m = (messages.withWatermark("ts", "2 minutes")
             .groupBy(F.window("ts", "1 minute", "30 seconds"), "username")
             .count().orderBy(F.desc("count")))
counts_10m = (messages.withWatermark("ts", "12 minutes")
              .groupBy(F.window("ts", "10 minutes", "30 seconds"), "username")
              .count().orderBy(F.desc("count")))

q1 = counts_1m.writeStream.outputMode("complete").format("console").option("truncate", False).start()
q2 = counts_10m.writeStream.outputMode("complete").format("console").option("truncate", False).start()

def normalize_proper(word):
    word = word.strip(".,;:!?-()[]{}\"'«»")
    if not re.fullmatch(r"[А-ЯЁа-яё]+", word):
        return None
    if word and word[0].islower():
        return None
    word = re.sub(r"[аеёиоуыэюяй]+$", "", word)
    return word or None

cumulative = {}
channel_cumulative = {}
batch_count = 0

def process_names(batch_df, batch_id):
    global batch_count
    rows = batch_df.select("channel_name", "text").collect()
    for channel, text in rows:
        if not text:
            continue
        if channel not in channel_cumulative:
            channel_cumulative[channel] = {}
        for word in re.findall(r"[А-ЯЁа-яёA-Za-z]+", text):
            normalized = normalize_proper(word)
            if normalized:
                cumulative[normalized] = cumulative.get(normalized, 0) + 1
                channel_cumulative[channel][normalized] = channel_cumulative[channel].get(normalized, 0) + 1

    batch_count += 1
    stamp = datetime.now().strftime("%Y%m%d_%H%M")
    if batch_count:
        global_path = os.path.join(OUTPUT_DIR, f"names_{stamp}.txt")
        with open(global_path, "w", encoding="utf-8") as f:
            for word, count in sorted(cumulative.items(), key=lambda x: (-x[1], x[0])):
                f.write(f"{word}, {count}\n")

        channel_path = os.path.join(OUTPUT_DIR, f"names_by_channel_{stamp}.txt")
        with open(channel_path, "w", encoding="utf-8") as f:
            for channel, d in sorted(channel_cumulative.items(), key=lambda x: str(x[0])):
                f.write(f"[{channel}]\n")
                for word, count in sorted(d.items(), key=lambda x: (-x[1], x[0])):
                    f.write(f"{word}, {count}\n")

    print("Top 10 имен:")
    for word, count in sorted(cumulative.items(), key=lambda x: (-x[1], x[0]))[:10]:
        print(word, count)
names_query = (messages.select("channel_name", "text")
               .writeStream
               .outputMode("append")
               .foreachBatch(process_names)
               .trigger(processingTime="1 minute")
               .start())

queries = (q1, q2, names_query)

try:
    deadline = time.monotonic() + duration_minutes * 60
    while time.monotonic() < deadline and all(q.isActive for q in queries):
        spark.streams.awaitAnyTermination(timeout=1000)
except KeyboardInterrupt:
    print("Получен сигнал остановки; сохраняю итоговые счётчики.")
finally:
    for query in queries:
        if query.isActive:
            query.stop()
    spark.stop()

print("Top 10 имен:")
for word, count in sorted(cumulative.items(), key=lambda x: (-x[1], x[0]))[:10]:
    print(word, count)
