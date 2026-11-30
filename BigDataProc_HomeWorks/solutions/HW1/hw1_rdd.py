# %% [markdown]
# # ДЗ 1. Spark RDD API
#
# **Выполнил студент группы ИУ6-54Б Гайсин М.В.**
#
# Расстояния вычисляются формулой гаверсинуса, а рейтинги и сходство фильмов
# агрегируются стандартными операциями RDD.

# %%
import csv
import json
import math
import os
import shutil
import sys
from pathlib import Path

def find_script_dir(script_name):
    if "__file__" in globals():
        return Path(__file__).resolve().parent
    cwd = Path.cwd().resolve()
    for base in (cwd, *cwd.parents):
        for candidate in (
            base,
            base / "solutions" / "HW1",
            base / "BigDataProc_HomeWorks" / "solutions" / "HW1",
        ):
            if (candidate / script_name).is_file():
                return candidate
    raise FileNotFoundError(f"Could not locate {script_name} from {cwd}")


SCRIPT_DIR = find_script_dir("hw1_rdd.py")
sys.path.insert(0, str(SCRIPT_DIR.parent / "common"))
from spark_env import DATASETS, HW_REPO, PRACTICE, file_uri, get_spark

spark = get_spark("hw1-rdd", master="local[4]", driver_memory="4g")
sc = spark.sparkContext

PLACES_PATH = file_uri(HW_REPO / "spark" / "data" / "places.csv")
REVIEWS_PATH = file_uri(DATASETS / "amazon" / "reviews_Electronics_5.json.gz")
META_PATH = file_uri(DATASETS / "amazon" / "meta_Electronics.json.gz")
ML_DIR = PRACTICE / "spark" / "data" / "movie-recommendation-data" / "ml-latest-small"
RATINGS_PATH = file_uri(ML_DIR / "ratings.csv")
MOVIES_PATH = file_uri(ML_DIR / "movies.csv")
OUTPUT_DIR = str(SCRIPT_DIR / "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

# %% [markdown]
# ## Задание 1
# Расстояния до заведений общепита.

# %%
COLUMNS = ["ID", "Name", "global_id", "IsNetObject", "OperatingCompany", "TypeObject",
           "AdmArea", "District", "Address", "PublicPhone", "SeatsCount",
           "SocialPrivileges", "Longitude_WGS84", "Latitude_WGS84", "geoData"]
IDX = {name: i for i, name in enumerate(COLUMNS)}

def parse_places(lines):
    for row in csv.reader(lines):
        try:
            yield (int(row[IDX["ID"]]), row[IDX["Name"]],
                   float(row[IDX["Latitude_WGS84"]]),
                   float(row[IDX["Longitude_WGS84"]]))
        except (ValueError, IndexError):
            continue

places = sc.textFile(PLACES_PATH).mapPartitions(parse_places).cache()
places_count = places.count()
print("Заведений:", places_count)

EARTH_RADIUS_KM = 6371.0

def haversine(lat1, lng1, lat2, lng2):
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    d_phi = phi2 - phi1
    d_lng = math.radians(lng2 - lng1)
    a = (math.sin(d_phi / 2) ** 2
         + math.cos(phi1) * math.cos(phi2) * math.sin(d_lng / 2) ** 2)
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(min(1.0, max(0.0, a))))

point = sc.broadcast((55.751244, 37.618423))
to_point = places.map(lambda p: (
    p[0], p[1], haversine(point.value[0], point.value[1], p[2], p[3])
)).cache()

print("Первые 10 расстояний до заданной точки")
for place_id, name, distance in to_point.take(10):
    print(place_id, name, round(distance, 3))

indexed_places = places.zipWithIndex().cache()
places_broadcast = sc.broadcast(indexed_places.collect())

def place_pairs(partition):
    values = places_broadcast.value
    for p1, index in partition:
        for p2, p2_index in values[index + 1:]:
            if p1[0] == p2[0]:
                continue
            yield (p1[0], p1[1], p2[0], p2[1],
                   haversine(p1[2], p1[3], p2[2], p2[3]))

pairs = indexed_places.mapPartitions(place_pairs)
print("Пар заведений:", pairs.count())
print("Первые 10 пар")
for id1, name1, id2, name2, distance in pairs.take(10):
    print(id1, name1, id2, name2, round(distance, 3))

print("10 ближайших заведений до заданной точки")
for place_id, name, distance in to_point.takeOrdered(10, key=lambda x: x[2]):
    print(place_id, name, round(distance, 3))

print("10 отдаленных заведений от заданной точки")
for place_id, name, distance in to_point.takeOrdered(10, key=lambda x: -x[2]):
    print(place_id, name, round(distance, 3))

# %% [markdown]
# ## Задание 2
# Средний рейтинг товаров Amazon.

# %%
def parse_review(line):
    try:
        row = json.loads(line)
        return row["asin"], float(row["overall"])
    except (json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None

reviews = sc.textFile(REVIEWS_PATH).map(parse_review).filter(lambda x: x is not None)
product_stats = reviews.mapValues(lambda rating: (rating, 1)).reduceByKey(
    lambda a, b: (a[0] + b[0], a[1] + b[1])
)
product_ratings = product_stats.mapValues(lambda value: value[0] / value[1])

average_rating = product_ratings.values().mean()
print("Средний рейтинг товаров:", round(average_rating, 6))

def parse_meta(line):
    try:
        row = eval(line, {"__builtins__": {}}, {})
        return row.get("asin"), row.get("title")
    except Exception:
        return None, None

meta = sc.textFile(META_PATH).map(parse_meta).filter(lambda x: x[0] is not None)
named_ratings = product_stats.join(meta).map(
    lambda x: (
        x[0],
        x[1][1],
        float(x[1][0][0] / x[1][0][1]),
        int(x[1][0][1]),
    )
)

print("Первые 10 товаров с названием и средним рейтингом")
for asin, title, rating, review_count in named_ratings.take(10):
    print(asin, title, round(rating, 4))

low_rated = named_ratings.filter(lambda x: x[2] < 3)

print("10 товаров с наименьшим рейтингом")
for asin, title, rating, count in low_rated.takeOrdered(10, key=lambda x: (x[2], -x[3])):
    print(asin, title, round(rating, 4), count)

LOW_RATED_DIR = os.path.join(OUTPUT_DIR, "amazon_low_rated")
shutil.rmtree(LOW_RATED_DIR, ignore_errors=True)
low_rated.map(lambda x: json.dumps({
    "asin": x[0], "title": x[1], "average_rating": x[2], "review_count": x[3]
}, ensure_ascii=False)).saveAsTextFile(file_uri(LOW_RATED_DIR))
print("Сохранено:", LOW_RATED_DIR)

# %% [markdown]
# ## Задание 3
# Косинусное сходство рейтингов фильмов.

# %%
def parse_ratings(line):
    row = csv.reader([line]).__next__()
    if row[0] == "userId":
        return None
    return int(row[1]), int(row[0]), float(row[2])

ratings = sc.textFile(RATINGS_PATH).map(parse_ratings).filter(lambda x: x is not None)

def parse_movies(line):
    row = csv.reader([line]).__next__()
    if row[0] == "movieId":
        return None
    return int(row[0]), row[1]

movies = sc.textFile(MOVIES_PATH).map(parse_movies).filter(lambda x: x is not None)

target_ratings = ratings.filter(lambda x: x[0] == 589).map(
    lambda x: (x[1], x[2])
).cache()
target_norm = math.sqrt(target_ratings.values().map(lambda rating: rating ** 2).sum())
if target_norm == 0:
    raise ValueError("Movie 589 has no ratings; cosine similarity cannot be computed.")

other_ratings = ratings.filter(lambda x: x[0] != 589).map(
    lambda x: (x[1], (x[0], x[2]))
)
dot_products = other_ratings.join(target_ratings).map(
    lambda x: (x[1][0][0], x[1][0][1] * x[1][1])
).reduceByKey(lambda a, b: a + b)
other_norms = ratings.filter(lambda x: x[0] != 589).map(
    lambda x: (x[0], x[2] ** 2)
).reduceByKey(lambda a, b: a + b).mapValues(math.sqrt)

target_items = dot_products.join(other_norms).map(
    lambda x: (x[0], x[1][0] / (target_norm * x[1][1]))
)
target_named = target_items.join(movies).map(
    lambda x: (x[0], x[1][1], x[1][0])
)

print("10 наиболее похожих на фильм 589")
for movie_id, title, similarity in target_named.takeOrdered(10, key=lambda x: -x[2]):
    print(movie_id, title, round(similarity, 6))

spark.stop()
