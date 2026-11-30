# %% [markdown]
# # ДЗ 2. Анализ поездок Citibike через Spark DataFrame API
#
# **Выполнил студент группы ИУ6-54Б Гайсин М.В.**
#
# Входные данные за апрель 2026 и границы районов NYC из NYC NTA 2020.
# Поездки агрегируются по станциям и календарным дням; точки станций сопоставляются
# с полигонами районов, а расстояния рассчитываются встроенными функциями Spark SQL.

# %%
import os, sys, glob, json
from pathlib import Path

def find_script_dir(script_name):
    if "__file__" in globals():
        return Path(__file__).resolve().parent
    cwd = Path.cwd().resolve()
    for base in (cwd, *cwd.parents):
        for candidate in (
            base,
            base / "solutions" / "HW2",
            base / "BigDataProc_HomeWorks" / "solutions" / "HW2",
        ):
            if (candidate / script_name).is_file():
                return candidate
    raise FileNotFoundError(f"Could not locate {script_name} from {cwd}")


SCRIPT_DIR = find_script_dir("hw2_dataframe.py")
sys.path.insert(0, str(SCRIPT_DIR.parent / "common"))
from spark_env import get_spark, HW_REPO

spark = get_spark("hw2-citibike", driver_memory="4g")
sc = spark.sparkContext

from pyspark.sql import functions as F, types as T

DATA_DIR = HW_REPO / "Данные для ДЗ №2"
GEOJSON_PATH = HW_REPO.parent / "datasets" / "nyc" / "nyc_nta_2020.geojson"
OUTPUT_DIR = SCRIPT_DIR / "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# %% [markdown]
# ## Загрузка и нормализация поездок

# %%
csv_files = sorted(str(p) for p in DATA_DIR.glob("*.csv"))
trips = (spark.read.option("header", True).option("inferSchema", True)
         .csv([os.path.abspath(p) for p in csv_files])
         .withColumn("started_at", F.to_timestamp("started_at"))
         .withColumn("ended_at", F.to_timestamp("ended_at"))
         .withColumn("start_lat", F.col("start_lat").cast("double"))
         .withColumn("start_lng", F.col("start_lng").cast("double"))
         .withColumn("end_lat", F.col("end_lat").cast("double"))
         .withColumn("end_lng", F.col("end_lng").cast("double"))
         .cache())

print("Файлов:", len(csv_files))
print("Поездок:", trips.count())
trips.select("ride_id", "started_at", "start_station_name", "end_station_name",
             "start_lat", "start_lng", "end_lat", "end_lng").show(5, False)

# %% [markdown]
# ## Задача 1. Станции и картограмма кварталов
#
# Для каждой станции считаются начала и завершения поездок. По координатам
# станция относится к району, после чего строится картограмма суммарных поездок.

# %%
start_counts = (trips.groupBy("start_station_id", "start_station_name", "start_lat", "start_lng")
                .agg(F.count("*").alias("started"))
                .withColumnRenamed("start_station_id", "station_id")
                .withColumnRenamed("start_station_name", "station_name")
                .withColumnRenamed("start_lat", "lat")
                .withColumnRenamed("start_lng", "lng"))
end_counts = (trips.groupBy("end_station_id", "end_station_name", "end_lat", "end_lng")
              .agg(F.count("*").alias("ended"))
              .withColumnRenamed("end_station_id", "station_id")
              .withColumnRenamed("end_station_name", "station_name")
              .withColumnRenamed("end_lat", "lat")
              .withColumnRenamed("end_lng", "lng"))

stations = (start_counts.select("station_id", "station_name", "lat", "lng", "started")
            .join(end_counts.select(
                "station_id",
                F.col("station_name").alias("end_station_name"),
                F.col("lat").alias("end_lat"),
                F.col("lng").alias("end_lng"),
                "ended",
            ), "station_id", "full")
            .withColumn("station_name", F.coalesce("station_name", "end_station_name"))
            .withColumn("lat", F.coalesce("lat", "end_lat"))
            .withColumn("lng", F.coalesce("lng", "end_lng"))
            .na.fill({"started": 0, "ended": 0})
            .select("station_id", "station_name", "lat", "lng", "started", "ended"))
stations = stations.withColumn("total", F.col("started") + F.col("ended"))
stations.orderBy(F.desc("total")).show(20, False)

# %%
with open(GEOJSON_PATH, "r", encoding="utf-8") as f:
    geo = json.load(f)
from shapely.geometry import shape, Point

zones = []
for feature in geo["features"]:
    prop = feature["properties"]
    zones.append((prop["nta2020"], prop.get("ntaname", prop["nta2020"]), shape(feature["geometry"])))
zones_b = sc.broadcast(zones)

@F.udf(returnType=T.StringType())
def zone_id(lat, lng):
    if lat is None or lng is None:
        return None
    p = Point(float(lng), float(lat))
    for z_id, z_name, polygon in zones_b.value:
        if polygon.covers(p):
            return z_id
    return None

stations_zones = stations.withColumn("zone_id", zone_id(F.col("lat"), F.col("lng")))
station_zone_totals = (stations_zones.where(F.col("zone_id").isNotNull())
                       .groupBy("zone_id")
                       .agg(F.sum("started").alias("started"),
                            F.sum("ended").alias("ended"),
                            F.sum("total").alias("total_trips")))
zone_rows = station_zone_totals.orderBy(F.desc("total_trips")).collect()
print("Районов со станциями:", len(zone_rows))
for r in zone_rows[:20]:
    print(r["zone_id"], r["started"], r["ended"], r["total_trips"])

# %%
import pandas as pd
import folium

zone_data = pd.DataFrame([r.asDict() for r in zone_rows])
if not zone_data.empty:
    m = folium.Map(location=[40.7128, -74.0060], zoom_start=11, tiles="OpenStreetMap")
    folium.Choropleth(
        geo_data=geo,
        data=zone_data,
        columns=["zone_id", "total_trips"],
        key_on="feature.properties.nta2020",
        fill_color="YlOrRd",
        fill_opacity=0.75,
        line_opacity=0.25,
        legend_name="Общее число поездок по NTA",
    ).add_to(m)
    map_path = str(OUTPUT_DIR / "hw2_choropleth.html")
    m.save(map_path)
    print("Карта сохранена:", map_path)

# %% [markdown]
# ## Задача 2. Расстояния поездок
#
# Поездки с отсутствующими координатами или совпадающими точками исключаются.
# Гаверсинус вычисляется векторно встроенными функциями DataFrame, без Python UDF.

# %%
trips_distance = (trips
                  .where(F.col("start_lat").isNotNull() & F.col("start_lng").isNotNull()
                         & F.col("end_lat").isNotNull() & F.col("end_lng").isNotNull())
                  .withColumn("same_point",
                              (F.abs(F.col("start_lat") - F.col("end_lat")) < F.lit(1e-9))
                              & (F.abs(F.col("start_lng") - F.col("end_lng")) < F.lit(1e-9)))
                  .where(~F.col("same_point")))

earth_radius_m = 6371000.0
lat1 = F.radians(F.col("start_lat"))
lat2 = F.radians(F.col("end_lat"))
delta_lat = F.radians(F.col("end_lat") - F.col("start_lat"))
delta_lng = F.radians(F.col("end_lng") - F.col("start_lng"))
haversine_a = (
    F.pow(F.sin(delta_lat / F.lit(2.0)), 2)
    + F.cos(lat1) * F.cos(lat2) * F.pow(F.sin(delta_lng / F.lit(2.0)), 2)
)
with_distance = trips_distance.withColumn(
    "distance_m",
    F.lit(2.0 * earth_radius_m)
    * F.asin(F.sqrt(F.least(F.lit(1.0), F.greatest(F.lit(0.0), haversine_a)))),
)

stats = with_distance.select(
    F.max("distance_m").alias("maximum_m"),
    F.avg("distance_m").alias("mean_m"),
    F.stddev_samp("distance_m").alias("stddev_m"),
    F.expr("percentile(distance_m, 0.5)").alias("median_m")
).first()
print("Максимум, м:", round(stats["maximum_m"], 2))
print("Среднее, м:", round(stats["mean_m"], 2))
print("Стандартное отклонение, м:", round(stats["stddev_m"], 2))
print("Медиана, м:", round(stats["median_m"], 2))

# %% [markdown]
# ## Задача 3. Средние начала/завершения по временным диапазонам
#
# Средние нормируются на все наблюдавшиеся дни (включая дни без поездок конкретной
# станции); для среды и воскресенья отдельно учитывается число дат каждого дня недели.

# %%
start_days = trips.select(F.to_date("started_at").alias("day")).distinct().count()
end_days = trips.select(F.to_date("ended_at").alias("day")).distinct().count()
print("Дней наблюдения:", start_days)

# Средние количества начал и завершений по каждой станции за день наблюдения.
started_by_day = (trips.groupBy(F.to_date("started_at").alias("day"), "start_station_id")
                  .agg(F.count("*").alias("started"))
                  .withColumnRenamed("start_station_id", "station_id"))
ended_by_day = (trips.groupBy(F.to_date("ended_at").alias("day"), "end_station_id")
                .agg(F.count("*").alias("ended"))
                .withColumnRenamed("end_station_id", "station_id"))

daily_station_counts = (started_by_day.groupBy("station_id")
                        .agg((F.sum("started") / F.lit(max(1, start_days))).alias("avg_started_per_day")))
daily_ended_counts = (ended_by_day.groupBy("station_id")
                      .agg((F.sum("ended") / F.lit(max(1, end_days))).alias("avg_ended_per_day")))
daily_station_stats = (daily_station_counts.join(daily_ended_counts, "station_id", "full")
                       .fillna(0))
print("Среднее число поездок по станциям за день")
daily_station_stats.orderBy("station_id").show(30, False)

ranges = [
    ("night", F.lit(0), F.lit(5)),
    ("morning", F.lit(6), F.lit(11)),
    ("day", F.lit(12), F.lit(17)),
    ("evening", F.lit(18), F.lit(23)),
]

# Divide each period total by all observed dates, including dates with no activity in that period.
period_frames = []
for name, h1, h2 in ranges:
    s = (trips.where((F.hour("started_at") >= h1) & (F.hour("started_at") <= h2))
         .groupBy("start_station_id").agg(F.count("*").alias("started"))
         .withColumnRenamed("start_station_id", "station_id"))
    e = (trips.where((F.hour("ended_at") >= h1) & (F.hour("ended_at") <= h2))
         .groupBy("end_station_id").agg(F.count("*").alias("ended"))
         .withColumnRenamed("end_station_id", "station_id"))
    joined = s.join(e, "station_id", "full")
    joined = joined.withColumn(
        "started", F.coalesce("started", F.lit(0)).cast("double") / F.lit(max(1, start_days))
    ).withColumn(
        "ended", F.coalesce("ended", F.lit(0)).cast("double") / F.lit(max(1, end_days))
    )
    period_frames.append(joined.withColumn("period", F.lit(name)))

period_stats = period_frames[0]
for frame in period_frames[1:]:
    period_stats = period_stats.unionByName(frame)
period_stats = period_stats.orderBy("station_id", "period")
period_stats.show(30, False)

# Средние для среды и воскресенья по всем временным диапазонам.
weekday_frames = []
for weekday_name, weekday_num in (("wednesday", 4), ("sunday", 1)):
    start_weekday_dates = (trips.where(F.dayofweek("started_at") == weekday_num)
                           .select(F.to_date("started_at").alias("day")).distinct().count())
    end_weekday_dates = (trips.where(F.dayofweek("ended_at") == weekday_num)
                         .select(F.to_date("ended_at").alias("day")).distinct().count())
    for name, h1, h2 in ranges:
        s = (trips.where((F.dayofweek("started_at") == weekday_num) & (F.hour("started_at") >= h1) & (F.hour("started_at") <= h2))
             .groupBy("start_station_id").agg(F.count("*").alias("started"))
             .withColumnRenamed("start_station_id", "station_id"))
        e = (trips.where((F.dayofweek("ended_at") == weekday_num) & (F.hour("ended_at") >= h1) & (F.hour("ended_at") <= h2))
             .groupBy("end_station_id").agg(F.count("*").alias("ended"))
             .withColumnRenamed("end_station_id", "station_id"))
        joined = s.join(e, "station_id", "full")
        joined = joined.withColumn("started", F.coalesce("started", F.lit(0)).cast("double") / F.lit(max(1, start_weekday_dates)))
        joined = joined.withColumn("ended", F.coalesce("ended", F.lit(0)).cast("double") / F.lit(max(1, end_weekday_dates)))
        joined = (joined.withColumn("weekday", F.lit(weekday_name)).withColumn("period", F.lit(name)))
        weekday_frames.append(joined)

weekday_stats = weekday_frames[0]
for frame in weekday_frames[1:]:
    weekday_stats = weekday_stats.unionByName(frame)
weekday_stats.show(40, False)

# HeatMapWithTime для среды и воскресенья.
from folium.plugins import HeatMapWithTime

heat_frames = []
for weekday_name, weekday_num in (("wednesday", 4), ("sunday", 1)):
    w = weekday_stats.where(F.col("weekday") == weekday_name).join(
        stations_zones.select("station_id", "lat", "lng"), "station_id", "inner")
    for name, _, _ in ranges:
        rows = w.where(F.col("period") == name).select("lat", "lng", "started", "ended").collect()
        points = []
        for r in rows:
            if r["lat"] is not None and r["lng"] is not None:
                points.append([float(r["lat"]), float(r["lng"]), float(r["started"] + r["ended"])])
        heat_frames.append(points)

if heat_frames:
    heat_map = folium.Map(location=[40.7128, -74.0060], zoom_start=11, tiles="OpenStreetMap")
    HeatMapWithTime(
        heat_frames,
        index=["ср ночь", "ср утро", "ср день", "ср вечер", "вс ночь", "вс утро", "вс день", "вс вечер"],
        radius=10,
        max_opacity=0.75,
        auto_play=True,
    ).add_to(heat_map)
    heat_path = str(OUTPUT_DIR / "hw2_heatmap_time.html")
    heat_map.save(heat_path)
    print("HeatMapWithTime сохранена:", heat_path)

spark.stop()
