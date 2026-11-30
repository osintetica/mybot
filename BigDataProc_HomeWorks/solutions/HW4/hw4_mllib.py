# %% [markdown]
# # ДЗ 4. Spark MLlib и MovieLens
#
# **Выполнил студент группы ИУ6-54Б Гайсин М.В.**
#
# Расчёт вариантов для фамилии **Гайсин**:
# - вариант ДЗ №1: 2 - Drama, Comedy, Musical;
# - вариант ДЗ №2: 2 - коллаборативная фильтрация по схожести объектов.
#
# Сначала анализируется выбранный MovieLens, затем item-based CF оценивается по RMSE.
# ALS подбирается по четырёхкратной кросс-валидации; в конце сравниваются рекомендации
# обеих моделей для одного пользователя.

# %%
import os, sys, math
from pathlib import Path

def find_script_dir(script_name):
    if "__file__" in globals():
        return Path(__file__).resolve().parent
    cwd = Path.cwd().resolve()
    for base in (cwd, *cwd.parents):
        for candidate in (
            base,
            base / "solutions" / "HW4",
            base / "BigDataProc_HomeWorks" / "solutions" / "HW4",
        ):
            if (candidate / script_name).is_file():
                return candidate
    raise FileNotFoundError(f"Could not locate {script_name} from {cwd}")


SCRIPT_DIR = find_script_dir("hw4_mllib.py")
sys.path.insert(0, str(SCRIPT_DIR.parent / "common"))
from spark_env import get_spark, PRACTICE

spark = get_spark("hw4-mllib", driver_memory="4g")
from pyspark.sql import functions as F
from pyspark.ml.recommendation import ALS
from pyspark.ml.evaluation import RegressionEvaluator

SMALL = PRACTICE / "spark" / "data" / "movie-recommendation-data" / "ml-latest-small"
FULL = PRACTICE / "spark" / "data" / "movie-recommendation-data" / "ml-latest"

# %% [markdown]
# ## Выбор набора данных
# По умолчанию используется небольшой MovieLens; для полного задайте
# MOVIELENS_DATASET_DIR на каталог распакованного ml-latest.

# %%
DATASET_DIR = Path(os.environ.get("MOVIELENS_DATASET_DIR", str(SMALL)))
if not (DATASET_DIR / "ratings.csv").is_file() or not (DATASET_DIR / "movies.csv").is_file():
    raise FileNotFoundError(
        f"MovieLens ratings.csv and movies.csv were not found in {DATASET_DIR}. "
        "Set MOVIELENS_DATASET_DIR to the extracted dataset directory."
    )
ratings = (spark.read.option("header", True).option("inferSchema", True).csv(str(DATASET_DIR / "ratings.csv"))
           .select(F.col("userId").cast("int").alias("userId"),
                   F.col("movieId").cast("int").alias("movieId"),
                   F.col("rating").cast("double").alias("rating"))
           .cache())
movies = (spark.read.option("header", True).option("inferSchema", True).csv(str(DATASET_DIR / "movies.csv"))
          .select("movieId", "title", "genres")
          .cache())
print("ratings:", ratings.count(), "movies:", movies.count())

# %% [markdown]
# ## Задание 1. Анализ датасета: Drama, Comedy, Musical

# %%
genre_counts = (movies
                .select(F.explode(F.split(F.col("genres"), "\\|")).alias("genre"))
                .groupBy("genre").count().orderBy(F.desc("count")))
genre_counts.show(30, False)

rating_stats = (ratings.groupBy("movieId")
                .agg(F.count("*").alias("rating_count"), F.avg("rating").alias("avg_rating"))
                .cache())
wanted = ["Drama", "Comedy", "Musical"]
for genre in wanted:
    genre_movies = movies.where(F.array_contains(F.split(F.col("genres"), "\\|"), genre).alias("has_genre"))
    stats = rating_stats.join(genre_movies.select("movieId", "title"), "movieId", "inner")

    print("\nЖанр:", genre, "- топ по количеству рейтингов")
    stats.orderBy(F.desc("rating_count"), F.asc("title")).select("title", "rating_count").show(10, False)

    print("Жанр:", genre, "- минимальное число рейтингов (>10), сначала меньше всего")
    stats.where(F.col("rating_count") > 10).orderBy(F.asc("rating_count"), F.asc("title")).select("title", "rating_count").show(10, False)

    reliable = stats.where(F.col("rating_count") > 10)
    print("Жанр:", genre, "- наибольший средний рейтинг")
    reliable.orderBy(F.desc("avg_rating"), F.asc("title")).select("title", "avg_rating", "rating_count").show(10, False)

    print("Жанр:", genre, "- наименьший средний рейтинг")
    reliable.orderBy(F.asc("avg_rating"), F.asc("title")).select("title", "avg_rating", "rating_count").show(10, False)

# %% [markdown]
# ## Задание 2. Коллаборативная фильтрация по схожести объектов
# Разделение на train/test с фиксированным seed. Бейзлайн предсказывает средний train-рейтинг.

# %%
train, test = ratings.randomSplit([0.8, 0.2], seed=42)
train = train.cache()
test = test.cache()
train_mean = train.agg(F.avg("rating").alias("m")).first()["m"]
print("Средний train-рейтинг:", round(train_mean, 4))

evaluator = RegressionEvaluator(metricName="rmse", labelCol="rating", predictionCol="prediction")
baseline = test.withColumn("prediction", F.lit(train_mean))
print("Baseline RMSE:", round(evaluator.evaluate(baseline), 4))

# Косинусное сходство предметов по общим пользователям.
a = train.select(F.col("userId"), F.col("movieId").alias("movie1"), F.col("rating").alias("rating1"))
b = train.select(F.col("userId"), F.col("movieId").alias("movie2"), F.col("rating").alias("rating2"))
item_pairs = (a.join(b, "userId").where(F.col("movie1") < F.col("movie2"))
              .groupBy("movie1", "movie2").agg(
                  F.sum(F.col("rating1") * F.col("rating2")).alias("dot"),
                  F.sum(F.col("rating1") * F.col("rating1")).alias("norm1_squared"),
                  F.sum(F.col("rating2") * F.col("rating2")).alias("norm2_squared"),
                  F.count("*").alias("common_users")))

sim = (item_pairs
       .withColumn("similarity", F.col("dot") /
                   (F.sqrt(F.col("norm1_squared")) * F.sqrt(F.col("norm2_squared")) + F.lit(1e-12)))
       .select("movie1", "movie2", "similarity", "common_users")
       .cache())

# Для тестовой пары берём рейтинги пользователя по train и схожести с target.
left_sim = sim.select(F.col("movie1").alias("other_movie"), F.col("movie2").alias("target_movie"), "similarity", "common_users")
right_sim = sim.select(F.col("movie2").alias("other_movie"), F.col("movie1").alias("target_movie"), "similarity", "common_users")
all_sim = left_sim.unionByName(right_sim)

test_alias = test.select(F.col("userId"), F.col("movieId").alias("test_movie"), F.col("rating").alias("target_rating"))
train_alias = train.select(F.col("userId"), F.col("movieId").alias("rated_movie"), F.col("rating").alias("user_rating"))
contributions = (test_alias.join(train_alias, "userId", "inner")
                 .join(all_sim, (F.col("rated_movie") == F.col("other_movie")) &
                                (F.col("test_movie") == F.col("target_movie")), "inner"))

item_cf = (contributions.groupBy("userId", "test_movie")
           .agg(F.sum(F.col("similarity") * F.col("user_rating")).alias("num"),
                F.sum(F.abs(F.col("similarity"))).alias("den"))
           .withColumn("prediction", F.col("num") / F.col("den") + F.lit(0.0))
           .select(F.col("userId"), F.col("test_movie").alias("movieId"), F.col("prediction")))
item_test = test.join(item_cf, ["userId", "movieId"], "left").na.fill({"prediction": train_mean})
print("Item-based CF RMSE:", round(evaluator.evaluate(item_test), 4))

# %% [markdown]
# ## Задание 3. ALS с 4-кратной кросс-валидацией

# %%
seed = 42
bucketed = ratings.withColumn("fold", (F.floor(F.rand(seed) * F.lit(4))).cast("int")).cache()
folds = [bucketed.where(F.col("fold") == k).drop("fold").cache() for k in range(4)]

results = []
for rank in [5, 10, 15]:
    for reg in [0.001, 0.01, 0.1, 1.0, 10.0]:
        fold_scores = []
        for k in range(4):
            test_fold = folds[k]
            train_fold = bucketed.where(F.col("fold") != k).drop("fold")
            als = ALS(rank=rank, regParam=reg, maxIter=10, numUserBlocks=10, numItemBlocks=10,
                      userCol="userId", itemCol="movieId", ratingCol="rating",
                      coldStartStrategy="drop", seed=seed)
            model = als.fit(train_fold)
            pred = model.transform(test_fold)
            rmse = evaluator.evaluate(pred)
            if not math.isnan(rmse):
                fold_scores.append(rmse)
        mean_rmse = sum(fold_scores) / len(fold_scores) if fold_scores else float("nan")
        results.append((rank, reg, mean_rmse))
        print("rank=", rank, "reg=", reg, "mean RMSE=", round(mean_rmse, 4))

valid_results = [r for r in results if not math.isnan(r[2])]
if not valid_results:
    raise RuntimeError("All ALS validation RMSE values are NaN; check the input data and folds.")
best = min(valid_results, key=lambda r: r[2])
print("Лучшая модель ALS: rank=", best[0], "regParam=", best[1], "RMSE=", round(best[2], 4))

# Итоговая тестовая оценка лучшей модели.
als_train, als_test = ratings.randomSplit([0.8, 0.2], seed=42)
als_model = ALS(rank=best[0], regParam=best[1], maxIter=10,
                userCol="userId", itemCol="movieId", ratingCol="rating",
                coldStartStrategy="drop", seed=42).fit(als_train)
als_rmse = evaluator.evaluate(als_model.transform(als_test))
print("Лучший ALS RMSE на 20% test:", round(als_rmse, 4))
print("Сравнение: baseline=", round(evaluator.evaluate(baseline), 4),
      "item-CF=", round(evaluator.evaluate(item_test), 4), "ALS=", round(als_rmse, 4))

# Compare concrete recommendations from both models for the same well-observed user.
target_user_id = (train.groupBy("userId").count()
                  .orderBy(F.desc("count"), F.asc("userId")).first()["userId"])
user_history = train.where(F.col("userId") == target_user_id)
history_for_cf = user_history.select(
    F.col("movieId").alias("rated_movie"), F.col("rating").alias("user_rating")
)
cf_recommendations = (history_for_cf.join(
    all_sim, F.col("rated_movie") == F.col("other_movie"), "inner"
).groupBy("target_movie").agg(
    F.sum(F.col("similarity") * F.col("user_rating")).alias("weighted_rating"),
    F.sum(F.abs("similarity")).alias("similarity_total"),
).withColumn("prediction", F.col("weighted_rating") / F.col("similarity_total"))
 .join(user_history.select(F.col("movieId").alias("target_movie")), "target_movie", "left_anti")
 .join(movies.select(F.col("movieId").alias("target_movie"), "title"), "target_movie", "inner")
 .orderBy(F.desc("prediction"))
 .select("title", "prediction")
)

als_recommendations = (als_model.recommendForUserSubset(
    spark.createDataFrame([(target_user_id,)], ["userId"]), 10
).select(F.explode("recommendations").alias("recommendation"))
 .select(F.col("recommendation.movieId").alias("movieId"),
         F.col("recommendation.rating").alias("prediction"))
 .join(user_history.select("movieId"), "movieId", "left_anti")
 .join(movies.select("movieId", "title"), "movieId", "inner")
 .orderBy(F.desc("prediction"))
 .select("title", "prediction")
)

print("Рекомендации item-CF для пользователя", target_user_id)
cf_recommendations.show(10, False)
print("Рекомендации ALS для пользователя", target_user_id)
als_recommendations.show(10, False)

spark.stop()
