"""Пути, константы и общие параметры проекта."""

from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = ROOT / "artifacts"

SEED = 42

# Источник: зеркало scikit-uplift (оригинал: соревнование X5 RetailHero на ods.ai).
X5_BASE_URL = "https://sklift.s3.eu-west-2.amazonaws.com"
X5_FILES = {
    "uplift_train.csv.gz": "2720bbb659daa9e0989b2777b6a42d19",
    "clients.csv.gz": "b9cdeb2806b732771de03e819b3354c5",
    "purchases.csv.gz": "48d2de13428e24e8b61d66fef02957a8",
}
# Справочник товаров есть только в оригинальном архиве соревнования.
X5_ARCHIVE_URL = (
    "https://storage.yandexcloud.net/datasouls-ods/materials/9c6913e5/retailhero-uplift.zip"
)
# файл на диске, путь внутри архива, md5 распакованного csv
X5_PRODUCTS = ("products.csv.gz", "data/products.csv", "cc72c92a8535a323d5e2ea4ee9260ea2")

# История покупок заканчивается 2019-03-18, SMS отправлены после.
# Все признаки считаются строго до этой даты, иначе в них попадет будущее.
CAMPAIGN_DATE = datetime(2019, 3, 19)

# Параметры CatBoost поверх models.DEFAULT_PARAMS, подобраны по Qini на valid.
MODEL_PARAMS: dict[str, dict] = {}

# Основная модель. Выбрана 5-fold кросс-валидацией на train+valid (scripts/experiments.py,
# docs/experiments.md): выбор по одной выборке valid слишком шумный, разница моделей
# сравнима с ее погрешностью.
BEST_MODEL = "s_ensemble"

TARGET = "target"
TREATMENT = "treatment_flg"
ID = "client_id"
