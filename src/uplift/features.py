"""Признаки клиента по анкете и истории покупок до кампании.

Покупки хранятся построчно по товарам, а поля чека (сумма, баллы, магазин, время)
повторяются в каждой строке чека. Поэтому сначала строим таблицу чеков,
потом агрегируем чеки по клиенту.

Важно: ``transaction_id`` уникален только внутри клиента, ключ чека (client_id, transaction_id).
"""

from __future__ import annotations

import logging
from datetime import datetime

import polars as pl

from uplift.config import CAMPAIGN_DATE, ID, PROCESSED_DIR, TARGET, TREATMENT
from uplift.data import load_clients, load_products, load_train, scan_purchases

log = logging.getLogger(__name__)

CATEGORICAL = ["gender"]

LABELS = {
    "age": "Возраст",
    "gender": "Пол",
    "card_age_days": "Стаж карты, дней",
    "redeem_age_days": "Дней с первого списания баллов",
    "has_redeemed": "Списывал баллы",
    "issue_to_redeem_days": "Дней от выдачи карты до списания",
    "n_trn": "Число чеков",
    "recency_days": "Дней с последней покупки",
    "first_trn_days": "Дней с первой покупки в истории",
    "active_days": "Дней с покупками",
    "sum_total": "Сумма покупок",
    "check_mean": "Средний чек",
    "check_median": "Медианный чек",
    "check_max": "Максимальный чек",
    "check_std": "Разброс чека",
    "n_trn_7d": "Чеков за 7 дней",
    "n_trn_30d": "Чеков за 30 дней",
    "n_trn_prev_30d": "Чеков за предыдущие 30 дней",
    "sum_30d": "Сумма за 30 дней",
    "sum_prev_30d": "Сумма за предыдущие 30 дней",
    "reg_points_received": "Начислено баллов",
    "express_points_received": "Начислено экспресс-баллов",
    "reg_points_spent": "Списано баллов",
    "express_points_spent": "Списано экспресс-баллов",
    "express_received_share": "Доля чеков с начислением экспресс-баллов",
    "express_spent_share": "Доля чеков со списанием экспресс-баллов",
    "reg_spent_share": "Доля чеков со списанием баллов",
    "n_stores": "Число магазинов",
    "products_per_trn": "Товаров в чеке",
    "quantity_per_trn": "Единиц в чеке",
    "weekend_share": "Доля покупок в выходные",
    "hour_mean": "Средний час покупки",
    "evening_share": "Доля вечерних покупок",
    "top_store_share": "Доля любимого магазина",
    "days_between_trn": "Дней между покупками",
    "trn_trend_30d": "Прирост числа чеков за месяц",
    "sum_share_30d": "Доля последнего месяца в сумме",
    "points_spent_rate": "Списано баллов на рубль покупок",
}


def _days_before(col: str | pl.Expr, ref: datetime) -> pl.Expr:
    expr = pl.col(col) if isinstance(col, str) else col
    return (pl.lit(ref) - expr).dt.total_seconds() / 86400


def transactions(purchases: pl.LazyFrame) -> pl.LazyFrame:
    """Одна строка на чек. Списанные баллы в сырых данных отрицательные, тут они положительные."""
    return purchases.group_by(ID, "transaction_id").agg(
        pl.col("transaction_datetime").first().alias("dt"),
        pl.col("store_id").first().alias("store_id"),
        pl.col("purchase_sum").first(),
        pl.col("regular_points_received").first(),
        pl.col("express_points_received").first(),
        -pl.col("regular_points_spent").first(),
        -pl.col("express_points_spent").first(),
        pl.col("product_id").n_unique().alias("n_products"),
        pl.col("product_quantity").sum().alias("quantity"),
    )


def purchase_features(trn: pl.LazyFrame, ref: datetime = CAMPAIGN_DATE) -> pl.LazyFrame:
    """RFM, динамика активности, лояльность и привычки клиента."""
    days_ago = _days_before("dt", ref)
    last = lambda d: days_ago <= d  # noqa: E731
    prev_30 = (days_ago > 30) & (days_ago <= 60)
    check = pl.col("purchase_sum")

    features = trn.group_by(ID).agg(
        # RFM
        pl.len().alias("n_trn"),
        days_ago.min().alias("recency_days"),
        days_ago.max().alias("first_trn_days"),
        pl.col("dt").dt.date().n_unique().alias("active_days"),
        check.sum().alias("sum_total"),
        check.mean().alias("check_mean"),
        check.median().alias("check_median"),
        check.max().alias("check_max"),
        check.std().alias("check_std"),
        # динамика
        last(7).sum().alias("n_trn_7d"),
        last(30).sum().alias("n_trn_30d"),
        prev_30.sum().alias("n_trn_prev_30d"),
        check.filter(last(30)).sum().alias("sum_30d"),
        check.filter(prev_30).sum().alias("sum_prev_30d"),
        # лояльность
        pl.col("regular_points_received").sum().alias("reg_points_received"),
        pl.col("express_points_received").sum().alias("express_points_received"),
        pl.col("regular_points_spent").sum().alias("reg_points_spent"),
        pl.col("express_points_spent").sum().alias("express_points_spent"),
        (pl.col("express_points_received") > 0).mean().alias("express_received_share"),
        (pl.col("express_points_spent") > 0).mean().alias("express_spent_share"),
        (pl.col("regular_points_spent") > 0).mean().alias("reg_spent_share"),
        # привычки
        pl.col("store_id").n_unique().alias("n_stores"),
        pl.col("store_id").value_counts(sort=True).first().struct.field("count").alias("top_store"),
        pl.col("n_products").mean().alias("products_per_trn"),
        pl.col("quantity").mean().alias("quantity_per_trn"),
        (pl.col("dt").dt.weekday() >= 6).mean().alias("weekend_share"),
        pl.col("dt").dt.hour().mean().alias("hour_mean"),
        (pl.col("dt").dt.hour() >= 18).mean().alias("evening_share"),
    )
    return features.with_columns(
        (pl.col("top_store") / pl.col("n_trn")).alias("top_store_share"),
        pl.when(pl.col("n_trn") > 1)
        .then((pl.col("first_trn_days") - pl.col("recency_days")) / (pl.col("n_trn") - 1))
        .alias("days_between_trn"),
        (pl.col("n_trn_30d").cast(pl.Int32) - pl.col("n_trn_prev_30d").cast(pl.Int32)).alias(
            "trn_trend_30d"
        ),
        # доля последнего месяца в сумме двух месяцев: 0.5 = без изменений
        (pl.col("sum_30d") / (pl.col("sum_30d") + pl.col("sum_prev_30d"))).alias("sum_share_30d"),
        (pl.col("reg_points_spent") / pl.col("sum_total")).alias("points_spent_rate"),
    ).drop("top_store")


def extra_features(purchases: pl.LazyFrame, ref: datetime = CAMPAIGN_DATE) -> pl.LazyFrame:
    """Кандидаты в признаки для экспериментов: свежесть промо-активности, регулярность,
    оплата баллами, разнообразие товаров."""
    trn = purchases.group_by(ID, "transaction_id").agg(
        pl.col("transaction_datetime").first().alias("dt"),
        pl.col("purchase_sum").first(),
        pl.col("regular_points_received").first(),
        -pl.col("regular_points_spent").first(),
        pl.col("express_points_received").first(),
        -pl.col("express_points_spent").first(),
        pl.col("trn_sum_from_iss").sum().alias("from_iss"),
        pl.col("trn_sum_from_red").sum().alias("from_red"),
    )
    days_ago = _days_before("dt", ref)
    by_client = trn.group_by(ID).agg(
        pl.len().alias("_n"),
        days_ago.min().alias("_recency"),
        days_ago.max().alias("_first"),
        (days_ago <= 14).sum().alias("n_trn_14d"),
        pl.col("purchase_sum").filter(days_ago <= 7).sum().alias("sum_7d"),
        (pl.col("express_points_spent") > 0)
        .filter(days_ago <= 30)
        .sum()
        .alias("express_spent_30d"),
        days_ago.filter(pl.col("express_points_spent") > 0).min().alias("express_spent_recency"),
        days_ago.filter(pl.col("express_points_received") > 0)
        .min()
        .alias("express_received_recency"),
        days_ago.filter(pl.col("regular_points_spent") > 0).min().alias("points_spent_recency"),
        pl.col("dt").sort().diff().dt.total_seconds().max().truediv(86400).alias("max_gap_days"),
        pl.col("purchase_sum").sort_by("dt").last().alias("last_check_sum"),
        pl.col("purchase_sum").filter(days_ago <= 30).mean().alias("check_mean_30d"),
        pl.col("purchase_sum").mean().alias("_check_mean"),
        pl.col("purchase_sum").sum().alias("_sum"),
        pl.col("regular_points_received").sum().alias("_reg_received"),
        pl.col("from_red").sum().alias("_red"),
        pl.col("from_iss").sum().alias("_iss"),
        pl.col("dt").dt.hour().std().alias("hour_std"),
    )
    products = purchases.group_by(ID).agg(
        pl.col("product_id").n_unique().alias("n_unique_products"),
        pl.len().alias("_rows"),
    )
    return (
        by_client.join(products, on=ID)
        .with_columns(
            pl.when(pl.col("_n") > 1)
            .then(pl.col("_recency") * (pl.col("_n") - 1) / (pl.col("_first") - pl.col("_recency")))
            .alias("overdue_ratio"),
            (pl.col("check_mean_30d") / pl.col("_check_mean")).alias("check_trend_30d"),
            (pl.col("_reg_received") / pl.col("_sum")).alias("points_received_rate"),
            (pl.col("_red") / (pl.col("_red") + pl.col("_iss"))).alias("red_share"),
            (1 - pl.col("n_unique_products") / pl.col("_rows")).alias("repeat_product_share"),
        )
        .with_columns(
            pl.when(pl.col("overdue_ratio").is_infinite())
            .then(None)
            .otherwise("overdue_ratio")
            .alias("overdue_ratio")
        )
        .select(pl.exclude("^_.*$"))
    )


def product_features(purchases: pl.LazyFrame, products: pl.DataFrame) -> pl.LazyFrame:
    """Что покупает клиент: доли трат на СТМ, алкоголь, категории верхнего уровня, разнообразие."""
    level_1 = products.drop_nulls("level_1")["level_1"].value_counts(sort=True)["level_1"].to_list()
    rows = purchases.with_columns(pl.col("product_id").cast(pl.String)).join(
        products.lazy(), on="product_id", how="left"
    )
    spend = pl.col("trn_sum_from_iss") + pl.col("trn_sum_from_red").fill_null(0)
    total = spend.sum()
    return rows.group_by(ID).agg(
        (spend.filter(pl.col("is_own_trademark") == 1).sum() / total).alias("own_brand_share"),
        (spend.filter(pl.col("is_alcohol") == 1).sum() / total).alias("alcohol_share"),
        *[
            (spend.filter(pl.col("level_1") == cat).sum() / total).alias(f"level1_share_{i + 1}")
            for i, cat in enumerate(level_1)
        ],
        pl.col("level_3").n_unique().alias("n_level_3"),
        pl.col("brand_id").n_unique().alias("n_brands"),
        pl.col("netto").mean().alias("netto_mean"),
    )


def client_features(clients: pl.DataFrame, ref: datetime = CAMPAIGN_DATE) -> pl.DataFrame:
    """Анкета клиента.

    ``first_redeem_date`` в данных бывает позже кампании (у 11% клиентов). Это утечка
    будущего: факт списания после SMS связан с покупкой после SMS. Такие даты
    обнуляем, клиент считается еще не списывавшим баллы на момент кампании.
    """
    redeem = pl.when(pl.col("first_redeem_date") < ref).then(pl.col("first_redeem_date"))
    return clients.select(
        ID,
        pl.when(pl.col("age").is_between(14, 100)).then(pl.col("age")).alias("age"),
        pl.col("gender"),
        _days_before("first_issue_date", ref).alias("card_age_days"),
        _days_before(redeem, ref).alias("redeem_age_days"),
        redeem.is_not_null().alias("has_redeemed"),
        ((redeem - pl.col("first_issue_date")).dt.total_seconds() / 86400).alias(
            "issue_to_redeem_days"
        ),
    )


def build(client_ids: pl.Series | None = None) -> pl.DataFrame:
    """Таблица признаков; по умолчанию для клиентов из uplift_train с флагом и откликом."""
    train = load_train()
    ids = train[ID] if client_ids is None else client_ids

    purchases = scan_purchases().with_columns(pl.col(ID).cast(pl.String))
    purchases = purchases.filter(pl.col(ID).is_in(ids.implode()))
    trn = transactions(purchases)
    by_purchases = purchase_features(trn).collect()

    clients = client_features(load_clients().filter(pl.col(ID).is_in(ids.implode())))
    out = clients.join(by_purchases, on=ID, how="left")
    if client_ids is None:
        out = train.join(out, on=ID, how="left")
    return out.sort(ID)


def feature_names(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c not in (ID, TARGET, TREATMENT)]


if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if "--extra" in sys.argv:
        ids = load_train()[ID]
        purchases = scan_purchases().with_columns(pl.col(ID).cast(pl.String))
        purchases = purchases.filter(pl.col(ID).is_in(ids.implode()))
        extra = extra_features(purchases).collect().sort(ID)
        extra.write_parquet(PROCESSED_DIR / "features_extra.parquet")
        log.info("features_extra.parquet: %s", extra.columns)
        prod = product_features(purchases, load_products()).collect().sort(ID)
        prod.write_parquet(PROCESSED_DIR / "features_products.parquet")
        log.info("features_products.parquet: %s", prod.columns)
        sys.exit()
    table = build()
    table.write_parquet(PROCESSED_DIR / "features.parquet")
    log.info("features.parquet: %s строк, %s признаков", table.height, len(feature_names(table)))
