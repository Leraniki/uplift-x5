"""Загрузка X5 RetailHero и перевод в parquet.

Сырые файлы: ``uplift_train`` (флаг SMS и отклик), ``clients`` (анкета клиента),
``purchases`` (история покупок до кампании, одна строка = товар в чеке, ~45 млн строк),
``products`` (справочник товаров: категории, СТМ, алкоголь).

Справочника товаров нет в зеркале scikit-uplift, он берется из оригинального архива
соревнования. Архив весит 625 МБ, поэтому из него читается только нужный файл:
zip хранит оглавление в конце, и HTTP-запросы с Range достают лишь нужные байты.
"""

from __future__ import annotations

import gzip
import hashlib
import io
import logging
import shutil
import urllib.request
import zipfile
from pathlib import Path

import polars as pl

from uplift.config import (
    PROCESSED_DIR,
    RAW_DIR,
    X5_ARCHIVE_URL,
    X5_BASE_URL,
    X5_FILES,
    X5_PRODUCTS,
)

log = logging.getLogger(__name__)

_DATETIME = pl.Datetime("us")


def _md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_raw(raw_dir: Path = RAW_DIR) -> None:
    """Скачивает сырые файлы, если их нет, и сверяет md5."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in X5_FILES.items():
        path = raw_dir / name
        if not path.exists():
            log.info("скачиваю %s", name)
            urllib.request.urlretrieve(f"{X5_BASE_URL}/{name}", path)
        if _md5(path) != expected:
            raise ValueError(f"{path} поврежден: md5 не совпадает, удалите файл и повторите")


class _HttpRangeFile(io.RawIOBase):
    """Файл на HTTP-сервере с произвольным доступом через заголовок Range."""

    def __init__(self, url: str):
        self.url = url
        self.pos = 0
        head = urllib.request.Request(url, method="HEAD")
        with urllib.request.urlopen(head) as resp:
            self.size = int(resp.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = base + offset
        return self.pos

    def readinto(self, buffer) -> int:  # type: ignore[override]
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buffer), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req) as resp:
            data = resp.read()
        buffer[: len(data)] = data
        self.pos += len(data)
        return len(data)


def download_products(raw_dir: Path = RAW_DIR) -> Path:
    """Достает products.csv из архива соревнования без скачивания всего архива."""
    name, member, expected = X5_PRODUCTS
    path = raw_dir / name
    if not path.exists():
        log.info("скачиваю %s из архива соревнования", member)
        remote = io.BufferedReader(_HttpRangeFile(X5_ARCHIVE_URL), buffer_size=1 << 20)
        with (
            zipfile.ZipFile(remote) as archive,
            archive.open(member) as src,
            gzip.open(path, "wb") as dst,
        ):
            shutil.copyfileobj(src, dst)
    if _md5_csv(path) != expected:
        raise ValueError(f"{path} поврежден: md5 не совпадает, удалите файл и повторите")
    return path


def _md5_csv(path: Path) -> str:
    """md5 распакованного содержимого: gzip-заголовок хранит время и от него не зависит."""
    digest = hashlib.md5()
    with gzip.open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _convert_purchases(raw: Path, out: Path) -> None:
    """gz -> csv на диске -> parquet в потоковом режиме, чтобы не держать 45 млн строк в памяти."""
    csv = raw.with_suffix("")
    with gzip.open(raw, "rb") as src, csv.open("wb") as dst:
        shutil.copyfileobj(src, dst, length=1 << 24)
    try:
        (
            pl.scan_csv(
                csv,
                schema_overrides={
                    "transaction_datetime": _DATETIME,
                    "product_quantity": pl.Float32,
                    "trn_sum_from_iss": pl.Float32,
                    "trn_sum_from_red": pl.Float32,
                    "regular_points_received": pl.Float32,
                    "express_points_received": pl.Float32,
                    "regular_points_spent": pl.Float32,
                    "express_points_spent": pl.Float32,
                    "purchase_sum": pl.Float32,
                },
            )
            .with_columns(pl.col("client_id", "store_id", "product_id").cast(pl.Categorical))
            .sink_parquet(out, compression="zstd")
        )
    finally:
        csv.unlink(missing_ok=True)


def prepare(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR) -> None:
    """Готовит parquet-файлы в ``out_dir``. Уже готовые файлы не пересчитываются."""
    download_raw(raw_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not (out_dir / "train.parquet").exists():
        pl.read_csv(raw_dir / "uplift_train.csv.gz").write_parquet(out_dir / "train.parquet")

    if not (out_dir / "clients.parquet").exists():
        pl.read_csv(
            raw_dir / "clients.csv.gz",
            schema_overrides={"first_issue_date": _DATETIME, "first_redeem_date": _DATETIME},
        ).write_parquet(out_dir / "clients.parquet")

    if not (out_dir / "purchases.parquet").exists():
        log.info("конвертирую purchases в parquet")
        _convert_purchases(raw_dir / "purchases.csv.gz", out_dir / "purchases.parquet")


def load_train(out_dir: Path = PROCESSED_DIR) -> pl.DataFrame:
    return pl.read_parquet(out_dir / "train.parquet")


def load_clients(out_dir: Path = PROCESSED_DIR) -> pl.DataFrame:
    return pl.read_parquet(out_dir / "clients.parquet")


def load_products(raw_dir: Path = RAW_DIR, out_dir: Path = PROCESSED_DIR) -> pl.DataFrame:
    """Справочник товаров. Нужен только экспериментам, основной пайплайн без него."""
    path = out_dir / "products.parquet"
    if not path.exists():
        pl.read_csv(download_products(raw_dir)).write_parquet(path)
    return pl.read_parquet(path)


def scan_purchases(out_dir: Path = PROCESSED_DIR) -> pl.LazyFrame:
    return pl.scan_parquet(out_dir / "purchases.parquet")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    prepare()
