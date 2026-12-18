"""Потоковое чтение CSV.gz, выборка пользователей и разбиение trainRatings."""
from dataclasses import dataclass
from pathlib import Path
import ast
import csv
import gzip
import hashlib
import json
import shutil
import tarfile

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

NAMES = ("user_ratings.gz", "item_meta.gz")


def locate_data(root="data"):
    """Два файла можно положить в data/ или data/zen_dataset/.
    Дополнительно поддерживается исходный tar.gz (извлекаем только нужные файлы).
    """
    root = Path(root)
    for d in (root, root / "zen_dataset"):
        if all((d / n).is_file() for n in NAMES):
            return d
    archive = root / "zen_dataset.tar.gz"
    if archive.is_file():
        folder = root / "zen_dataset"
        folder.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as tar:
            for member in tar:
                name = Path(member.name).name
                if name not in NAMES or not member.isfile():
                    continue
                temporary = folder / (name + ".part")
                with tar.extractfile(member) as src, temporary.open("wb") as dst:
                    shutil.copyfileobj(src, dst)
                temporary.replace(folder / name)
        if all((folder / n).is_file() for n in NAMES):
            return folder
    raise FileNotFoundError(
        "Положите user_ratings.gz и item_meta.gz в hw2/data/ "
        "или оригинальный zen_dataset.tar.gz в hw2/data/; см. DATA.md."
    )


def rows(path):
    csv.field_size_limit(2**30)
    with gzip.open(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"Пустой файл: {path}")
        for line in reader:
            if line:
                yield line


def parse_ratings(value):
    try:
        record = json.loads(value)
    except json.JSONDecodeError:
        record = ast.literal_eval(value)
    if not isinstance(record, dict):
        raise ValueError("Ожидался словарь оценок")
    if any(y not in (0, 1) for y in record.values()):
        raise ValueError("Ожидались бинарные оценки 0/1")
    return {str(k): int(v) for k, v in record.items()}


def stable_priority(uid, seed):
    return hashlib.blake2b(f"{seed}:{uid}".encode(), digest_size=8).digest()


@dataclass
class Dataset:
    users: list
    items: list
    titles: list
    texts: list
    has_meta: np.ndarray
    ratings: csr_matrix
    counts: pd.DataFrame


def load_train(folder, max_users=10_000, seed=42, text_chars=1600):
    """Отбор по хешу ID, без обращения к testRatings. Первый проход — статистики
    всего train, второй — загрузка только выбранных пользователей в CSR.
    Явная оценка 0 хранится как -1, отсутствие оценки как структурный ноль.
    """
    if max_users is not None and max_users < 1:
        raise ValueError("max_users должен быть положительным или None")
    folder = Path(folder)
    path = folder / NAMES[0]
    all_users, all_items = [], set()
    full_n, full_pos = 0, 0
    for row in rows(path):
        if len(row) < 4:
            raise ValueError("В user_ratings.gz ожидались 4 столбца")
        uid = row[1]
        ratings = parse_ratings(row[2])
        all_users.append(uid)
        all_items.update(ratings)
        full_n += len(ratings)
        full_pos += sum(ratings.values())
    if len(set(all_users)) != len(all_users):
        raise ValueError("Идентификаторы пользователей должны быть уникальны")
    full_users = len(all_users)
    n = full_users if max_users is None else min(max_users, full_users)
    chosen = set(sorted(all_users, key=lambda u: (stable_priority(u, seed), u))[:n])
    del all_users[:]
    # Кодировщик элементов пополняется на лету; ID строковые, включая отрицательные.
    item_index, users, indices, values, indptr = {}, [], [], [], [0]
    from array import array
    indices, values = array("i"), array("b")
    for row in rows(path):
        uid = row[1]
        if uid not in chosen:
            continue
        ratings = parse_ratings(row[2])
        users.append(uid)
        for item, y in ratings.items():
            if item not in item_index:
                item_index[item] = len(item_index)
            indices.append(item_index[item])
            values.append(1 if y else -1)
        indptr.append(len(indices))
    if not users or not indices:
        raise ValueError("Выбранная обучающая выборка пуста")
    items = list(item_index)
    train = csr_matrix((np.asarray(values, dtype=np.int8), np.asarray(indices, dtype=np.int32),
                        np.asarray(indptr, dtype=np.int32)), shape=(len(users), len(items)))
    train.sort_indices()
    titles, texts = [""] * len(items), [""] * len(items)
    has_meta = np.zeros(len(items), dtype=bool)
    for row in rows(folder / NAMES[1]):
        if len(row) < 4:
            continue
        item = row[1]
        if item in item_index:
            i = item_index[item]
            titles[i] = row[2].strip()
            texts[i] = row[3].strip()[:text_chars]
            has_meta[i] = True
    counts = pd.DataFrame([
        ("Полный trainRatings", full_users,
         len(all_items), full_n, full_pos),
        ("Выбранные пользователи", len(users), len(items), train.nnz, int((train.data == 1).sum()))
    ], columns=["Этап", "Пользователи", "Объекты", "Оценки", "Единицы"])
    counts["Пользователи"] = counts["Пользователи"].astype(int)
    return Dataset(users, items, titles, texts, has_meta, train, counts)


def split_train(train, seed=42, fractions=(.60, .15, .10, .15)):
    """H / A / R / V; порядок событий неизвестен. Разбиение внутри пользователя."""
    if len(fractions) != 4 or not np.isclose(sum(fractions), 1):
        raise ValueError("Нужно четыре доли, сумма = 1")
    rng = np.random.default_rng(seed)
    assignment = np.empty(train.nnz, dtype=np.int8)
    cuts = np.cumsum(fractions)[:-1]
    for start, end in zip(train.indptr[:-1], train.indptr[1:]):
        size = end - start
        bounds = np.r_[0, np.rint(size * cuts).astype(int), size]
        order = rng.permutation(size)
        for part in range(4):
            assignment[start + order[bounds[part]:bounds[part+1]]] = part
    user = np.repeat(np.arange(train.shape[0], dtype=np.int32), np.diff(train.indptr))
    matrices = []
    for part in range(4):
        keep = assignment == part
        matrices.append(csr_matrix((train.data[keep], (user[keep], train.indices[keep])),
                                   shape=train.shape, dtype=np.int8))
    assert sum(m.nnz for m in matrices) == train.nnz
    assert (sum(matrices) != train).nnz == 0
    return matrices


def positives(matrix):
    return (matrix > 0).astype(np.float32).tocsr()


def choose_catalog(history, has_meta, min_likes=3):
    support = np.asarray(positives(history).sum(axis=0)).ravel()
    return has_meta & (support >= min_likes)


def read_test(folder, users, items):
    """Вызывается только после построения всех тестовых рекомендаций.
    Неизвестные train ID учитываем в счётчиках исключённых целей.
    """
    item_index = {v: i for i, v in enumerate(items)}
    user_index = {v: i for i, v in enumerate(users)}
    test = [None] * len(users)
    outside = np.zeros(len(users), dtype=np.int64)
    for row in rows(Path(folder) / NAMES[0]):
        u = user_index.get(row[1])
        if u is None:
            continue
        ratings = parse_ratings(row[3])
        test[u] = {item_index[k]: y for k, y in ratings.items() if k in item_index}
        outside[u] = sum(y for k, y in ratings.items() if k not in item_index)
    if any(x is None for x in test):
        raise ValueError("Не удалось найти testRatings всех выбранных пользователей")
    return test, outside
