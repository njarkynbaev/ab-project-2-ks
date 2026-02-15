
"""ab_utils.py

Вспомогательные функции для проекта:
- Автоподгрузка groups_add.csv (разные заголовки/разделители)
- Объединение справочников групп с проверками качества
- Подготовка user-level датасета для A/B
- Пересчёт метрик по параметрам
- Построение простых графиков по метрикам

Файл сделан так, чтобы его можно было импортировать и использовать в ноутбуке/скрипте.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple, Union, Set

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ---------------------------
# CSV helpers
# ---------------------------

def detect_csv_delimiter(
    path: Union[str, Path],
    *,
    delimiters: Sequence[str] = (",", ";", "\t", "|"),
    sample_bytes: int = 4096,
) -> str:
    """Определяет разделитель CSV по сэмплу файла.

    Нужен для groups_add.csv, где формат может отличаться.
    """
    path = Path(path)
    sample = path.read_text(encoding="utf-8", errors="ignore")[:sample_bytes]
    try:
        dialect = csv.Sniffer().sniff(sample, delimiters=delimiters)
        return dialect.delimiter
    except csv.Error:
        return ","


def _normalize_col(col: str) -> str:
    return (
        str(col).strip().lower()
        .replace(" ", "")
        .replace("-", "_")
        .replace("__", "_")
    )


def _find_col(columns: Iterable[str], aliases_norm: Set[str], *, fuzzy: bool = True) -> Optional[str]:
    """Ищет колонку по алиасам (с нормализацией).

    Возвращает исходное имя колонки (как в df.columns), чтобы корректно сделать df[[col]].
    """
    mapping = {_normalize_col(c): c for c in columns}

    # 1) точное совпадение с алиасами
    for norm, orig in mapping.items():
        if norm in aliases_norm:
            return orig

    if not fuzzy:
        return None

    # 2) мягкий поиск
    for norm, orig in mapping.items():
        if "id" in aliases_norm and (norm == "id" or norm.endswith("_id") or norm.endswith("id")):
            return orig
        if ("grp" in aliases_norm or "group" in aliases_norm) and ("grp" in norm or "group" in norm):
            return orig

    return None


def read_groups_add(
    path: Union[str, Path],
    *,
    id_aliases: Sequence[str] = ("id", "student_id", "st_id", "user_id"),
    grp_aliases: Sequence[str] = ("grp", "group", "test_grp", "experiment_group"),
    sep: Optional[str] = None,
) -> pd.DataFrame:
    """Читает groups_add.csv (формат может отличаться) и возвращает стандартизованный DF.

    Output:
      - student_id: int
      - grp: str ('A'/'B')
    """
    path = Path(path)
    if sep is None:
        sep = detect_csv_delimiter(path)

    df = pd.read_csv(path, sep=sep)

    id_col = _find_col(df.columns, set(map(_normalize_col, id_aliases)) | {"id"})
    grp_col = _find_col(df.columns, set(map(_normalize_col, grp_aliases)) | {"grp", "group"})

    if id_col is None or grp_col is None:
        raise ValueError(
            "Не удалось определить колонки id/grp в groups_add.\n"
            f"Колонки файла: {list(df.columns)}\n"
            f"Ожидались id ~ {list(id_aliases)}; grp ~ {list(grp_aliases)}"
        )

    out = df[[id_col, grp_col]].rename(columns={id_col: "student_id", grp_col: "grp"}).copy()

    out["grp"] = out["grp"].astype(str).str.strip().str.upper()
    out["student_id"] = pd.to_numeric(out["student_id"], errors="coerce")
    out = out.dropna(subset=["student_id", "grp"])
    out["student_id"] = out["student_id"].astype(int)

    bad = sorted(set(out["grp"]) - {"A", "B"})
    if bad:
        raise ValueError(f"В groups_add найдены неизвестные группы: {bad}. Ожидались только A/B.")

    # Если в add есть дубликаты id — оставляем последнюю запись (политику можно поменять)
    out = out.drop_duplicates(subset=["student_id"], keep="last").reset_index(drop=True)

    return out


def read_groups_base(path: Union[str, Path], *, sep: str = ";") -> pd.DataFrame:
    """Читает groups.csv и стандартизует колонки -> student_id, grp."""
    path = Path(path)
    df = pd.read_csv(path, sep=sep)
    # Ожидаемые колонки: id, grp (как в задании)
    if "id" not in df.columns or "grp" not in df.columns:
        raise ValueError(f"Неожиданные колонки в groups.csv: {list(df.columns)} (ожидались: id, grp)")
    out = df.rename(columns={"id": "student_id"}).copy()
    out["grp"] = out["grp"].astype(str).str.strip().str.upper()
    out["student_id"] = out["student_id"].astype(int)
    return out[["student_id", "grp"]].drop_duplicates("student_id")


def merge_groups(base_groups: pd.DataFrame, groups_add: pd.DataFrame) -> pd.DataFrame:
    """Объединяет основной справочник групп и groups_add.

    ВАЖНО: если один и тот же student_id присутствует в обоих файлах,
    но группы различаются — это критический конфликт данных (поднимаем ошибку).
    """
    base = base_groups[["student_id", "grp"]].copy()
    add = groups_add[["student_id", "grp"]].copy()

    base["grp"] = base["grp"].astype(str).str.strip().str.upper()
    add["grp"] = add["grp"].astype(str).str.strip().str.upper()

    merged = base.merge(add, on="student_id", how="outer", suffixes=("_base", "_add"), indicator=True)
    conflicts = merged[(merged["_merge"] == "both") & (merged["grp_base"] != merged["grp_add"])]

    if not conflicts.empty:
        sample = conflicts.head(5)[["student_id", "grp_base", "grp_add"]]
        raise ValueError(
            "Конфликт назначения групп: один и тот же student_id имеет разные grp.\n"
            f"Пример:\n{sample.to_string(index=False)}"
        )

    merged["grp"] = merged["grp_add"].combine_first(merged["grp_base"])
    out = merged[["student_id", "grp"]].drop_duplicates("student_id").reset_index(drop=True)

    return out


# ---------------------------
# Metrics
# ---------------------------

@dataclass(frozen=True)
class ABParams:
    """Параметры расчёта метрик."""
    population: str = "active"  # 'active' | 'all'
    id_col: str = "student_id"
    grp_col: str = "grp"
    money_col: str = "rev"


def prepare_ab_df(
    groups: pd.DataFrame,
    checks: pd.DataFrame,
    *,
    active_studs: Optional[pd.DataFrame] = None,
    params: ABParams = ABParams(),
) -> pd.DataFrame:
    """Собирает user-level датасет для A/B.

    groups: [student_id, grp]
    checks: [student_id, rev] (может быть 0 строк у неплатящих -> после merge заполним 0)
    active_studs: [student_id] — нужен, если population='active' или нужен признак is_active.

    Возвращает DF с колонками:
      - student_id
      - grp
      - rev (float)
      - is_active (0/1)
    """
    g = groups[[params.id_col, params.grp_col]].copy()
    g[params.grp_col] = g[params.grp_col].astype(str).str.strip().str.upper()

    ch = checks[[params.id_col, params.money_col]].copy()

    if params.population not in {"active", "all"}:
        raise ValueError("population must be 'active' or 'all'")

    if params.population == "active":
        if active_studs is None:
            raise ValueError("active_studs обязателен при population='active'")
        base = active_studs[[params.id_col]].drop_duplicates().copy()
        df = base.merge(g, on=params.id_col, how="left").merge(ch, on=params.id_col, how="left")
        df["is_active"] = 1
    else:
        df = g.merge(ch, on=params.id_col, how="left")
        if active_studs is None:
            df["is_active"] = np.nan
        else:
            act = active_studs[[params.id_col]].drop_duplicates().assign(is_active=1)
            df = df.merge(act, on=params.id_col, how="left")
            df["is_active"] = df["is_active"].fillna(0).astype(int)

    df[params.money_col] = df[params.money_col].fillna(0).astype(float)
    return df


def calc_group_metrics(df: pd.DataFrame, *, params: ABParams = ABParams()) -> pd.DataFrame:
    """Считает основные метрики по группам.

    Возвращает таблицу по grp:
      users, active_users, payers, revenue,
      CR, CR_active, ARPU, ARPAU, ARPPU
    """
    id_col, grp_col, money_col = params.id_col, params.grp_col, params.money_col

    # Гарантируем "1 строка = 1 пользователь" (на всякий случай)
    tmp = (
        df.groupby([id_col, grp_col], as_index=False)
        .agg(is_active=("is_active", "max"), rev=(money_col, "sum"))
    )

    rows = []
    for grp, part in tmp.groupby(grp_col):
        users = int(part[id_col].nunique())
        active_users = int(part["is_active"].sum()) if "is_active" in part.columns else 0
        payers = int((part["rev"] > 0).sum())
        revenue = float(part["rev"].sum())

        cr = payers / users if users else 0.0
        cr_active = (
            float(part.loc[part["is_active"] == 1, "rev"].gt(0).mean()) if active_users else 0.0
        )

        arpu = revenue / users if users else 0.0
        arpau = revenue / active_users if active_users else 0.0
        arppu = revenue / payers if payers else 0.0

        rows.append(
            {
                "grp": grp,
                "users": users,
                "active_users": active_users,
                "payers": payers,
                "revenue": revenue,
                "CR": cr,
                "CR_active": cr_active,
                "ARPU": arpu,
                "ARPAU": arpau,
                "ARPPU": arppu,
            }
        )

    return pd.DataFrame(rows).sort_values("grp").reset_index(drop=True)


def recalc_metrics_from_files(
    *,
    data_dir: Union[str, Path],
    population: str = "active",
    groups_file: str = "groups.csv",
    groups_add_file: str = "groups_add.csv",
    checks_file: str = "checks.csv",
    active_file: str = "active_studs.csv",
    sep_groups: str = ";",
    sep_checks: str = ";",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """High-level функция под задание 3.1.

    1) читает groups.csv
    2) читает groups_add.csv (авто-разделитель + авто-колонки)
    3) объединяет справочник групп с проверкой конфликтов
    4) читает checks.csv и active_studs.csv
    5) готовит датасет под выбранную population ('active'/'all')
    6) пересчитывает метрики по группам

    Возвращает:
      - user-level df
      - metrics df
    """
    data_dir = Path(data_dir)

    base_groups = read_groups_base(data_dir / groups_file, sep=sep_groups)
    add_groups = read_groups_add(data_dir / groups_add_file)
    groups = merge_groups(base_groups, add_groups)

    checks = pd.read_csv(data_dir / checks_file, sep=sep_checks)
    active = pd.read_csv(data_dir / active_file)

    params = ABParams(population=population)
    ab_df = prepare_ab_df(groups, checks, active_studs=active, params=params)
    metrics = calc_group_metrics(ab_df, params=params)

    return ab_df, metrics


# ---------------------------
# Plots
# ---------------------------

def plot_metrics(
    metrics: pd.DataFrame,
    *,
    cols: Sequence[str] = ("CR", "ARPU", "ARPPU"),
    figsize: Tuple[int, int] = (6, 3),
) -> None:
    """Строит простые графики A vs B для выбранных метрик."""
    m = metrics.set_index("grp")
    for col in cols:
        if col not in m.columns:
            raise ValueError(f"Метрика {col} не найдена. Доступно: {list(m.columns)}")

        plt.figure(figsize=figsize)
        plt.bar(m.index.astype(str), m[col].values)
        plt.title(col)
        plt.xlabel("Group")
        plt.ylabel(col)
        plt.tight_layout()
        plt.show()
