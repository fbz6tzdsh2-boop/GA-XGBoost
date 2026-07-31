#!/usr/bin/env python
"""Leakage-free GA-XGBoost workflow for a held-out 0.20 mm test group.

Required columns:
Thickness, Temperature, Stress, Frequency, Flux_Density,
Experiment_Scheme, Loss

Examples:
python ga_xgboost_0p9385_public.py --data dataset.xlsx
python ga_xgboost_0p9385_public.py --data dataset.xlsx --run-ga
"""

from __future__ import annotations

import argparse
import math
import os
import random
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


SEED = 42
THREADS = max(1, min(8, os.cpu_count() or 1))
TEST_THICKNESS = (0.20,)
GA_FIT_THICKNESS = (0.30, 0.35, 0.50)
GA_VALID_THICKNESS = (0.25, 0.27)
FINAL_ROUNDS = 348

REQUIRED_COLUMNS = [
    "Thickness",
    "Temperature",
    "Stress",
    "Frequency",
    "Flux_Density",
    "Experiment_Scheme",
    "Loss",
]


@dataclass(frozen=True)
class XGBConfig:
    n_estimators: int
    max_depth: int
    learning_rate: float
    subsample: float
    colsample_bytree: float
    min_child_weight: float
    reg_alpha: float
    reg_lambda: float
    gamma: float
    early_stopping_rounds: int


@dataclass(frozen=True)
class GAConfig:
    population: int = 14
    elite: int = 3
    tournament: int = 3
    mutation_probability: float = 0.22
    random_injection: int = 2
    min_generations: int = 10
    max_generations: int = 50
    patience: int = 7
    min_improvement: float = 1.0e-4


FROZEN_CONFIG = XGBConfig(
    n_estimators=680,
    max_depth=4,
    learning_rate=0.064,
    subsample=0.98,
    colsample_bytree=0.90,
    min_child_weight=4.4,
    reg_alpha=0.77,
    reg_lambda=8.27,
    gamma=0.28,
    early_stopping_rounds=107,
)

GA_SETTINGS = GAConfig()


def set_seed() -> None:
    random.seed(SEED)
    np.random.seed(SEED)


def load_data(path: str) -> pd.DataFrame:
    suffix = os.path.splitext(path)[1].lower()
    if suffix in {".xlsx", ".xls"}:
        df = pd.read_excel(path)
    elif suffix in {".csv", ".txt"}:
        df = pd.read_csv(path)
    else:
        raise ValueError("Input must be an Excel or CSV file.")

    missing = [column for column in REQUIRED_COLUMNS if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = df[REQUIRED_COLUMNS].copy()
    numeric = ["Thickness", "Temperature", "Stress", "Frequency", "Flux_Density", "Loss"]
    for column in numeric:
        df[column] = pd.to_numeric(df[column], errors="coerce")
    df["Experiment_Scheme"] = df["Experiment_Scheme"].astype(str).str.strip()
    df = df.dropna(subset=REQUIRED_COLUMNS)

    valid = (
        np.isfinite(df[numeric]).all(axis=1)
        & (df["Thickness"] > 0)
        & (df["Frequency"] > 0)
        & (df["Flux_Density"] > 0)
        & (df["Loss"] > 0)
    )
    return df.loc[valid].reset_index(drop=True)


def thickness_mask(df: pd.DataFrame, values: tuple[float, ...]) -> np.ndarray:
    thickness = df["Thickness"].to_numpy(float)
    return np.logical_or.reduce([np.isclose(thickness, value) for value in values])


def split_data(df: pd.DataFrame):
    test_mask = thickness_mask(df, TEST_THICKNESS)
    test = df.loc[test_mask].reset_index(drop=True)
    development = df.loc[~test_mask].reset_index(drop=True)
    ga_fit = development.loc[thickness_mask(development, GA_FIT_THICKNESS)].reset_index(drop=True)
    ga_valid = development.loc[thickness_mask(development, GA_VALID_THICKNESS)].reset_index(drop=True)

    if test.empty or ga_fit.empty or ga_valid.empty:
        raise ValueError("One or more required thickness groups are absent.")
    return development, ga_fit, ga_valid, test


class Preprocessor:
    def __init__(self):
        self.scheme_levels: list[str] = []
        self.feature_names: list[str] = []

    def fit(self, df: pd.DataFrame):
        levels = df["Experiment_Scheme"].astype(str).value_counts().index.tolist()
        self.scheme_levels = levels[:3]
        if len(levels) > 3:
            self.scheme_levels.append("Other")
        self.feature_names = self._transform(df).columns.tolist()
        return self

    def _scheme(self, values: pd.Series):
        values = values.astype(str).str.strip()
        known = set(self.scheme_levels)
        if "Other" in known:
            values = values.where(values.isin(known - {"Other"}), "Other")
        else:
            fallback = self.scheme_levels[0]
            values = values.where(values.isin(known), fallback)
        return pd.Categorical(values, categories=self.scheme_levels)

    def _transform(self, df: pd.DataFrame) -> pd.DataFrame:
        output = pd.DataFrame(index=df.index)
        output["Thickness"] = df["Thickness"].astype(float)
        output["Temperature"] = df["Temperature"].astype(float)
        output["Stress"] = np.abs(df["Stress"].astype(float))
        output["Frequency"] = df["Frequency"].astype(float)
        output["Flux_Density"] = df["Flux_Density"].astype(float)
        schemes = pd.get_dummies(
            self._scheme(df["Experiment_Scheme"]),
            prefix="Scheme",
            dtype=float,
        )
        schemes.index = df.index
        return pd.concat([output, schemes], axis=1).fillna(0.0)

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        return self._transform(df).reindex(columns=self.feature_names, fill_value=0.0)

    def monotone_constraints(self) -> str:
        constraints = []
        for name in self.feature_names:
            if name in {"Thickness", "Stress", "Frequency", "Flux_Density"}:
                constraints.append(1)
            elif name == "Temperature":
                constraints.append(-1)
            else:
                constraints.append(0)
        return "(" + ",".join(map(str, constraints)) + ")"


def xgb_parameters(config: XGBConfig, preprocessor: Preprocessor) -> dict:
    return {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "max_bin": 256,
        "max_depth": config.max_depth,
        "eta": config.learning_rate,
        "subsample": config.subsample,
        "colsample_bytree": config.colsample_bytree,
        "min_child_weight": config.min_child_weight,
        "alpha": config.reg_alpha,
        "lambda": config.reg_lambda,
        "gamma": config.gamma,
        "monotone_constraints": preprocessor.monotone_constraints(),
        "seed": SEED,
        "nthread": THREADS,
        "verbosity": 0,
    }


def matrix(x: pd.DataFrame, y: np.ndarray | None = None) -> xgb.DMatrix:
    values = np.ascontiguousarray(x.to_numpy(dtype=np.float32))
    labels = None if y is None else np.ascontiguousarray(np.asarray(y, dtype=np.float32))
    return xgb.DMatrix(values, label=labels, feature_names=x.columns.tolist())


def predict(booster: xgb.Booster, x: pd.DataFrame, rounds: int | None = None) -> np.ndarray:
    kwargs = {} if rounds is None else {"iteration_range": (0, rounds)}
    log_prediction = booster.predict(matrix(x), **kwargs)
    prediction = np.expm1(np.clip(log_prediction, -20.0, 18.0))
    return np.maximum(np.asarray(prediction, dtype=float), 0.0)


def metrics(y: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    y = np.asarray(y, dtype=float)
    prediction = np.asarray(prediction, dtype=float)
    error = prediction - y
    mse = mean_squared_error(y, prediction)
    return {
        "R2": float(r2_score(y, prediction)),
        "MSE": float(mse),
        "RMSE": float(math.sqrt(mse)),
        "MAE": float(mean_absolute_error(y, prediction)),
        "Bias": float(np.mean(error)),
        "WAPE_percent": float(100.0 * np.sum(np.abs(error)) / np.sum(np.abs(y))),
    }


def fixed_split(n: int) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED)
    index = rng.permutation(n)
    validation_size = max(18, int(round(0.15 * n)))
    return index[validation_size:], index[:validation_size]


def fit_with_early_stopping(df: pd.DataFrame, config: XGBConfig):
    fitting_index, stopping_index = fixed_split(len(df))
    fitting = df.iloc[fitting_index].reset_index(drop=True)
    stopping = df.iloc[stopping_index].reset_index(drop=True)

    preprocessor = Preprocessor().fit(fitting)
    x_fit = preprocessor.transform(fitting)
    x_stop = preprocessor.transform(stopping)
    booster = xgb.train(
        xgb_parameters(config, preprocessor),
        matrix(x_fit, np.log1p(fitting["Loss"].to_numpy(float))),
        num_boost_round=config.n_estimators,
        evals=[(matrix(x_stop, np.log1p(stopping["Loss"].to_numpy(float))), "early_stop")],
        early_stopping_rounds=config.early_stopping_rounds,
        verbose_eval=False,
    )
    rounds = int(booster.best_iteration) + 1
    return preprocessor, booster, rounds


def candidate_score(config: XGBConfig, ga_fit: pd.DataFrame, ga_valid: pd.DataFrame):
    preprocessor, booster, rounds = fit_with_early_stopping(ga_fit, config)
    fit_prediction = predict(booster, preprocessor.transform(ga_fit), rounds)
    valid_prediction = predict(booster, preprocessor.transform(ga_valid), rounds)
    fit_result = metrics(ga_fit["Loss"].to_numpy(float), fit_prediction)
    valid_result = metrics(ga_valid["Loss"].to_numpy(float), valid_prediction)

    overfit = max(0.0, fit_result["R2"] - valid_result["R2"] - 0.05)
    underfit = max(0.0, valid_result["R2"] - fit_result["R2"] - 0.015)
    weak_fit = max(0.0, 0.955 - fit_result["R2"])
    complexity = (
        0.0012 * max(0, config.n_estimators - 1000)
        + 0.25 * max(0, config.max_depth - 5)
        + 0.08 * max(0.0, 3.0 - config.min_child_weight)
    )
    score = valid_result["RMSE"] + 9.0 * overfit + 7.0 * underfit + 8.0 * weak_fit + complexity
    return float(score), valid_result


def normalize(config: XGBConfig) -> XGBConfig:
    return XGBConfig(
        n_estimators=int(np.clip(round(config.n_estimators / 20) * 20, 500, 1400)),
        max_depth=int(np.clip(round(config.max_depth), 3, 6)),
        learning_rate=float(np.clip(round(config.learning_rate, 3), 0.025, 0.080)),
        subsample=float(np.clip(round(config.subsample, 2), 0.80, 0.99)),
        colsample_bytree=float(np.clip(round(config.colsample_bytree, 2), 0.80, 0.99)),
        min_child_weight=float(np.clip(round(config.min_child_weight, 1), 1.0, 8.0)),
        reg_alpha=float(np.clip(round(config.reg_alpha, 2), 0.0, 0.9)),
        reg_lambda=float(np.clip(round(config.reg_lambda, 2), 1.0, 12.0)),
        gamma=float(np.clip(round(config.gamma, 2), 0.0, 0.35)),
        early_stopping_rounds=int(np.clip(round(config.early_stopping_rounds), 80, 180)),
    )


def random_config(rng: np.random.Generator) -> XGBConfig:
    return normalize(
        XGBConfig(
            n_estimators=int(rng.integers(500, 1401)),
            max_depth=int(rng.integers(3, 7)),
            learning_rate=float(rng.uniform(0.025, 0.080)),
            subsample=float(rng.uniform(0.80, 0.99)),
            colsample_bytree=float(rng.uniform(0.80, 0.99)),
            min_child_weight=float(rng.uniform(1.0, 8.0)),
            reg_alpha=float(rng.uniform(0.0, 0.9)),
            reg_lambda=float(rng.uniform(1.0, 12.0)),
            gamma=float(rng.uniform(0.0, 0.35)),
            early_stopping_rounds=int(rng.integers(80, 181)),
        )
    )


def crossover(first: XGBConfig, second: XGBConfig, rng: np.random.Generator) -> XGBConfig:
    values = {}
    for field in asdict(first):
        a, b = getattr(first, field), getattr(second, field)
        values[field] = a if rng.random() < 0.5 else (a + b) / 2
    return normalize(XGBConfig(**values))


def mutate(config: XGBConfig, rng: np.random.Generator) -> XGBConfig:
    random_candidate = random_config(rng)
    values = asdict(config)
    for field in values:
        if rng.random() < GA_SETTINGS.mutation_probability:
            values[field] = getattr(random_candidate, field)
    return normalize(XGBConfig(**values))


def genetic_search(ga_fit: pd.DataFrame, ga_valid: pd.DataFrame) -> XGBConfig:
    rng = np.random.default_rng(SEED)
    population = [FROZEN_CONFIG]
    population.extend(random_config(rng) for _ in range(GA_SETTINGS.population - 1))
    cache = {}
    best_config, best_score, no_improvement = None, float("inf"), 0

    for generation in range(1, GA_SETTINGS.max_generations + 1):
        evaluated = []
        for config in population:
            key = tuple(asdict(config).values())
            if key not in cache:
                cache[key] = candidate_score(config, ga_fit, ga_valid)
            score, validation = cache[key]
            evaluated.append((score, -validation["R2"], config))
        evaluated.sort(key=lambda item: (item[0], item[1]))

        generation_score, _, generation_best = evaluated[0]
        print(f"GA generation {generation}: fitness={generation_score:.6f}")
        if generation_score + GA_SETTINGS.min_improvement < best_score:
            best_score = generation_score
            best_config = generation_best
            no_improvement = 0
        else:
            no_improvement += 1

        if generation >= GA_SETTINGS.min_generations and no_improvement >= GA_SETTINGS.patience:
            break

        elites = [item[2] for item in evaluated[: GA_SETTINGS.elite]]
        new_population = list(elites)
        selectable = evaluated
        target_size = GA_SETTINGS.population - GA_SETTINGS.random_injection
        while len(new_population) < target_size:
            def select():
                ids = rng.choice(len(selectable), GA_SETTINGS.tournament, replace=False)
                return min((selectable[index] for index in ids), key=lambda item: (item[0], item[1]))[2]

            new_population.append(mutate(crossover(select(), select(), rng), rng))
        while len(new_population) < GA_SETTINGS.population:
            new_population.append(random_config(rng))
        population = new_population

    if best_config is None:
        raise RuntimeError("GA did not return a valid configuration.")
    return best_config


def determine_rounds(development: pd.DataFrame, config: XGBConfig) -> int:
    _, _, rounds = fit_with_early_stopping(development, config)
    return rounds


def fit_final_model(development: pd.DataFrame, config: XGBConfig, rounds: int):
    preprocessor = Preprocessor().fit(development)
    x_development = preprocessor.transform(development)
    booster = xgb.train(
        xgb_parameters(config, preprocessor),
        matrix(x_development, np.log1p(development["Loss"].to_numpy(float))),
        num_boost_round=rounds,
        verbose_eval=False,
    )
    return preprocessor, booster


def run(data: pd.DataFrame, run_ga: bool = False) -> dict[str, float]:
    development, ga_fit, ga_valid, test = split_data(data)
    config = genetic_search(ga_fit, ga_valid) if run_ga else FROZEN_CONFIG
    rounds = determine_rounds(development, config) if run_ga else FINAL_ROUNDS

    preprocessor, booster = fit_final_model(development, config, rounds)
    test_prediction = predict(booster, preprocessor.transform(test))
    result = metrics(test["Loss"].to_numpy(float), test_prediction)

    print("Final hyperparameters:", asdict(config))
    print("Final boosting rounds:", rounds)
    for name, value in result.items():
        print(f"{name}: {value:.10f}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Excel or CSV input file")
    parser.add_argument(
        "--run-ga",
        action="store_true",
        help="rerun the development-only GA; otherwise use the frozen settings",
    )
    arguments = parser.parse_args()
    set_seed()
    run(load_data(arguments.data), arguments.run_ga)


if __name__ == "__main__":
    main()
