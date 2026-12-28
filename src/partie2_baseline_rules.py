from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def load_processed_data(data_dir: Path = Path("data/processed")) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Charge les données nettoyées produites par la Partie 1."""
    users = pd.read_csv(data_dir / "users.csv")
    exercises = pd.read_csv(data_dir / "exercises.csv")
    interactions = pd.read_csv(data_dir / "interactions.csv")
    return users, exercises, interactions


def train_test_split_by_user(
    interactions: pd.DataFrame,
    test_ratio: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Découpe les interactions par utilisateur (chronologique via last_day si possible)."""
    rng = np.random.default_rng(seed)
    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []

    for _, group in interactions.groupby("user_id", sort=False):
        if len(group) < 2:
            train_parts.append(group)
            continue

        if "last_day" in group.columns:
            ordered = group.sort_values("last_day", ascending=True)
            n_test = max(1, int(np.floor(len(ordered) * test_ratio)))
            test_parts.append(ordered.iloc[-n_test:])
            train_parts.append(ordered.iloc[:-n_test])
        else:
            shuffled = group.sample(frac=1.0, random_state=int(rng.integers(0, 1_000_000)))
            n_test = max(1, int(np.floor(len(shuffled) * test_ratio)))
            test_parts.append(shuffled.iloc[:n_test])
            train_parts.append(shuffled.iloc[n_test:])

    return pd.concat(train_parts, ignore_index=True), pd.concat(test_parts, ignore_index=True)


def fit_popularity_scores(train_interactions: pd.DataFrame, exercises: pd.DataFrame) -> pd.Series:
    """Calcule un score de popularité combinant volume d'interactions et note moyenne lissée."""
    stats = (
        train_interactions.groupby("exercise_id")
        .agg(count=("rating", "count"), mean_rating=("rating", "mean"))
    )
    global_mean = float(train_interactions["rating"].mean()) if len(train_interactions) else 3.0

    # Lissage bayésien léger pour éviter qu'un exercice à 1 note 5/5 domine
    m = 5.0
    smoothed_rating = (stats["count"] * stats["mean_rating"] + m * global_mean) / (stats["count"] + m)
    pop_score = np.log1p(stats["count"]) * smoothed_rating

    scores = pd.Series(0.0, index=exercises["exercise_id"], dtype=float)
    scores.update(pop_score)
    return scores


def recommend_popularity(
    user_row: pd.Series,
    exercises: pd.DataFrame,
    pop_scores: pd.Series,
    top_k: int = 10,
    seen_exercises: set[str] | None = None,
) -> list[str]:
    """Base de référence : recommande les exercices les plus populaires (hors déjà vus)."""
    seen = seen_exercises or set()
    df = exercises.copy()
    df["score"] = df["exercise_id"].map(pop_scores).fillna(0.0)
    df = df[~df["exercise_id"].isin(seen)]
    return df.sort_values("score", ascending=False).head(top_k)["exercise_id"].tolist()


def score_rules_and_profile(
    user_row: pd.Series,
    exercises: pd.DataFrame,
    pop_scores: pd.Series,
    strict_constraints: bool = True,
) -> pd.DataFrame:
    """Algorithme 1 : filtrage de sécurité (contraintes) + score de compatibilité profil."""
    goal_to_categories = {
        "perte_poids": {"hiit": 1.0, "cardio": 0.9, "musculation": 0.5, "core": 0.6, "mobilite": 0.3},
        "prise_masse": {"musculation": 1.0, "core": 0.6, "hiit": 0.3, "cardio": 0.2, "mobilite": 0.2},
        "cardio": {"cardio": 1.0, "hiit": 0.85, "mobilite": 0.4, "core": 0.4, "musculation": 0.3},
        "mobilite": {"mobilite": 1.0, "core": 0.7, "cardio": 0.4, "musculation": 0.3, "hiit": 0.1},
    }
    level_to_num = {"debutant": 1, "intermediaire": 2, "avance": 3}

    user_goal = str(user_row["goal"])
    user_level_num = level_to_num.get(str(user_row["level"]), 2)
    user_constraint = str(user_row["constraint"])

    cat_weights = goal_to_categories.get(user_goal, {})
    max_pop = float(pop_scores.max()) if float(pop_scores.max()) > 0 else 1.0

    df = exercises.copy()
    df["pop_norm"] = df["exercise_id"].map(pop_scores).fillna(0.0) / max_pop

    # 1. Gestion des contre-indications articulaires
    is_conflict = (user_constraint != "aucune") & (df["contraindication"] == user_constraint)
    if strict_constraints:
        df = df[~is_conflict].copy()
        constraint_penalty = 0.0
    else:
        constraint_penalty = np.where(is_conflict, -2.0, 0.0)

    # 2. Adéquation objectif -> catégorie
    goal_score = df["category"].map(cat_weights).fillna(0.3)

    # 3. Adéquation niveau -> difficulté
    diff_gap = (df["difficulty"] - user_level_num).abs()
    level_score = np.where(diff_gap == 0, 1.0, np.where(diff_gap == 1, 0.5, -0.4))

    # 4. Score composite final
    df["rule_score"] = (
        0.45 * goal_score
        + 0.35 * level_score
        + 0.20 * df["pop_norm"]
        + constraint_penalty
    )
    return df.sort_values("rule_score", ascending=False)


def recommend_rules_profile(
    user_row: pd.Series,
    exercises: pd.DataFrame,
    pop_scores: pd.Series,
    top_k: int = 10,
    seen_exercises: set[str] | None = None,
) -> list[str]:
    """Retourne le Top-K d'exercices pour un utilisateur selon les règles et le profil."""
    seen = seen_exercises or set()
    scored = score_rules_and_profile(user_row, exercises, pop_scores, strict_constraints=True)
    scored = scored[~scored["exercise_id"].isin(seen)]
    return scored.head(top_k)["exercise_id"].tolist()


def ndcg_at_k(recommended: list[str], relevant: set[str], k: int) -> float:
    """Calcule NDCG@K binaire."""
    dcg = 0.0
    for rank, item_id in enumerate(recommended[:k], start=1):
        if item_id in relevant:
            dcg += 1.0 / np.log2(rank + 1)

    ideal_hits = min(len(relevant), k)
    if ideal_hits == 0:
        return 0.0
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg


def evaluate_recommender(
    model_name: str,
    recommend_fn,
    users: pd.DataFrame,
    exercises: pd.DataFrame,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    pop_scores: pd.Series,
    k: int = 10,
    relevance_threshold: float = 3.5,
) -> dict[str, float | str]:
    """Évalue Precision@K, Recall@K, NDCG@K, couverture catalogue et diversité intra-liste."""
    user_map = users.set_index("user_id")
    train_seen = train_df.groupby("user_id")["exercise_id"].apply(set).to_dict()

    relevant_by_user = (
        test_df[test_df["rating"] >= relevance_threshold]
        .groupby("user_id")["exercise_id"]
        .apply(set)
        .to_dict()
    )

    precisions: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    diversities: list[float] = []
    recommended_catalog: set[str] = set()

    exercise_cat_map = exercises.set_index("exercise_id")["category"].to_dict()

    for user_id, rel_items in relevant_by_user.items():
        if user_id not in user_map.index or not rel_items:
            continue

        user_row = user_map.loc[user_id]
        seen = train_seen.get(user_id, set())
        recs = recommend_fn(user_row, exercises, pop_scores, k, seen)

        recommended_catalog.update(recs)
        hits = [item for item in recs if item in rel_items]

        precisions.append(len(hits) / k)
        recalls.append(len(hits) / len(rel_items))
        ndcgs.append(ndcg_at_k(recs, rel_items, k))

        # Diversité simple : proportion de catégories distinctes dans le Top-K
        if recs:
            cats = {exercise_cat_map.get(item_id, "") for item_id in recs}
            diversities.append(len(cats) / len(recs))

    catalog_coverage = len(recommended_catalog) / max(len(exercises), 1)

    return {
        "model": model_name,
        f"precision@{k}": round(float(np.mean(precisions)) if precisions else 0.0, 4),
        f"recall@{k}": round(float(np.mean(recalls)) if recalls else 0.0, 4),
        f"ndcg@{k}": round(float(np.mean(ndcgs)) if ndcgs else 0.0, 4),
        "coverage": round(float(catalog_coverage), 4),
        f"intra_list_diversity@{k}": round(float(np.mean(diversities)) if diversities else 0.0, 4),
    }


def predict_rating_popularity_mean(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
) -> dict[str, float]:
    """Estimation simple d'erreur de prédiction (RMSE / MAE) via moyenne item + biais global."""
    global_mean = float(train_df["rating"].mean())
    item_means = train_df.groupby("exercise_id")["rating"].mean().to_dict()

    preds = test_df["exercise_id"].map(item_means).fillna(global_mean).to_numpy(dtype=float)
    actuals = test_df["rating"].to_numpy(dtype=float)

    errors = actuals - preds
    rmse = float(np.sqrt(np.mean(errors ** 2)))
    mae = float(np.mean(np.abs(errors)))
    return {"rmse_baseline": round(rmse, 4), "mae_baseline": round(mae, 4)}


def main() -> None:
    users, exercises, interactions = load_processed_data()
    train_df, test_df = train_test_split_by_user(interactions, test_ratio=0.2, seed=42)

    pop_scores = fit_popularity_scores(train_df, exercises)

    rating_metrics = predict_rating_popularity_mean(train_df, test_df)
    print("=== Prédiction de notes (référence) ===")
    for k, v in rating_metrics.items():
        print(f"- {k}: {v}")

    results = [
        evaluate_recommender(
            "Popularity (Baseline)",
            recommend_popularity,
            users,
            exercises,
            train_df,
            test_df,
            pop_scores,
            k=10,
        ),
        evaluate_recommender(
            "Rules + Profile (Algo 1)",
            recommend_rules_profile,
            users,
            exercises,
            train_df,
            test_df,
            pop_scores,
            k=10,
        ),
    ]

    results_df = pd.DataFrame(results)
    print("\n=== Comparaison Top-10 ===")
    print(results_df.to_string(index=False))

    # Exemple concret pour le premier utilisateur
    sample_user = users.iloc[0]
    sample_recs = recommend_rules_profile(sample_user, exercises, pop_scores, top_k=5)
    sample_names = exercises.set_index("exercise_id").loc[sample_recs, "name"].tolist()
    print(
        f"\nExemple Top-5 (Règles + Profil) pour {sample_user['user_id']} "
        f"[goal={sample_user['goal']}, level={sample_user['level']}, constraint={sample_user['constraint']}] :"
    )
    print(sample_names)


if __name__ == "__main__":
    main()