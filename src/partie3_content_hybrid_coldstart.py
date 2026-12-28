from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd

from partie2_baseline_rules import (
    evaluate_recommender,
    fit_popularity_scores,
    load_processed_data,
    recommend_popularity,
    recommend_rules_profile,
    score_rules_and_profile,
    train_test_split_by_user,
)


def _resolve_data_dir() -> Path:
    """Resolve data/processed whether invoked from project root or src/."""
    cwd_candidate = Path("data/processed")
    if (cwd_candidate / "users.csv").exists():
        return cwd_candidate

    project_root = Path(__file__).resolve().parent.parent
    root_candidate = project_root / "data" / "processed"
    if (root_candidate / "users.csv").exists():
        return root_candidate

    return cwd_candidate


def _extract_user_id(user_row: pd.Series) -> str:
    """Support both DataFrame rows (with 'user_id' column) and indexed rows (ID in .name)."""
    if "user_id" in user_row.index:
        return str(user_row["user_id"])
    return str(user_row.name)


def build_exercise_feature_matrix(exercises: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    """Construit une matrice de caractéristiques normalisées (one-hot + difficulté) pour le contenu."""
    cat_dummies = pd.get_dummies(exercises["category"], prefix="cat", dtype=float)
    eq_dummies = pd.get_dummies(exercises["equipment"], prefix="eq", dtype=float)
    zone_dummies = pd.get_dummies(exercises["target_zone"], prefix="zone", dtype=float)
    contra_dummies = pd.get_dummies(exercises["contraindication"], prefix="contra", dtype=float)

    diff_norm = ((exercises["difficulty"].astype(float) - 1.0) / 2.0).to_frame("difficulty_norm")
    duration_norm = (
        (exercises["duration_min"].astype(float) - exercises["duration_min"].min())
        / max(float(exercises["duration_min"].max() - exercises["duration_min"].min()), 1.0)
    ).to_frame("duration_norm")

    features = pd.concat(
        [cat_dummies, eq_dummies, zone_dummies, contra_dummies, diff_norm, duration_norm],
        axis=1,
    )
    matrix = features.to_numpy(dtype=float)

    # Normalisation L2 pour similarité cosinus rapide
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    normalized = matrix / norms
    return features, normalized


def compute_content_scores_for_user(
    user_id: str,
    exercises: pd.DataFrame,
    train_df: pd.DataFrame,
    item_vectors: np.ndarray,
) -> pd.Series:
    """Calcule un score de filtrage par contenu basé sur les exercices aimés par l'utilisateur."""
    ex_index = {ex_id: idx for idx, ex_id in enumerate(exercises["exercise_id"])}

    user_hist = train_df[train_df["user_id"] == user_id]
    liked = user_hist[user_hist["rating"] >= 3.5]
    if liked.empty:
        liked = user_hist

    if liked.empty:
        return pd.Series(0.0, index=exercises["exercise_id"], dtype=float)

    weights: list[float] = []
    vectors: list[np.ndarray] = []
    for _, row in liked.iterrows():
        idx = ex_index.get(row["exercise_id"])
        if idx is not None:
            weight = max(float(row["rating"]) - 2.5, 0.2)
            vectors.append(item_vectors[idx])
            weights.append(weight)

    if not vectors:
        return pd.Series(0.0, index=exercises["exercise_id"], dtype=float)

    v_mat = np.vstack(vectors)
    w_arr = np.asarray(weights, dtype=float)[:, None]
    user_profile = (v_mat * w_arr).sum(axis=0)
    norm = float(np.linalg.norm(user_profile))
    if norm > 0.0:
        user_profile = user_profile / norm

    sims = item_vectors @ user_profile
    # Mise à l'échelle [0, 1]
    min_s, max_s = float(sims.min()), float(sims.max())
    scaled = (sims - min_s) / (max_s - min_s) if max_s > min_s else np.zeros_like(sims)
    return pd.Series(scaled, index=exercises["exercise_id"], dtype=float)


def make_content_recommender(train_df: pd.DataFrame, item_vectors: np.ndarray):
    """Fabrique une fonction de recommandation filtrage par contenu (avec repli règles si historique vide)."""

    def _recommend(
        user_row: pd.Series,
        exercises: pd.DataFrame,
        pop_scores: pd.Series,
        top_k: int = 10,
        seen_exercises: set[str] | None = None,
    ) -> list[str]:
        seen = seen_exercises or set()
        user_id = _extract_user_id(user_row)
        content_scores = compute_content_scores_for_user(user_id, exercises, train_df, item_vectors)

        # Repli automatique sur Règles + Profil si l'utilisateur n'a aucun historique en train
        if float(content_scores.sum()) == 0.0:
            return recommend_rules_profile(user_row, exercises, pop_scores, top_k=top_k, seen_exercises=seen)

        # Filtrage de sécurité de base sur les contre-indications
        constraint = str(user_row["constraint"])
        df = exercises.copy()
        df["score"] = df["exercise_id"].map(content_scores).fillna(0.0)
        if constraint != "aucune":
            df = df[df["contraindication"] != constraint]

        df = df[~df["exercise_id"].isin(seen)]
        return df.sort_values("score", ascending=False).head(top_k)["exercise_id"].tolist()

    return _recommend


def make_hybrid_recommender(
    train_df: pd.DataFrame,
    item_vectors: np.ndarray,
    alpha_rules: float = 0.45,
    beta_content: float = 0.35,
    gamma_pop: float = 0.20,
):
    """Approche hybride : Règles/Profil + Filtrage par contenu + Popularité lissée."""

    def _recommend(
        user_row: pd.Series,
        exercises: pd.DataFrame,
        pop_scores: pd.Series,
        top_k: int = 10,
        seen_exercises: set[str] | None = None,
    ) -> list[str]:
        seen = seen_exercises or set()
        user_id = _extract_user_id(user_row)

        rules_df = score_rules_and_profile(user_row, exercises, pop_scores, strict_constraints=True)
        rules_map = rules_df.set_index("exercise_id")["rule_score"]

        content_scores = compute_content_scores_for_user(user_id, exercises, train_df, item_vectors)
        has_history = float(content_scores.sum()) > 0.0

        max_pop = float(pop_scores.max()) if float(pop_scores.max()) > 0.0 else 1.0
        pop_norm = pop_scores / max_pop

        candidates = exercises[exercises["exercise_id"].isin(rules_map.index)].copy()
        r_vals = candidates["exercise_id"].map(rules_map).fillna(0.0).to_numpy(dtype=float)
        c_vals = candidates["exercise_id"].map(content_scores).fillna(0.0).to_numpy(dtype=float)
        p_vals = candidates["exercise_id"].map(pop_norm).fillna(0.0).to_numpy(dtype=float)

        if has_history:
            candidates["hybrid_score"] = alpha_rules * r_vals + beta_content * c_vals + gamma_pop * p_vals
        else:
            # Cold-start utilisateur : poids renforcé sur règles et sécurité
            candidates["hybrid_score"] = 0.75 * r_vals + 0.25 * p_vals

        candidates = candidates[~candidates["exercise_id"].isin(seen)]
        return candidates.sort_values("hybrid_score", ascending=False).head(top_k)["exercise_id"].tolist()

    return _recommend


def demo_cold_start_user(
    exercises: pd.DataFrame,
    pop_scores: pd.Series,
    train_df: pd.DataFrame,
    item_vectors: np.ndarray,
    top_k: int = 5,
) -> pd.DataFrame:
    """Simule un nouvel utilisateur sans historique (cold-start user) avec contrainte genou."""
    new_user = pd.Series(
        {
            "user_id": "U_NEW_001",
            "age": 34,
            "goal": "perte_poids",
            "level": "debutant",
            "constraint": "genou",
            "sessions_per_week": 3,
        }
    )
    hybrid_fn = make_hybrid_recommender(train_df, item_vectors)
    rec_ids = hybrid_fn(new_user, exercises, pop_scores, top_k=top_k, seen_exercises=set())
    return exercises[exercises["exercise_id"].isin(rec_ids)][
        ["exercise_id", "name", "category", "difficulty", "contraindication"]
    ]


def demo_cold_start_exercise(
    exercises: pd.DataFrame,
    item_vectors: np.ndarray,
    top_k: int = 5,
) -> pd.DataFrame:
    """Simule un nouvel exercice sans interaction (cold-start item) via similarité de contenu."""
    target_idx = 0
    target_id = exercises.loc[target_idx, "exercise_id"]
    sims = item_vectors @ item_vectors[target_idx]

    df = exercises[["exercise_id", "name", "category", "equipment", "difficulty"]].copy()
    df["similarity_to_new_item"] = np.round(sims, 4)
    df = df[df["exercise_id"] != target_id].sort_values("similarity_to_new_item", ascending=False)
    print(f"\nExercices proches du nouvel exercice {target_id} ({exercises.loc[target_idx, 'name']}) :")
    return df.head(top_k)


def main() -> None:
    data_dir = _resolve_data_dir()
    users, exercises, interactions = load_processed_data(data_dir)
    train_df, test_df = train_test_split_by_user(interactions, test_ratio=0.2, seed=42)
    pop_scores = fit_popularity_scores(train_df, exercises)

    _, item_vectors = build_exercise_feature_matrix(exercises)

    content_fn = make_content_recommender(train_df, item_vectors)
    hybrid_fn = make_hybrid_recommender(train_df, item_vectors)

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
        evaluate_recommender(
            "Content-Based (Algo 2)",
            content_fn,
            users,
            exercises,
            train_df,
            test_df,
            pop_scores,
            k=10,
        ),
        evaluate_recommender(
            "Hybrid (Rules + Content + Pop)",
            hybrid_fn,
            users,
            exercises,
            train_df,
            test_df,
            pop_scores,
            k=10,
        ),
    ]

    print("=== Tableau comparatif consolidé (Top-10) ===")
    print(pd.DataFrame(results).to_string(index=False))

    print("\n=== Démarrage à froid : nouvel utilisateur (contrainte genou) ===")
    print(demo_cold_start_user(exercises, pop_scores, train_df, item_vectors, top_k=5).to_string(index=False))

    print("\n=== Démarrage à froid : nouvel exercice ===")
    print(demo_cold_start_exercise(exercises, item_vectors, top_k=5).to_string(index=False))


if __name__ == "__main__":
    main()