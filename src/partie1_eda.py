from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


def generate_simulated_data(
    n_users: int = 300,
    n_exercises: int = 80,
    n_interactions: int = 4500,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Génère un jeu de données simulé : profils utilisateurs, exercices et interactions."""
    rng = np.random.default_rng(seed)

    # 1. Profils utilisateurs
    goals = ["perte_poids", "prise_masse", "cardio", "mobilite"]
    levels = ["debutant", "intermediaire", "avance"]
    constraints = ["aucune", "genou", "dos", "epaule"]

    users = pd.DataFrame(
        {
            "user_id": [f"U{i:04d}" for i in range(n_users)],
            "age": rng.integers(18, 60, size=n_users),
            "goal": rng.choice(goals, size=n_users, p=[0.35, 0.30, 0.20, 0.15]),
            "level": rng.choice(levels, size=n_users, p=[0.40, 0.40, 0.20]),
            "constraint": rng.choice(constraints, size=n_users, p=[0.55, 0.15, 0.20, 0.10]),
            "sessions_per_week": rng.integers(2, 7, size=n_users),
        }
    )

    # 2. Catalogue d'exercices
    categories = ["musculation", "cardio", "hiit", "mobilite", "core"]
    equipment = ["aucun", "halteres", "elastique", "machine", "tapis"]
    target_zones = ["full_body", "haut_corps", "bas_corps", "dos", "cardio"]

    # Popularité biaisée (loi de puissance) pour simuler un biais de popularité réaliste
    raw_pop = rng.pareto(a=1.6, size=n_exercises) + 0.1
    exercise_probs = raw_pop / raw_pop.sum()

    exercises = pd.DataFrame(
        {
            "exercise_id": [f"E{i:03d}" for i in range(n_exercises)],
            "name": [f"Exercice_{i:03d}" for i in range(n_exercises)],
            "category": rng.choice(categories, size=n_exercises),
            "equipment": rng.choice(equipment, size=n_exercises),
            "target_zone": rng.choice(target_zones, size=n_exercises),
            "difficulty": rng.integers(1, 4, size=n_exercises),  # 1: débutant, 2: intermédiaire, 3: avancé
            "duration_min": rng.integers(5, 35, size=n_exercises),
            "contraindication": rng.choice(
                ["aucune", "genou", "dos", "epaule"],
                size=n_exercises,
                p=[0.65, 0.12, 0.13, 0.10],
            ),
            "base_popularity": exercise_probs,
        }
    )

    # 3. Interactions (notes implicites/explicites + complétion)
    sampled_user_idx = rng.integers(0, n_users, size=n_interactions)
    sampled_ex_idx = rng.choice(n_exercises, size=n_interactions, p=exercise_probs)

    user_level_map = dict(zip(users["user_id"], users["level"]))
    level_to_num = {"debutant": 1, "intermediaire": 2, "avance": 3}

    rows = []
    for u_idx, e_idx in zip(sampled_user_idx, sampled_ex_idx):
        u_id = users.loc[u_idx, "user_id"]
        e_id = exercises.loc[e_idx, "exercise_id"]
        diff = int(exercises.loc[e_idx, "difficulty"])
        u_lvl = level_to_num[user_level_map[u_id]]

        # Note influencée par l'adéquation difficulté / niveau + bruit
        fit_bonus = 0.8 if diff == u_lvl else (-0.7 if abs(diff - u_lvl) >= 2 else 0.1)
        rating = float(np.clip(np.round(3.6 + fit_bonus + rng.normal(0, 0.9)), 1, 5))
        completed = int(rating >= 3 and rng.random() > 0.15)

        rows.append(
            {
                "user_id": u_id,
                "exercise_id": e_id,
                "rating": rating,
                "completed": completed,
                "session_day": int(rng.integers(1, 91)),
            }
        )

    interactions = pd.DataFrame(rows)

    # Injection volontaire de quelques anomalies pour tester le nettoyage
    dup_sample = interactions.sample(n=15, random_state=seed)
    interactions = pd.concat([interactions, dup_sample], ignore_index=True)
    interactions.loc[interactions.sample(n=10, random_state=seed).index, "rating"] = np.nan

    return users, exercises, interactions


def clean_data(
    users: pd.DataFrame,
    exercises: pd.DataFrame,
    interactions: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Nettoie les tables : doublons, valeurs manquantes, bornes et intégrité référentielle."""
    users_clean = users.drop_duplicates(subset=["user_id"]).copy()
    exercises_clean = exercises.drop_duplicates(subset=["exercise_id"]).copy()

    valid_users = set(users_clean["user_id"])
    valid_exercises = set(exercises_clean["exercise_id"])

    inter_clean = interactions.copy()
    inter_clean = inter_clean[
        inter_clean["user_id"].isin(valid_users) & inter_clean["exercise_id"].isin(valid_exercises)
    ]
    inter_clean = inter_clean.dropna(subset=["rating"])
    inter_clean["rating"] = inter_clean["rating"].clip(1.0, 5.0)

    # Agrégation des doublons (user_id, exercise_id) par moyenne des notes
    inter_clean = (
        inter_clean.groupby(["user_id", "exercise_id"], as_index=False)
        .agg(
            rating=("rating", "mean"),
            completed=("completed", "max"),
            interactions_count=("session_day", "count"),
            last_day=("session_day", "max"),
        )
    )

    return users_clean, exercises_clean, inter_clean


def compute_eda_metrics(
    users: pd.DataFrame,
    exercises: pd.DataFrame,
    interactions: pd.DataFrame,
) -> dict[str, object]:
    """Calcule la sparsité, la distribution des notes et les statistiques de popularité."""
    n_users = users["user_id"].nunique()
    n_exercises = exercises["exercise_id"].nunique()
    n_pairs = len(interactions)

    total_matrix_cells = n_users * n_exercises
    density = n_pairs / total_matrix_cells if total_matrix_cells else 0.0
    sparsity = 1.0 - density

    user_counts = interactions.groupby("user_id")["exercise_id"].count()
    item_counts = interactions.groupby("exercise_id")["user_id"].count()

    # Détection des cas de démarrage à froid (0 interaction dans le log)
    cold_users = set(users["user_id"]) - set(interactions["user_id"])
    cold_exercises = set(exercises["exercise_id"]) - set(interactions["exercise_id"])

    popularity_df = (
        exercises[["exercise_id", "name", "category", "difficulty"]]
        .merge(item_counts.rename("n_interactions"), on="exercise_id", how="left")
        .fillna({"n_interactions": 0})
        .sort_values("n_interactions", ascending=False)
    )

    top_10_share = (
        popularity_df.head(10)["n_interactions"].sum() / max(n_pairs, 1)
    )

    return {
        "n_users": n_users,
        "n_exercises": n_exercises,
        "n_interactions_clean": n_pairs,
        "sparsity": round(sparsity, 4),
        "density": round(density, 4),
        "cold_users_count": len(cold_users),
        "cold_exercises_count": len(cold_exercises),
        "rating_mean": round(float(interactions["rating"].mean()), 3),
        "rating_std": round(float(interactions["rating"].std()), 3),
        "user_interactions_median": float(user_counts.median()),
        "item_interactions_median": float(item_counts.median()),
        "top_10_exercises_share": round(float(top_10_share), 4),
        "top_exercises": popularity_df.head(10),
    }


def save_outputs(
    users: pd.DataFrame,
    exercises: pd.DataFrame,
    interactions: pd.DataFrame,
    output_dir: Path = Path("data/processed"),
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    users.to_csv(output_dir / "users.csv", index=False)
    exercises.to_csv(output_dir / "exercises.csv", index=False)
    interactions.to_csv(output_dir / "interactions.csv", index=False)


def main() -> None:
    users_raw, exercises_raw, inter_raw = generate_simulated_data()
    users, exercises, interactions = clean_data(users_raw, exercises_raw, inter_raw)

    metrics = compute_eda_metrics(users, exercises, interactions)

    print("=== Résumé EDA - Partie 1 ===")
    for k, v in metrics.items():
        if k != "top_exercises":
            print(f"- {k}: {v}")

    print("\nTop 10 exercices les plus populaires :")
    print(metrics["top_exercises"].to_string(index=False))

    save_outputs(users, exercises, interactions)
    print("\nFichiers enregistrés dans data/processed/")


if __name__ == "__main__":
    main()