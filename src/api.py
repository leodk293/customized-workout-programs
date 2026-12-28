from __future__ import annotations

from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from partie2_baseline_rules import (
    evaluate_recommender,
    fit_popularity_scores,
    load_processed_data,
    recommend_popularity,
    recommend_rules_profile,
    train_test_split_by_user,
)
from partie3_content_hybrid_coldstart import (
    build_exercise_feature_matrix,
    make_content_recommender,
    make_hybrid_recommender,
)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data" / "processed"

app = FastAPI(title="Customized Workout Programs - Recommender API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class ColdStartUserRequest(BaseModel):
    age: int = Field(default=30, ge=14, le=90)
    goal: Literal["perte_poids", "prise_masse", "cardio", "mobilite"] = "perte_poids"
    level: Literal["debutant", "intermediaire", "avance"] = "debutant"
    constraint: Literal["aucune", "genou", "dos", "epaule"] = "aucune"
    sessions_per_week: int = Field(default=3, ge=1, le=7)
    algorithm: Literal["popularity", "rules", "content", "hybrid"] = "hybrid"
    top_k: int = Field(default=10, ge=1, le=30)


class RecommenderState:
    def __init__(self) -> None:
        self.users, self.exercises, self.interactions = load_processed_data(DATA_DIR)
        self.train_df, self.test_df = train_test_split_by_user(self.interactions, test_ratio=0.2, seed=42)
        self.pop_scores = fit_popularity_scores(self.train_df, self.exercises)
        _, self.item_vectors = build_exercise_feature_matrix(self.exercises)

        self.content_fn = make_content_recommender(self.train_df, self.item_vectors)
        self.hybrid_fn = make_hybrid_recommender(self.train_df, self.item_vectors)

        self.train_seen: dict[str, set[str]] = (
            self.train_df.groupby("user_id")["exercise_id"].apply(set).to_dict()
        )
        self.exercise_map: dict[str, dict[str, object]] = (
            self.exercises.set_index("exercise_id").to_dict(orient="index")
        )
        self._metrics_cache: list[dict[str, object]] | None = None

    def get_metrics(self, k: int = 10) -> list[dict[str, object]]:
        if self._metrics_cache is not None:
            return self._metrics_cache

        self._metrics_cache = [
            evaluate_recommender(
                "Popularity (Baseline)",
                recommend_popularity,
                self.users,
                self.exercises,
                self.train_df,
                self.test_df,
                self.pop_scores,
                k=k,
            ),
            evaluate_recommender(
                "Rules + Profile",
                recommend_rules_profile,
                self.users,
                self.exercises,
                self.train_df,
                self.test_df,
                self.pop_scores,
                k=k,
            ),
            evaluate_recommender(
                "Content-Based",
                self.content_fn,
                self.users,
                self.exercises,
                self.train_df,
                self.test_df,
                self.pop_scores,
                k=k,
            ),
            evaluate_recommender(
                "Hybrid",
                self.hybrid_fn,
                self.users,
                self.exercises,
                self.train_df,
                self.test_df,
                self.pop_scores,
                k=k,
            ),
        ]
        return self._metrics_cache

    def format_recommendations(self, exercise_ids: list[str]) -> list[dict[str, object]]:
        items: list[dict[str, object]] = []
        for rank, ex_id in enumerate(exercise_ids, start=1):
            meta = self.exercise_map.get(ex_id, {})
            items.append(
                {
                    "rank": rank,
                    "exercise_id": ex_id,
                    "name": meta.get("name", ex_id),
                    "category": meta.get("category", ""),
                    "equipment": meta.get("equipment", ""),
                    "target_zone": meta.get("target_zone", ""),
                    "difficulty": int(meta.get("difficulty", 1)),
                    "duration_min": int(meta.get("duration_min", 15)),
                    "contraindication": meta.get("contraindication", "aucune"),
                }
            )
        return items

    def run_recommender(
        self,
        user_row: pd.Series,
        algorithm: str,
        top_k: int,
        seen: set[str],
    ) -> list[str]:
        if algorithm == "popularity":
            return recommend_popularity(user_row, self.exercises, self.pop_scores, top_k=top_k, seen_exercises=seen)
        if algorithm == "rules":
            return recommend_rules_profile(user_row, self.exercises, self.pop_scores, top_k=top_k, seen_exercises=seen)
        if algorithm == "content":
            return self.content_fn(user_row, self.exercises, self.pop_scores, top_k=top_k, seen_exercises=seen)
        return self.hybrid_fn(user_row, self.exercises, self.pop_scores, top_k=top_k, seen_exercises=seen)


state = RecommenderState()


@app.get("/health")
def health() -> dict[str, object]:
    return {
        "status": "ok",
        "users": int(len(state.users)),
        "exercises": int(len(state.exercises)),
        "interactions": int(len(state.interactions)),
    }


@app.get("/users")
def list_users() -> list[dict[str, object]]:
    cols = ["user_id", "age", "goal", "level", "constraint", "sessions_per_week"]
    records = state.users[cols].to_dict(orient="records")
    for r in records:
        r["train_interactions"] = len(state.train_seen.get(str(r["user_id"]), set()))
        r["is_cold_start"] = r["train_interactions"] == 0
    return records


@app.get("/metrics")
def metrics(k: int = Query(default=10, ge=1, le=20)) -> dict[str, object]:
    return {"k": k, "results": state.get_metrics(k=k)}


@app.get("/recommendations/{user_id}")
def recommendations_for_user(
    user_id: str,
    algorithm: Literal["popularity", "rules", "content", "hybrid"] = "hybrid",
    top_k: int = Query(default=10, ge=1, le=30),
    exclude_seen: bool = True,
) -> dict[str, object]:
    matches = state.users[state.users["user_id"] == user_id]
    if matches.empty:
        raise HTTPException(status_code=404, detail=f"Utilisateur introuvable : {user_id}")

    user_row = matches.iloc[0]
    seen = state.train_seen.get(user_id, set()) if exclude_seen else set()
    rec_ids = state.run_recommender(user_row, algorithm=algorithm, top_k=top_k, seen=seen)

    return {
        "mode": "existing_user",
        "user": {
            "user_id": str(user_row["user_id"]),
            "age": int(user_row["age"]),
            "goal": str(user_row["goal"]),
            "level": str(user_row["level"]),
            "constraint": str(user_row["constraint"]),
            "sessions_per_week": int(user_row["sessions_per_week"]),
            "is_cold_start": len(state.train_seen.get(user_id, set())) == 0,
        },
        "algorithm": algorithm,
        "top_k": top_k,
        "recommendations": state.format_recommendations(rec_ids),
    }


@app.post("/recommendations/cold-start")
def recommendations_cold_start(payload: ColdStartUserRequest) -> dict[str, object]:
    user_row = pd.Series(
        {
            "user_id": "U_COLD_DEMO",
            "age": payload.age,
            "goal": payload.goal,
            "level": payload.level,
            "constraint": payload.constraint,
            "sessions_per_week": payload.sessions_per_week,
        }
    )
    rec_ids = state.run_recommender(user_row, algorithm=payload.algorithm, top_k=payload.top_k, seen=set())
    return {
        "mode": "cold_start_user",
        "user": {**payload.model_dump(exclude={"algorithm", "top_k"}), "user_id": "U_COLD_DEMO", "is_cold_start": True},
        "algorithm": payload.algorithm,
        "top_k": payload.top_k,
        "recommendations": state.format_recommendations(rec_ids),
    }


@app.get("/exercises/{exercise_id}/similar")
def similar_exercises(
    exercise_id: str,
    top_k: int = Query(default=5, ge=1, le=20),
) -> dict[str, object]:
    ids = state.exercises["exercise_id"].tolist()
    if exercise_id not in ids:
        raise HTTPException(status_code=404, detail=f"Exercice introuvable : {exercise_id}")

    idx = ids.index(exercise_id)
    sims = state.item_vectors @ state.item_vectors[idx]
    order = np.argsort(-sims)

    similar: list[dict[str, object]] = []
    for i in order:
        cand_id = ids[int(i)]
        if cand_id == exercise_id:
            continue
        row = state.exercises.iloc[int(i)]
        similar.append(
            {
                "exercise_id": cand_id,
                "name": str(row["name"]),
                "category": str(row["category"]),
                "equipment": str(row["equipment"]),
                "difficulty": int(row["difficulty"]),
                "similarity": round(float(sims[int(i)]), 4),
            }
        )
        if len(similar) >= top_k:
            break

    return {"exercise_id": exercise_id, "similar": similar}