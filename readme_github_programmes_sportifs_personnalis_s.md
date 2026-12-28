# 🏋️ Programmes sportifs personnalisés — Système de recommandation

Mini-projet **n°11** (*Thème C : Alimentation, bien-être et santé*).

Ce projet implémente un **système de recommandation d'exercices et de programmes sportifs** adapté au profil de chaque utilisateur (objectif, niveau, contraintes articulaires). Il compare plusieurs approches de recommandation, gère le **démarrage à froid** (*cold start*) et expose les résultats via une **API FastAPI** connectée à une **interface web Next.js**.

---

## 🎯 Objectifs du projet

Contrairement à une recommandation classique de divertissement, la recommandation sportive impose des **contraintes de sécurité** : un utilisateur ayant une blessure au genou ou un niveau débutant ne doit pas recevoir d'exercices inadaptés, même s'ils sont très populaires.

Le projet couvre les éléments suivants :
1. **Jeu de données simulé** reproductible (utilisateurs, exercices, interactions), nettoyage et analyse exploratoire (sparsité, biais de popularité).
2. **Base de référence (*Baseline*)** : recommandation par popularité lissée et prédiction de note par moyenne.
3. **Algorithme 1 — Règles & profil utilisateur** : filtrage strict des contre-indications articulaires et score d'adéquation objectif/niveau.
4. **Algorithme 2 — Filtrage par contenu** : vectorisation des caractéristiques des exercices (one-hot + normalisation) et similarité cosinus avec le profil utilisateur.
5. **Approche hybride** : combinaison pondérée des règles métier, du filtrage par contenu et de la popularité.
6. **Gestion du démarrage à froid** : pour un nouvel utilisateur (sans historique) et pour un nouvel exercice (sans interaction).
7. **Évaluation comparative** : Précision@10, Rappel@10, NDCG@10, couverture du catalogue et diversité intra-liste.
8. **Démonstration interactive** : interface web Next.js consommant l'API Python FastAPI.

---

## 🗂️ Structure du projet

```text
CUSTOMIZED-WORKOUT-PROGRAMS/
└── src/
    ├── data/
    │   └── processed/                  # Données générées et nettoyées (CSV)
    │       ├── users.csv
    │       ├── exercises.csv
    │       └── interactions.csv
    ├── web_page/                       # Interface web Next.js
    │   ├── app/
    │   │   ├── layout.jsx
    │   │   ├── page.jsx                # Page principale de démonstration
    │   │   └── globals.css
    │   └── package.json
    ├── partie1_eda.py                  # Génération, nettoyage et EDA
    ├── partie2_baseline_rules.py       # Split train/test, popularité, règles & métriques
    ├── partie3_content_hybrid_coldstart.py  # Contenu, hybride & démarrage à froid
    └── api.py                          # API FastAPI exposant les recommandations
```

---

## ⚙️ Installation

### Prérequis
- **Python 3.10+** (recommandé)
- **Node.js 18+** et `npm` (pour l'interface Next.js)

### 1. Cloner le dépôt
```bash
git clone <url-du-depot>
cd CUSTOMIZED-WORKOUT-PROGRAMS
```

### 2. Installer les dépendances Python
```bash
pip install numpy pandas fastapi uvicorn pydantic
```

### 3. Installer les dépendances Next.js
```bash
cd src/web_page
npm install
cd ../..
```

---

## 🚀 Utilisation étape par étape

### Étape 1 : Générer et explorer les données
Depuis le dossier `src/` :
```bash
cd src
python partie1_eda.py
```
Ce script génère `users.csv`, `exercises.csv` et `interactions.csv` dans `src/data/processed/`, nettoie les anomalies (doublons, valeurs manquantes, bornage des notes) et affiche les indicateurs d'analyse exploratoire (sparsité de la matrice, part du Top 10, cas de démarrage à froid).

### Étape 2 : Tester la base de référence et les règles métier
```bash
python partie2_baseline_rules.py
```
Effectue le découpage *train/test* par utilisateur, calcule l'erreur de référence (RMSE / MAE) et compare la **Baseline Popularité** avec **Règles + Profil** sur le Top-10.

### Étape 3 : Comparer tous les algorithmes et le démarrage à froid
```bash
python partie3_content_hybrid_coldstart.py
```
Affiche le tableau comparatif complet (Popularité, Règles + Profil, Filtrage par contenu, Hybride) ainsi que deux démonstrations de démarrage à froid (nouvel utilisateur avec contrainte genou et nouvel exercice).

### Étape 4 : Lancer l'API FastAPI
Toujours depuis `src/` :
```bash
uvicorn api:app --reload --port 8000
```
L'API est accessible sur `http://127.0.0.1:8000` (documentation interactive Swagger disponible sur `http://127.0.0.1:8000/docs`).

### Étape 5 : Lancer l'interface web Next.js
Dans un **second terminal**, depuis `src/web_page/` :
```bash
cd src/web_page
npm run dev
```
Ouvre ensuite **`http://localhost:3000`** dans ton navigateur.

> **Astuce :** si ton API tourne sur une autre adresse ou un autre port, crée un fichier `src/web_page/.env.local` contenant :
> ```env
> NEXT_PUBLIC_API_URL=http://127.0.0.1:8000
> ```

---

## 🔌 Endpoints de l'API (`src/api.py`)

| Méthode | Route | Description |
| :--- | :--- | :--- |
| `GET` | `/health` | État de l'API et taille du jeu de données |
| `GET` | `/users` | Liste des utilisateurs avec nombre d'interactions (*train*) et statut *cold-start* |
| `GET` | `/metrics?k=10` | Tableau comparatif des métriques (`Precision@K`, `Recall@K`, `NDCG@K`, couverture, diversité) |
| `GET` | `/recommendations/{user_id}` | Recommandations pour un utilisateur existant (`algorithm`, `top_k`, `exclude_seen`) |
| `POST` | `/recommendations/cold-start` | Recommandations pour un nouvel utilisateur simulé (sans historique) |
| `GET` | `/exercises/{exercise_id}/similar` | Exercices les plus proches par similarité cosinus (*cold-start* exercice) |

---

## 🧠 Fonctionnement des algorithmes

- **Popularité lissée (*Baseline*)** : score combinant le logarithme du nombre d'interactions et une note moyenne lissée (bayésienne) pour éviter qu'un exercice très peu noté ne domine le classement.
- **Règles + Profil** : exclusion stricte des exercices en conflit avec la contrainte articulaire de l'utilisateur (`genou`, `dos`, `epaule`), puis pondération selon l'objectif (`perte_poids`, `prise_masse`, `cardio`, `mobilite`), l'écart de niveau et la popularité.
- **Filtrage par contenu** : chaque exercice est représenté par un vecteur normalisé $L_2$ (catégorie, équipement, zone ciblée, contre-indication, difficulté et durée). Le profil utilisateur est la moyenne pondérée des exercices qu'il a appréciés ($\text{note} \ge 3{,}5$). La recommandation utilise la similarité cosinus.
- **Hybride** : fusionne les trois signaux :
  $$\text{Score} = 0{,}45 \times \text{Règles} + 0{,}35 \times \text{Contenu} + 0{,}20 \times \text{Popularité}$$
  En cas d'absence d'historique (*cold-start* utilisateur), le modèle bascule automatiquement sur une combinaison renforcée **Règles (75 %) + Popularité (25 %)**.

---

## 📊 Métriques d'évaluation

- **Précision (Top 10)** : proportion d'exercices pertinents parmi les 10 recommandés.
- **Rappel (Top 10)** : proportion des exercices pertinents de l'utilisateur retrouvés dans le Top 10.
- **Qualité du classement (`NDCG@10`)** : évalue l'ordre des recommandations en valorisant les bons résultats placés en haut de liste.
- **Couverture du catalogue** : part des exercices du catalogue effectivement recommandée au moins une fois.
- **Diversité intra-liste** : variété des catégories d'exercices au sein d'un même Top-K.