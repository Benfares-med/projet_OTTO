# OTTO : système de recommandation multi-objectifs

Projet réalisé sur la compétition Kaggle [OTTO – Multi-Objective Recommender System](https://www.kaggle.com/competitions/otto-recommender-system). À partir du début d'une session d'achat sur le site e-commerce allemand OTTO, il faut prédire ce que le client fera ensuite.

> Les soumissions ont été faites **après la date limite** (*late submission*). Les scores sont réels et vérifiables sur Kaggle, mais il n'y a pas de classement officiel.

## Objectif

Pour chaque session de test, prédire jusqu'à **20 produits** (`aid`) pour chacun de ces trois types d'action :

| Type | Cible |
|---|---|
| `clicks` | le **prochain** produit cliqué |
| `carts` | **tous** les produits ajoutés au panier ensuite |
| `orders` | **tous** les produits commandés ensuite |

**Métrique :** Recall@20 pondéré, avec 10 % pour `clicks`, 30 % pour `carts` et 60 % pour `orders`.

## Données

- 216 millions d'événements (clic, panier, commande), environ 12 millions de sessions, 1,8 million de produits.
- Fichiers d'origine : `train.jsonl` et `test.jsonl` (environ 11 Go au total).
- **Les données ne sont pas dans ce dépôt** (taille, et règlement de la compétition). Téléchargement, après avoir accepté le règlement sur la page de la compétition :

```bash
pip install kaggle
kaggle competitions download -c otto-recommender-system
```

Le jeton d'API Kaggle doit rester **en dehors du dépôt** (`~/.kaggle/access_token`).

## Méthode

Pipeline en deux étages, **sans réseau de neurones** : un étage de comptage pour trouver des candidats, un modèle appris pour les classer.

```
JSONL (11 Go) -> Parquet -> candidats (80 par session) -> 34 variables -> XGBoost (GPU) -> top 20 par type
```

### 1. Préparation des données

Conversion du JSONL en Parquet, par morceaux, pour tenir en mémoire : une ligne par événement, types encodés en entiers (`clicks=0`, `carts=1`, `orders=2`).

### 2. Génération de candidats (5 sources)

- **Produits déjà vus** dans la session.
- **4 matrices de co-visitation**, construites par morceaux (calcul reprenable) :
  - tout vers tout, fenêtre de 24 h ;
  - produit vu vers produit ajouté au panier ou commandé ;
  - panier/commande vers panier/commande, fenêtre de 14 jours ;
  - produit suivant dans l'heure, pondéré par la proximité temporelle.
- **Word2Vec** entraîné sur les séquences de produits des sessions. Les 40 voisins de chaque produit sont calculés par similarité cosinus sur GPU.

### 3. Reranking

- **XGBoost** (`binary:logistic`, GPU), **un modèle par type d'action**, avec arrêt anticipé.
- 34 variables par couple session-produit : nombre de clics, paniers et commandes du produit dans la session, récence, position, score et nombre de voisins de chaque source, popularité du produit, taux de panier et de commande, longueur et durée de la session.

### 4. Validation locale

Un morceau de `train` est réservé. Chaque session y est coupée en deux (début en entrée, fin en vérité à prédire) et le Recall@20 pondéré est calculé comme dans la compétition. Les matrices de co-visitation et la popularité sont reconstruites **sans** ce morceau, pour éviter toute fuite. Cela permet de comparer des versions entre elles sans attendre l'envoi sur Kaggle. Seules les comparaisons faites **sur les mêmes sessions** sont valables : le score local n'est pas comparable au score Kaggle.

## Résultats

| Version | Description | Public | Privé |
|---|---|---|---|
| Baseline | co-visitation + formule fixe | 0,54978 | 0,54887 |
| v1 | + XGBoost (60 candidats, 10 variables) | 0,56376 | 0,56302 |
| v2 | 80 candidats, 22 variables, plus de sessions | 0,56695 | 0,56579 |
| **v3b** | **5 sources de candidats dont Word2Vec, 34 variables** | **0,57074** | **0,56957** |

La meilleure version gagne environ +0,021 en public par rapport à la baseline. L'écart entre score public et privé reste faible (environ 0,001), ce qui indique l'absence de sur-apprentissage sur le classement public.

## Installation

Python : `[Python 3.14.3]`

```bash
pip install -r requirements.txt
# PyTorch avec CUDA 12.4 (GPU NVIDIA) :
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
```

Bibliothèques principales : Polars, Pandas, PyArrow, NumPy, XGBoost, Gensim, PyTorch.

## Reproduire

1. Télécharger les données (voir plus haut) et adapter le chemin des fichiers en haut du notebook.
2. Ouvrir `codePython_Projet.ipynb` et exécuter les cellules **dans l'ordre** : conversion en Parquet, matrices de co-visitation, validation locale, candidats et variables, Word2Vec, entraînement XGBoost, génération de la soumission.
3. Compresser le CSV en `.zip` avant l'envoi sur Kaggle, puis le soumettre :

```bash
kaggle competitions submit -c otto-recommender-system -f submission.zip -m "description"
```

Les étapes les plus longues (conversion, co-visitation, inférence sur le test) prennent de quelques dizaines de minutes à plus d'une heure. Les fichiers intermédiaires sont régénérés localement et ne sont pas versionnés.

## Matériel

Ordinateur portable avec GPU NVIDIA RTX 4050 (6 Go de VRAM). Les traitements lourds sont faits par morceaux pour limiter la mémoire.

## Limites et pistes d'amélioration

- Entraînement sur environ 200 000 sessions seulement.
- 80 candidats par session, là où les meilleures solutions en utilisent plus de 1 000.
- Pas de réseau de neurones (GRU, Transformer) pour produire des candidats.
- Pistes : `LGBMRanker` avec échantillonnage des négatifs pour entraîner sur beaucoup plus de sessions, davantage de variables sur les produits (popularité par fenêtre de temps), ensemble de plusieurs rerankers.

## Contenu du dépôt

```
otto-recsys/
├── README.md              ← le plus important
├── requirements.txt
├── .gitignore
├── src/
│   ├── convert.py         ← JSONL vers Parquet
│   ├── covisit.py         ← matrice de co-visitation
│   ├── covisit_buy.py     ← matrice panier/commande
│   ├── covisit_extra.py   ← matrices b2b et short
│   └── predict.py         ← baseline
├── notebooks/
│   └── Python_Projet.ipynb   ← validation, XGBoost, Word2Vec, v3b
└── docs/
    └── scores.png         ← capture de la page Submissions de Kaggle
```

## Liens

- Vidéo : [Vidéo explicative du Projet](https://drive.google.com/file/d/18KJ_cidIcsxyyJ7rM3yBFQi47cYr8ltM/view?usp=drive_link)
- Compétition : [lien de compétition](https://www.kaggle.com/competitions/otto-recommender-system)

## Auteur

[BEN FARES Mohamed] : Master WISD / EID², [2026/2027]
