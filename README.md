# IoT-Edge Defender
## Lightweight IoT Intrusion Detection System

**Projet 10 – Intelligence Artificielle pour la Cybersécurité | EMSI**

IoT-Edge Defender est un système intelligent de détection d'intrusions destiné aux environnements IoT. Il exploite des modèles de Machine Learning et de Deep Learning pour identifier quatre catégories de trafic : **Benign, DDoS, Mirai et Recon**.

Le projet compare plusieurs architectures de détection, optimise leur déploiement avec ONNX et la quantification INT8, puis évalue leurs performances en matière de classification, de consommation mémoire et de rapidité d'inférence.

---

## Sommaire

- [1. Objectifs du projet](#1-objectifs-du-projet)
- [2. Architecture générale](#2-architecture-générale)
- [3. Dataset CICIoT2023](#3-dataset-ciciot2023)
- [4. Méthodologie expérimentale](#4-méthodologie-expérimentale)
- [5. Modèles développés](#5-modèles-développés)
- [6. Résultats de classification](#6-résultats-de-classification)
- [7. Optimisation et déploiement ONNX](#7-optimisation-et-déploiement-onnx)
- [8. Benchmark Edge](#8-benchmark-edge)
- [9. Dashboard Streamlit](#9-dashboard-streamlit)
- [10. Analyse des erreurs et limites](#10-analyse-des-erreurs-et-limites)
- [11. Installation](#11-installation)
- [12. Exécution du projet](#12-exécution-du-projet)
- [13. Tests](#13-tests)
- [14. Déploiement sur Raspberry Pi](#14-déploiement-sur-raspberry-pi)
- [15. Structure du projet](#15-structure-du-projet)
- [16. Perspectives d'amélioration](#16-perspectives-damélioration)
- [17. Références](#17-références)

---

## 1. Objectifs du projet

L'objectif principal est de concevoir un système de détection d'intrusions capable de reconnaître différents comportements malveillants dans le trafic IoT, tout en restant adapté à des ressources matérielles limitées.

Les objectifs spécifiques sont :

- Exploiter le dataset CICIoT2023 pour entraîner et évaluer les modèles.
- Préparer et nettoyer les données avant leur utilisation.
- Comparer des modèles Random Forest et MLP.
- Évaluer les performances à l'aide de métriques adaptées à la détection d'intrusions.
- Exporter les modèles au format ONNX.
- Étudier l'effet de la quantification dynamique INT8.
- Mesurer la latence, le débit d'inférence, la taille des modèles et leur consommation mémoire.
- Développer une interface interactive pour tester les modèles et consulter les résultats.

## 2. Architecture générale

Le système est organisé autour de cinq étapes principales :

1. **Préparation des données :** nettoyage, filtrage, suppression des doublons et préparation des caractéristiques.
2. **Entraînement :** apprentissage des modèles Random Forest et MLP.
3. **Évaluation :** comparaison des performances sur les données de test.
4. **Optimisation :** export ONNX et quantification dynamique INT8.
5. **Exploitation :** benchmark et visualisation à travers un dashboard Streamlit.

## 3. Dataset CICIoT2023

Le projet utilise le dataset **CICIoT2023**, publié par le Canadian Institute for Cybersecurity.

Source officielle : https://www.unb.ca/cic/datasets/iotdataset-2023.html

### 3.1 Catégories étudiées

Quatre catégories sont retenues :

| Catégorie | Description |
|---|---|
| Benign | Trafic réseau légitime |
| DDoS | Attaques par déni de service distribué |
| Mirai | Activités associées au botnet Mirai |
| Recon | Activités de reconnaissance réseau |

### 3.2 Fichier source

Les expériences reposent sur un fichier agrégé unique :

`data/raw/Merged01.csv`

Ce fichier constitue la source des données utilisées dans le pipeline expérimental. Il contient les catégories retenues sous une forme regroupée.

### 3.3 Audit et nettoyage

Le prétraitement comprend :

- Suppression des valeurs manquantes.
- Suppression des valeurs infinies.
- Élimination des doublons exacts.
- Traitement des conflits de labels.
- Filtrage des catégories sélectionnées.
- Sous-échantillonnage stratifié proportionnel par catégorie.
- Conservation des caractéristiques numériques retenues pour l'apprentissage.

**Doublons supprimés :** 155 237 lignes en double, soit environ 26,7 % du dataset brut, ont été retirées avant la séparation des données. CICIoT2023 contient de nombreux flux répétés, notamment dans les catégories Benign et DDoS. Leur conservation aurait pu provoquer une présence de flux identiques dans plusieurs ensembles et fausser l'évaluation des modèles.

Cette opération est documentée dans `meta.json`, à travers la clé `exact_duplicates_removed`.

**Conflits de labels :** 12 lignes présentaient des caractéristiques identiques associées à des labels différents. Elles ont été retirées. Cette opération est suivie par `rows_label_conflict_removed`.

**Valeurs invalides :** 13 lignes contenant des valeurs NaN ou infinies ont été retirées. Cette opération est documentée par `rows_with_nan_or_inf`.

### 3.4 Caractéristiques utilisées

Après préparation, le jeu de données exploitable contient **39 caractéristiques numériques** utilisées pour l'entraînement et l'évaluation des modèles.

Les données préparées sont enregistrées dans `data/processed/`.

## 4. Méthodologie expérimentale

### 4.1 Préparation des données

Le pipeline de préparation réalise les opérations suivantes :

1. Chargement de `Merged01.csv`.
2. Vérification des colonnes et des types de données.
3. Nettoyage des valeurs invalides.
4. Suppression des doublons exacts.
5. Traitement des conflits de labels.
6. Sélection des quatre catégories.
7. Sous-échantillonnage éventuel.
8. Préparation des caractéristiques numériques.
9. Séparation des données.

### 4.2 Séparation des données

Le dataset est divisé en trois ensembles à l'aide d'un **split aléatoire stratifié**.

| Ensemble | Proportion |
|---|---:|
| Entraînement (Train) | 70 % |
| Validation (Validation) | 15 % |
| Test (Test) | 15 % |
| **Total** | **100 %** |

La stratification permet de conserver approximativement les proportions des différentes catégories dans chaque ensemble.

- Le jeu d'entraînement sert à apprendre les paramètres des modèles.
- Le jeu de validation est utilisé pour le suivi des performances et l'early stopping du MLP.
- Le jeu de test est réservé à l'évaluation finale et n'est utilisé ni pour l'entraînement ni pour l'early stopping.

### 4.3 Justification du fichier agrégé unique

Le dataset CICIoT2023 est utilisé sous sa forme agrégée officielle `Merged01.csv`, fournie par le Canadian Institute for Cybersecurity. Ce fichier contient les quatre catégories retenues (Benign, DDoS, Mirai et Recon) déjà regroupées.

La colonne `source_file` peut être conservée dans les fichiers Parquet `train`, `val` et `test` pour assurer la traçabilité des données. Dans le cadre de cette expérimentation, elle correspond au fichier source unique `Merged01.csv`.

**Contrôle anti-fuite :** la séparation des ensembles est vérifiée au niveau des lignes à l'aide d'un hash des caractéristiques, calculé avec `pd.util.hash_pandas_object`. Le test `test_no_leakage_between_splits` vérifie qu'aucun flux identique ne se retrouve dans deux ensembles différents.

Par ailleurs, les 155 237 doublons exacts identifiés pendant l'audit ont été supprimés avant la séparation des données. Cette opération réduit significativement le risque de retrouver des observations strictement identiques dans les différents ensembles.

### 4.4 Normalisation et prétraitement du MLP

Les paramètres de normalisation sont calculés uniquement à partir des données d'entraînement, puis appliqués aux ensembles de validation et de test.

Le prétraitement du MLP repose sur :

- Une transformation `signed-log1p` pour réduire l'influence des valeurs extrêmes.
- Une standardisation des caractéristiques.
- L'intégration des transformations nécessaires dans le modèle ONNX exporté.

Ainsi, le modèle ONNX du MLP peut recevoir directement les caractéristiques brutes et effectuer lui-même les transformations prévues.

## 5. Modèles développés

Deux familles de modèles sont étudiées.

### 5.1 Random Forest

Random Forest est utilisé comme modèle de Machine Learning de référence.

Deux configurations sont comparées :

| Modèle | Configuration |
|---|---|
| `rf_full` | 200 arbres |
| `rf_compact` | 30 arbres, profondeur maximale de 12 |

La version compacte vise à réduire la taille du modèle et les besoins en mémoire, tout en conservant de bonnes performances de classification.

### 5.2 Multi-Layer Perceptron (MLP)

Le MLP est un réseau de neurones entièrement connecté.

Architecture principale :

`39 → 128 → 64 → 4`

Il est entraîné sur les caractéristiques préparées et évalué sur les mêmes ensembles de données que Random Forest.

### 5.3 Versions des modèles

| Modèle | Description |
|---|---|
| `rf_full` | Random Forest complet |
| `rf_compact` | Random Forest compact |
| `rf_full_onnx` | Version ONNX du Random Forest complet |
| `rf_compact_onnx` | Version ONNX du Random Forest compact |
| `mlp_torch` | MLP entraîné avec PyTorch |
| `mlp_onnx_fp32` | MLP exporté en ONNX FP32 |
| `mlp_onnx_int8` | MLP avec quantification dynamique INT8 |

## 6. Résultats de classification

Les modèles sont évalués à partir de plusieurs métriques :

- **Macro-F1 :** moyenne harmonique de la précision et du rappel, calculée par catégorie.
- **Recall par catégorie :** capacité à identifier correctement les observations d'une catégorie.
- **FPR :** proportion de flux légitimes classés à tort comme malveillants.
- **Macro PR-AUC :** mesure de la qualité de la classification à différents seuils.

### 6.1 Résultats obtenus

| Modèle | Macro-F1 | FPR |
|---|---:|---:|
| RF Full | 0.9056 | 11.71 % |
| RF Compact | 0.8984 | 17.59 % |
| MLP PyTorch | 0.8995 | 15.14 % |
| MLP ONNX INT8 | 0.8989 | 13.00 % |

Ces résultats montrent que les différentes architectures présentent des compromis entre qualité de classification et contraintes de déploiement.

Le Random Forest complet obtient le meilleur Macro-F1 parmi les résultats présentés. La version compacte réduit les ressources nécessaires, mais présente un FPR plus élevé.

## 7. Optimisation et déploiement ONNX

ONNX permet de déployer les modèles dans un environnement d'inférence indépendant du framework d'entraînement.

### 7.1 Export ONNX

Les modèles Random Forest et MLP sont exportés au format ONNX afin de permettre leur exécution avec ONNX Runtime.

### 7.2 Quantification dynamique INT8

La quantification dynamique réduit la taille du modèle MLP en utilisant une représentation entière pour certaines opérations.

Deux versions sont comparées :

- `mlp_onnx_fp32` : version standard en précision FP32.
- `mlp_onnx_int8` : version quantifiée dynamiquement en INT8.

L'objectif est d'étudier le compromis entre taille du fichier, consommation mémoire, latence et débit d'inférence.

## 8. Benchmark Edge

Le benchmark mesure les performances d'exécution des modèles ONNX.

Les indicateurs étudiés sont :

- **Model Size :** taille du fichier ONNX.
- **RAM :** mémoire utilisée pendant l'exécution.
- **p50 Latency :** latence médiane d'inférence.
- **Throughput :** nombre de flux traités par seconde.

### 8.1 Résultats du benchmark

| Modèle | Taille (MB) | RAM (MB) | p50 (ms) | Débit (flux/s) |
|---|---:|---:|---:|---:|
| RF Full ONNX | 68.94 | 292.08 | 0.1337 | 25 031 |
| RF Compact ONNX | 1.26 | 28.41 | 0.0525 | 246 476 |
| MLP ONNX FP32 | 0.057 | 22.18 | 0.0383 | 710 598 |
| MLP ONNX INT8 | 0.020 | 22.13 | 0.0626 | 486 896 |

### 8.2 Interprétation

**MLP ONNX FP32**

- Présente la latence médiane la plus faible.
- Atteint le débit le plus élevé.
- Conserve une taille de modèle très réduite.
- Offre un bon compromis pour l'inférence rapide.

**MLP ONNX INT8**

- Présente la plus petite taille de fichier.
- Réduit légèrement la mémoire mesurée par rapport à la version FP32.
- Son débit reste inférieur à celui de la version FP32 dans les mesures obtenues.

**Random Forest Compact ONNX**

- Réduit considérablement la taille du modèle par rapport au Random Forest complet.
- Diminue fortement la consommation mémoire.
- Offre un débit nettement supérieur à celui du modèle complet.

La latence p50 et le débit mesurent deux aspects différents. La latence représente le temps médian nécessaire pour une inférence, tandis que le débit mesure le nombre de flux traités par seconde dans les conditions du benchmark. Les deux indicateurs doivent donc être interprétés ensemble.

Les mesures ont été réalisées sur des inférences individuelles et des traitements par lots de 256 flux.

## 9. Dashboard Streamlit

Le projet intègre une interface interactive développée avec Streamlit.

Lancement :

```bash
streamlit run app/dashboard.py
```

Le dashboard comporte trois onglets principaux.

### 9.1 Batch Inference

Cette section permet de :

- Sélectionner un ou plusieurs modèles.
- Tester un échantillon du jeu de test.
- Importer un fichier CSV.
- Comparer les prédictions des modèles.
- Consulter les métriques F1, FPR et Recall.
- Visualiser les matrices de confusion.
- Examiner les prédictions incorrectes.

### 9.2 Benchmark

Cette section présente :

- Les résultats de performance des modèles.
- La taille des fichiers ONNX.
- La consommation mémoire.
- Les latences p50 et p95.
- Les graphiques comparatifs.

### 9.3 Audit Log

Le journal d'audit permet de suivre les opérations effectuées dans le dashboard.

Les événements sont enregistrés dans :

`logs/audit.jsonl`

Les informations conservées comprennent notamment :

- Horodatage UTC.
- Modèle utilisé.
- Nombre de flux traités.
- Source des données.
- Durée de l'opération.
- Résultats des prédictions.
- Opérations d'importation et d'exportation.

Les 200 derniers événements peuvent être consultés et exportés au format JSONL.

## 10. Analyse des erreurs et limites

### 10.1 Analyse des erreurs

L'analyse des matrices de confusion montre que les confusions les plus importantes concernent les catégories Benign et Recon.

Exemples de confusions observées :

| Modèle | Benign prédit Recon | Recon prédit Benign |
|---|---:|---:|
| RF Full | 291 | 424 |
| RF Compact | 437 | 351 |
| MLP | 376 | 391 |

Ces erreurs peuvent s'expliquer par la proximité de certaines caractéristiques réseau entre des flux légitimes et des activités de reconnaissance, notamment lorsque les observations sont étudiées individuellement.

Les catégories DDoS et Mirai sont généralement mieux différenciées par les modèles étudiés.

### 10.2 Limites du projet

**Dépendance au dataset :** les performances dépendent des caractéristiques et des conditions de collecte de CICIoT2023. Elles ne garantissent pas une généralisation identique sur tous les réseaux IoT réels.

**Split aléatoire stratifié :** le fichier `Merged01.csv` étant agrégé, la séparation retenue est un split aléatoire stratifié 70/15/15 au niveau des lignes. La vérification anti-fuite par hash permet d'écarter les flux strictement identiques entre les ensembles. Cependant, cette méthode ne garantit pas une séparation complète des sessions d'attaque ou des contextes temporels. Des observations statistiquement proches peuvent donc être présentes dans plusieurs ensembles. Les performances doivent être interprétées en tenant compte de cette stratégie d'évaluation.

**Sous-échantillonnage :** la limitation du nombre d'observations par catégorie facilite les expériences, mais peut modifier la distribution des données par rapport au dataset original.

**Quantification INT8 :** la réduction de taille peut modifier les performances du modèle et ne garantit pas systématiquement une inférence plus rapide.

**Dépendance matérielle :** les mesures de latence, de débit et de mémoire dépendent de la machine utilisée pour le benchmark.

**Temps d'entraînement :** l'entraînement du MLP peut être long sur une machine disposant de ressources CPU limitées. Dans les expériences réalisées, l'entraînement a nécessité environ 12 heures sur une configuration CPU à un seul thread.

## 11. Installation

### 11.1 Prérequis

- Python 3.10 ou version compatible avec les dépendances du projet.
- Git.
- Environnement virtuel Python recommandé.
- Dataset CICIoT2023 et fichier `Merged01.csv`.

### 11.2 Cloner le dépôt

```bash
git clone <URL_DU_DEPOT>
cd iot-edge-defender
```

### 11.3 Créer l'environnement virtuel

Linux/macOS :

```bash
python -m venv .venv
source .venv/bin/activate
```

Windows :

```powershell
python -m venv .venv
.venv\Scripts\activate
```

### 11.4 Installer les dépendances

```bash
pip install -r requirements.txt
```

### 11.5 Préparer les données

Placer le fichier source dans :

```text
data/raw/Merged01.csv
```

## 12. Exécution du projet

### 12.1 Pipeline complet

Sous Linux/macOS :

```bash
chmod +x run_all.sh
./run_all.sh
```

### 12.2 Exécution étape par étape

Préparation des données :

```bash
python -m src.data_prep --raw data/raw --frac 1.0 --max-per-class 60000
```

Entraînement Random Forest :

```bash
python -m src.train_rf
```

Entraînement MLP :

```bash
python -m src.train_dl
```

Export ONNX :

```bash
python -m src.export_onnx
```

Benchmark :

```bash
python -m src.benchmark --n-single 1000 --batch 256
```

Importance des caractéristiques :

```bash
python feature_importance.py
```

Lancement du dashboard :

```bash
streamlit run app/dashboard.py
```

### 12.3 Données synthétiques de test

Pour générer des données synthétiques destinées à vérifier le fonctionnement technique du pipeline :

```bash
python -m src.synthetic --out data/raw
```

Ces données sont uniquement destinées aux tests techniques. Elles ne remplacent pas CICIoT2023 et ne doivent pas être utilisées pour présenter les performances scientifiques des modèles.

## 13. Tests

Les tests automatisés peuvent être exécutés avec :

```bash
python -m pytest -q
```

Les vérifications couvrent notamment :

- Conversion et gestion des catégories.
- Préparation et filtrage des données.
- Suppression des doublons.
- Vérification de la séparation des ensembles.
- Conservation de la stratification.
- Calcul des métriques FPR et Recall.
- Comparaison des prédictions Random Forest et ONNX.
- Vérification de la parité MLP et ONNX INT8.
- Validation des colonnes du benchmark.
- Vérification des résultats d'importance des caractéristiques.

## 14. Déploiement sur Raspberry Pi

Le déploiement sur Raspberry Pi constitue une piste d'évaluation du comportement des modèles dans un environnement Edge à ressources limitées.

Les éléments nécessaires sont :

- Les fichiers ONNX du répertoire `artifacts/`.
- Les métadonnées de préparation dans `data/processed/`.
- Les bibliothèques Python nécessaires à l'inférence et au benchmark.

Installation indicative :

```bash
pip install numpy pandas pyarrow scikit-learn onnxruntime psutil
```

Le benchmark peut ensuite être lancé avec :

```bash
python -m src.benchmark
```
## 15. Structure du projet

```text
iot-edge-defender/
│
├── data/
│   ├── raw/
│   │   └── Merged01.csv
│   └── processed/
│       ├── meta.json
│       ├── train.parquet
│       ├── val.parquet
│       └── test.parquet
│
├── src/
│   ├── data_prep.py
│   ├── train_rf.py
│   ├── train_dl.py
│   ├── export_onnx.py
│   ├── benchmark.py
│   └── synthetic.py
│
├── artifacts/
│   └── modèles ONNX
│
├── app/
│   └── dashboard.py
│
├── logs/
│   └── audit.jsonl
│
├── tests/
│   └── tests automatisés
│
├── feature_importance.py
├── run_all.sh
├── requirements.txt
└── README.md
```

Cette arborescence présente l'organisation logique du projet. Les fichiers générés peuvent varier selon les étapes exécutées.

## 16. Perspectives d'amélioration

Plusieurs améliorations peuvent être envisagées :

- Ajouter des caractéristiques temporelles calculées sur des fenêtres glissantes.
- Étudier les relations entre plusieurs flux successifs.
- Tester des architectures CNN 1D pour l'analyse de séquences.
- Évaluer les modèles sur des environnements IoT réels.
- Étudier les performances sur différentes plateformes Edge.
- Améliorer la détection des activités Recon.
- Optimiser davantage la consommation mémoire et la latence.
- Ajouter des mécanismes de surveillance et de mise à jour des modèles.

## 17. Références

### Dataset

Canadian Institute for Cybersecurity, CICIoT2023 Dataset.

https://www.unb.ca/cic/datasets/iotdataset-2023.html

### Publication scientifique

E. C. P. Neto, S. Ahmad, D. C. L. et al., « CICIoT2023: A Real-Time Dataset and Benchmark for Large-Scale Attacks in IoT Environment », *Sensors*, vol. 23, no. 13, 2023.

### Technologies utilisées

- Python
- Pandas et NumPy
- Scikit-learn
- PyTorch
- ONNX
- ONNX Runtime
- Streamlit
- Pytest
