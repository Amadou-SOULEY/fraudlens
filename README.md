# FraudLens

**Dispositif de détection de la fraude aux sinistres automobiles, des données brutes à l'alerte
expliquée à l'analyste, construit sur des données publiques réelles.**

FraudLens reproduit le travail d'un data analyst fraude dans un organisme de lutte contre la fraude
à l'assurance : rassembler et fiabiliser des sources hétérogènes, repérer les signaux de fraude,
construire des règles et un score, relier les dossiers pour faire apparaître les réseaux, et
restituer le tout aux enquêteurs sous une forme qu'ils peuvent utiliser sans être data scientists.

| Besoin métier | Réponse dans le projet |
|---|---|
| Rassembler, normaliser, consolider des sources | Pipeline Python et SQL (DuckDB) : sinistres labellisés Angoss, accidents BAAC 2023-2024 (ONISR), garages SIRENE |
| Profiler, contrôler, automatiser | Profilage automatique de chaque colonne, 26 contrôles qualité (unicité, validité, complétude, cohérence, intégrité référentielle), rejets motivés, journal des traitements, empreinte SHA-256 des sources |
| Produire des jeux fiables pour les analystes | Table `sinistres_analyste` construite en SQL, dictionnaire des données généré depuis le code et vérifié par les tests |
| Analyses exploratoires et statistiques | Taux de fraude par modalité avec intervalle de Wilson, lift, khi-deux, V de Cramér, valeur d'information, diagramme en entonnoir des gestionnaires |
| Scores et dispositifs d'alerte | 17 règles métier lisibles, régression logistique et gradient boosting (LightGBM), validation hors temps, explication de chaque score (SHAP), file d'alertes calibrée sur la capacité d'instruction |
| Schémas récurrents, fraude organisée | Analyse de réseau (NetworkX) : identités partagées, témoins récurrents, concentration expert-garage, garages radiés ; contrôle de vraisemblance des circonstances par les accidents réels |
| Tableaux de bord et reporting | Application Streamlit (11 pages), export Excel pour les analystes, note métier de deux pages générée à chaque run |
| Industrialisation et gouvernance | GitHub Actions (lint, 52 tests, documentation à jour ; pipeline mensuel qui publie base et rapports), pseudonymisation des dirigeants |

## Résultats sur les données réelles

Sinistres Angoss : apprentissage sur 1994-1995 (11 336 dossiers), test hors temps sur 1996
(4 083 dossiers, 5,2 % de fraudes). L'équipe instruit 5 % des dossiers chaque mois.

| Stratégie (test 1996, 5 % des dossiers) | AUC | Fraudes parmi les alertes | Gain par rapport au hasard |
|---|---|---|---|
| Règles métier seules | 0,65 | 9,3 % | × 1,8 |
| Régression logistique | 0,77 | 9,3 % | × 1,8 |
| **Gradient boosting, retenu** | **0,78** | **16,1 %** | **× 3,1** |
| Combiné boosting + règles | 0,76 | 10,7 % | × 2,1 |

- La stratégie retenue est choisie en validation croisée sur 1994-1995, sans regarder 1996.
- Les priorités P1 (1 % des dossiers du mois) contiennent 30 % de fraudes avérées, soit six fois le taux moyen.
- 3 règles métier sur 17 sont discriminantes sur 1996 (sinistre le jour de la souscription ou dans les
  15 jours, assuré responsable avec garantie dommages) et 6 sont « à revoir » : l'intuition métier ne
  résiste pas toujours aux données, et le dispositif le rend visible.
- **Découverte qualité** : le label fraude est quasi absent sur neuf mois entiers (ex. mai à août 1995 :
  0,2 %, contre 6 % en moyenne). Ces dossiers n'ont probablement pas été enquêtés : « non frauduleux »
  y signifie « non vérifié » (contrôle A12). C'est la principale limite de la base.

Analyse de réseau sur le portefeuille France simulé (6 000 sinistres, circonstances BAAC réelles) :
les réseaux organisés, témoins récurrents, collusions expert-garage et garages radiés injectés sont
tous retrouvés ; la vraisemblance BAAC repère 67 % des fraudes opportunistes, pour 4,2 % de faux
positifs.

## Ce qui est réel, ce qui est simulé

| Brique | Données | Statut |
|---|---|---|
| Fiabilisation, signaux, règles, modèles, file d'alertes | *Vehicle Insurance Claim Fraud* (Angoss / Oracle) : 15 420 sinistres auto d'un assureur américain, 1994-1996, label issu des enquêtes | **Réel** |
| Vraisemblance des circonstances | BAAC 2023-2024 (ONISR, data.gouv.fr) : 109 224 accidents corporels | **Réel** |
| Référentiel des garages | SIRENE (API Recherche d'entreprises) : 21 265 garages NAF 45.20A (13, 93, 69, 59) | **Réel**, dirigeants pseudonymisés |
| Analyse de réseau | Portefeuille France : circonstances BAAC et attributs de garages SIRENE réels ; personnes, contacts, experts, témoins, montants et fraudes fictifs | **Simulé** |
| Montants évités | Coût moyen d'une fraude, coût d'instruction | **Hypothèse** paramétrée |

Aucune base publique française de sinistres labellisés n'existe ; les sinistres Angoss (États-Unis)
ne sont jamais reliés aux accidents BAAC (France).

## Architecture

```mermaid
flowchart LR
    A[Angoss] --> N[Normalisation<br/>+ manifeste SHA-256]
    B[BAAC 2023-2024] --> N
    S[SIRENE] --> N
    N --> Q[Profilage<br/>+ 26 contrôles] --> J[Jeu analyste<br/>SQL] --> D[Signaux · règles · modèles<br/>+ SHAP] --> F[File d'alertes<br/>+ indicateurs]
    N --> R[Vraisemblance BAAC<br/>+ réseau simulé]
    F --> APP[Streamlit]
    F --> XL[Excel]
    F --> PDF[Note métier]
    R --> APP
```

## Démarrage rapide

```bash
pip install -e ".[dev,app,docs]"

fraudlens demo --base data/demo.duckdb   # tout le pipeline sur des jeux de test, sans réseau
fraudlens run                            # téléchargement des vraies sources, puis tout le pipeline
streamlit run app/streamlit_app.py
python scripts/note_metier.py            # note de deux pages (docs/note_metier.pdf)

pytest -q                                # 52 tests
fraudlens docs                           # régénère dictionnaire et catalogues
```

## Documentation

- [Méthode et sources](docs/methode.md) : ce qui est réel, simulé ou hypothétique, chaîne de traitement, limites.
- `fraudlens docs` génère en local le dictionnaire des données (48 tables et vues, chaque colonne décrite),
  le catalogue des contrôles qualité et celui des règles métier, à partir du code.
- Le dictionnaire est aussi consultable dans l'application (page « Dictionnaire des données »).

## Licence et sources

Code sous licence MIT. Données : *Vehicle Insurance Claim Fraud* (Angoss / Oracle, diffusée sur Kaggle) ;
bases annuelles des accidents corporels de la circulation routière (ONISR, data.gouv.fr, Licence Ouverte) ;
répertoire SIRENE (INSEE) via l'API Recherche d'entreprises (data.gouv.fr).
