### Ce qui est réel, ce qui est simulé

| Brique | Données | Statut |
|---|---|---|
| Fiabilisation, signaux, règles, modèles, file d'alertes | *Vehicle Insurance Claim Fraud* (Angoss / Oracle) : 15 420 sinistres auto, assureur américain, 1994-1996, label fraude issu des enquêtes | **Réel** (seule base publique de sinistres auto labellisée ; aucune base française équivalente n'est ouverte) |
| Référentiel de vraisemblance des circonstances | BAAC 2023-2024 (ONISR, data.gouv.fr) : environ 109 000 accidents corporels | **Réel** |
| Référentiel des garages | SIRENE via l'API Recherche d'entreprises : garages NAF 45.20A des départements 13, 93, 69 et 59 | **Réel** (dirigeants pseudonymisés) |
| Portefeuille France pour l'analyse de réseau | Circonstances d'accidents BAAC réels, attributs de garages SIRENE réels ; assurés, téléphones, IBAN, experts, témoins, montants et fraudes **fictifs** | **Simulé** |
| Montants évités | Coût moyen d'une fraude et coût d'instruction fixés en paramètre | **Hypothèse** |

Les sinistres Angoss (États-Unis) ne peuvent pas être reliés aux accidents BAAC (France) : les deux bases
sont exploitées séparément, chacune pour ce qu'elle apporte.

### Chaîne de traitement

1. **Collecte** : téléchargement des sources, empreinte SHA-256 et volumétrie de chaque fichier (`manifeste_sources`).
2. **Normalisation** : noms de colonnes et modalités en français, types, dates reconstituées, variables dérivées.
3. **Contrôles qualité** : 26 contrôles (unicité, validité, complétude, cohérence, intégrité référentielle,
   stabilité). Les anomalies bloquantes écartent la ligne (`rejets`), les autres sont signalées sur le dossier.
4. **Profilage automatique** de chaque table (complétude, cardinalité, valeurs fréquentes).
5. **Jeu « prêt analyste »** `sinistres_analyste`, construit en SQL et documenté (dictionnaire de données).
6. **Signaux** : taux de fraude par modalité avec intervalle de confiance, lift, khi-deux, V de Cramér,
   valeur d'information ; diagramme en entonnoir des gestionnaires.
7. **Règles métier** (17) à dire d'expert, confrontées aux données (précision, lift, rappel).
8. **Modèles** : régression logistique et gradient boosting (LightGBM), validation croisée sur 1994-1995 puis
   test hors temps sur 1996 ; explication de chaque score par contributions SHAP.
9. **File d'alertes** : chaque mois, les 5 % de dossiers les mieux classés par la stratégie retenue. Quatre
   stratégies sont comparées (règles seules, logistique, gradient boosting, combiné 70 % modèle + 30 % règles) ;
   la stratégie retenue est celle qui a la meilleure précision en validation croisée sur 1994-1995, sans
   regarder 1996. Sur les données réelles, c'est le gradient boosting ; les règles restent affichées comme motifs.
10. **Réseau et vraisemblance** sur le portefeuille France simulé.

### Limites

- La base Angoss est ancienne et américaine ; ses variables sont des tranches, sans montants ni texte libre.
- Le label fraude ne couvre que les fraudes détectées : les fraudes non découvertes sont comptées comme saines.
- Les BAAC ne recensent que les accidents corporels, pas les sinistres matériels.
- Les performances de l'analyse de réseau sont mesurées sur des scénarios injectés : elles valident la méthode,
  pas un taux de détection réel.
