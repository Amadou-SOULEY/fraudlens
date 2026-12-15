"""Dictionnaire des données de l'entrepôt FraudLens : chaque table et chaque colonne.

Ce module est la référence unique : il alimente `docs/dictionnaire_donnees.md` (via `fraudlens docs`)
et la page « Dictionnaire » de l'application, et un test vérifie que toute colonne présente dans la
base y est décrite. Ajouter une colonne sans la documenter fait donc échouer l'intégration continue.

Organisation :
- `COLONNES` décrit une fois les colonnes qui portent le même sens dans plusieurs tables ;
- `TABLES` décrit chaque table (couche, source, grain, rôle) et, si besoin, précise le sens d'une
  colonne propre à cette table (la description locale l'emporte sur la description commune).
"""

from __future__ import annotations

import json
from pathlib import Path

from .sources.angoss import MODALITES
from .sources.baac import AGGLO, COLLISION, GRAVITE, LUMINOSITE, METEO


def _codes(d: dict) -> str:
    return " ; ".join(f"{k} = {v}" for k, v in d.items())


# Ordre des couches : du fichier brut jusqu'à la restitution
COUCHES = {
    "Brut": "Copie fidèle du fichier source, toutes colonnes en texte, pour la traçabilité",
    "Normalisé": "Données typées, renommées en français, modalités traduites, variables dérivées",
    "Qualité": "Résultats des contrôles, anomalies, rejets et profilage",
    "Analyste": "Jeu fiabilisé mis à disposition des analystes fraude",
    "Détection": "Signaux, règles, modèles, explications",
    "Restitution": "File d'alertes et indicateurs de pilotage",
    "Référentiel": "Référentiels de contrôle construits sur données réelles (BAAC, SIRENE)",
    "Simulé": "Portefeuille France simulé pour l'analyse de réseau (personnes et fraudes fictives)",
    "Audit": "Journal des traitements et manifeste des sources",
}

# ----------------------------------------------------------------------------- colonnes communes
COLONNES: dict[str, str] = {
    # --- sinistres Angoss
    "id_dossier": "Identifiant du dossier sinistre (numéro de contrat PolicyNumber, unique)",
    "annee": "Année de l'accident (Angoss : 1994-1996) ou année du fichier (BAAC)",
    "date_accident": "Date de l'accident (Angoss : reconstituée à partir du mois, de la semaine du mois et du jour)",
    "date_declaration": "Date de la déclaration du sinistre (reconstituée)",
    "delai_declaration_jours": "Nombre de jours entre l'accident et la déclaration",
    "mois_accident": "Mois de l'accident (1 à 12)",
    "semaine_accident": "Semaine du mois de l'accident (1 à 5)",
    "jour_accident": "Jour de la semaine de l'accident (1 = lundi … 7 = dimanche)",
    "mois_declaration": "Mois de la déclaration (1 à 12)",
    "semaine_declaration": "Semaine du mois de la déclaration (1 à 5)",
    "jour_declaration": "Jour de la semaine de la déclaration (1 = lundi … 7 = dimanche)",
    "marque": "Marque du véhicule (orthographe corrigée : Accura → Acura, Nisson → Nissan…)",
    "zone": "Zone de l'accident : " + ", ".join(MODALITES["zone"].values()),
    "sexe": "Sexe de l'assuré",
    "situation_familiale": "Situation familiale de l'assuré",
    "age_conducteur": "Âge du conducteur en années (0 dans la source = inconnu ; vide dans le jeu analyste)",
    "tranche_age_assure": "Tranche d'âge du souscripteur : " + ", ".join(MODALITES["tranche_age_assure"].values()),
    "responsabilite": "Responsabilité dans l'accident : assuré responsable ou tiers responsable",
    "type_contrat": "Type de contrat brut « catégorie - garantie » (ex. Sedan - Collision)",
    "categorie_vehicule": "Catégorie du véhicule assuré : Berline, Sportive, Utilitaire",
    "prix_vehicule": "Tranche de prix du véhicule en dollars : " + ", ".join(MODALITES["prix_vehicule"].values()),
    "age_vehicule": "Âge du véhicule : " + ", ".join(MODALITES["age_vehicule"].values()),
    "garantie": "Garantie de base : Responsabilité civile, Collision, Tous risques",
    "franchise": "Montant de la franchise en dollars (300, 400, 500, 700)",
    "note_conducteur": "Note de risque du conducteur attribuée par l'assureur (1 à 4)",
    "delai_souscription_accident": "Délai entre la souscription du contrat et l'accident (tranches)",
    "delai_souscription_declaration": "Délai entre la souscription du contrat et la déclaration (tranches)",
    "nb_sinistres_anterieurs": "Nombre de sinistres antérieurs de l'assuré (tranches)",
    "rapport_police": "Un rapport de police a été établi (Oui / Non)",
    "temoin": "Un témoin était présent (Oui / Non)",
    "type_apporteur": "Canal de souscription : apporteur Interne ou Externe",
    "nb_complements": "Nombre de compléments apportés à la déclaration (tranches)",
    "changement_adresse": "Ancienneté du dernier changement d'adresse avant la déclaration",
    "nb_vehicules": "Nombre de véhicules au contrat (Angoss, tranches) ou impliqués dans l'accident (BAAC, entier)",
    "id_gestionnaire": "Gestionnaire du sinistre chez l'assureur (RepNumber, 1 à 16)",
    "fraude": "Cible : 1 si le dossier a été reconnu frauduleux après enquête, 0 sinon",
    "type_contrat_categorie": "Catégorie de véhicule lue dans le type de contrat (dérivée)",
    "type_contrat_garantie": "Garantie lue dans le type de contrat (dérivée)",
    "accident_week_end": "Accident un samedi ou un dimanche (dérivée)",
    "declaration_week_end": "Déclaration un samedi ou un dimanche (dérivée)",
    "libelle_jour_accident": "Jour de la semaine de l'accident en toutes lettres (dérivée)",
    "nb_alertes_qualite": "Nombre d'anomalies qualité non bloquantes relevées sur le dossier",
    "codes_qualite": "Codes des contrôles qualité en alerte sur le dossier (ex. A06, A07)",
    "incoherence_contrat_vehicule": "Vrai si la catégorie du type de contrat diffère de la catégorie du véhicule",
    # --- BAAC
    "num_acc": "Identifiant de l'accident BAAC (Num_Acc), clé commune aux quatre fichiers",
    "jour": "Jour du mois de l'accident",
    "mois": "Mois de l'accident (1 à 12)",
    "an": "Année de l'accident lue dans le fichier",
    "lum": "Luminosité : " + _codes(LUMINOSITE),
    "agg": "Localisation : " + _codes(AGGLO),
    "int": "Type d'intersection (code BAAC, 1 = hors intersection … 9 = autre)",
    "atm": "Conditions atmosphériques : " + _codes(METEO),
    "col": "Type de collision : " + _codes(COLLISION),
    "heure": "Heure de l'accident (0 à 23)",
    "minute": "Minute de l'accident (0 à 59)",
    "hrmn_brut": "Heure et minute telles que saisies dans le fichier (HH:MM), conservées pour le contrôle B04",
    "dep": "Code du département (2 caractères, 2A/2B pour la Corse, 971… pour l'outre-mer)",
    "com": "Code INSEE de la commune",
    "lat": "Latitude (degrés décimaux, virgule convertie en point)",
    "lon": "Longitude (degrés décimaux)",
    "jour_semaine": "Jour de la semaine (1 = lundi … 7 = dimanche)",
    "id_vehicule": "Identifiant du véhicule dans le fichier BAAC",
    "num_veh": "Repère du véhicule dans l'accident (A01, B01…)",
    # --- SIRENE
    "siren": "Numéro SIREN de l'unité légale (9 chiffres, clé de Luhn)",
    "siret_siege": "Numéro SIRET de l'établissement siège",
    "denomination": "Raison sociale ou nom complet de l'entreprise",
    "nature_juridique": "Code de catégorie juridique INSEE (ex. 5499 = SARL, 1000 = entrepreneur individuel)",
    "categorie_entreprise": "Catégorie d'entreprise INSEE : PME, ETI, GE",
    "activite_principale": "Code NAF de l'activité principale (45.20A attendu)",
    "date_creation": "Date de création de l'entreprise",
    "date_fermeture": "Date de cessation (vide si l'entreprise est active)",
    "etat_administratif": "État administratif : A = active, C = cessée",
    "tranche_effectif": "Tranche d'effectif salarié INSEE (NN = non renseigné, 00 = 0 salarié, 01 = 1-2…)",
    "nombre_etablissements": "Nombre d'établissements de l'entreprise",
    "nombre_etablissements_ouverts": "Nombre d'établissements ouverts",
    "adresse": "Adresse du siège",
    "code_postal": "Code postal du siège",
    "commune": "Commune du siège",
    "code_commune": "Code INSEE de la commune du siège",
    "departement": "Département du siège",
    "latitude": "Latitude du siège",
    "longitude": "Longitude du siège",
    "departement_requete": "Département interrogé dans l'API (peut différer du siège)",
    "est_entrepreneur_individuel": "Vrai pour un entrepreneur individuel",
    "id_dirigeant": "Identifiant pseudonymisé du dirigeant (DIR- + empreinte SHA-256 salée), ou PM- + SIREN "
                    "pour une personne morale",
    "type_dirigeant": "Personne physique ou personne morale",
    "qualite": "Qualité du dirigeant (gérant, président…)",
    # --- simulé
    "id_sinistre": "Identifiant du sinistre simulé (FR-AAAA-NNNNNN)",
    "id_assure": "Assuré fictif (ASS-…)",
    "telephone": "Téléphone fictif (TEL-…), partagé entre assurés dans les schémas de fraude organisée",
    "iban": "IBAN fictif (IBAN-…), partagé entre assurés dans les schémas de fraude organisée",
    "id_garage": "Garage pseudonymisé (GAR-…) portant les attributs réels d'un garage SIRENE",
    "id_expert": "Expert automobile fictif (EXP-département-…)",
    "id_temoin": "Témoin fictif (TEM-…) ; vide si aucun témoin",
    "montant_estime_eur": "Montant estimé du sinistre en euros (fictif)",
    "scenario_fraude": "Schéma de fraude injecté (vide si aucun) ; voir le catalogue des scénarios",
    "est_simule": "Toujours vrai : la ligne provient du portefeuille simulé",
    "id_composante": "Identifiant d'une composante connexe du graphe des identités (COMP-…)",
    "montant_total_eur": "Somme des montants estimés des sinistres concernés (euros)",
    "nb_sinistres": "Nombre de sinistres concernés",
    "nb_assures": "Nombre d'assurés distincts concernés",
    # --- génériques
    "code": "Code du contrôle qualité (A.. Angoss, B.. BAAC, S.. SIRENE) ou de la règle métier (R..)",
    "libelle": "Libellé lisible",
    "source": "Source de données : angoss, baac ou sirene",
    "dimension": "Dimension qualité : unicité, validité, complétude, cohérence, intégrité référentielle, stabilité",
    "gravite": "BLOQUANT (ligne rejetée), MAJEUR (ligne signalée), INFO (suivi)",
    "nb_lignes": "Nombre de lignes",
    "nb_dossiers": "Nombre de dossiers",
    "nb_alertes": "Nombre d'alertes émises",
    "nb_fraudes": "Nombre de dossiers frauduleux",
    "taux_fraude": "Part de dossiers frauduleux",
    "variable": "Nom technique de la variable",
    "libelle_variable": "Libellé métier de la variable",
    "modalite": "Valeur prise par la variable",
    "precision": "Part des dossiers alertés (ou déclenchés) qui sont réellement frauduleux",
    "lift": "Taux de fraude parmi les dossiers déclenchés divisé par le taux moyen (1 = pas mieux que le hasard)",
    "rappel": "Part des fraudes de l'échantillon captées",
    "echantillon": "Apprentissage (1994-1995) ou Test (1996)",
    "p": "Probabilité conditionnelle observée dans les accidents réels",
    "n": "Nombre d'accidents réels",
}

# ----------------------------------------------------------------------------- tables
# nom : (couche, source, grain, description, {colonne: description propre à la table})
TABLES: dict[str, tuple[str, str, str, str, dict[str, str]]] = {
    "brut_angoss": ("Brut", "Angoss", "1 ligne = 1 sinistre", "Fichier fraud_oracle.csv tel quel (33 colonnes texte, noms "
                    "anglais d'origine)", {}),
    "sinistres": ("Normalisé", "Angoss", "1 ligne = 1 sinistre", "Sinistres normalisés, toutes lignes (y compris celles "
                  "qui seront rejetées)", {}),
    "sinistres_analyste": ("Analyste", "Angoss", "1 ligne = 1 sinistre", "Jeu « prêt analyste » : sinistres sans anomalie "
                           "bloquante, âge 0 neutralisé, alertes qualité rattachées (sql/jeu_analyste.sql)", {}),
    "baac_caracteristiques": ("Normalisé", "BAAC", "1 ligne = 1 accident", "Circonstances de l'accident : date, heure, "
                              "lieu, luminosité, météo, collision", {}),
    "baac_lieux": ("Normalisé", "BAAC", "1 ligne = 1 accident", "Description de la route", {
        "catr": "Catégorie de route (1 = autoroute, 2 = nationale, 3 = départementale, 4 = communale…)",
        "circ": "Régime de circulation (1 = sens unique, 2 = bidirectionnelle…)",
        "surf": "État de la surface (1 = normale, 2 = mouillée…)", "infra": "Aménagement ou infrastructure",
        "situ": "Situation de l'accident (1 = sur chaussée…)", "vma": "Vitesse maximale autorisée (km/h)",
        "plan": "Tracé en plan", "prof": "Profil en long"}),
    "baac_vehicules": ("Normalisé", "BAAC", "1 ligne = 1 véhicule impliqué", "Véhicules impliqués", {
        "catv": "Catégorie du véhicule (07 = véhicule léger…)", "obs": "Obstacle fixe heurté",
        "obsm": "Obstacle mobile heurté (2 = véhicule…)", "choc": "Point de choc initial",
        "manv": "Manœuvre principale avant l'accident", "motor": "Type de motorisation"}),
    "baac_usagers": ("Normalisé", "BAAC", "1 ligne = 1 usager", "Usagers impliqués", {
        "id_usager": "Identifiant de l'usager", "catu": "Catégorie d'usager (1 = conducteur, 2 = passager, 3 = piéton)",
        "grav": "Gravité : " + _codes(GRAVITE), "an_nais": "Année de naissance", "trajet": "Motif du déplacement",
        "sexe": "Sexe de l'usager (1 = masculin, 2 = féminin)"}),
    "baac_accidents": ("Référentiel", "BAAC", "1 ligne = 1 accident", "Caractéristiques enrichies du nombre de véhicules "
                       "et de victimes, base du contrôle de vraisemblance", {
                           "nb_tues": "Nombre d'usagers tués", "nb_hospitalises": "Nombre de blessés hospitalisés",
                           "nb_blesses_legers": "Nombre de blessés légers"}),
    "ref_luminosite": ("Référentiel", "BAAC", "1 ligne = mois × heure × luminosité", "P(luminosité | mois, heure) "
                       "sur les accidents réels", {}),
    "ref_meteo": ("Référentiel", "BAAC", "1 ligne = département × mois × météo", "P(météo | département, mois), lissée "
                  "vers la distribution nationale (50 accidents équivalents)", {
                      "p_nat": "Probabilité nationale pour le même mois", "p": "Probabilité lissée du département"}),
    "ref_meteo_national": ("Référentiel", "BAAC", "1 ligne = mois × météo", "P(météo | mois) au niveau national", {
        "n_nat": "Nombre d'accidents réels en France", "p_nat": "Probabilité nationale"}),
    "ref_collision": ("Référentiel", "BAAC", "1 ligne = classe de véhicules × collision", "P(type de collision | nombre "
                      "de véhicules impliqués)", {"nbv": "Nombre de véhicules impliqués : 1, 2 ou 3+"}),
    "ref_creneau": ("Référentiel", "BAAC", "1 ligne = jour × heure", "Fréquence relative des créneaux horaires", {
        "indice": "Nombre d'accidents du créneau divisé par la moyenne des créneaux (1 = créneau moyen)"}),
    "sirene_garages": ("Normalisé", "SIRENE", "1 ligne = 1 entreprise (par département interrogé)", "Garages NAF 45.20A "
                       "et leur siège", {}),
    "sirene_dirigeants": ("Normalisé", "SIRENE", "1 ligne = 1 lien garage-dirigeant", "Dirigeants pseudonymisés : aucun "
                          "nom de personne physique n'est stocké", {}),
    "sirene_indicateurs": ("Référentiel", "SIRENE", "1 ligne = 1 garage", "Garages enrichis d'indicateurs de référentiel",
                           {"anciennete_ans": "Ancienneté en années à la date du run",
                            "cree_moins_1_an": "Garage créé depuis moins d'un an",
                            "est_cesse": "Garage cessé (état C)",
                            "nb_garages_meme_adresse": "Nombre de garages dont le siège a exactement la même adresse",
                            "nb_garages_dirigeant_commun": "Plus grand nombre de garages partageant un dirigeant avec "
                                                           "celui-ci (1 = aucun partage)"}),
    "controles_catalogue": ("Qualité", "Toutes", "1 ligne = 1 contrôle", "Catalogue des contrôles qualité", {
        "table": "Table contrôlée", "description": "Description détaillée du contrôle"}),
    "controles_resultats": ("Qualité", "Toutes", "1 ligne = 1 contrôle exécuté", "Résultat de chaque contrôle au dernier "
                            "run", {"table_": "Table contrôlée", "nb_anomalies": "Nombre d'anomalies relevées",
                                    "nb_cles": "Nombre de lignes distinctes en anomalie",
                                    "taux_conformite": "1 - (lignes en anomalie / lignes contrôlées)",
                                    "statut": "OK (aucune anomalie), ALERTE (anomalies non bloquantes), KO (bloquantes)"}),
    "controles_anomalies": ("Qualité", "Toutes", "1 ligne = 1 anomalie", "Détail des anomalies", {
        "cle": "Clé de la ligne en anomalie (id_dossier, num_acc ou siren)", "detail": "Valeur ou explication"}),
    "rejets": ("Qualité", "Angoss", "1 ligne = 1 dossier × motif", "Dossiers écartés du jeu analyste (anomalie bloquante)",
               {"cle": "Identifiant du dossier rejeté", "code_controle": "Contrôle bloquant en cause",
                "motif": "Libellé du contrôle", "detail": "Valeur fautive"}),
    "profil_colonnes": ("Qualité", "Toutes", "1 ligne = 1 colonne d'une table", "Profilage automatique", {
        "table_": "Table profilée", "colonne": "Colonne profilée", "type": "Type de donnée",
        "nb_vides": "Valeurs vides ou manquantes", "taux_completude": "Part de valeurs renseignées",
        "nb_distincts": "Nombre de valeurs distinctes", "taux_unicite": "Valeurs distinctes / valeurs renseignées",
        "min": "Minimum (ou longueur minimale pour un texte)", "max": "Maximum (ou longueur maximale)",
        "moyenne": "Moyenne (colonnes numériques)", "valeurs_frequentes": "Cinq valeurs les plus fréquentes (effectif)"}),
    "signaux_variables": ("Détection", "Angoss", "1 ligne = 1 variable", "Pouvoir de séparation de chaque variable "
                          "(années d'apprentissage)", {
                              "nb_modalites": "Nombre de modalités", "khi2": "Statistique du khi-deux d'indépendance",
                              "p_valeur": "p-valeur du khi-deux", "v_cramer": "V de Cramér (0 = aucun lien, 1 = lien parfait)",
                              "iv": "Valeur d'information", "force": "Lecture de l'IV : Inutile, Faible, Moyen, Fort",
                              "modalite_la_plus_risquee": "Modalité au lift le plus élevé", "lift_max": "Lift de cette modalité"}),
    "signaux_modalites": ("Détection", "Angoss", "1 ligne = 1 modalité d'une variable", "Taux de fraude par modalité", {
        "ic_bas": "Borne basse de l'intervalle de confiance de Wilson à 95 %", "ic_haut": "Borne haute",
        "woe": "Poids de l'évidence : log(part des fraudes / part des dossiers sains)",
        "iv_contribution": "Contribution de la modalité à l'IV", "part_dossiers": "Part des dossiers dans la modalité",
        "significatif": "Vrai si l'intervalle de confiance exclut le taux moyen"}),
    "signaux_gestionnaires": ("Détection", "Angoss", "1 ligne = 1 gestionnaire", "Diagramme en entonnoir", {
        "limite_95_haut": "Limite haute de contrôle à 95 %", "limite_95_bas": "Limite basse à 95 %",
        "limite_998_haut": "Limite haute à 99,8 %", "limite_998_bas": "Limite basse à 99,8 %",
        "z_score": "Écart au taux moyen en nombre d'écarts-types", "taux_moyen": "Taux de fraude moyen",
        "statut": "Dans la norme, À surveiller, Anormalement élevé, Faible"}),
    "regles_catalogue": ("Détection", "Code", "1 ligne = 1 règle", "Règles métier", {
        "famille": "Contrat, Assuré, Véhicule, Circonstances, Gestion", "poids": "Poids dans le score règles (1 à 3)",
        "justification": "Raisonnement métier"}),
    "regles_declenchements": ("Détection", "Angoss", "1 ligne = 1 dossier × règle déclenchée", "Règles déclenchées", {}),
    "regles_performance": ("Détection", "Angoss", "1 ligne = 1 règle × échantillon", "Performance mesurée des règles", {
        "nb_declenchements": "Dossiers sur lesquels la règle se déclenche",
        "taux_declenchement": "Part des dossiers concernés", "nb_fraudes_captees": "Fraudes parmi les déclenchements",
        "avis": "Discriminante (lift ≥ 2), Signal faible, À revoir (lift < 1), Trop rare (< 10 déclenchements)"}),
    "modele_evaluation": ("Détection", "Angoss", "1 ligne = 1 stratégie × échantillon", "Comparaison des stratégies", {
        "strategie": "Règles seules, régression logistique, gradient boosting, combiné",
        "auc": "Aire sous la courbe ROC (0,5 = hasard, 1 = parfait)",
        "pr_auc": "Aire sous la courbe précision-rappel (adaptée aux classes rares)",
        "brier": "Score de Brier (erreur quadratique des probabilités ; vide si le score n'est pas une probabilité)",
        "capacite": "Part des dossiers instruits", "nb_alertes": "Nombre d'alertes à cette capacité",
        "precision_capacite": "Précision à capacité", "rappel_capacite": "Rappel à capacité",
        "lift_capacite": "Précision à capacité / taux moyen",
        "retenue": "Vrai pour la stratégie qui classe la file d'alertes"}),
    "modele_importance": ("Détection", "Angoss", "1 ligne = 1 variable", "Importance des variables du gradient boosting",
                          {"shap_moyen_abs": "Moyenne de la valeur absolue des contributions SHAP sur le test"}),
    "modele_coefficients": ("Détection", "Angoss", "1 ligne = 1 modalité encodée", "Coefficients de la régression "
                            "logistique", {"modalite_encodee": "Variable_modalité après encodage one-hot",
                                           "coefficient": "Coefficient (log-odds)",
                                           "odds_ratio": "exp(coefficient) : > 1 augmente le risque"}),
    "modele_calibration": ("Détection", "Angoss", "1 ligne = 1 décile de score", "Calibration sur le test", {
        "decile": "Décile de score (10 = plus suspect)", "score_moyen": "Probabilité moyenne prédite",
        "taux_observe": "Taux de fraude observé"}),
    "explications": ("Détection", "Angoss", "1 ligne = 1 dossier × facteur", "Facteurs qui augmentent le score de chaque "
                     "dossier du test (contributions SHAP positives)", {
                         "rang": "Rang du facteur (1 = le plus fort)", "valeur": "Valeur du dossier pour la variable",
                         "contribution": "Contribution SHAP en log-odds"}),
    "file_alertes": ("Restitution", "Angoss", "1 ligne = 1 dossier de l'année de test", "File d'alertes mensuelle", {
        "priorite": "P1 (1 % du mois), P2 (jusqu'à 5 %), — (non alerté)", "en_alerte": "Dossier proposé à l'instruction",
        "rang_mois": "Rang du dossier dans son mois",
        "score_priorite": "Rang du dossier (0 à 1, 1 = le plus suspect) selon la stratégie retenue",
        "strategie": "Stratégie qui a classé la file (choisie en validation croisée sur l'apprentissage)",
        "proba_boosting": "Probabilité de fraude du gradient boosting",
        "proba_logistique": "Probabilité de fraude de la régression logistique",
        "score_regles": "Somme des poids des règles déclenchées", "nb_regles": "Nombre de règles déclenchées",
        "motifs_regles": "Règles déclenchées en clair", "motifs_modele": "Trois premiers facteurs du modèle",
        "statut_instruction": "À instruire ou Non alerté",
        "fraude": "Issue réelle, pour l'évaluation uniquement (jamais exportée vers les analystes)"}),
    "synthese_financiere": ("Restitution", "Angoss", "1 ligne", "Synthèse de la file et ordre de grandeur financier", {
        "nb_alertes_fondees": "Alertes qui sont des fraudes avérées", "taux_detection": "Rappel sur l'année",
        "hyp_cout_moyen_fraude_eur": "HYPOTHÈSE : montant évité par fraude détectée",
        "hyp_cout_instruction_eur": "HYPOTHÈSE : coût d'instruction d'une alerte",
        "montant_evite_estime_eur": "Alertes fondées × coût moyen", "cout_instruction_eur": "Alertes × coût d'instruction",
        "gain_net_estime_eur": "Montant évité - coût d'instruction",
        "retour_sur_investissement": "Euros évités par euro d'instruction"}),
    "v_kpi_mensuels": ("Restitution", "Angoss", "1 ligne = 1 mois", "Vue SQL : indicateurs mensuels de la file", {
        "nb_alertes": "Alertes émises", "nb_alertes_fondees": "Alertes fondées", "taux_detection": "Rappel du mois"}),
    "v_qualite_synthese": ("Restitution", "Toutes", "1 ligne = 1 source", "Vue SQL : synthèse qualité", {
        "nb_controles": "Contrôles exécutés", "nb_ok": "Contrôles sans anomalie", "nb_alertes": "Contrôles en alerte",
        "nb_ko": "Contrôles bloquants en échec", "conformite_moyenne": "Taux de conformité moyen"}),
    "v_gestionnaires": ("Restitution", "Angoss", "1 ligne = 1 gestionnaire", "Vue SQL : charge et taux de fraude", {}),
    "fr_sinistres": ("Simulé", "BAAC + SIRENE + fictif", "1 ligne = 1 sinistre simulé", "Portefeuille France simulé et "
                     "résultat du contrôle de vraisemblance", {
                         "num_acc_baac": "Accident BAAC réel dont les circonstances sont reprises",
                         "est_fraude_simulee": "Vrai si un schéma de fraude a été injecté",
                         "p_lum": "P(luminosité déclarée | mois, heure) dans les accidents réels",
                         "p_atm": "P(météo déclarée | département, mois)",
                         "p_col": "P(collision déclarée | nombre de véhicules)",
                         "indice_creneau": "Fréquence relative du créneau jour × heure",
                         "v_luminosite": "Luminosité invraisemblable (p_lum < 2 %)",
                         "v_meteo": "Météo invraisemblable (p_atm < 0,5 %)",
                         "v_collision": "Collision invraisemblable (p_col < 1 %)",
                         "v_creneau": "Créneau très rare (indice < 0,15)",
                         "nb_invraisemblances": "Nombre de circonstances invraisemblables",
                         "indice_invraisemblance": "Somme des -log10 des probabilités (plus élevé = moins vraisemblable)",
                         "motifs_vraisemblance": "Explication en clair"}),
    "fr_garages": ("Simulé", "SIRENE (pseudonymisé)", "1 ligne = 1 garage", "Garages du portefeuille simulé : attributs "
                   "réels, identité masquée", {"dep": "Département"}),
    "fr_composantes": ("Simulé", "Calculé", "1 ligne = 1 composante", "Composantes du graphe des identités réunissant au "
                       "moins deux assurés", {
                           "nb_telephones_partages": "Téléphones utilisés par au moins deux assurés",
                           "nb_iban_partages": "IBAN utilisés par au moins deux assurés",
                           "nb_temoins_partages": "Témoins présents chez au moins deux assurés",
                           "garage_principal": "Garage le plus fréquent", "part_garage_principal": "Sa part des sinistres",
                           "duree_jours": "Écart entre premier et dernier accident", "densite": "Densité du sous-graphe",
                           "score_reseau": "Score de suspicion de la composante (alerte à partir de 8)"}),
    "fr_composantes_membres": ("Simulé", "Calculé", "1 ligne = 1 sinistre × composante", "Appartenance aux composantes", {}),
    "fr_temoins": ("Simulé", "Calculé", "1 ligne = 1 témoin récurrent", "Témoins présents dans au moins 3 sinistres", {
        "nb_garages": "Nombre de garages distincts"}),
    "fr_concentration": ("Simulé", "Calculé", "1 ligne = expert × garage", "Concentration des dossiers d'un expert sur un "
                         "garage", {"nb_dossiers_expert": "Dossiers de l'expert", "nb_dossiers_garage": "Dont confiés à ce garage",
                                    "part_observee": "Part observée", "part_attendue": "Part du garage chez les autres experts",
                                    "ratio": "Part observée / part attendue", "p_valeur": "Test binomial unilatéral",
                                    "montant_moyen_eur": "Montant moyen des dossiers expert × garage",
                                    "montant_moyen_expert_eur": "Montant moyen de tous les dossiers de l'expert",
                                    "anormal": "Part ≥ 5 %, ratio ≥ 5, au moins 10 dossiers et p < 0,000001"}),
    "fr_garages_alertes": ("Simulé", "Calculé", "1 ligne = 1 garage", "Garages recevant des sinistres après leur "
                           "radiation ou moins de 6 mois après leur création", {
                               "nb_apres_fermeture": "Sinistres postérieurs à la date de fermeture SIRENE",
                               "nb_moins_6_mois": "Sinistres survenus moins de 6 mois après la création"}),
    "fr_alertes_reseau": ("Simulé", "Calculé", "1 ligne = 1 sinistre × motif", "Alertes de l'analyse de réseau", {
        "type_alerte": "Réseau d'identités, témoin récurrent, concentration expert-garage, garage radié",
        "entite": "Entité en cause (composante, témoin, couple expert → garage, garage)"}),
    "fr_evaluation": ("Simulé", "Calculé", "1 ligne = 1 scénario", "Part des sinistres de chaque scénario retrouvés", {
        "scenario": "Scénario injecté (AUCUN = sinistres sans fraude : mesure des faux positifs)",
        "detectes_reseau": "Retrouvés par l'analyse de réseau", "detectes_vraisemblance": "Retrouvés par la vraisemblance",
        "detectes_total": "Retrouvés par l'un ou l'autre", "taux_detection": "detectes_total / nb_sinistres"}),
    "journal_traitements": ("Audit", "Pipeline", "1 ligne = 1 étape exécutée", "Piste d'audit des traitements", {
        "id_traitement": "Numéro d'ordre", "etape": "Étape du pipeline", "debut": "Début (UTC)", "fin": "Fin (UTC)",
        "statut": "OK ou ECHEC", "detail": "Résumé ou message d'erreur", "version_code": "Version du code (et commit git)"}),
    "manifeste_sources": ("Audit", "Pipeline", "1 ligne = 1 fichier source", "Version des données utilisées", {
        "fichier": "Nom du fichier", "url": "URL d'origine", "taille_octets": "Taille",
        "sha256": "Empreinte SHA-256 (identifie la version exacte du fichier)", "charge_le": "Date de chargement (UTC)"}),
}


SCHEMA_PATH = Path(__file__).resolve().parent / "schema.json"


def schema_reference() -> dict[str, list[str]]:
    """Colonnes de chaque table, dans l'ordre de la base (instantané versionné, mis à jour par
    `fraudlens docs --base <base>`)."""
    return json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))


def schema_base(con) -> dict[str, list[str]]:
    sch: dict[str, list[str]] = {}
    rows = con.execute("SELECT table_name, column_name FROM information_schema.columns "
                       "ORDER BY table_name, ordinal_position").fetchall()
    for t, c in rows:
        sch.setdefault(t, []).append(c)
    return sch


def description(table: str, colonne: str) -> str | None:
    """Description d'une colonne : celle propre à la table, sinon la description commune."""
    propre = TABLES.get(table, ("", "", "", "", {}))[4]
    if colonne in propre:
        return propre[colonne]
    if table == "brut_angoss":
        from .sources.angoss import RENOMMAGE
        cible = RENOMMAGE.get(colonne)
        return f"Colonne d'origine, renommée « {cible} » dans `sinistres`" if cible else None
    return COLONNES.get(colonne)


def non_documentees(schema: dict[str, list[str]]) -> list[str]:
    """Colonnes de la base sans description (utilisé par les tests)."""
    manque = [f"{t} (table)" for t in schema if t not in TABLES]
    manque += [f"{t}.{c}" for t, cols in schema.items() for c in cols if t in TABLES and not description(t, c)]
    return manque


def markdown(schema: dict[str, list[str]] | None = None) -> str:
    """Dictionnaire complet en Markdown (par défaut sur le schéma de référence versionné)."""
    schema = schema or schema_reference()
    out = ["# Dictionnaire des données", "",
           "_Généré par `fraudlens docs` depuis `fraudlens/dictionnaire.py`. Ne pas modifier à la main._", "",
           "L'entrepôt est une base DuckDB (`data/fraudlens.duckdb`). Les tables sont rangées par couche, du fichier "
           "brut jusqu'à la restitution. Les vues SQL commencent par `v_`.", "", "## Couches", "",
           "| Couche | Rôle | Tables |", "|---|---|---|"]
    for couche, role in COUCHES.items():
        tabs = ", ".join(f"[`{t}`](#{t})" for t, v in TABLES.items() if v[0] == couche)
        out.append(f"| {couche} | {role} | {tabs} |")
    for couche in COUCHES:
        out += ["", f"## {couche}"]
        for t, (c, src, grain, desc, propres) in TABLES.items():
            if c != couche:
                continue
            out += ["", f"### {t}", "", f"{desc}. Source : {src}. Grain : {grain}.", "", "| Colonne | Description |",
                    "|---|---|"]
            cols = (schema or {}).get(t) or list(propres) or []
            for col in cols:
                out.append(f"| `{col}` | {description(t, col) or ''} |")
    return "\n".join(out) + "\n"
