-- Indicateurs de pilotage du dispositif, mois par mois, sur l'année de production simulée (hors apprentissage).
CREATE OR REPLACE VIEW v_kpi_mensuels AS
SELECT annee,
       mois_accident AS mois,
       count(*) AS nb_dossiers,
       sum(fraude) AS nb_fraudes,
       sum(CASE WHEN en_alerte THEN 1 ELSE 0 END) AS nb_alertes,
       sum(CASE WHEN en_alerte AND fraude = 1 THEN 1 ELSE 0 END) AS nb_alertes_fondees,
       round(sum(CASE WHEN en_alerte AND fraude = 1 THEN 1 ELSE 0 END)
             / nullif(sum(CASE WHEN en_alerte THEN 1 ELSE 0 END), 0), 4) AS precision,
       round(sum(CASE WHEN en_alerte AND fraude = 1 THEN 1 ELSE 0 END) / nullif(sum(fraude), 0), 4) AS taux_detection
FROM file_alertes
GROUP BY ALL
ORDER BY annee, mois;

-- Synthèse qualité par source
CREATE OR REPLACE VIEW v_qualite_synthese AS
SELECT source,
       count(*) AS nb_controles,
       sum(CASE WHEN statut = 'OK' THEN 1 ELSE 0 END) AS nb_ok,
       sum(CASE WHEN statut = 'ALERTE' THEN 1 ELSE 0 END) AS nb_alertes,
       sum(CASE WHEN statut = 'KO' THEN 1 ELSE 0 END) AS nb_ko,
       round(avg(taux_conformite), 4) AS conformite_moyenne
FROM controles_resultats
GROUP BY source
ORDER BY source;

-- Charge et rendement par gestionnaire de sinistres
CREATE OR REPLACE VIEW v_gestionnaires AS
SELECT id_gestionnaire,
       count(*) AS nb_dossiers,
       sum(fraude) AS nb_fraudes,
       round(avg(fraude), 4) AS taux_fraude
FROM sinistres_analyste
GROUP BY id_gestionnaire
ORDER BY id_gestionnaire;
