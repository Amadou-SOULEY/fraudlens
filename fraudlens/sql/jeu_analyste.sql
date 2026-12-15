-- Jeu « prêt analyste » : sinistres normalisés, sans les lignes en anomalie bloquante,
-- avec les corrections tracées (âge 0 neutralisé) et le nombre d'alertes qualité par dossier.
CREATE OR REPLACE TABLE rejets AS
SELECT DISTINCT r.source, a.cle, a.code AS code_controle, r.libelle AS motif, a.detail
FROM controles_anomalies a
JOIN controles_resultats r USING (code)
WHERE r.gravite = 'BLOQUANT' AND r.source = 'angoss';

CREATE OR REPLACE TABLE sinistres_analyste AS
WITH alertes AS (
    SELECT a.cle, count(*) AS nb_alertes_qualite, string_agg(DISTINCT a.code, ', ' ORDER BY a.code) AS codes_qualite
    FROM controles_anomalies a
    JOIN controles_resultats r USING (code)
    WHERE r.source = 'angoss' AND r.gravite IN ('MAJEUR', 'INFO') AND r.table_ = 'sinistres'
    GROUP BY a.cle
)
SELECT s.* REPLACE (CASE WHEN s.age_conducteur = 0 THEN NULL ELSE s.age_conducteur END AS age_conducteur),
       coalesce(al.nb_alertes_qualite, 0) AS nb_alertes_qualite,
       al.codes_qualite,
       s.type_contrat_categorie <> s.categorie_vehicule AS incoherence_contrat_vehicule
FROM sinistres s
LEFT JOIN alertes al ON al.cle = CAST(s.id_dossier AS VARCHAR)
WHERE CAST(s.id_dossier AS VARCHAR) NOT IN (SELECT cle FROM rejets);
