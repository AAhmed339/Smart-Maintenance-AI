-- Named analytical queries (python scripts/run_sql.py [name]).

-- name: headline_kpis
SELECT COUNT(*) AS work_orders,
       SUM(wo_type = 'Corrective') AS corrective, SUM(wo_type = 'Preventive') AS preventive,
       ROUND(100.0 * SUM(wo_type = 'Preventive') / COUNT(*), 1) AS pm_share_pct,
       ROUND(AVG(CASE WHEN wo_type = 'Corrective' THEN repair_h END), 2) AS mttr_h,
       ROUND(100.0 * AVG(CASE WHEN wo_type = 'Corrective' THEN sla_response_met END), 1) AS sla_response_pct,
       ROUND(100.0 * AVG(sla_resolution_met), 1) AS sla_resolution_pct,
       ROUND(100.0 * AVG(CASE WHEN wo_type = 'Corrective' THEN is_repeat END), 1) AS repeat_pct,
       ROUND(SUM(total_cost_sar)) AS total_cost_sar
FROM v_wo;

-- name: sla_by_priority
SELECT priority, COUNT(*) AS n,
       ROUND(AVG(response_h), 2) AS avg_response_h, sla_response_h,
       ROUND(100.0 * AVG(sla_response_met), 1) AS response_met_pct,
       ROUND(100.0 * AVG(sla_resolution_met), 1) AS resolution_met_pct
FROM v_wo GROUP BY priority, sla_response_h ORDER BY priority;

-- name: tickets_by_building_specialty
SELECT b.name_en AS building, w.specialty, COUNT(*) AS tickets,
       RANK() OVER (PARTITION BY w.specialty ORDER BY COUNT(*) DESC) AS rank_in_specialty
FROM fact_work_order w JOIN dim_building b USING (building_id)
WHERE w.wo_type = 'Corrective'
GROUP BY b.name_en, w.specialty ORDER BY w.specialty, tickets DESC;

-- name: top_fault_types
SELECT f.fault_category, f.specialty, COUNT(*) AS tickets,
       ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (), 1) AS share_pct,
       ROUND(AVG(v.repair_h), 2) AS avg_repair_h
FROM v_wo v JOIN dim_fault f USING (fault_code)
WHERE v.wo_type = 'Corrective' GROUP BY f.fault_category, f.specialty ORDER BY tickets DESC LIMIT 12;

-- name: mtbf_by_asset_class
-- Mean time between failures = observed days / failures, per asset class (assets with >= 1 failure contribute)
WITH span AS (SELECT julianday(MAX(created_at)) - julianday(MIN(created_at)) AS days FROM fact_work_order),
     f AS (SELECT a.asset_class, COUNT(w.work_order_id) AS failures, COUNT(DISTINCT a.asset_id) AS assets
           FROM dim_asset a LEFT JOIN fact_work_order w ON w.asset_id = a.asset_id AND w.wo_type = 'Corrective'
           GROUP BY a.asset_class)
SELECT asset_class, assets, failures, ROUND(assets * span.days / NULLIF(failures, 0), 1) AS mtbf_days
FROM f, span ORDER BY mtbf_days;

-- name: technician_scorecard
SELECT * FROM v_technician_scorecard ORDER BY specialty, ftf_rank_in_specialty;

-- name: open_and_overdue
SELECT status, priority, COUNT(*) AS n,
       SUM(CASE WHEN (julianday((SELECT MAX(created_at) FROM fact_work_order)) - julianday(created_at)) * 24 > sla_resolution_h THEN 1 ELSE 0 END) AS overdue
FROM fact_work_order WHERE status IN ('Open', 'In progress') GROUP BY status, priority;

-- name: pm_vs_corrective_monthly
SELECT month, SUM(wo_type = 'Preventive') AS preventive, SUM(wo_type = 'Corrective') AS corrective,
       ROUND(1.0 * SUM(wo_type = 'Preventive') / NULLIF(SUM(wo_type = 'Corrective'), 0), 2) AS pm_to_cm_ratio
FROM v_wo GROUP BY month ORDER BY month;

-- name: repeat_faults_top_assets
WITH r AS (
    SELECT asset_id, COUNT(*) AS repeats FROM fact_work_order WHERE repeat_of IS NOT NULL GROUP BY asset_id
)
SELECT r.asset_id, a.asset_class, a.building_id, r.repeats,
       DENSE_RANK() OVER (ORDER BY r.repeats DESC) AS rnk
FROM r JOIN dim_asset a USING (asset_id) ORDER BY r.repeats DESC LIMIT 15;

-- name: cost_by_building_and_type
SELECT b.name_en AS building, v.wo_type, ROUND(SUM(v.total_cost_sar)) AS cost_sar,
       ROUND(SUM(v.total_cost_sar) / b.area_m2, 2) AS cost_per_m2
FROM v_wo v JOIN dim_building b USING (building_id)
GROUP BY b.name_en, v.wo_type, b.area_m2 ORDER BY cost_sar DESC;

-- name: spare_parts_consumption
SELECT p.part_name, SUM(u.quantity) AS qty, ROUND(SUM(u.quantity * u.unit_cost_sar)) AS cost_sar,
       ROUND(100.0 * AVG(u.stock_out), 1) AS stock_out_pct
FROM fact_parts_usage u JOIN dim_part p USING (part_id)
GROUP BY p.part_name ORDER BY cost_sar DESC;

-- name: parts_wait_effect
SELECT waited_for_parts, COUNT(*) AS n, ROUND(AVG(resolution_h), 1) AS avg_resolution_h,
       ROUND(100.0 * AVG(sla_resolution_met), 1) AS sla_resolution_pct
FROM v_wo WHERE wo_type = 'Corrective' AND completed_at IS NOT NULL GROUP BY waited_for_parts;
