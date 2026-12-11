-- Analytical views. Times are ISO strings; julianday() differences give days.

-- One row per work order with durations, SLA flags and cost
CREATE VIEW v_wo AS
SELECT w.*,
       (julianday(responded_at) - julianday(created_at)) * 24        AS response_h,
       (julianday(completed_at) - julianday(created_at)) * 24        AS resolution_h,
       (julianday(completed_at) - julianday(responded_at)) * 24      AS repair_h,
       CASE WHEN responded_at IS NULL THEN NULL
            WHEN (julianday(responded_at) - julianday(created_at)) * 24 <= sla_response_h THEN 1 ELSE 0 END AS sla_response_met,
       CASE WHEN completed_at IS NULL THEN NULL
            WHEN (julianday(completed_at) - julianday(created_at)) * 24 <= sla_resolution_h THEN 1 ELSE 0 END AS sla_resolution_met,
       COALESCE(labour_cost_sar, 0) + COALESCE((SELECT SUM(quantity * unit_cost_sar) FROM fact_parts_usage p
                                                WHERE p.work_order_id = w.work_order_id), 0) AS total_cost_sar,
       CASE WHEN repeat_of IS NOT NULL THEN 1 ELSE 0 END AS is_repeat,
       substr(created_at, 1, 7) AS month
FROM fact_work_order w;

-- Corrective failures per asset with time between failures (LAG window)
CREATE VIEW v_asset_failures AS
SELECT asset_id, work_order_id, created_at, fault_code,
       julianday(created_at) - julianday(LAG(created_at) OVER (PARTITION BY asset_id ORDER BY created_at)) AS days_since_prev_failure,
       ROW_NUMBER() OVER (PARTITION BY asset_id ORDER BY created_at) AS failure_no
FROM fact_work_order WHERE wo_type = 'Corrective';

-- Monthly KPIs by specialty
CREATE VIEW v_monthly_specialty AS
SELECT month, specialty,
       COUNT(*) AS work_orders,
       SUM(wo_type = 'Corrective') AS corrective,
       SUM(wo_type = 'Preventive') AS preventive,
       ROUND(AVG(CASE WHEN wo_type = 'Corrective' THEN repair_h END), 2) AS mttr_h,
       ROUND(100.0 * AVG(sla_resolution_met), 1) AS sla_resolution_pct,
       ROUND(SUM(total_cost_sar), 0) AS cost_sar
FROM v_wo GROUP BY month, specialty;

-- Technician scorecard with ranks
CREATE VIEW v_technician_scorecard AS
WITH s AS (
    SELECT technician_id, COUNT(*) AS jobs, SUM(wo_type = 'Corrective') AS corrective_jobs,
           AVG(CASE WHEN wo_type = 'Corrective' THEN repair_h END) AS avg_repair_h,
           AVG(CASE WHEN wo_type = 'Corrective' THEN response_h END) AS avg_response_h,
           AVG(sla_resolution_met) AS sla_rate, AVG(CASE WHEN wo_type = 'Corrective' THEN first_time_fix END) AS ftf_rate,
           SUM(labour_hours) AS labour_hours
    FROM v_wo GROUP BY technician_id
)
SELECT t.technician_id, t.name, t.campus, t.specialty, t.level, s.jobs, s.corrective_jobs,
       ROUND(s.avg_response_h, 2) AS avg_response_h, ROUND(s.avg_repair_h, 2) AS avg_repair_h,
       ROUND(100 * s.sla_rate, 1) AS sla_resolution_pct, ROUND(100 * s.ftf_rate, 1) AS first_time_fix_pct,
       ROUND(s.labour_hours, 1) AS labour_hours,
       RANK() OVER (PARTITION BY t.specialty ORDER BY s.ftf_rate DESC) AS ftf_rank_in_specialty
FROM s JOIN dim_technician t USING (technician_id);
