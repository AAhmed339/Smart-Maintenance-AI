// Power Query (M) — load one CSV exported by scripts/run_pipeline.py.
// Set the parameter DataFolder to the absolute path of data/processed/powerbi/ and duplicate per table.
let
    Source = Csv.Document(File.Contents(DataFolder & "fact_work_order.csv"), [Delimiter = ",", Encoding = 65001, QuoteStyle = QuoteStyle.Csv]),
    Promoted = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    Typed = Table.TransformColumnTypes(Promoted, {
        {"created_at", type datetime}, {"responded_at", type datetime}, {"completed_at", type datetime}, {"closed_at", type datetime},
        {"created_date", type date}, {"labour_hours", type number}, {"labour_cost_sar", type number}, {"total_cost_sar", type number},
        {"sla_response_h", type number}, {"sla_resolution_h", type number}, {"response_h", type number}, {"resolution_h", type number},
        {"repair_h", type number}, {"first_time_fix", Int64.Type}, {"waited_for_parts", Int64.Type}, {"is_repeat", Int64.Type},
        {"sla_response_met", Int64.Type}, {"sla_resolution_met", Int64.Type}
    }, "en-US")
in
    Typed
