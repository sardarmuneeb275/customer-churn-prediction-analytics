// Customer Churn Analytics — Power Query (M) script
// In Power BI Desktop: Transform Data > Advanced Editor, paste this script,
// and update the file path in the first step to where you saved the CSV.
let
    Source = Csv.Document(
        File.Contents("C:\Users\YourName\customer_churn_powerbi.csv"),
        [Delimiter = ",", Columns = 24, Encoding = 65001, QuoteStyle = QuoteStyle.None]
    ),
    PromotedHeaders = Table.PromoteHeaders(Source, [PromoteAllScalars = true]),
    TypedColumns = Table.TransformColumnTypes(
        PromotedHeaders,
        {
            {"Customer ID", type text},
            {"Gender", type text},
            {"Senior Citizen", Int64.Type},
            {"Partner", type text},
            {"Dependents", type text},
            {"Tenure (months)", Int64.Type},
            {"Tenure Group", type text},
            {"Contract", type text},
            {"Internet Service", type text},
            {"Online Security", type text},
            {"Tech Support", type text},
            {"Paperless Billing", type text},
            {"Payment Method", type text},
            {"Monthly Charges", type number},
            {"Total Charges", type number},
            {"Services Count", Int64.Type},
            {"Churn", type text},
            {"Churn Probability", type number},
            {"Risk Band", type text},
            {"Value Segment", type text},
            {"Segment", type text},
            {"Churn Flag", Int64.Type},
            {"Retained Flag", Int64.Type},
            {"Expected Revenue at Risk", type number}
        }
    ),
    // Order the risk bands logically for charts (Low < Medium < High)
    AddedRiskOrder = Table.AddColumn(
        TypedColumns,
        "Risk Order",
        each if [Risk Band] = "Low" then 1 else if [Risk Band] = "Medium" then 2 else 3,
        Int64.Type
    ),
    RemovedDuplicates = Table.Distinct(AddedRiskOrder, {"Customer ID"})
in
    RemovedDuplicates
