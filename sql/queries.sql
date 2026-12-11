-- churn_by_contract
SELECT Contract, COUNT(*) customers,
            SUM(Churn='Yes') churned,
            ROUND(100.0*SUM(Churn='Yes')/COUNT(*),2) churn_rate_pct
            FROM customers GROUP BY Contract ORDER BY churn_rate_pct DESC;

-- revenue_at_risk
SELECT risk_band, COUNT(*) customers,
            ROUND(SUM(MonthlyCharges),2) monthly_revenue,
            ROUND(SUM(MonthlyCharges*churn_probability),2) expected_revenue_at_risk
            FROM customers GROUP BY risk_band;

-- high_risk_customers
SELECT customerID, tenure, Contract, MonthlyCharges,
            churn_probability FROM customers WHERE risk_band='High'
            ORDER BY churn_probability DESC LIMIT 50;