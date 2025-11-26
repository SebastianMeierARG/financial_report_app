import yaml
import os
from src.data_generator import SyntheticDataLoader
from src.calculations import CreditRiskFormulas
from src.ai_engine import RiskReporter

def main():
    """
    Main function to run the credit risk report generation process.
    """
    # Load configuration
    with open('config.yaml', 'r') as f:
        config = yaml.safe_load(f)

    # 1. Load data
    data_loader = SyntheticDataLoader()
    raw_data = {
        'auc_trends': data_loader.generate_auc_trends(),
        'chi_squared': data_loader.generate_chi_squared_results(),
        'binomial_test': data_loader.generate_binomial_test_results(),
        'jeffrey_test': data_loader.generate_jeffrey_test_results(),
        't_test': data_loader.generate_t_test_results()
    }
    print("Successfully loaded synthetic data.")

    # 2. Perform calculations
    calculator = CreditRiskFormulas(config)
    processed_data = calculator.process_data(raw_data)
    print("Successfully performed credit risk calculations.")

    # 3. Generate report
    reporter = RiskReporter(config)
    report_content = reporter.generate_report(processed_data)
    print("Successfully generated AI-powered report.")

    # 4. Save the report
    output_dir = 'data'
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, 'Credit_Risk_Report.md')
    with open(output_path, 'w') as f:
        f.write(report_content)

    print(f"Report saved to {output_path}")

if __name__ == "__main__":
    main()
