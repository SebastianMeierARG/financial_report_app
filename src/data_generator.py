import pandas as pd
import numpy as np

class SyntheticDataLoader:
    """
    Generates synthetic credit risk data for testing and validation purposes.
    """

    def __init__(self, seed=42):
        self.seed = seed
        np.random.seed(self.seed)

    def generate_auc_trends(self):
        """
        Generates a DataFrame with synthetic AUC (Area Under the Curve) data.
        """
        data = {
            'Month': pd.to_datetime(['2023-01-01', '2023-02-01', '2023-03-01', '2023-04-01']),
            'AUC_Initial': [0.75, 0.76, 0.74, 0.77],
            'AUC_Current': [0.73, 0.75, 0.72, 0.78],
            'N_Initial': [1000, 1050, 1020, 1080],
            'N_Current': [1200, 1250, 1220, 1280]
        }
        return pd.DataFrame(data)

    def generate_chi_squared_results(self):
        """
        Generates a DataFrame with synthetic Chi-Squared test results.
        """
        data = {
            'Feature': ['Age', 'Income', 'Loan_Amount'],
            'Chi_Squared_Statistic': [12.5, 8.2, 15.1],
            'P_Value': [0.002, 0.042, 0.0005],
            'Degrees_of_Freedom': [3, 2, 4]
        }
        return pd.DataFrame(data)

    def generate_binomial_test_results(self):
        """
        Generates a DataFrame with synthetic Binomial test results.
        """
        data = {
            'Segment': ['Retail', 'Corporate', 'SME'],
            'N': [500, 300, 200],
            'Observed_Defaults': [25, 10, 15],
            'Predicted_PD': [0.04, 0.03, 0.08]
        }
        return pd.DataFrame(data)

    def generate_jeffrey_test_results(self):
        """
        Generates a DataFrame with synthetic Jeffrey's test results.
        """
        data = {
            'Model': ['Model_A', 'Model_B', 'Model_C'],
            'N': [1000, 1000, 1000],
            'Defaults': [50, 55, 45]
        }
        return pd.DataFrame(data)

    def generate_t_test_results(self):
        """
        Generates a DataFrame with synthetic T-test results.
        """
        data = {
            'Metric': ['FICO_Score', 'Loan_to_Value'],
            'T_Statistic': [2.5, -1.8],
            'P_Value': [0.015, 0.075]
        }
        return pd.DataFrame(data)
