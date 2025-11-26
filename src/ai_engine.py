import os
import json
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

class RiskReporter:
    """
    Connects to an AI model to generate a credit risk report.
    """

    def __init__(self, config):
        load_dotenv()
        self.api_key = os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY not found in .env file")

        self.client = OpenAI(api_key=self.api_key)
        self.config = config

    def _convert_data_to_json(self, data_dict):
        """
        Converts a dictionary of pandas DataFrames to a JSON string.
        """
        json_dict = {}
        for name, df in data_dict.items():
            # Convert datetime columns to string
            for col in df.select_dtypes(include=['datetime64[ns]']).columns:
                df[col] = df[col].astype(str)
            json_dict[name] = df.to_dict(orient='records')
        return json.dumps(json_dict, indent=2)

    def generate_report(self, processed_data):
        """
        Generates a credit risk report using the AI model.
        """
        json_context = self._convert_data_to_json(processed_data)

        system_prompt = self.config['prompts']['system_persona']
        user_prompt = f"{self.config['prompts']['report_instruction']}\n\nData:\n{json_context}"

        try:
            response = self.client.chat.completions.create(
                model=self.config['ai_settings']['model'],
                temperature=self.config['ai_settings']['temperature'],
                max_tokens=self.config['ai_settings']['max_tokens'],
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ]
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"Error generating report: {e}"
