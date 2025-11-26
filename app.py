import yaml
from shiny import App, render, ui, reactive
import pandas as pd
from markdown import markdown

# Project modules
from src.data_generator import SyntheticDataLoader
from src.calculations import CreditRiskFormulas
from src.ai_engine import RiskReporter

# Load initial configuration
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

# --- Shiny UI Definition ---
app_ui = ui.page_fluid(
    ui.layout_sidebar(
        ui.sidebar(
            ui.h4("Configuration"),
            ui.input_slider("alpha", "Significance Level (Alpha)", 0.01, 0.20, config['thresholds']['significance_level_alpha']),
            ui.input_slider("auc_tol", "AUC Tolerance", 0.01, 0.10, config['thresholds']['auc_tolerance']),

            ui.hr(),
            ui.h4("AI Settings"),
            ui.input_select("model", "Model", choices=["gpt-4o", "gpt-3.5-turbo"], selected=config['ai_settings']['model']),
            ui.input_slider("temp", "Temperature", 0.0, 1.0, config['ai_settings']['temperature']),
            ui.input_numeric("max_tokens", "Max Tokens", value=config['ai_settings']['max_tokens']),

            ui.hr(),
            ui.input_action_button("generate_report", "Generate Report", class_="btn-primary")
        ),
        ui.h2("Credit Risk Analysis Dashboard"),
        ui.navset_tab(
            ui.nav_panel("AUC Trends", ui.output_data_frame("auc_trends_df")),
            ui.nav_panel("Chi-Squared Test", ui.output_data_frame("chi_squared_df")),
            ui.nav_panel("Binomial Test", ui.output_data_frame("binomial_test_df")),
            ui.nav_panel("Jeffrey's Test", ui.output_data_frame("jeffrey_test_df")),
            ui.nav_panel("T-Test", ui.output_data_frame("t_test_df"))
        ),
        ui.hr(),
        ui.h3("Generated Report"),
        ui.output_ui("report_output")
    )
)

# --- Shiny Server Logic ---
def server(input, output, session):

    # Reactive value to store the generated report
    report_content = reactive.Value("")

    @reactive.Calc
    def updated_config():
        """Creates a reactive version of the config based on UI inputs."""
        new_config = config.copy()
        new_config['thresholds']['significance_level_alpha'] = input.alpha()
        new_config['thresholds']['auc_tolerance'] = input.auc_tol()
        new_config['ai_settings']['model'] = input.model()
        new_config['ai_settings']['temperature'] = input.temp()
        new_config['ai_settings']['max_tokens'] = input.max_tokens()
        return new_config

    @reactive.Calc
    def processed_data():
        """Generates and processes data based on the updated config."""
        data_loader = SyntheticDataLoader()
        raw_data = {
            'auc_trends': data_loader.generate_auc_trends(),
            'chi_squared': data_loader.generate_chi_squared_results(),
            'binomial_test': data_loader.generate_binomial_test_results(),
            'jeffrey_test': data_loader.generate_jeffrey_test_results(),
            't_test': data_loader.generate_t_test_results()
        }

        calculator = CreditRiskFormulas(updated_config())
        return calculator.process_data(raw_data)

    # --- Render DataFrames ---
    @output
    @render.data_frame
    def auc_trends_df():
        return processed_data()['auc_trends']

    @output
    @render.data_frame
    def chi_squared_df():
        return processed_data()['chi_squared']

    @output
    @render.data_frame
    def binomial_test_df():
        return processed_data()['binomial_test']

    @output
    @render.data_frame
    def jeffrey_test_df():
        return processed_data()['jeffrey_test']

    @output
    @render.data_frame
    def t_test_df():
        return processed_data()['t_test']

    # --- Handle Report Generation ---
    @reactive.Effect
    @reactive.event(input.generate_report)
    def _():
        with ui.Progress(min=1, max=10) as p:
            p.set(message="Generating report...", detail="Please wait.")

            # Instantiate the reporter with the latest config
            reporter = RiskReporter(updated_config())

            # Generate the report content
            content = reporter.generate_report(processed_data())
            report_content.set(content)

    # --- Render the Report ---
    @output
    @render.ui
    def report_output():
        if report_content():
            return ui.HTML(markdown(report_content()))
        else:
            return "Click the 'Generate Report' button to see the AI-powered analysis."

# Create the Shiny app
app = App(app_ui, server)
