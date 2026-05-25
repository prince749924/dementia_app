import joblib
import pandas as pd
import gradio as gr
from pathlib import Path

MODEL_PATH = Path("models/best_model.pkl")
LABEL_ENCODER_PATH = Path("models/label_encoder.pkl")
RESULTS_PATH = Path("models/final_model_comparison.csv")


def safe_load_file(path: Path, name: str):
    if not path.exists():
        raise FileNotFoundError(f"{name} not found at {path}.")
    if path.stat().st_size == 0:
        raise ValueError(f"{name} is empty.")
    return joblib.load(path)


model = safe_load_file(MODEL_PATH, "best_model.pkl")
label_encoder = safe_load_file(LABEL_ENCODER_PATH, "label_encoder.pkl")


def format_label(prediction_label: str) -> str:
    label = str(prediction_label).strip().lower()
    if label in ["dementia", "converted"]:
        return "Likely Dementia"
    return "Likely No Dementia"


def predict_single_record(input_df: pd.DataFrame):
    prediction = model.predict(input_df)[0]
    prediction_label = label_encoder.inverse_transform([prediction])[0]
    display_label = format_label(prediction_label)

    confidence_text = "Confidence not available"
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]
        confidence_text = f"Confidence: {max(probabilities) * 100:.2f}%"
    elif hasattr(model, "named_steps") and hasattr(model.named_steps["classifier"], "predict_proba"):
        probabilities = model.predict_proba(input_df)[0]
        confidence_text = f"Confidence: {max(probabilities) * 100:.2f}%"

    return display_label, confidence_text


def build_result_card(display_label: str, confidence_text: str) -> str:
    if display_label == "Likely Dementia":
        badge_color = "#ef4444"
        border_color = "#7f1d1d"
        glow = "rgba(239,68,68,0.20)"
        summary = "The patient record is closer to dementia-related patterns identified in the trained dataset."
        icon = "⚠️"
    else:
        badge_color = "#22c55e"
        border_color = "#14532d"
        glow = "rgba(34,197,94,0.20)"
        summary = "The patient record is closer to non-dementia patterns identified in the trained dataset."
        icon = "✅"

    return f"""
    <div class="result-card" style="border-color:{border_color}; box-shadow: 0 0 0 1px {border_color}, 0 12px 30px {glow};">
        <div class="result-header">
            <div class="result-left">
                <div class="result-kicker">Prediction Output</div>
                <div class="result-title">{icon} {display_label}</div>
            </div>
            <div class="result-badge" style="background:{badge_color};">{confidence_text}</div>
        </div>
        <p class="result-summary">{summary}</p>
    </div>
    """


def build_note_html() -> str:
    return """
    <div class="notice-card">
        <div class="notice-title">Academic Use Notice</div>
        <div class="notice-text">
            This application is designed for academic and research demonstration. It supports predictive screening
            and model comparison, but it is <strong>not a medical diagnosis system</strong> and should not replace
            professional clinical assessment.
        </div>
    </div>
    """


def build_input_df(gender, age, educ, ses, mmse, cdr, etiv, nwbv, asf):
    return pd.DataFrame([{
        "M/F": gender,
        "Age": float(age),
        "EDUC": float(educ),
        "SES": float(ses),
        "MMSE": float(mmse),
        "CDR": float(cdr),
        "eTIV": float(etiv),
        "nWBV": float(nwbv),
        "ASF": float(asf)
    }])


def predict_dementia(prediction_mode, gender, exact_age, age_from, age_to, educ, ses, mmse, cdr, etiv, nwbv, asf):
    try:
        if prediction_mode == "Exact Age":
            input_df = build_input_df(gender, exact_age, educ, ses, mmse, cdr, etiv, nwbv, asf)
            display_label, confidence_text = predict_single_record(input_df)

            result_html = build_result_card(display_label, confidence_text)
            range_df = pd.DataFrame()
            return result_html, build_note_html(), range_df

        start_age = int(age_from)
        end_age = int(age_to)

        if start_age > end_age:
            raise ValueError("Age From must be less than or equal to Age To.")

        if end_age - start_age > 30:
            raise ValueError("Please keep the age range within 30 years for analysis.")

        results = []
        dementia_count = 0
        non_dementia_count = 0

        for age in range(start_age, end_age + 1):
            input_df = build_input_df(gender, age, educ, ses, mmse, cdr, etiv, nwbv, asf)
            display_label, confidence_text = predict_single_record(input_df)

            results.append({
                "Age": age,
                "Prediction": display_label,
                "Confidence": confidence_text.replace("Confidence: ", "")
            })

            if display_label == "Likely Dementia":
                dementia_count += 1
            else:
                non_dementia_count += 1

        results_df = pd.DataFrame(results)

        overall_label = "Likely Dementia" if dementia_count >= non_dementia_count else "Likely No Dementia"
        summary_conf = f"Range Tested: {start_age} to {end_age}"

        summary_html = build_result_card(overall_label, summary_conf)
        summary_html += f"""
        <div class="notice-card" style="margin-top:12px;">
            <div class="notice-title">Age Range Summary</div>
            <div class="notice-text">
                Total ages tested: <strong>{len(results_df)}</strong><br>
                Dementia predictions: <strong>{dementia_count}</strong><br>
                Non-dementia predictions: <strong>{non_dementia_count}</strong><br><br>
                The system performed multiple predictions across the selected age range using the same remaining patient values.
            </div>
        </div>
        """

        return summary_html, build_note_html(), results_df

    except Exception as e:
        error_html = f"""
        <div class="error-card">
            <div class="notice-title">Prediction Failed</div>
            <div class="notice-text">{str(e)}</div>
        </div>
        """
        return error_html, "", pd.DataFrame()


def load_results():
    if RESULTS_PATH.exists() and RESULTS_PATH.stat().st_size > 0:
        try:
            return pd.read_csv(RESULTS_PATH)
        except Exception:
            pass
    return pd.DataFrame({"Message": ["Model comparison file not found."]})


def load_sample_low_risk():
    return "Exact Age", "F", 70, 65, 75, 14, 2, 29, 0.0, 1450, 0.78, 1.20


def load_sample_high_risk():
    return "Exact Age", "M", 78, 72, 82, 10, 3, 18, 1.0, 1500, 0.68, 1.10


def clear_inputs():
    return "Exact Age", "M", 75, 65, 75, 12, 2, 24, 0.5, 1500, 0.70, 1.10, "", "", pd.DataFrame()


custom_css = """
.gradio-container {
    max-width: 1280px !important;
    margin: 0 auto;
    padding-top: 10px !important;
    background: #020617 !important;
}

body {
    background: #020617 !important;
}

.main-shell {
    background:
        radial-gradient(circle at top left, rgba(59,130,246,0.10), transparent 30%),
        radial-gradient(circle at top right, rgba(168,85,247,0.10), transparent 30%),
        linear-gradient(180deg, #020617 0%, #07111f 100%);
    border: 1px solid rgba(148,163,184,0.12);
    border-radius: 28px;
    padding: 28px;
    margin-bottom: 22px;
    box-shadow: 0 25px 60px rgba(0,0,0,0.45);
}

.hero-box {
    border: 1px solid rgba(148,163,184,0.14);
    border-radius: 24px;
    padding: 28px;
    background: linear-gradient(135deg, rgba(15,23,42,0.96), rgba(17,24,39,0.96));
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.03);
}

.hero-badge {
    display: inline-block;
    background: linear-gradient(90deg, #2563eb, #7c3aed);
    color: white;
    font-size: 0.82rem;
    font-weight: 700;
    padding: 8px 14px;
    border-radius: 999px;
    margin-bottom: 14px;
    letter-spacing: 0.02em;
}

.main-title {
    font-size: 2.5rem;
    font-weight: 800;
    line-height: 1.05;
    margin-bottom: 10px;
    color: #f8fafc;
}

.sub-text {
    font-size: 1rem;
    color: #cbd5e1;
    line-height: 1.8;
    max-width: 920px;
}

.info-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 18px;
    margin-top: 24px;
}

.info-box {
    border: 1px solid rgba(148,163,184,0.12);
    border-radius: 18px;
    padding: 18px;
    background: rgba(15,23,42,0.85);
    backdrop-filter: blur(8px);
}

.info-box h4 {
    margin: 0 0 8px 0;
    color: #f8fafc;
    font-size: 1rem;
    font-weight: 700;
}

.info-box p {
    margin: 0;
    color: #cbd5e1;
    line-height: 1.65;
    font-size: 0.95rem;
}

.panel-card {
    border: 1px solid rgba(148,163,184,0.12);
    border-radius: 22px;
    padding: 18px;
    background: rgba(15,23,42,0.72);
    min-height: 100%;
    box-shadow: inset 0 1px 0 rgba(255,255,255,0.02);
}

.warning-strip {
    margin-top: 16px;
    margin-bottom: 6px;
    padding: 14px 16px;
    border-radius: 16px;
    background: rgba(245,158,11,0.10);
    border: 1px solid rgba(245,158,11,0.28);
    color: #fde68a;
    line-height: 1.6;
    font-size: 0.95rem;
}

.button-row button {
    min-height: 54px !important;
    border-radius: 16px !important;
    font-weight: 700 !important;
    font-size: 0.98rem !important;
    box-shadow: 0 10px 25px rgba(0,0,0,0.20);
}

.result-card, .notice-card, .error-card, .footer-card {
    border-radius: 22px;
    padding: 22px;
    margin-top: 16px;
    background: rgba(15,23,42,0.92);
    border: 1px solid rgba(148,163,184,0.12);
}

.result-header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
    flex-wrap: wrap;
}

.result-kicker {
    color: #93c5fd;
    font-size: 0.88rem;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 6px;
}

.result-title {
    color: #f8fafc;
    font-size: 1.55rem;
    font-weight: 800;
    line-height: 1.2;
}

.result-badge {
    color: white;
    padding: 10px 16px;
    border-radius: 999px;
    font-weight: 700;
    font-size: 0.94rem;
}

.result-summary, .notice-text, .footer-card p {
    margin-top: 14px;
    color: #cbd5e1;
    line-height: 1.75;
    font-size: 0.97rem;
}

.notice-title, .footer-card h3 {
    margin: 0;
    color: #f8fafc;
    font-size: 1.08rem;
    font-weight: 800;
}

.metric-strip {
    display: flex;
    gap: 12px;
    flex-wrap: wrap;
    margin-top: 16px;
}

.metric-pill {
    border: 1px solid rgba(148,163,184,0.14);
    background: rgba(30,41,59,0.7);
    color: #e2e8f0;
    border-radius: 999px;
    padding: 8px 14px;
    font-size: 0.9rem;
    font-weight: 600;
}

.footer-meta {
    margin-top: 12px;
    color: #cbd5e1;
    line-height: 1.8;
}

@media (max-width: 900px) {
    .info-grid {
        grid-template-columns: 1fr;
    }

    .main-title {
        font-size: 2rem;
    }
}
"""


with gr.Blocks(title="Dementia Detection Web App", css=custom_css) as demo:
    gr.HTML("""
    <div class="main-shell">
        <div class="hero-box">
            <div class="hero-badge">AI + Healthcare Academic Project</div>
            <div class="main-title">Dementia Detection Web Application</div>
            <div class="sub-text">
                A professional machine learning web application for predicting likely dementia status using
                patient clinical and brain-related variables. This system supports both exact-age prediction
                and age-range analysis for more flexible exploration.
            </div>

            <div class="metric-strip">
                <div class="metric-pill">4 Classical Models</div>
                <div class="metric-pill">2 Deep Learning Models</div>
                <div class="metric-pill">Live Hugging Face Deployment</div>
                <div class="metric-pill">Exact Age + Range Analysis</div>
            </div>

            <div class="info-grid">
                <div class="info-box">
                    <h4>Prediction Goal</h4>
                    <p>Estimate whether a patient profile is closer to dementia or non-dementia patterns found in the dataset.</p>
                </div>
                <div class="info-box">
                    <h4>Model Scope</h4>
                    <p>Includes classical machine learning and deep learning results for strong academic comparison.</p>
                </div>
                <div class="info-box">
                    <h4>Project Purpose</h4>
                    <p>Built for demonstration, evaluation, deployment, and report submission with a modern interface.</p>
                </div>
            </div>
        </div>
    </div>
    """)

    with gr.Tab("Prediction"):
        gr.Markdown("### Enter Patient Information")
        gr.Markdown("Choose exact age or age range analysis, then enter the remaining patient values.")

        prediction_mode = gr.Radio(
            choices=["Exact Age", "Age Range"],
            value="Exact Age",
            label="Prediction Mode",
            info="Choose whether to predict for one exact age or test a full age range."
        )

        with gr.Row():
            with gr.Column(elem_classes=["panel-card"]):
                gender = gr.Dropdown(
                    ["M", "F"],
                    label="Gender",
                    value="M",
                    info="Select the patient's biological sex from the dataset."
                )

                exact_age = gr.Number(
                    label="Exact Age",
                    value=75,
                    precision=0,
                    minimum=50,
                    maximum=100,
                    info="Use this when Prediction Mode is set to Exact Age."
                )

                age_from = gr.Number(
                    label="Age From",
                    value=65,
                    precision=0,
                    minimum=50,
                    maximum=100,
                    info="Start of age range. Used only in Age Range mode."
                )

                age_to = gr.Number(
                    label="Age To",
                    value=75,
                    precision=0,
                    minimum=50,
                    maximum=100,
                    info="End of age range. Used only in Age Range mode."
                )

                educ = gr.Number(
                    label="Education (years)",
                    value=12,
                    precision=0,
                    minimum=0,
                    maximum=25,
                    info="Total completed years of education. Example values: 10, 12, 14, 16."
                )

                ses = gr.Number(
                    label="Socioeconomic Status (SES)",
                    value=2,
                    precision=0,
                    minimum=1,
                    maximum=5,
                    info="Socioeconomic score from the dataset. Typical range: 1 to 5."
                )

            with gr.Column(elem_classes=["panel-card"]):
                mmse = gr.Number(
                    label="MMSE",
                    value=24,
                    minimum=0,
                    maximum=30,
                    info="Mini-Mental State Examination score. Typical range: 0 to 30."
                )

                cdr = gr.Number(
                    label="CDR",
                    value=0.5,
                    minimum=0,
                    maximum=3,
                    info="Clinical Dementia Rating. Common values: 0, 0.5, 1, 2, and 3."
                )

                etiv = gr.Number(
                    label="eTIV",
                    value=1500,
                    minimum=1000,
                    maximum=2000,
                    info="Estimated total intracranial volume from the dataset."
                )

                nwbv = gr.Number(
                    label="nWBV",
                    value=0.70,
                    minimum=0.60,
                    maximum=0.90,
                    info="Normalized whole brain volume. Typical values are below 1.0."
                )

                asf = gr.Number(
                    label="ASF",
                    value=1.10,
                    minimum=0.80,
                    maximum=1.60,
                    info="Atlas scaling factor from the dataset."
                )

        gr.HTML("""
        <div class="warning-strip">
            This application is for academic screening, demonstration, and model comparison only.
            It is not intended to provide real clinical diagnosis.
        </div>
        """)

        with gr.Row(elem_classes=["button-row"]):
            predict_btn = gr.Button("Predict Result", variant="primary")
            sample1_btn = gr.Button("Load Lower-Risk Sample")
            sample2_btn = gr.Button("Load Higher-Risk Sample")
            clear_btn = gr.Button("Clear Form")

        result_output = gr.HTML()
        explanation_output = gr.HTML()
        range_table = gr.Dataframe(
            label="Age Range Results",
            interactive=False,
            wrap=True
        )

        predict_btn.click(
            fn=predict_dementia,
            inputs=[prediction_mode, gender, exact_age, age_from, age_to, educ, ses, mmse, cdr, etiv, nwbv, asf],
            outputs=[result_output, explanation_output, range_table]
        )

        sample1_btn.click(
            fn=load_sample_low_risk,
            inputs=[],
            outputs=[prediction_mode, gender, exact_age, age_from, age_to, educ, ses, mmse, cdr, etiv, nwbv, asf]
        )

        sample2_btn.click(
            fn=load_sample_high_risk,
            inputs=[],
            outputs=[prediction_mode, gender, exact_age, age_from, age_to, educ, ses, mmse, cdr, etiv, nwbv, asf]
        )

        clear_btn.click(
            fn=clear_inputs,
            inputs=[],
            outputs=[prediction_mode, gender, exact_age, age_from, age_to, educ, ses, mmse, cdr, etiv, nwbv, asf, result_output, explanation_output, range_table]
        )

    with gr.Tab("Model Comparison"):
        gr.Markdown("### Final Model Comparison")
        gr.Markdown("This table presents the final ranked comparison across all classical and deep learning models.")
        gr.Dataframe(
            value=load_results(),
            interactive=False,
            wrap=True
        )

    with gr.Tab("About Project"):
        gr.HTML("""
        <div class="footer-card">
            <h3>Project Overview</h3>
            <p>
                This dementia detection web application was developed as an academic machine learning project
                using patient-related variables such as age, education, MMSE, CDR, eTIV, nWBV, and ASF.
                The final system supports exact-age prediction, age-range analysis, model comparison,
                and professional web-based presentation.
            </p>

            <h3 style="margin-top:16px;">Implemented Models</h3>
            <p>
                Logistic Regression, Decision Tree, Random Forest, Support Vector Machine,
                Artificial Neural Network (ANN), and Deep Neural Network (DNN).
            </p>

            <h3 style="margin-top:16px;">Deployment</h3>
            <p>
                The project was deployed through Hugging Face Spaces using a Gradio interface,
                making the system accessible through a live browser-based application.
            </p>

            <h3 style="margin-top:16px;">Project Credits</h3>
            <div class="footer-meta">
                <strong>Client / Lecturer:</strong> Asif Kareem<br>
                <strong>Developer / Student:</strong> Prince Kumar Sah
            </div>
        </div>
        """)

demo.launch()