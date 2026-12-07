
import streamlit as st
import pandas as pd
import joblib
import os

st.set_page_config(
    page_title="APS Failure Prediction",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODEL_FILES = {
    "Logistic Regression": "logistic_regression.pkl",
    "Decision Tree": "decision_tree.pkl",
    "Random Forest": "random_forest.pkl"
}

st.markdown("""
<style>
.stApp {
    background: #F4F7FC;
    color: #1E293B;
}

[data-testid="stHeader"] {
    background: transparent;
}

[data-testid="stSidebar"] {
    background: #14213D;
}

[data-testid="stSidebar"] * {
    color: #F8FAFC !important;
}

[data-testid="stSidebar"] [data-testid="stRadio"] label {
    background: transparent;
}

.block-container {
    max-width: 1250px;
    padding-top: 2.5rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #14213D !important;
    font-weight: 700 !important;
}

p, label {
    color: #475569;
}

.hero {
    background: linear-gradient(120deg, #14213D, #2563EB);
    padding: 42px;
    border-radius: 18px;
    margin-bottom: 30px;
    box-shadow: 0 8px 25px rgba(20, 33, 61, 0.12);
}

.hero h1 {
    color: #FFFFFF !important;
    font-size: 40px;
    margin-bottom: 10px;
}

.hero p {
    color: #DBEAFE !important;
    font-size: 18px;
}

.metric-card {
    background: #FFFFFF;
    padding: 25px;
    border-radius: 15px;
    border: 1px solid #E2E8F0;
    text-align: center;
    box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04);
}

.metric-label {
    color: #64748B;
    font-size: 14px;
}

.metric-value {
    color: #2563EB;
    font-size: 30px;
    font-weight: 800;
}

.model-card {
    background: #FFFFFF;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    min-height: 170px;
}

.model-card h3 {
    color: #1D4ED8 !important;
}

.stButton button {
    background: #2563EB;
    color: #FFFFFF;
    border: none;
    border-radius: 10px;
    padding: 12px 22px;
    font-weight: 600;
}

.stButton button:hover {
    background: #1D4ED8;
    color: #FFFFFF;
}

.stDownloadButton button {
    background: #14213D;
    color: white;
    border-radius: 10px;
}

[data-testid="stFileUploader"] {
    background: #FFFFFF;
    border: 1px dashed #94A3B8;
    border-radius: 12px;
    padding: 15px;
}

[data-testid="stDataFrame"] {
    background: #FFFFFF;
    border-radius: 12px;
}

[data-testid="stAlert"] {
    border-radius: 10px;
}

hr {
    border-color: #E2E8F0;
}

</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_model(path):
    return joblib.load(path)


def show_home():

    st.markdown("""
    <div class="hero">
        <h1>APS Failure Prediction</h1>
        <p>Machine Learning System for Scania Truck Failure Detection</p>
    </div>
    """, unsafe_allow_html=True)

    st.subheader("Project Overview")

    st.write(
        "An intelligent prediction system that uses Machine Learning "
        "to detect potential failures in the Air Pressure System (APS) "
        "of heavy trucks."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Machine Learning Models</div>
            <div class="metric-value">3</div>
        </div>
        """, unsafe_allow_html=True)

    with col2:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Prediction Classes</div>
            <div class="metric-value">2</div>
        </div>
        """, unsafe_allow_html=True)

    with col3:
        st.markdown("""
        <div class="metric-card">
            <div class="metric-label">Dataset</div>
            <div class="metric-value">APS</div>
        </div>
        """, unsafe_allow_html=True)

    st.write("")
    st.subheader("Machine Learning Models")

    descriptions = [
        (
            "Logistic Regression",
            "A classification algorithm used to estimate the probability of failure."
        ),
        (
            "Decision Tree",
            "A tree-based model that makes predictions through decision rules."
        ),
        (
            "Random Forest",
            "An ensemble model that combines multiple decision trees."
        )
    ]

    columns = st.columns(3)

    for column, (name, description) in zip(columns, descriptions):
        with column:
            st.markdown(f"""
            <div class="model-card">
                <h3>{name}</h3>
                <p>{description}</p>
            </div>
            """, unsafe_allow_html=True)

            if os.path.exists(MODEL_FILES[name]):
                st.success("Model Available")
            else:
                st.error("Model File Missing")

    st.write("")
    st.info(
        "Select Failure Prediction from the sidebar to upload your "
        "dataset and generate predictions."
    )


def show_prediction():

    st.title("Failure Prediction")

    st.write(
        "Upload a processed APS dataset and select a trained "
        "Machine Learning model."
    )

    available_models = {
        name: path
        for name, path in MODEL_FILES.items()
        if os.path.exists(path)
    }

    if not available_models:
        st.error(
            "No model files found. Make sure all .pkl files "
            "are in the project folder."
        )
        return

    col1, col2 = st.columns(2)

    with col1:
        selected_model = st.selectbox(
            "Select Machine Learning Model",
            list(available_models.keys())
        )

    with col2:
        uploaded_file = st.file_uploader(
            "Upload CSV Dataset",
            type=["csv"]
        )

    if uploaded_file is None:
        st.info("Upload a CSV file to start prediction.")
        return

    try:
        data = pd.read_csv(uploaded_file)

        st.subheader("Uploaded Dataset")

        col1, col2 = st.columns(2)

        col1.metric("Number of Rows", data.shape[0])
        col2.metric("Number of Columns", data.shape[1])

        st.dataframe(
            data.head(10),
            use_container_width=True
        )

        if "class" in data.columns:
            data = data.drop(columns=["class"])

        model = load_model(available_models[selected_model])

        expected_features = getattr(
            model,
            "feature_names_in_",
            None
        )

        if expected_features is not None:

            missing_features = [
                feature
                for feature in expected_features
                if feature not in data.columns
            ]

            if missing_features:
                st.error(
                    f"Missing {len(missing_features)} required columns."
                )
                st.write("Missing columns:", missing_features)
                return

            data = data.loc[:, expected_features]

        else:

            expected_count = getattr(
                model,
                "n_features_in_",
                None
            )

            if expected_count is not None and data.shape[1] != expected_count:
                st.error(
                    f"Expected {expected_count} columns, "
                    f"but received {data.shape[1]}."
                )
                return

        data = data.apply(
            pd.to_numeric,
            errors="coerce"
        )

        st.write("")

        if st.button("Run Prediction", use_container_width=True):

            predictions = model.predict(data)

            results = pd.DataFrame({
                "Prediction": [
                    "Failure" if prediction == 1 else "No Failure"
                    for prediction in predictions
                ]
            })

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(data)

                results["Failure Probability (%)"] = (
                    probabilities[:, 1] * 100
                ).round(2)

            st.session_state["prediction_results"] = results
            st.session_state["prediction_model"] = selected_model

        if "prediction_results" in st.session_state:

            results = st.session_state["prediction_results"]

            st.divider()

            st.subheader("Prediction Results")

            total = len(results)

            failures = (
                results["Prediction"] == "Failure"
            ).sum()

            normal = total - failures

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Predictions", total)
            col2.metric("Predicted Failures", failures)
            col3.metric("No Failure", normal)

            chart_data = pd.DataFrame({
                "Count": [failures, normal]
            }, index=["Failure", "No Failure"])

            st.subheader("Prediction Distribution")

            st.bar_chart(chart_data)

            st.subheader("Detailed Results")

            st.dataframe(
                results,
                use_container_width=True
            )

            csv = results.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                label="Download Prediction Results",
                data=csv,
                file_name="aps_prediction_results.csv",
                mime="text/csv",
                use_container_width=True
            )

    except Exception as error:

        st.error(f"An error occurred: {error}")


def show_about():

    st.title("About the Project")

    st.write("""
    APS Failure Prediction is a Machine Learning project based on
    the Scania APS dataset.

    The objective is to predict failures in the Air Pressure System
    of heavy trucks.

    Three trained Machine Learning models are available:

    - Logistic Regression
    - Decision Tree
    - Random Forest

    The application accepts processed CSV data and generates
    predictions for potential failures.
    """)


with st.sidebar:

    st.title("🚛 APS Prediction")

    st.caption("Machine Learning Dashboard")

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "Home",
            "Failure Prediction",
            "About"
        ]
    )

    st.divider()

    st.caption("APS Failure Prediction Project")


if page == "Home":
    show_home()

elif page == "Failure Prediction":
    show_prediction()

else:
    show_about()
