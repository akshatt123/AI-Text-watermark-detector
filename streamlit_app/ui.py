import streamlit as st
import requests
import json
import plotly.graph_objects as go
from typing import Dict, Any

API_URL = "http://localhost:8000/api/analyze"
API_URL_FILE = "http://localhost:8000/api/analyze/file"

# Custom CSS styling
st.set_page_config(
    page_title="AI Text Analyzer",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Apply custom CSS
st.markdown("""
<style>
    /* Modern color scheme */
    :root {
        --primary-color: #4A90E2;
        --secondary-color: #2ECC71;
        --background-color: #F7F9FC;
        --text-color: #2C3E50;
        --card-border: #E1E8ED;
    }
    
    /* Main container styling */
    .main {
        background-color: var(--background-color);
        padding: 2rem;
    }
    
    /* Card styling */
    .stCard {
        border-radius: 12px;
        padding: 1.5rem;
        margin: 1rem 0;
        background: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        border: 1px solid var(--card-border);
    }
    
    /* Headers */
    h1 {
        color: var(--text-color);
        font-weight: 700 !important;
        font-size: 2.5rem !important;
        margin-bottom: 1.5rem !important;
    }
    
    h2 {
        color: var(--text-color);
        font-weight: 600 !important;
        font-size: 1.8rem !important;
        margin: 1rem 0 !important;
    }
    
    /* Button styling */
    .stButton>button {
        background-color: var(--primary-color);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
        transition: all 0.3s;
    }
    
    .stButton>button:hover {
        background-color: #357ABD;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
    }
    
    /* Text area styling */
    .stTextArea>div>div>textarea {
        border-radius: 8px;
        border: 2px solid #E1E8ED;
        padding: 1rem;
        font-size: 1.1rem;
    }
    
    /* Metrics styling */
    .metric-card {
        background: white;
        padding: 1rem;
        border-radius: 8px;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.05);
    }
    
    /* Progress bar colors */
    .stProgress > div > div > div {
        background-color: var(--secondary-color);
    }
</style>
""", unsafe_allow_html=True)

def create_gauge_chart(value: float, title: str) -> go.Figure:
    """Create a gauge chart for confidence visualization."""
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value * 100,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': title, 'font': {'size': 24}},
        gauge={
            'axis': {'range': [0, 100]},
            'bar': {'color': "#4A90E2"},
            'steps': [
                {'range': [0, 33], 'color': "#E8F5E9"},
                {'range': [33, 66], 'color': "#C8E6C9"},
                {'range': [66, 100], 'color': "#A5D6A7"}
            ],
            'threshold': {
                'line': {'color': "red", 'width': 4},
                'thickness': 0.75,
                'value': value * 100
            }
        }
    ))
    fig.update_layout(height=250)
    return fig

def display_metrics_card(title: str, metrics: Dict[str, Any], is_expandable: bool = True):
    """Display metrics in a styled card format."""
    with st.expander(title, expanded=not is_expandable):
        cols = st.columns(2)
        for i, (key, value) in enumerate(metrics.items()):
            if isinstance(value, dict):
                st.markdown(f"**{key}**")
                for sub_key, sub_value in value.items():
                    if isinstance(sub_value, float):
                        st.metric(sub_key, f"{sub_value:.2f}")
                    else:
                        st.metric(sub_key, sub_value)
            else:
                if isinstance(value, float):
                    cols[i % 2].metric(key, f"{value:.2f}")
                else:
                    cols[i % 2].metric(key, value)

# Page Header
st.title("🔍 AI Text Analysis Suite")
st.markdown("Upload your text to analyze AI generation patterns, writing style, and embedded watermarks.")

# Main content area
with st.container():
    text = st.text_area(
        "Input Text for Analysis",
        height=200,
        placeholder="Paste your text here..."
    )
    
    # Analysis options in columns
    col1, col2 = st.columns([3, 1])
    with col2:
        st.markdown("### Analysis Options")
        check_plag = st.checkbox("Include Plagiarism Check", value=False)
        uploaded_file = None
        if check_plag:
            st.markdown("**Plagiarism options**")
            top_k = st.slider("Number of Matches", 1, 10, 3)
            uploaded_file = st.file_uploader("Optional: upload a file to compare against", type=["txt", "md", "docx"], help="If provided, the checker will compare the input text against this uploaded file instead of the corpus.")
        
    with col1:
        if st.button("🔍 Analyze Text", use_container_width=True):
            if not text.strip():
                st.warning("⚠️ Please enter some text to analyze.")
            else:
                # Analysis process with progress
                with st.spinner("🔄 Analyzing text patterns..."):
                    try:
                        # If a file was uploaded and plagiarism is requested, use multipart endpoint
                        if check_plag and uploaded_file is not None:
                            files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type or "text/plain")}
                            data = {"text": text, "check_plagiarism": str(True).lower(), "top_k": str(top_k)}
                            r = requests.post(API_URL_FILE, data=data, files=files, timeout=60)
                        else:
                            payload = {
                                "text": text,
                                "check_plagiarism": check_plag,
                                "top_k": top_k if check_plag else 3
                            }
                            r = requests.post(API_URL, json=payload, timeout=30)
                        r.raise_for_status()
                        res = r.json()
                        
                        # Results section
                        st.markdown("## 📊 Analysis Results")
                        
                        # AI Detection with gauge chart
                        ai_res = res.get("ai_detection", {})
                        if ai_res:
                            st.markdown("### 🤖 AI Detection")
                            cols = st.columns([2, 1])
                            with cols[0]:
                                fig = create_gauge_chart(
                                    ai_res.get("ai_probability", 0),
                                    "AI Probability"
                                )
                                st.plotly_chart(fig, use_container_width=True)
                            with cols[1]:
                                st.markdown(f"""
                                    - **Verdict**: {ai_res.get('label', 'Unknown')}
                                    - **Confidence**: {ai_res.get('confidence', 'N/A')}
                                """)
                        
                        # Stylometry Analysis
                        if "stylometry" in res:
                            display_metrics_card("📝 Writing Style Analysis", res["stylometry"])
                        
                        # Watermark Analysis
                        if "watermark" in res:
                            watermark = res["watermark"]
                            display_metrics_card("🔒 Watermark Detection", {
                                "Verdict": watermark.get("verdict", "Unknown"),
                                "Confidence": f"{watermark.get('watermark_confidence', 0) * 100:.1f}%",
                                "Metrics": {
                                    "Repeat Fraction": watermark.get("repeat_fraction", 0),
                                    "Punctuation Ratio": watermark.get("punct_ratio", 0)
                                }
                            })
                        
                        # Plagiarism Results (if requested)
                        if check_plag and "plagiarism" in res:
                            with st.expander("🔍 Similarity Matches", expanded=False):
                                matches = res["plagiarism"].get("matches", [])
                                if matches:
                                    for idx, match in enumerate(matches, 1):
                                        st.markdown(f"""
                                        #### Match {idx} - {match['source']}
                                        - Similarity Score: {match['score']:.2f}
                                        - Preview: {match['snippet'][:200]}...
                                        """)
                                        # If the user uploaded a file, show its name
                                        if uploaded_file is not None and match.get('source') == 'uploaded_file':
                                            st.info(f"Compared against uploaded file: {uploaded_file.name}")
                                else:
                                    st.info("No significant matches found.")
                                    
                    except Exception as e:
                        st.error(f"❌ Analysis failed: {str(e)}")
                        st.info("Please check if the API server is running at " + API_URL)
