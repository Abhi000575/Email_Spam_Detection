import streamlit as st
import joblib
import os
import importlib.util

# -----------------------------
# Project paths
# -----------------------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC_FOLDER = os.path.join(PROJECT_ROOT, "src")

PREPROCESS_PATH = os.path.join(SRC_FOLDER, "preprocess.py")
GMAIL_READER_PATH = os.path.join(SRC_FOLDER, "gmail_reader.py")

# -----------------------------
# Load preprocess.py manually
# -----------------------------
preprocess_spec = importlib.util.spec_from_file_location(
    "preprocess", PREPROCESS_PATH)
preprocess_module = importlib.util.module_from_spec(preprocess_spec)
preprocess_spec.loader.exec_module(preprocess_module)
clean_text = preprocess_module.clean_text

# -----------------------------
# Load gmail_reader.py manually
# -----------------------------
gmail_spec = importlib.util.spec_from_file_location(
    "gmail_reader", GMAIL_READER_PATH)
gmail_module = importlib.util.module_from_spec(gmail_spec)
gmail_spec.loader.exec_module(gmail_module)

get_latest_emails = gmail_module.get_latest_emails
apply_label_to_email = gmail_module.apply_label_to_email

# -----------------------------
# Load trained models
# -----------------------------
spam_model = joblib.load(os.path.join(
    PROJECT_ROOT, "models", "spam_model.pkl"))
spam_vectorizer = joblib.load(os.path.join(
    PROJECT_ROOT, "models", "vectorizer.pkl"))

priority_model = joblib.load(os.path.join(
    PROJECT_ROOT, "models", "priority_model.pkl"))
priority_vectorizer = joblib.load(os.path.join(
    PROJECT_ROOT, "models", "priority_vectorizer.pkl"))

# -----------------------------
# Page config
# -----------------------------
st.set_page_config(
    page_title="Smart Email Assistant",
    page_icon="📧",
    layout="wide"
)

# -----------------------------
# Modern CSS
# -----------------------------
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(180deg, #07111f 0%, #0b1220 100%);
        color: #f8fafc;
    }

    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
        max-width: 1400px;
    }

    .hero {
        background: linear-gradient(135deg, rgba(59,130,246,0.22), rgba(168,85,247,0.18));
        border: 1px solid rgba(255,255,255,0.08);
        backdrop-filter: blur(18px);
        border-radius: 24px;
        padding: 28px 30px;
        margin-bottom: 24px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.25);
    }

    .hero-title {
        font-size: 2.2rem;
        font-weight: 800;
        color: white;
        margin-bottom: 6px;
        letter-spacing: -0.5px;
    }

    .hero-subtitle {
        font-size: 1rem;
        color: #cbd5e1;
        line-height: 1.6;
    }

    .section-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #ffffff;
        margin-bottom: 14px;
    }

    .glass-card {
        background: rgba(15, 23, 42, 0.72);
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 22px;
        padding: 18px 18px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.25);
    }

    .metric-card {
        background: linear-gradient(180deg, rgba(15,23,42,0.95), rgba(30,41,59,0.82));
        border: 1px solid rgba(255,255,255,0.07);
        border-radius: 20px;
        padding: 18px 18px;
        min-height: 120px;
        box-shadow: 0 8px 20px rgba(0,0,0,0.22);
    }

    .metric-label {
        color: #94a3b8;
        font-size: 0.95rem;
        margin-bottom: 12px;
    }

    .metric-value {
        color: white;
        font-size: 2rem;
        font-weight: 800;
        line-height: 1;
        margin-bottom: 8px;
    }

    .metric-sub {
        color: #cbd5e1;
        font-size: 0.86rem;
    }

    .email-card {
        background: linear-gradient(180deg, rgba(15,23,42,0.95), rgba(17,24,39,0.92));
        border: 1px solid rgba(255,255,255,0.08);
        border-radius: 22px;
        padding: 22px;
        margin-bottom: 18px;
        box-shadow: 0 8px 24px rgba(0,0,0,0.24);
    }

    .email-header {
        display: flex;
        justify-content: space-between;
        align-items: flex-start;
        gap: 14px;
        margin-bottom: 14px;
    }

    .email-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: white;
        margin-bottom: 6px;
    }

    .email-meta {
        color: #cbd5e1;
        font-size: 0.93rem;
        line-height: 1.6;
    }

    .preview-box {
        background: rgba(255,255,255,0.03);
        border: 1px solid rgba(255,255,255,0.05);
        border-radius: 16px;
        padding: 14px;
        color: #dbeafe;
        font-size: 0.95rem;
        line-height: 1.6;
        margin: 14px 0 16px 0;
    }

    .chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 10px;
        margin-top: 10px;
        margin-bottom: 14px;
    }

    .chip {
        padding: 8px 14px;
        border-radius: 999px;
        font-weight: 700;
        font-size: 0.84rem;
        display: inline-block;
        border: 1px solid rgba(255,255,255,0.07);
    }

    .chip-spam {
        background: rgba(220, 38, 38, 0.18);
        color: #fecaca;
    }

    .chip-ham {
        background: rgba(22, 163, 74, 0.18);
        color: #bbf7d0;
    }

    .chip-high {
        background: rgba(239, 68, 68, 0.18);
        color: #fecaca;
    }

    .chip-medium {
        background: rgba(245, 158, 11, 0.18);
        color: #fde68a;
    }

    .chip-low {
        background: rgba(37, 99, 235, 0.18);
        color: #bfdbfe;
    }

    .chip-label {
        background: rgba(168, 85, 247, 0.18);
        color: #e9d5ff;
    }

    .small-muted {
        color: #94a3b8;
        font-size: 0.88rem;
    }

    .divider-space {
        height: 10px;
    }

    .stButton > button {
        border-radius: 14px;
        border: 1px solid rgba(255,255,255,0.08);
        padding: 0.65rem 1rem;
        font-weight: 700;
        background: linear-gradient(135deg, #2563eb, #7c3aed);
        color: white;
        transition: 0.2s ease;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 8px 20px rgba(37,99,235,0.24);
    }

    div[data-baseweb="tab-list"] {
        gap: 10px;
    }

    button[data-baseweb="tab"] {
        border-radius: 14px !important;
        padding: 10px 16px !important;
    }

    .stTextArea textarea {
        border-radius: 18px !important;
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------
# Helper functions
# -----------------------------


def classify_email(email_text: str):
    cleaned_text = clean_text(email_text)

    spam_input = spam_vectorizer.transform([cleaned_text])
    spam_prediction = spam_model.predict(spam_input)[0]
    spam_probabilities = spam_model.predict_proba(spam_input)[0]
    spam_confidence = max(spam_probabilities) * 100

    result = {
        "spam_prediction": spam_prediction,
        "spam_confidence": spam_confidence,
        "cleaned_text": cleaned_text,
        "spam_probabilities": dict(zip(spam_model.classes_, spam_probabilities)),
    }

    if spam_prediction == "ham":
        priority_input = priority_vectorizer.transform([cleaned_text])
        priority_prediction = priority_model.predict(priority_input)[0]
        priority_probabilities = priority_model.predict_proba(priority_input)[
            0]
        priority_confidence = max(priority_probabilities) * 100

        result["priority_prediction"] = priority_prediction
        result["priority_confidence"] = priority_confidence
        result["priority_probabilities"] = dict(
            zip(priority_model.classes_, priority_probabilities))
    else:
        result["priority_prediction"] = "not applicable"
        result["priority_confidence"] = None
        result["priority_probabilities"] = {}

    return result


def get_label_name(result):
    if result["spam_prediction"] == "spam":
        return "AI-Spam"
    if result["priority_prediction"] == "high":
        return "AI-High"
    elif result["priority_prediction"] == "medium":
        return "AI-Medium"
    return "AI-Low"


def show_probabilities(title, probabilities_dict):
    st.markdown(f"**{title}**")
    sorted_items = sorted(probabilities_dict.items(),
                          key=lambda x: x[1], reverse=True)
    for label, prob in sorted_items:
        st.write(f"{label.upper()}: {prob * 100:.2f}%")
        st.progress(float(prob))


def summarize_counts(analyzed_results):
    spam_count = 0
    high_count = 0
    medium_count = 0
    low_count = 0

    for item in analyzed_results:
        result = item["result"]
        if result["spam_prediction"] == "spam":
            spam_count += 1
        else:
            priority = result["priority_prediction"]
            if priority == "high":
                high_count += 1
            elif priority == "medium":
                medium_count += 1
            else:
                low_count += 1

    return spam_count, high_count, medium_count, low_count


def render_metric_card(label, value, subtext):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-sub">{subtext}</div>
        </div>
        """,
        unsafe_allow_html=True
    )


# -----------------------------
# Header
# -----------------------------
st.markdown(
    """
    <div class="hero">
        <div class="hero-title">📧 Smart Email Assistant</div>
        <div class="hero-subtitle">
            A modern AI inbox dashboard that fetches Gmail emails, detects spam, predicts priority,
            and intelligently organizes messages with custom Gmail labels.
        </div>
    </div>
    """,
    unsafe_allow_html=True
)

tab1, tab2 = st.tabs(["Manual Analysis", "Gmail Intelligence Dashboard"])

# -----------------------------
# Tab 1: Manual Analysis
# -----------------------------
with tab1:
    st.markdown('<div class="section-title">Analyze a Custom Email</div>',
                unsafe_allow_html=True)

    left, right = st.columns([1.15, 0.85], gap="large")

    with left:
        email_text = st.text_area(
            "Paste email content",
            height=260,
            placeholder="Paste your email body, subject, or full message here..."
        )

        analyze_manual = st.button("Analyze Email", use_container_width=True)

    with right:
        st.markdown('<div class="glass-card">', unsafe_allow_html=True)
        st.markdown("### What this does")
        st.write("• Detects whether the message is spam or legitimate")
        st.write("• Predicts High / Medium / Low priority")
        st.write("• Suggests the Gmail label your assistant would apply")
        st.write("• Shows confidence and class probabilities")
        st.markdown('</div>', unsafe_allow_html=True)

    if analyze_manual:
        if email_text.strip() == "":
            st.warning("Please enter some email text.")
        else:
            result = classify_email(email_text)
            label_name = get_label_name(result)

            st.markdown('<div class="divider-space"></div>',
                        unsafe_allow_html=True)
            st.markdown("## Analysis Result")

            c1, c2, c3 = st.columns(3, gap="large")
            with c1:
                render_metric_card(
                    "Spam Confidence", f"{result['spam_confidence']:.1f}%", "Model certainty for spam decision")
            with c2:
                if result["spam_prediction"] == "ham":
                    render_metric_card(
                        "Priority Confidence", f"{result['priority_confidence']:.1f}%", "Model certainty for priority class")
                else:
                    render_metric_card("Priority Confidence",
                                       "--", "Not available for spam emails")
            with c3:
                render_metric_card("Suggested Label",
                                   label_name, "Recommended Gmail action")

            if result["spam_prediction"] == "spam":
                spam_chip = '<span class="chip chip-spam">SPAM</span>'
                priority_chip = '<span class="chip chip-label">NOT APPLICABLE</span>'
            else:
                spam_chip = '<span class="chip chip-ham">HAM</span>'
                if result["priority_prediction"] == "high":
                    priority_chip = '<span class="chip chip-high">HIGH PRIORITY</span>'
                elif result["priority_prediction"] == "medium":
                    priority_chip = '<span class="chip chip-medium">MEDIUM PRIORITY</span>'
                else:
                    priority_chip = '<span class="chip chip-low">LOW PRIORITY</span>'

            st.markdown(
                f"""
                <div class="email-card">
                    <div class="email-title">Manual Email Result</div>
                    <div class="small-muted">AI classification output for the submitted text</div>
                    <div class="chip-row">
                        {spam_chip}
                        {priority_chip}
                        <span class="chip chip-label">{label_name}</span>
                    </div>
                </div>
                """,
                unsafe_allow_html=True
            )

            p1, p2 = st.columns(2, gap="large")
            with p1:
                show_probabilities("Spam Class Probabilities",
                                   result["spam_probabilities"])
            with p2:
                if result["spam_prediction"] == "ham":
                    show_probabilities(
                        "Priority Class Probabilities", result["priority_probabilities"])

            with st.expander("See cleaned text used by the model"):
                st.code(result["cleaned_text"])

# -----------------------------
# Tab 2: Gmail Dashboard
# -----------------------------
with tab2:
    top_left, top_right = st.columns([1.2, 0.8], gap="large")

    with top_left:
        st.markdown(
            '<div class="section-title">Gmail Intelligence Dashboard</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="small-muted">Fetch the latest emails, classify them, and label them directly in Gmail.</div>', unsafe_allow_html=True)

    with top_right:
        max_emails = st.slider("Emails to fetch", 1, 15, 5)

    fetch_clicked = st.button(
        "Fetch & Analyze Gmail Emails", use_container_width=True)

    if fetch_clicked:
        try:
            emails = get_latest_emails(max_emails)

            if not emails:
                st.info("No emails found.")
            else:
                analyzed_results = []
                for email in emails:
                    subject = email.get("subject", "").strip()
                    body = email.get("body", "").strip()
                    combined_text = f"{subject} {body}"
                    result = classify_email(combined_text)
                    analyzed_results.append({"email": email, "result": result})

                spam_count, high_count, medium_count, low_count = summarize_counts(
                    analyzed_results)

                st.markdown('<div class="divider-space"></div>',
                            unsafe_allow_html=True)
                m1, m2, m3, m4, m5 = st.columns(5, gap="large")

                with m1:
                    render_metric_card("Spam", spam_count,
                                       "Flagged as suspicious")
                with m2:
                    render_metric_card(
                        "High Priority", high_count, "Needs immediate attention")
                with m3:
                    render_metric_card(
                        "Medium", medium_count, "Needs review later")
                with m4:
                    render_metric_card("Low", low_count, "Can be deferred")
                with m5:
                    render_metric_card("Total", len(
                        analyzed_results), "Emails analyzed")

                st.markdown('<div class="divider-space"></div>',
                            unsafe_allow_html=True)

                auto_label_clicked = st.button(
                    "Auto Label All Fetched Emails", use_container_width=True)

                if auto_label_clicked:
                    labeled_count = 0
                    for item in analyzed_results:
                        email = item["email"]
                        result = item["result"]
                        message_id = email.get("id", "")
                        if message_id:
                            label_name = get_label_name(result)
                            try:
                                apply_label_to_email(message_id, label_name)
                                labeled_count += 1
                            except Exception:
                                pass
                    st.success(f"Applied labels to {labeled_count} email(s).")

                st.markdown('<div class="divider-space"></div>',
                            unsafe_allow_html=True)

                for i, item in enumerate(analyzed_results, start=1):
                    email = item["email"]
                    result = item["result"]

                    subject = email.get("subject", "").strip()
                    sender = email.get("from", "").strip()
                    body = email.get("body", "").strip()
                    message_id = email.get("id", "")
                    label_name = get_label_name(result)

                    preview = body[:420] + ("..." if len(body) > 420 else "")

                    if result["spam_prediction"] == "spam":
                        spam_chip = '<span class="chip chip-spam">SPAM</span>'
                        priority_chip = '<span class="chip chip-label">NOT APPLICABLE</span>'
                    else:
                        spam_chip = '<span class="chip chip-ham">HAM</span>'
                        if result["priority_prediction"] == "high":
                            priority_chip = '<span class="chip chip-high">HIGH PRIORITY</span>'
                        elif result["priority_prediction"] == "medium":
                            priority_chip = '<span class="chip chip-medium">MEDIUM PRIORITY</span>'
                        else:
                            priority_chip = '<span class="chip chip-low">LOW PRIORITY</span>'

                    st.markdown(
                        f"""
                        <div class="email-card">
                            <div class="email-header">
                                <div>
                                    <div class="email-title">Email {i}</div>
                                    <div class="email-meta">
                                        <b>From:</b> {sender if sender else 'Unknown'}<br>
                                        <b>Subject:</b> {subject if subject else '(No Subject)'}
                                    </div>
                                </div>
                            </div>

                            <div class="preview-box">
                                {preview if preview else '(No preview text found)'}
                            </div>

                            <div class="chip-row">
                                {spam_chip}
                                {priority_chip}
                                <span class="chip chip-label">{label_name}</span>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                    c1, c2, c3 = st.columns([1, 1, 1.2], gap="large")

                    with c1:
                        render_metric_card(
                            "Spam Confidence", f"{result['spam_confidence']:.1f}%", "Certainty of spam prediction")

                    with c2:
                        if result["spam_prediction"] == "ham":
                            render_metric_card(
                                "Priority Confidence", f"{result['priority_confidence']:.1f}%", "Certainty of priority prediction")
                        else:
                            render_metric_card(
                                "Priority Confidence", "--", "Not available for spam")

                    with c3:
                        st.markdown('<div class="glass-card">',
                                    unsafe_allow_html=True)
                        st.markdown(
                            f"**Suggested Gmail Label:** `{label_name}`")
                        if message_id:
                            if st.button(f"Apply Label to Email {i}", key=f"label_btn_{i}", use_container_width=True):
                                try:
                                    apply_label_to_email(
                                        message_id, label_name)
                                    st.success(
                                        f"Applied '{label_name}' to Email {i}.")
                                except Exception as e:
                                    st.error(
                                        f"Failed to apply label: {str(e)}")
                        else:
                            st.warning("Message ID missing.")
                        st.markdown('</div>', unsafe_allow_html=True)

                    with st.expander(f"Detailed probabilities for Email {i}"):
                        p1, p2 = st.columns(2, gap="large")
                        with p1:
                            show_probabilities(
                                "Spam Class Probabilities", result["spam_probabilities"])
                        with p2:
                            if result["spam_prediction"] == "ham":
                                show_probabilities(
                                    "Priority Class Probabilities", result["priority_probabilities"])

                    with st.expander(f"See cleaned text used by the model for Email {i}"):
                        st.code(result["cleaned_text"])

        except Exception as e:
            st.error(f"Error while fetching Gmail emails: {str(e)}")
