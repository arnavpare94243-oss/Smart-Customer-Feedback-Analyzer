import re
import pandas as pd
import plotly.express as px
import streamlit as st
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

st.set_page_config(page_title="Smart Customer Feedback Analyzer", page_icon="💬", layout="wide")
st.title("💬 Smart Customer Feedback Analyzer")
st.caption("Analyse customer reviews, discover common problems and understand customer sentiment.")

analyzer = SentimentIntensityAnalyzer()
STOP_WORDS = set(ENGLISH_STOP_WORDS) | {"product", "service", "customer", "really", "also", "would", "could"}

CATEGORIES = {
    "Delivery": ["delivery", "delivered", "shipping", "shipment", "courier", "late", "delay", "delayed", "parcel"],
    "Product Quality": ["quality", "damaged", "broken", "defective", "faulty", "poor", "leaking"],
    "Price": ["price", "expensive", "cost", "costly", "cheap", "discount", "value", "refund", "charged"],
    "Customer Support": ["support", "staff", "response", "respond", "rude", "behavior", "behaviour", "help"],
    "Payment": ["payment", "paid", "transaction", "billing", "bill", "money", "deducted", "upi", "card"],
    "Packaging": ["packaging", "packed", "box"],
    "Website / App": ["website", "app", "application", "login", "crash", "error", "checkout", "loading"],
}

def clean_text(text):
    text = re.sub(r"https?://\S+|www\.\S+", " ", str(text))
    text = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", text).strip()

def sentiment(text):
    scores = analyzer.polarity_scores(clean_text(text))
    score = scores["compound"]
    label = "Positive" if score >= 0.05 else "Negative" if score <= -0.05 else "Neutral"
    return label, score

def category(text):
    text = clean_text(text).lower()
    found = []
    for name, words in CATEGORIES.items():
        count = sum(bool(re.search(r"\b" + re.escape(w) + r"\b", text)) for w in words)
        if count:
            found.append((name, count))
    return max(found, key=lambda x: x[1])[0] if found else "General Feedback"

def get_top_terms(texts, n=15):
    texts = [clean_text(t).lower() for t in texts if clean_text(t)]
    if not texts:
        return pd.DataFrame(columns=["Term", "Frequency"])
    try:
        vec = CountVectorizer(stop_words=list(STOP_WORDS), ngram_range=(1, 2),
                              token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b", max_features=3000)
        matrix = vec.fit_transform(texts)
        df = pd.DataFrame({"Term": vec.get_feature_names_out(), "Frequency": matrix.sum(axis=0).A1})
        return df.sort_values("Frequency", ascending=False).head(n)
    except ValueError:
        return pd.DataFrame(columns=["Term", "Frequency"])

def analyse(df, col):
    out = df.copy()
    out[col] = out[col].fillna("").astype(str)
    out = out[out[col].str.strip().ne("")].copy()
    values = out[col].apply(sentiment)
    out["Sentiment"] = values.apply(lambda x: x[0])
    out["Sentiment Score"] = values.apply(lambda x: x[1])
    out["Detected Category"] = out[col].apply(category)
    out["Word Count"] = out[col].apply(lambda x: len(re.findall(r"\b\w+\b", clean_text(x))))
    return out.reset_index(drop=True)

with st.sidebar:
    st.header("📥 Add Customer Feedback")
    mode = st.radio("Input method", ["Upload CSV / Excel", "Paste feedback", "Try sample data"])
    st.divider()
    st.info("No database is required. Data is processed in the current session.")

data = None
col = "Feedback"

if mode == "Upload CSV / Excel":
    file = st.file_uploader("Upload feedback file", type=["csv", "xlsx", "xls"])
    if file:
        try:
            data = pd.read_csv(file) if file.name.lower().endswith(".csv") else pd.read_excel(file)
            if not data.empty:
                col = st.selectbox("Choose the feedback text column", data.columns.tolist())
        except Exception as e:
            st.error(f"Unable to read file: {e}")
elif mode == "Paste feedback":
    pasted = st.text_area("Enter one feedback message per line", height=220,
        placeholder="Delivery was late.\nProduct quality is excellent.\nCustomer support never responds.")
    if pasted.strip():
        data = pd.DataFrame({"Feedback": [x.strip() for x in pasted.splitlines() if x.strip()]})
else:
    examples = [
        "The delivery was very late and the package arrived damaged.",
        "Excellent product quality. I am very happy with my purchase.",
        "Customer support never responds to my messages.",
        "The price is reasonable and the product is worth the money.",
        "My payment was deducted but my order was not confirmed.",
        "The packaging was neat and the delivery was quick.",
        "Very poor quality. The item stopped working after two days.",
        "The staff was polite and helped me solve the issue.",
        "The website is slow and checkout keeps showing an error.",
        "Amazing experience. I will definitely buy again.",
        "The product is okay, nothing special.",
        "Shipping took longer than expected.",
        "I received the wrong item and I want a refund.",
        "Good value for money and fast delivery.",
        "The app keeps crashing whenever I try to log in."
    ]
    data = pd.DataFrame({"Feedback": examples})
    st.info("Sample feedback is ready to analyse.")

if data is not None and not data.empty:
    if st.button("🔍 Analyse Customer Feedback", type="primary", use_container_width=True):
        st.session_state["result"] = analyse(data, col)
        st.session_state["text_col"] = col

if "result" in st.session_state:
    result = st.session_state["result"]
    text_col = st.session_state["text_col"]
    if result.empty:
        st.warning("No feedback messages were found.")
        st.stop()

    total = len(result)
    pos = int((result.Sentiment == "Positive").sum())
    neu = int((result.Sentiment == "Neutral").sum())
    neg = int((result.Sentiment == "Negative").sum())

    st.divider()
    st.subheader("📊 Analysis Overview")
    a, b, c, d = st.columns(4)
    a.metric("Total Feedback", total)
    b.metric("Positive", pos, f"{pos / total * 100:.1f}%")
    c.metric("Neutral", neu, f"{neu / total * 100:.1f}%")
    d.metric("Negative", neg, f"{neg / total * 100:.1f}%")

    left, right = st.columns(2)
    with left:
        st.subheader("Sentiment Distribution")
        counts = result["Sentiment"].value_counts().reindex(["Positive", "Neutral", "Negative"], fill_value=0)
        chart = pd.DataFrame({"Sentiment": counts.index, "Count": counts.values})
        st.plotly_chart(px.pie(chart, names="Sentiment", values="Count", hole=0.45), use_container_width=True)
    with right:
        st.subheader("Common Feedback Categories")
        cats = result["Detected Category"].value_counts().rename_axis("Category").reset_index(name="Count")
        st.plotly_chart(px.bar(cats, x="Count", y="Category", orientation="h"), use_container_width=True)

    st.divider()
    st.subheader("🔎 Frequently Mentioned Words and Phrases")
    terms = get_top_terms(result[text_col].tolist())
    if not terms.empty:
        st.plotly_chart(px.bar(terms.sort_values("Frequency"), x="Frequency", y="Term",
                               orientation="h"), use_container_width=True)
    else:
        st.info("Not enough text to extract frequent terms.")

    st.subheader("⚠️ Negative Feedback")
    negatives = result[result.Sentiment == "Negative"]
    if negatives.empty:
        st.success("No negative feedback was detected.")
    else:
        issue_counts = negatives["Detected Category"].value_counts().rename_axis("Issue").reset_index(name="Count")
        st.dataframe(issue_counts, use_container_width=True, hide_index=True)
        with st.expander("View negative messages"):
            st.dataframe(negatives[[text_col, "Detected Category", "Sentiment Score"]],
                         use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("🧾 Detailed Feedback")
    sentiments = st.multiselect("Filter sentiment", ["Positive", "Neutral", "Negative"],
                                default=["Positive", "Neutral", "Negative"])
    categories = sorted(result["Detected Category"].unique().tolist())
    selected_categories = st.multiselect("Filter category", categories, default=categories)
    filtered = result[result.Sentiment.isin(sentiments) & result["Detected Category"].isin(selected_categories)]
    st.dataframe(filtered[[text_col, "Sentiment", "Sentiment Score", "Detected Category", "Word Count"]],
                 use_container_width=True, hide_index=True)

    st.download_button("⬇️ Download full analysis (CSV)", result.to_csv(index=False).encode("utf-8-sig"),
                       "customer_feedback_analysis.csv", "text/csv", use_container_width=True)
    report = [
        "SMART CUSTOMER FEEDBACK ANALYSIS REPORT", "=" * 40,
        f"Total feedback: {total}", f"Positive: {pos}", f"Neutral: {neu}", f"Negative: {neg}",
        "", "CATEGORY COUNTS:"
    ]
    report += [f"{r['Category']}: {r['Count']}" for _, r in cats.iterrows()]
    report += ["", "TOP WORDS / PHRASES:"]
    report += [f"{r['Term']}: {r['Frequency']}" for _, r in terms.head(10).iterrows()]
    st.download_button("⬇️ Download summary report (TXT)", "\n".join(report).encode("utf-8"),
                       "customer_feedback_summary.txt", "text/plain", use_container_width=True)

    st.caption("Sentiment uses VADER's English sentiment lexicon. Category detection uses keyword rules. "
               "Review results before making business decisions.")
else:
    st.info("Choose an input method, add feedback, then click Analyse Customer Feedback.")
    st.markdown("**Expected CSV / Excel format:** one column containing customer review text.")


