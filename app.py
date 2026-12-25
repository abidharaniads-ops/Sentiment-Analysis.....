
import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud, STOPWORDS
from collections import Counter
import re

from sentiment import analyze_text

# =====================================
# PAGE CONFIGURATION
# =====================================

st.set_page_config(
    page_title="Sentiment Studio",
    page_icon="◈",
    layout="wide"
)

# =====================================
# CUSTOM CSS - PLUM THEME
# =====================================

st.markdown("""
<style>

.stApp {
    background-color: #E8DDE3;
    color: #392B38;
}

header {
    visibility: hidden;
}

.block-container {
    padding-top: 2rem;
    padding-bottom: 3rem;
}

h1, h2, h3 {
    color: #392B38 !important;
    font-family: Georgia, serif;
}

p, label {
    color: #645160;
}

div[data-testid="stMetric"] {
    background: #F8F2F5;
    padding: 22px;
    border: 1px solid #D4C0CE;
    border-radius: 14px;
}

div[data-testid="stMetricValue"] {
    color: #49354A;
}

.stTextArea textarea,
.stTextInput input {
    background: #F8F2F5;
    color: #392B38;
    border: 1px solid #D4C0CE;
    border-radius: 10px;
}

.stButton button {
    background: #75566C;
    color: white;
    border-radius: 9px;
    border: none;
    padding: 10px 20px;
}

.stButton button:hover {
    background: #49354A;
    color: white;
}

section[data-testid="stSidebar"] {
    background: #382936;
}

section[data-testid="stSidebar"] * {
    color: #F8F2F5 !important;
}

div[data-testid="stDataFrame"] {
    border: 1px solid #D4C0CE;
    border-radius: 10px;
}

</style>
""", unsafe_allow_html=True)


# =====================================
# SAMPLE DATA
# =====================================

sample_reviews = [
    "This product is amazing and excellent.",
    "I love the quality and fast delivery.",
    "Very happy with this purchase.",
    "Wonderful product, totally worth buying.",
    "Excellent customer service.",
    "Worst product. Completely disappointed.",
    "Poor quality and terrible experience.",
    "I hate this product.",
    "Very bad customer support.",
    "The product is okay.",
    "Nothing special, average quality.",
    "It is a normal product.",
    "I am worried about the product quality.",
    "I am excited about my purchase.",
    "The service was frustrating and annoying.",
    "The product is beautiful and lovely.",
    "Unexpectedly good experience.",
    "I am sad about this purchase.",
    "Fantastic quality and great service.",
    "The delivery was very slow."
]

sample_df = pd.DataFrame({
    "Review": sample_reviews
})


# =====================================
# PROCESS REVIEWS
# =====================================

def process_reviews(data):

    data = data.copy()

    data["Review"] = data["Review"].fillna("").astype(str)

    data = data[
        data["Review"].str.strip() != ""
    ].copy()

    results = data["Review"].apply(analyze_text)

    data["Sentiment"] = results.apply(
        lambda x: x["Sentiment"]
    )

    data["Score"] = results.apply(
        lambda x: x["Score"]
    )

    data["Emotion"] = results.apply(
        lambda x: x["Emotion"]
    )

    return data


# =====================================
# SESSION STATE
# =====================================

if "uploaded_data" not in st.session_state:
    st.session_state.uploaded_data = None


if st.session_state.uploaded_data is not None:
    df = st.session_state.uploaded_data.copy()
else:
    df = process_reviews(sample_df)


# =====================================
# SIDEBAR
# =====================================

st.sidebar.title("◈ SENTIMENT STUDIO")

st.sidebar.caption("NLP | CUSTOMER INSIGHTS")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Dashboard",
        "Text Analysis",
        "Review Analysis",
        "Emotion Insights",
        "Word Cloud",
        "About Project"
    ]
)

st.sidebar.divider()

st.sidebar.caption("CUSTOMER VOICE ANALYTICS")
st.sidebar.caption("Powered by Python & NLP")


# =====================================
# HEADER
# =====================================

st.title("Sentiment Studio")

st.caption(
    "UNDERSTANDING CUSTOMER VOICES THROUGH NLP"
)

st.divider()


# =====================================
# 1. DASHBOARD
# =====================================

if page == "Dashboard":

    st.subheader("Overview")

    st.write(
        "Explore customer opinions, sentiment distribution "
        "and emotional patterns."
    )

    total = len(df)

    positive = (df["Sentiment"] == "Positive").sum()
    negative = (df["Sentiment"] == "Negative").sum()
    neutral = (df["Sentiment"] == "Neutral").sum()

    positive_rate = (
        positive / total * 100 if total > 0 else 0
    )

    # KPI CARDS

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Reviews", total)
    c2.metric("Positive", positive)
    c3.metric("Negative", negative)
    c4.metric("Neutral", neutral)

    st.divider()

    # CHARTS

    left, right = st.columns(2)

    with left:

        st.subheader("Sentiment Distribution")

        counts = df["Sentiment"].value_counts().reindex(
            ["Positive", "Negative", "Neutral"],
            fill_value=0
        )

        fig, ax = plt.subplots(figsize=(7, 4))

        fig.patch.set_facecolor("#E8DDE3")
        ax.set_facecolor("#E8DDE3")

        ax.bar(
            counts.index,
            counts.values,
            color=["#75566C", "#B58C9F", "#D1B8C5"],
            width=0.55
        )

        ax.set_ylabel("Number of Reviews")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        st.pyplot(fig)
        plt.close(fig)

    with right:

        st.subheader("Sentiment Percentage")

        fig, ax = plt.subplots(figsize=(7, 4))

        fig.patch.set_facecolor("#E8DDE3")

        if total > 0:

            ax.pie(
                counts.values,
                labels=counts.index,
                autopct="%1.1f%%",
                startangle=90,
                colors=[
                    "#75566C",
                    "#B58C9F",
                    "#D1B8C5"
                ],
                wedgeprops={"width": 0.45}
            )

        st.pyplot(fig)
        plt.close(fig)

    st.divider()

    # CUSTOMER SATISFACTION

    st.subheader("Positive Review Rate")

    st.metric(
        "Customer Positive Feedback",
        f"{positive_rate:.1f}%"
    )

    st.progress(int(positive_rate))

    st.divider()

    # RECENT REVIEWS

    st.subheader("Recent Customer Reviews")

    st.dataframe(
        df.tail(10),
        use_container_width=True,
        hide_index=True
    )


# =====================================
# 2. TEXT ANALYSIS
# =====================================

elif page == "Text Analysis":

    st.subheader("Individual Text Analysis")

    st.write(
        "Enter any sentence or customer review "
        "to identify its sentiment and emotion."
    )

    text = st.text_area(
        "Enter Your Text",
        placeholder="Example: I absolutely love this product!",
        height=150
    )

    if st.button("Analyze Text", use_container_width=True):

        if text.strip():

            result = analyze_text(text)

            st.divider()

            st.subheader("Analysis Results")

            a, b, c = st.columns(3)

            a.metric(
                "Sentiment",
                result["Sentiment"]
            )

            b.metric(
                "Sentiment Score",
                result["Score"]
            )

            c.metric(
                "Detected Emotion",
                result["Emotion"]
            )

            if result["Sentiment"] == "Positive":
                st.success(
                    "This text expresses a positive opinion."
                )

            elif result["Sentiment"] == "Negative":
                st.error(
                    "This text expresses a negative opinion."
                )

            else:
                st.info(
                    "This text expresses a neutral opinion."
                )

            st.write("Original Text:")
            st.write(text)

        else:

            st.warning("Please enter some text.")


# =====================================
# 3. REVIEW ANALYSIS
# =====================================

elif page == "Review Analysis":

    st.subheader("Customer Review Analysis")

    st.write(
        "Upload a CSV file to analyze multiple customer reviews."
    )

    uploaded_file = st.file_uploader(
        "Upload CSV File",
        type=["csv"]
    )

    if uploaded_file:

        try:

            uploaded_df = pd.read_csv(uploaded_file)

            if uploaded_df.empty:

                st.warning("The uploaded file is empty.")

            else:

                column = st.selectbox(
                    "Select Review Column",
                    uploaded_df.columns
                )

                if st.button("Analyze All Reviews"):

                    source = uploaded_df.rename(
                        columns={column: "Review"}
                    )

                    st.session_state.uploaded_data = process_reviews(
                        source
                    )

                    st.success("Analysis completed successfully!")

                    st.rerun()

        except Exception as e:

            st.error(f"Unable to process file: {e}")

    st.divider()

    st.subheader("Analysis Results")

    search = st.text_input(
        "Search Reviews",
        placeholder="Search customer feedback..."
    )

    sentiment_filter = st.selectbox(
        "Filter by Sentiment",
        ["All", "Positive", "Negative", "Neutral"]
    )

    filtered = df.copy()

    if search:

        filtered = filtered[
            filtered["Review"].str.contains(
                search,
                case=False,
                na=False
            )
        ]

    if sentiment_filter != "All":

        filtered = filtered[
            filtered["Sentiment"] == sentiment_filter
        ]

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    csv = filtered.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download Analysis Report",
        data=csv,
        file_name="sentiment_analysis_report.csv",
        mime="text/csv"
    )

    if st.button("Reset to Sample Dataset"):

        st.session_state.uploaded_data = None
        st.rerun()


# =====================================
# 4. EMOTION INSIGHTS
# =====================================

elif page == "Emotion Insights":

    st.subheader("Emotion Detection")

    st.write(
        "Explore emotional expressions in customer reviews."
    )

    emotion_counts = df["Emotion"].value_counts()

    fig, ax = plt.subplots(figsize=(9, 4))

    fig.patch.set_facecolor("#E8DDE3")
    ax.set_facecolor("#E8DDE3")

    ax.bar(
        emotion_counts.index,
        emotion_counts.values,
        color="#9A748F"
    )

    ax.set_ylabel("Number of Reviews")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.xticks(rotation=25)

    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Emotion Summary")

    emotion_table = (
        emotion_counts
        .rename_axis("Emotion")
        .reset_index(name="Count")
    )

    st.dataframe(
        emotion_table,
        use_container_width=True,
        hide_index=True
    )

    st.caption(
        "Emotion detection uses a keyword-based lexicon "
        "to identify the strongest matching emotion."
    )


# =====================================
# 5. WORD CLOUD
# =====================================

elif page == "Word Cloud":

    st.subheader("Customer Review Word Cloud")

    all_text = " ".join(
        df["Review"].astype(str)
    )

    if all_text.strip():

        wordcloud = WordCloud(
            width=1000,
            height=450,
            background_color="#F8F2F5",
            colormap="BuPu",
            stopwords=STOPWORDS,
            max_words=100,
            collocations=False
        ).generate(all_text)

        fig, ax = plt.subplots(figsize=(12, 5))

        fig.patch.set_facecolor("#E8DDE3")

        ax.imshow(
            wordcloud,
            interpolation="bilinear"
        )

        ax.axis("off")

        st.pyplot(fig)
        plt.close(fig)

        st.caption(
            "Larger words represent more frequently used words."
        )

    else:

        st.info("No text available.")

    st.divider()

    st.subheader("Most Frequently Used Words")

    words = re.findall(
        r"\b[a-zA-Z]{3,}\b",
        all_text.lower()
    )

    stop_words = set(STOPWORDS)

    filtered_words = [
        word for word in words
        if word not in stop_words
    ]

    common = Counter(filtered_words).most_common(10)

    if common:

        word_df = pd.DataFrame(
            common,
            columns=["Word", "Frequency"]
        )

        st.dataframe(
            word_df,
            use_container_width=True,
            hide_index=True
        )


# =====================================
# 6. ABOUT PROJECT
# =====================================

elif page == "About Project":

    st.subheader("About Sentiment Analysis")

    st.write("""
    Sentiment Analysis is a Natural Language Processing (NLP)
    technique used to identify opinions and emotional expressions
    from textual data.

    This project analyzes customer reviews and classifies
    them into Positive, Negative and Neutral categories.
    """)

    st.divider()

    st.subheader("Project Objectives")

    st.markdown("""
    - Understand customer opinions.
    - Identify positive and negative feedback.
    - Detect basic emotional expressions.
    - Analyze customer review patterns.
    - Generate visual insights and reports.
    - Support data-driven business decisions.
    """)

    st.subheader("Technology Stack")

    st.markdown("""
    | Technology | Purpose |
    |---|---|
    | Python | Core programming |
    | VADER | Sentiment classification |
    | NLP | Text processing |
    | Pandas | Data analysis |
    | Matplotlib | Data visualization |
    | WordCloud | Word visualization |
    | Streamlit | Interactive dashboard |
    """)

    st.divider()

    st.subheader("Real-World Applications")

    st.markdown("""
    1. E-commerce customer feedback.
    2. Product review analysis.
    3. Brand reputation monitoring.
    4. Social media opinion analysis.
    5. Customer experience improvement.
    6. Marketing strategy insights.
    """)

    st.caption(
        "Sentiment Studio | Python NLP Project"
    )


# =====================================
# FOOTER
# =====================================

st.divider()

st.caption(
    "SENTIMENT STUDIO  |  CUSTOMER INSIGHTS  |  NLP ANALYTICS"
)
