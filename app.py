import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# ── PAGE CONFIG ──
st.set_page_config(
    page_title="Tech Stack Recommender",
    page_icon="🚀",
    layout="centered",
)

# ── TITLE ──
st.title("🚀 Tech Stack Recommender")
st.caption("Built by Tayyaba Hussain — DecodeLabs AI Internship | Project 3")
st.divider()


# ── LOAD DATA ──
@st.cache_data
def load_data():
    df = pd.read_csv("raw_skills.csv")
    return df


df = load_data()

# ── INTRO ──
st.subheader("🎯 Find Your Perfect Career Path")
st.write(
    "Enter your skills below and the AI engine will match you with the most "
    "relevant job roles using **TF-IDF** and **Cosine Similarity**."
)
st.divider()

# ── HOW IT WORKS ──
st.subheader("⚙️ How It Works")
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.info("**1. Ingestion**\nYour skills are captured as user profile")
with col2:
    st.info("**2. Scoring**\nTF-IDF vectors + Cosine Similarity calculated")
with col3:
    st.info("**3. Sorting**\nResults ranked by similarity score")
with col4:
    st.info("**4. Filtering**\nTop-N results displayed to you")

st.divider()

# ── DATASET OVERVIEW ──
st.subheader("📊 Available Job Roles")
col1, col2 = st.columns(2)
col1.metric("Total Job Roles", len(df))
col2.metric("Algorithm", "Cosine Similarity")

with st.expander("👀 View All Job Roles in Dataset"):
    st.dataframe(df[["job_role"]], use_container_width=True)

st.divider()

# ── USER INPUT ──
st.subheader("🛠️ Enter Your Skills")
st.write("Add at least **3 skills** for accurate recommendations:")

col1, col2, col3 = st.columns(3)
with col1:
    skill1 = st.text_input("Skill 1", placeholder="e.g. Python")
with col2:
    skill2 = st.text_input("Skill 2", placeholder="e.g. Machine Learning")
with col3:
    skill3 = st.text_input("Skill 3", placeholder="e.g. TensorFlow")

col4, col5 = st.columns(2)
with col4:
    skill4 = st.text_input("Skill 4 (optional)", placeholder="e.g. SQL")
with col5:
    skill5 = st.text_input("Skill 5 (optional)", placeholder="e.g. Docker")

# ── TOP N SLIDER ──
top_n = st.slider("How many recommendations do you want?", 1, 5, 3)

st.divider()

# ── RECOMMEND BUTTON ──
if st.button("🔍 Find My Career Match"):
    # Collect skills
    user_skills = [
        s.strip() for s in [skill1, skill2, skill3, skill4, skill5] if s.strip()
    ]

    if len(user_skills) < 3:
        st.warning("⚠️ Please enter at least 3 skills for accurate recommendations!")
    else:
        user_profile = ", ".join(user_skills)

        # ── TF-IDF VECTORIZATION ──
        all_texts = df["skills"].tolist() + [user_profile]

        vectorizer = TfidfVectorizer()
        tfidf_matrix = vectorizer.fit_transform(all_texts)

        # ── COSINE SIMILARITY ──
        user_vector = tfidf_matrix[-1]
        item_vectors = tfidf_matrix[:-1]
        similarity_scores = cosine_similarity(user_vector, item_vectors).flatten()

        # ── SORT & FILTER (Top N) ──
        df["similarity"] = similarity_scores
        top_results = df.sort_values("similarity", ascending=False).head(top_n)

        # ── DISPLAY RESULTS ──
        st.subheader(f"🏆 Top {top_n} Career Matches for You")
        st.write(f"**Your Skills:** {user_profile}")
        st.divider()

        medals = ["🥇", "🥈", "🥉", "4️⃣", "5️⃣"]

        for i, (_, row) in enumerate(top_results.iterrows()):
            score = row["similarity"]
            match_percent = round(score * 100, 1)

            with st.container():
                col1, col2 = st.columns([3, 1])
                with col1:
                    st.markdown(f"### {medals[i]} {row['job_role']}")
                    st.write(f"**Required Skills:** {row['skills']}")
                with col2:
                    st.metric("Match Score", f"{match_percent}%")

                # Progress bar
                st.progress(score if score <= 1.0 else 1.0)
                st.divider()

        # ── LOW MATCH WARNING ──
        top_score = top_results.iloc[0]["similarity"]
        if top_score < 0.2:
            st.info(
                "💡 Match scores are low. Try adding more specific or technical skills "
                "for better recommendations!"
            )
