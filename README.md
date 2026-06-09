# 🚀 Tech Stack Recommender

**DecodeLabs AI Internship — Project 3**
Built by **Tayyaba Hussain**

---

## 📌 About the Project
An AI-powered Tech Stack Recommender that maps a user's skills to the most relevant job roles using Content-Based Filtering. The system uses TF-IDF vectorization and Cosine Similarity to calculate match scores and recommend the Top-N most suitable career paths.

---

## 🎯 How It Works
The system follows a strict 4-step pipeline:

| Step | Name | Description |
|------|------|-------------|
| 1 | Ingestion | User enters minimum 3 skills as input |
| 2 | Scoring | TF-IDF vectors built, Cosine Similarity calculated |
| 3 | Sorting | Results ranked by similarity score (highest first) |
| 4 | Filtering | Top-N results displayed to prevent choice overload |

---

## 🤖 AI Concepts Used
- **TF-IDF (Term Frequency-Inverse Document Frequency):** Converts skills into weighted numerical vectors — specific skills get higher weight than common ones
- **Cosine Similarity:** Measures the angle between user skill vector and job role vectors — closer the angle, better the match
- **Content-Based Filtering:** Matches user profile directly to item attributes without needing historical data

---

## 📊 Dataset
- **File:** `raw_skills.csv`
- **Total Job Roles:** 20
- **Fields:** `job_role`, `skills`
- **Sample Roles:** AI Engineer, Data Scientist, Frontend Developer, Backend Developer, DevOps Engineer, Prompt Engineer, and more

---

## ✅ Features
- Accepts 3 to 5 skill inputs from the user
- Displays match percentage and progress bar for each result
- Adjustable Top-N slider (1 to 5 recommendations)
- Shows all available job roles in the dataset
- Low match score warning for better user guidance
- Clean 4-step pipeline explanation

---

## 🛠️ Technologies Used
- Python
- Streamlit
- Scikit-learn (TF-IDF, Cosine Similarity)
- Pandas

---

## 🚀 How to Run

```bash
# Install dependencies
uv add streamlit scikit-learn pandas

# Run the app
uv run streamlit run app.py
```

---

## 📁 Project Structure

```
DecodeLabs_TechStackRecommender/
│
├── app.py            # Main Streamlit application
├── raw_skills.csv    # Job roles and skills dataset
└── README.md         # Project documentation
```
