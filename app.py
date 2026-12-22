from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
from recommender import recommend

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")
DIR = Path(__file__).parent / "models"

@st.cache_resource(show_spinner="Loading models...")
def load():
    data = joblib.load(DIR / "recommendation_data.joblib")
    data["content"] = joblib.load(DIR / "movie_similarity.joblib")
    data["collab"] = joblib.load(DIR / "collaborative_similarity.joblib")
    return data

try:
    art = load()
except Exception as e:
    st.error(f"Model files load nahi hui: {e}")
    st.stop()

m = art["movies"]
st.title("🎬 Movie Recommendation System")
page = st.sidebar.radio("Navigation", ["Home", "Data Analysis", "Recommend", "Model Performance"])

def reset():
    for key in ["search", "movie", "method", "n"]:
        st.session_state.pop(key, None)

if page == "Home":
    st.write("Movie similarity aur user rating patterns se movies suggest karne wala system. Data: MovieLens Latest Small (GroupLens).")
    a, b, c = st.columns(3)
    a.metric("Movies", f"{len(m):,}")
    b.metric("Users", f"{len(art['per_user']):,}")
    c.metric("Ratings", f"{art['n_ratings']:,}")
    st.info("Algorithms: Popularity, Content-Based (TF-IDF), Item-Based Collaborative, Hybrid")

elif page == "Data Analysis":
    left, right = st.columns(2)
    left.subheader("Genre distribution")
    left.bar_chart(m.genres.str.split("|").explode().value_counts())
    right.subheader("Rating distribution")
    right.bar_chart(art["rating_dist"])
    left.subheader("Most rated movies")
    left.dataframe(m.nlargest(10, "count")[["title", "count", "mean"]], hide_index=True)
    right.subheader("Highest rated (min 50 ratings)")
    right.dataframe(m[m["count"] >= 50].nlargest(10, "mean")[["title", "mean", "count"]], hide_index=True)
    st.subheader("Movies by release year")
    st.line_chart(m.year.dropna().astype(int).value_counts().sort_index())
    st.subheader("User rating statistics (ratings per user)")
    st.dataframe(art["per_user"].describe().rename("value"))

elif page == "Recommend":
    query = st.text_input("Search movie title", key="search")
    options = m.index[m.title.str.contains(query, case=False, regex=False)].tolist()
    if not options:
        st.error("Koi movie nahi mili. Doosra naam try karo.")
    choice = st.selectbox("Select movie", options, index=None, format_func=lambda i: m.title[i], key="movie")
    method = st.selectbox("Recommendation type", ["Hybrid", "Content", "Collaborative", "Popularity"], key="method")
    n = st.slider("Number of recommendations", 5, 20, 10, key="n")
    go = st.button("Recommend Movies", type="primary", key="go")
    st.button("Reset", on_click=reset)
    if go and choice is None:
        st.warning("Pehle movie select karo.")
    elif go:
        with st.spinner("Finding movies..."):
            recs = recommend(art, [choice], method, n)
        if not recs:
            st.warning("Is movie ke liye kaafi data nahi hai (cold start). Content try karo.")
        for rank, (i, score) in enumerate(recs, 1):
            row = m.loc[i]
            label = "Weighted rating" if method == "Popularity" else "Similarity score"
            rating = f"{row['mean']:.2f} ({int(row['count'])} ratings)" if row["count"] else "No ratings"
            with st.container(border=True):
                st.markdown(f"**{rank}. {row['title']}**")
                st.caption(row["genres"].replace("|", " • "))
                st.write(f"⭐ {rating} | {label}: {score:.3f}")

else:
    st.write("Time-based 80/20 split, relevant = rating 4+, K = 10.")
    st.dataframe(art["results"].round(4))
    st.bar_chart(art["results"], stack=False)
