

import pandas as pd
import numpy as np

import re
import string



from sqlalchemy import create_engine
from sqlalchemy import text



import nltk

from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize



from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity



import matplotlib.pyplot as plt
import seaborn as sns



import streamlit as st


nltk.download("punkt")
nltk.download("stopwords")



engine = create_engine(
    "postgresql://postgres:pwd@localhost:5432/imdb_movie_db"
)



with engine.connect() as connection:

    connection.execute(text("""

    CREATE TABLE IF NOT EXISTS imdb_movies (

        movie_name TEXT,
        storyline TEXT

    );

    """))

    connection.commit()

print("Table Created Successfully")



csv_path = r"C:\Users\ragur\OneDrive\Documents\G_project5\imdb_movies_2024.csv"

movie_df = pd.read_csv(csv_path)

print(movie_df.head())



movie_df = movie_df[
    [
        "Movie Name",
        "Storyline"
    ]
]

# Rename Columns

movie_df.columns = [
    "movie_name",
    "storyline"
]



movie_df.dropna(inplace=True)

movie_df.reset_index(
    drop=True,
    inplace=True
)

print(movie_df.info())



existing_data = pd.read_sql(

    "SELECT * FROM imdb_movies",

    engine

)

if existing_data.empty:

    movie_df.to_sql(

        "imdb_movies",

        engine,

        if_exists="append",

        index=False

    )

    print("Dataset Stored Successfully")

else:

    print("Dataset Already Exists")



movie_df = pd.read_sql(

    "SELECT * FROM imdb_movies",

    engine

)

print(movie_df.head())

print(movie_df.shape)

print(movie_df.info())

print("Part 1 Completed Successfully")



movie_df["storyline"] = movie_df["storyline"].astype(str)



stop_words = set(stopwords.words("english"))



def clean_storyline(text):

    # Convert to lowercase
    text = text.lower()

    # Remove HTML tags
    text = re.sub(r"<.*?>", " ", text)

    # Remove URLs
    text = re.sub(r"http\S+|www\S+", " ", text)

    # Remove Numbers
    text = re.sub(r"\d+", " ", text)

    # Remove Punctuation
    text = text.translate(
        str.maketrans(
            "",
            "",
            string.punctuation
        )
    )

    # Remove Extra Spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    ).strip()

    # Tokenization
    words = word_tokenize(text)

    # Remove Stopwords
    words = [
        word
        for word in words
        if word not in stop_words
    ]

    # Join Words
    cleaned_text = " ".join(words)

    return cleaned_text


movie_df["clean_storyline"] = movie_df["storyline"].apply(
    clean_storyline
)

print("\nCleaned Storylines")

print(
    movie_df[
        [
            "movie_name",
            "clean_storyline"
        ]
    ].head()
)



movie_df = movie_df[
    movie_df["clean_storyline"] != ""
]

movie_df.reset_index(
    drop=True,
    inplace=True
)

print("\nDataset Shape")

print(movie_df.shape)



movie_df["Story_Length"] = movie_df[
    "clean_storyline"
].apply(
    lambda x: len(x.split())
)

print("\nStory Length Statistics")

print(
    movie_df["Story_Length"].describe()
)


all_words = " ".join(
    movie_df["clean_storyline"]
).split()

word_frequency = (
    pd.Series(all_words)
      .value_counts()
      .head(20)
)

print("\nTop 20 Frequent Words")

print(word_frequency)


plt.figure(figsize=(12,6))

word_frequency.plot(
    kind="bar"
)

plt.title("Top 20 Frequent Words in Movie Storylines")

plt.xlabel("Words")

plt.ylabel("Frequency")

plt.xticks(rotation=45)

plt.tight_layout()

plt.show()

print("\nPart 2 Completed Successfully")

tfidf = TfidfVectorizer(

    max_features=5000,

    ngram_range=(1,2),

    stop_words="english"

)



tfidf_matrix = tfidf.fit_transform(

    movie_df["clean_storyline"]

)

print("\nTF-IDF Matrix Shape")

print(tfidf_matrix.shape)



cosine_sim = cosine_similarity(

    tfidf_matrix,

    tfidf_matrix

)

print("\nCosine Similarity Matrix Shape")

print(cosine_sim.shape)



def recommend_movies(user_story):

    # Clean User Storyline

    cleaned_story = clean_storyline(user_story)

    # Check Empty Input

    if cleaned_story == "":

        return pd.DataFrame()

    # Convert User Story into TF-IDF Vector

    user_vector = tfidf.transform(

        [cleaned_story]

    )

    # Calculate Similarity

    similarity = cosine_similarity(

        user_vector,

        tfidf_matrix

    )[0]

    # Top 5 Movies

    top_index = similarity.argsort()[-5:][::-1]

    # Result DataFrame

    result = movie_df.iloc[top_index].copy()

    result["Similarity Score"] = similarity[top_index]

    result = result[

        [

            "movie_name",

            "storyline",

            "Similarity Score"

        ]

    ]

    return result



sample_story = """

A young wizard joins a magical school,
makes loyal friends,
and fights dangerous dark forces.

"""

recommendation = recommend_movies(

    sample_story

)

print("\nTop 5 Recommended Movies\n")

print(recommendation)

print("\nPart 3 Completed Successfully")


st.set_page_config(

    page_title="IMDb Movie Recommendation System",

    page_icon="🎬",

    layout="wide"

)



st.title("🎬 IMDb Movie Recommendation System")

st.write(
    """
    Enter a movie storyline below.
    The system recommends the Top 5 most similar movies
    using TF-IDF and Cosine Similarity.
    """
)



user_story = st.text_area(

    "Enter Movie Storyline",

    height=200,

    placeholder="Example: A young wizard joins a magical school and battles dark forces..."

)



if st.button("Recommend Movies"):

    if user_story.strip() == "":

        st.warning("Please enter a movie storyline.")

    else:

        recommendations = recommend_movies(user_story)

        if recommendations.empty:

            st.error("No recommendations found.")

        else:

            st.success("Top 5 Recommended Movies")

            recommendations = recommendations.reset_index(drop=True)

            for i in range(len(recommendations)):

                st.subheader(
                    f"{i+1}. {recommendations.loc[i,'movie_name']}"
                )

                st.write("**Storyline**")

                st.write(
                    recommendations.loc[i,"storyline"]
                )

                st.write(
                    "**Similarity Score:**",
                    round(
                        recommendations.loc[i,"Similarity Score"],
                        4
                    )
                )

                st.markdown("---")



st.sidebar.header("Dataset")

if st.sidebar.checkbox("Show Dataset"):

    st.dataframe(

        movie_df,

        use_container_width=True

    )



st.sidebar.header("Dataset Information")

st.sidebar.write(
    "Total Movies:",
    len(movie_df)
)

st.sidebar.write(
    "Total Storylines:",
    movie_df["storyline"].count()
)



st.subheader("Storyline Length Distribution")

fig, ax = plt.subplots(figsize=(10,5))

ax.hist(

    movie_df["Story_Length"],

    bins=20

)

ax.set_title("Storyline Length Distribution")

ax.set_xlabel("Number of Words")

ax.set_ylabel("Frequency")

st.pyplot(fig)



st.subheader("Top 20 Frequent Words")

fig2, ax2 = plt.subplots(figsize=(12,6))

word_frequency.plot(

    kind="bar",

    ax=ax2

)

ax2.set_title("Top 20 Frequent Words")

ax2.set_xlabel("Words")

ax2.set_ylabel("Frequency")

plt.xticks(rotation=45)

st.pyplot(fig2)



st.markdown("---")

st.write("IMDb Movie Recommendation System")

st.write("Developed using Python, PostgreSQL, NLP, TF-IDF, Cosine Similarity and Streamlit.")

print("Part 4 Completed Successfully")