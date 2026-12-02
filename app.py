
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Spotify Music Insights",
    page_icon="🎵",
    layout="wide"
)

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>
.stApp {
    background-color: #101010;
    color: white;
}
[data-testid="stSidebar"] {
    background-color: #181818;
}
h1, h2, h3 {
    color: #1DB954;
}
div[data-testid="stMetric"] {
    background-color: #202020;
    padding: 18px;
    border-radius: 12px;
}
.stButton button {
    background-color: #1DB954;
    color: white;
    border-radius: 8px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.title("🎵 Spotify Music Insights")
st.markdown("### Explore songs, artists, genres and music moods.")
st.write("An interactive music analysis platform using the Spotify Tracks Dataset.")

# ---------------- DATA UPLOAD ----------------

st.sidebar.title("🎧 Navigation")

uploaded_file = st.sidebar.file_uploader(
    "Upload Spotify CSV Dataset",
    type=["csv"]
)

# ---------------- LOAD DATA ----------------

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

if uploaded_file is None:
    st.info("Please upload your Spotify Tracks CSV dataset using the sidebar.")
    st.markdown("""
    ### Dataset Information
    Upload the Spotify Tracks Dataset containing columns such as:
    - track_name
    - artists
    - popularity
    - track_genre
    - danceability
    - energy
    - valence
    - tempo
    - duration_ms
    """)
    st.stop()

try:
    df = load_data(uploaded_file)
except Exception as e:
    st.error(f"Unable to read the CSV file: {e}")
    st.stop()

if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

# ---------------- DATA CLEANING ----------------

df.columns = df.columns.str.strip().str.lower()

required_columns = ["track_name", "artists"]

missing = [col for col in required_columns if col not in df.columns]

if missing:
    st.error("Missing required columns: " + ", ".join(missing))
    st.stop()

df = df.drop_duplicates().copy()

numeric_columns = [
    "popularity", "danceability", "energy", "valence",
    "tempo", "duration_ms", "acousticness",
    "instrumentalness", "speechiness", "liveness",
    "loudness"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

if "popularity" not in df.columns:
    df["popularity"] = 0

if "track_genre" not in df.columns:
    df["track_genre"] = "Unknown"

if "duration_ms" not in df.columns:
    df["duration_ms"] = 0

df["popularity"] = df["popularity"].fillna(0)
df["track_genre"] = df["track_genre"].fillna("Unknown")
df["duration_ms"] = df["duration_ms"].fillna(0)

for col in numeric_columns:
    if col in df.columns:
        df[col] = df[col].fillna(df[col].median())

df["duration_min"] = df["duration_ms"] / 60000

# ---------------- MOOD DETECTION ----------------

def detect_mood(row):
    energy = row.get("energy", 0)
    valence = row.get("valence", 0)

    if energy >= 0.7 and valence >= 0.6:
        return "Happy & Energetic"
    elif energy >= 0.7 and valence < 0.4:
        return "Intense"
    elif energy < 0.4 and valence >= 0.6:
        return "Calm & Happy"
    elif energy < 0.4 and valence < 0.4:
        return "Sad & Relaxing"
    else:
        return "Balanced"

if "energy" not in df.columns:
    df["energy"] = 0

if "valence" not in df.columns:
    df["valence"] = 0

df["mood"] = df.apply(detect_mood, axis=1)

# ---------------- SIDEBAR MENU ----------------

page = st.sidebar.radio(
    "Choose a Section",
    [
        "Dashboard",
        "Top Songs",
        "Genre Analysis",
        "Artist Analysis",
        "Mood Detection",
        "Song Recommendations",
        "Search Songs"
    ]
)

st.sidebar.markdown("---")
st.sidebar.write(f"🎵 Total Records: {len(df):,}")

# ==================================================
# 1. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("📊 Music Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Songs", f"{len(df):,}")
    col2.metric("Total Artists", f"{df['artists'].nunique():,}")
    col3.metric("Total Genres", f"{df['track_genre'].nunique():,}")
    col4.metric(
        "Average Popularity",
        f"{df['popularity'].mean():.1f}"
    )

    st.markdown("---")

    left, right = st.columns(2)

    with left:
        st.subheader("Top 10 Popular Songs")

        top_songs = df.nlargest(10, "popularity")

        fig = px.bar(
            top_songs,
            x="popularity",
            y="track_name",
            orientation="h",
            color="popularity",
            title="Most Popular Songs"
        )

        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(fig, use_container_width=True)

    with right:
        st.subheader("Top 10 Genres")

        genre_counts = df["track_genre"].value_counts().head(10)

        fig = px.pie(
            values=genre_counts.values,
            names=genre_counts.index,
            title="Songs by Genre"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Audio Features Distribution")

    available_features = [
        col for col in ["danceability", "energy", "valence", "acousticness"]
        if col in df.columns
    ]

    if available_features:
        feature_data = df[available_features].mean().reset_index()
        feature_data.columns = ["Audio Feature", "Average Value"]

        fig = px.bar(
            feature_data,
            x="Audio Feature",
            y="Average Value",
            color="Audio Feature",
            title="Average Audio Features"
        )

        st.plotly_chart(fig, use_container_width=True)

# ==================================================
# 2. TOP SONGS
# ==================================================

elif page == "Top Songs":

    st.header("🔥 Most Popular Songs")

    limit = st.slider("Number of songs to display", 5, 50, 10)

    top_songs = df.nlargest(limit, "popularity")

    display_columns = [
        col for col in [
            "track_name", "artists", "track_genre",
            "popularity", "duration_min"
        ] if col in df.columns
    ]

    st.dataframe(
        top_songs[display_columns].reset_index(drop=True),
        use_container_width=True
    )

    fig = px.bar(
        top_songs,
        x="popularity",
        y="track_name",
        orientation="h",
        color="popularity",
        title="Top Songs by Popularity"
    )

    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

# ==================================================
# 3. GENRE ANALYSIS
# ==================================================

elif page == "Genre Analysis":

    st.header("🎼 Genre Analysis")

    genre_counts = df["track_genre"].value_counts().reset_index()
    genre_counts.columns = ["Genre", "Number of Songs"]

    st.subheader("Songs in Each Genre")

    fig = px.bar(
        genre_counts.head(20),
        x="Genre",
        y="Number of Songs",
        color="Number of Songs",
        title="Top 20 Genres"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Genre Popularity")

    genre_popularity = (
        df.groupby("track_genre")["popularity"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )

    genre_popularity.columns = ["Genre", "Average Popularity"]

    fig = px.bar(
        genre_popularity,
        x="Genre",
        y="Average Popularity",
        color="Average Popularity",
        title="Most Popular Genres"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Select a Genre")

    genres = sorted(df["track_genre"].dropna().unique())

    selected_genre = st.selectbox("Choose Genre", genres)

    genre_songs = df[df["track_genre"] == selected_genre]

    st.write(f"Total songs in {selected_genre}: {len(genre_songs)}")

    st.dataframe(
        genre_songs[["track_name", "artists", "popularity"]]
        .sort_values("popularity", ascending=False)
        .head(20),
        use_container_width=True
    )

# ==================================================
# 4. ARTIST ANALYSIS
# ==================================================

elif page == "Artist Analysis":

    st.header("🎤 Artist Analysis")

    artist_data = df.copy()

    artist_data["artists"] = artist_data["artists"].fillna("Unknown")

    artist_data["artist_list"] = artist_data["artists"].str.split(
        r";|,"
    )

    artist_data = artist_data.explode("artist_list")

    artist_data["artist_list"] = artist_data["artist_list"].str.strip()

    artist_counts = artist_data["artist_list"].value_counts().head(15)

    st.subheader("Top 15 Artists by Number of Songs")

    fig = px.bar(
        x=artist_counts.values,
        y=artist_counts.index,
        orientation="h",
        labels={"x": "Number of Songs", "y": "Artist"},
        title="Artists with Most Songs"
    )

    fig.update_layout(yaxis={"categoryorder": "total ascending"})
    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Explore an Artist")

    artists = sorted(
        artist_data["artist_list"].dropna().unique()
    )

    selected_artist = st.selectbox("Select Artist", artists)

    selected_songs = artist_data[
        artist_data["artist_list"] == selected_artist
    ]

    st.write(f"Songs by {selected_artist}: {len(selected_songs)}")

    st.dataframe(
        selected_songs[
            ["track_name", "artist_list", "popularity", "track_genre"]
        ].head(30),
        use_container_width=True
    )

# ==================================================
# 5. MOOD DETECTION
# ==================================================

elif page == "Mood Detection":

    st.header("😊 Music Mood Detection")

    st.write(
        "Songs are grouped into moods using their energy and valence values."
    )

    mood_counts = df["mood"].value_counts().reset_index()
    mood_counts.columns = ["Mood", "Number of Songs"]

    fig = px.pie(
        mood_counts,
        names="Mood",
        values="Number of Songs",
        title="Music Mood Distribution"
    )

    st.plotly_chart(fig, use_container_width=True)

    selected_mood = st.selectbox(
        "Choose a Mood",
        sorted(df["mood"].unique())
    )

    mood_songs = df[df["mood"] == selected_mood]

    st.subheader(f"Songs with Mood: {selected_mood}")

    st.dataframe(
        mood_songs[
            ["track_name", "artists", "popularity", "energy", "valence"]
        ].head(30),
        use_container_width=True
    )

# ==================================================
# 6. SONG RECOMMENDATIONS
# ==================================================

elif page == "Song Recommendations":

    st.header("✨ Song Recommendation System")

    st.write(
        "Find songs with similar audio characteristics using "
        "a nearest-neighbors model."
    )

    features = [
        "danceability",
        "energy",
        "valence",
        "tempo",
        "acousticness",
        "instrumentalness",
        "speechiness",
        "liveness"
    ]

    available_features = [
        col for col in features if col in df.columns
    ]

    if len(available_features) < 2:
        st.warning("Not enough audio feature columns are available.")
    elif len(df) < 2:
        st.warning("At least two songs are required.")
    else:

        recommendation_df = df.copy()

        recommendation_df[available_features] = (
            recommendation_df[available_features]
            .replace([np.inf, -np.inf], np.nan)
            .fillna(0)
        )

        scaler = StandardScaler()

        scaled_features = scaler.fit_transform(
            recommendation_df[available_features]
        )

        model = NearestNeighbors(
            n_neighbors=min(6, len(df)),
            metric="cosine"
        )

        model.fit(scaled_features)

        song_options = (
            recommendation_df["track_name"].fillna("Unknown")
            + " — "
            + recommendation_df["artists"].fillna("Unknown")
        )

        selected_song = st.selectbox(
            "Choose a Song",
            song_options.tolist()
        )

        selected_index = song_options.tolist().index(selected_song)

        if st.button("Get Recommendations"):

            distances, indices = model.kneighbors(
                [scaled_features[selected_index]]
            )

            recommended_indices = [
                i for i in indices[0] if i != selected_index
            ]

            recommendations = recommendation_df.iloc[
                recommended_indices
            ].copy()

            st.subheader("🎵 Recommended Songs")

            st.dataframe(
                recommendations[
                    ["track_name", "artists", "track_genre", "popularity"]
                ],
                use_container_width=True
            )

# ==================================================
# 7. SEARCH SONGS
# ==================================================

elif page == "Search Songs":

    st.header("🔍 Search Your Favourite Songs")

    search_query = st.text_input(
        "Enter song name or artist name"
    )

    if search_query:

        results = df[
            df["track_name"].astype(str).str.contains(
                search_query,
                case=False,
                na=False
            )
            |
            df["artists"].astype(str).str.contains(
                search_query,
                case=False,
                na=False
            )
        ]

        st.write(f"Found {len(results)} matching songs.")

        if not results.empty:

            st.dataframe(
                results[
                    ["track_name", "artists", "track_genre", "popularity"]
                ].head(100),
                use_container_width=True
            )

        else:
            st.warning("No matching songs found.")

# ---------------- FOOTER ----------------

st.markdown("---")

st.markdown(
    "<center>🎵 Spotify Music Insights | Built using Python, "
    "Streamlit, Pandas, Plotly and Machine Learning</center>",
    unsafe_allow_html=True
)
