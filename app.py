import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# ---------------- PAGE CONFIGURATION ----------------

st.set_page_config(
    page_title="Spotify Music Analytics",
    page_icon="🎵",
    layout="wide"
)

# ---------------- CUSTOM DESIGN ----------------

st.markdown("""
<style>
.stApp {
    background-color: #101010;
    color: white;
}
[data-testid="stSidebar"] {
    background-color: #191919;
}
h1, h2, h3 {
    color: #1DB954 !important;
}
div[data-testid="stMetric"] {
    background-color: #202020;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)

# ---------------- HEADER ----------------

st.title("🎵 Spotify Music Analytics")
st.markdown("### Discover songs, explore genres and find your music mood.")
st.write("An interactive music analysis and recommendation platform.")

# ---------------- DATA UPLOAD ----------------

st.sidebar.title("🎧 Navigation")

uploaded_file = st.sidebar.file_uploader(
    "Upload Spotify CSV Dataset",
    type=["csv"]
)

if uploaded_file is None:
    st.info("👈 Upload your Spotify dataset using the sidebar to begin.")
    st.markdown("""
    ### Welcome to Spotify Music Analytics!

    Explore:
    - Popular songs
    - Music genres
    - Artists
    - Song moods
    - Similar song recommendations

    **Upload your `dataset.csv` file to get started.**
    """)
    st.stop()

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

df = load_data(uploaded_file)

# ---------------- DATA CLEANING ----------------

required = ["track_name", "artists"]

missing = [col for col in required if col not in df.columns]

if missing:
    st.error(f"Your CSV is missing required columns: {missing}")
    st.stop()

df = df.drop_duplicates().copy()

for col in [
    "popularity", "danceability", "energy", "valence",
    "tempo", "duration_ms", "loudness", "acousticness",
    "speechiness", "instrumentalness", "liveness"
]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

if "track_genre" not in df.columns:
    df["track_genre"] = "Unknown"

if "popularity" not in df.columns:
    df["popularity"] = 0

df["popularity"] = df["popularity"].fillna(0)

for col in ["energy", "valence", "danceability", "tempo", "duration_ms"]:
    if col not in df.columns:
        df[col] = 0
    df[col] = df[col].fillna(df[col].median() if df[col].notna().any() else 0)

df["duration_min"] = df["duration_ms"] / 60000

# ---------------- MOOD CLASSIFICATION ----------------

def get_mood(row):
    energy = row["energy"]
    valence = row["valence"]

    if energy >= 0.7 and valence >= 0.6:
        return "Happy & Energetic"
    elif energy >= 0.7 and valence < 0.4:
        return "Intense"
    elif energy < 0.4 and valence >= 0.6:
        return "Relaxed & Happy"
    elif energy < 0.4 and valence < 0.4:
        return "Calm & Melancholic"
    else:
        return "Balanced"

df["mood"] = df.apply(get_mood, axis=1)

# ---------------- SIDEBAR NAVIGATION ----------------

page = st.sidebar.radio(
    "Choose a section",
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

st.sidebar.success(f"{len(df):,} songs loaded successfully!")

# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.header("📊 Music Dashboard")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Songs", f"{len(df):,}")
    c2.metric("Unique Artists", f"{df['artists'].nunique():,}")
    c3.metric("Music Genres", f"{df['track_genre'].nunique():,}")
    c4.metric("Average Popularity", f"{df['popularity'].mean():.1f}/100")

    st.divider()

    col1, col2 = st.columns(2)

    with col1:
        genre_counts = df["track_genre"].value_counts().head(10)
        fig = px.bar(
            x=genre_counts.index,
            y=genre_counts.values,
            title="Top 10 Genres by Number of Songs",
            labels={"x": "Genre", "y": "Number of Songs"}
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        fig = px.histogram(
            df,
            x="popularity",
            nbins=20,
            title="Song Popularity Distribution"
        )
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("🎶 Dataset Preview")
    st.dataframe(df.head(10), use_container_width=True)

# ---------------- TOP SONGS ----------------

elif page == "Top Songs":

    st.header("🔥 Most Popular Songs")

    top_songs = df.nlargest(10, "popularity")

    st.dataframe(
        top_songs[["track_name", "artists", "track_genre", "popularity"]],
        use_container_width=True
    )

    fig = px.bar(
        top_songs,
        x="track_name",
        y="popularity",
        color="popularity",
        hover_data=["artists", "track_genre"],
        title="Top 10 Popular Songs"
    )

    st.plotly_chart(fig, use_container_width=True)

# ---------------- GENRE ANALYSIS ----------------

elif page == "Genre Analysis":

    st.header("🎼 Genre Analysis")

    genre_counts = df["track_genre"].value_counts().head(15)

    fig = px.bar(
        x=genre_counts.index,
        y=genre_counts.values,
        title="Most Common Music Genres",
        labels={"x": "Genre", "y": "Number of Songs"}
    )
    st.plotly_chart(fig, use_container_width=True)

    genre_popularity = (
        df.groupby("track_genre")["popularity"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )

    fig = px.bar(
        genre_popularity,
        x="track_genre",
        y="popularity",
        title="Genres with Highest Average Popularity"
    )
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(genre_popularity, use_container_width=True)

# ---------------- ARTIST ANALYSIS ----------------

elif page == "Artist Analysis":

    st.header("🎤 Artist Analysis")

    artist_counts = (
        df.assign(artist=df["artists"].str.split(";|,"))
        .explode("artist")
    )

    artist_counts["artist"] = artist_counts["artist"].str.strip()

    top_artists = artist_counts["artist"].value_counts().head(15)

    fig = px.bar(
        x=top_artists.values,
        y=top_artists.index,
        orientation="h",
        title="Artists with the Most Tracks",
        labels={"x": "Number of Tracks", "y": "Artist"}
    )

    st.plotly_chart(fig, use_container_width=True)

# ---------------- MOOD DETECTION ----------------

elif page == "Mood Detection":

    st.header("😊 Music Mood Detection")

    st.write("Songs are classified using their energy and valence audio features.")

    mood_counts = df["mood"].value_counts()

    fig = px.pie(
        values=mood_counts.values,
        names=mood_counts.index,
        title="Distribution of Music Moods"
    )

    st.plotly_chart(fig, use_container_width=True)

    selected_mood = st.selectbox(
        "Choose a mood",
        sorted(df["mood"].unique())
    )

    mood_songs = df[df["mood"] == selected_mood]

    st.subheader(f"Songs with mood: {selected_mood}")

    st.dataframe(
        mood_songs[["track_name", "artists", "popularity", "energy", "valence"]].head(50),
        use_container_width=True
    )

# ---------------- SONG RECOMMENDATIONS ----------------

elif page == "Song Recommendations":

    st.header("💚 Similar Song Recommendations")

    features = [
        "danceability", "energy", "valence",
        "tempo", "duration_ms"
    ]

    valid_df = df.dropna(subset=features).copy()

    if len(valid_df) < 2:
        st.warning("Not enough songs for recommendations.")
    else:
        valid_df = valid_df.reset_index(drop=True)

        valid_df["song_label"] = (
            valid_df["track_name"].astype(str)
            + " — "
            + valid_df["artists"].astype(str)
        )

        selected_song = st.selectbox(
            "Select a song",
            valid_df["song_label"].tolist()
        )

        if st.button("Find Similar Songs"):
            scaler = StandardScaler()
            scaled = scaler.fit_transform(valid_df[features])

            model = NearestNeighbors(
                n_neighbors=min(6, len(valid_df)),
                metric="euclidean"
            )

            model.fit(scaled)

            song_index = valid_df.index[
                valid_df["song_label"] == selected_song
            ][0]

            distances, indices = model.kneighbors(
                [scaled[song_index]]
            )

            recommendations = valid_df.iloc[indices[0][1:]]

            st.subheader("🎧 Recommended Songs")

            st.dataframe(
                recommendations[
                    ["track_name", "artists", "track_genre", "popularity"]
                ],
                use_container_width=True
            )

# ---------------- SEARCH SONGS ----------------

elif page == "Search Songs":

    st.header("🔎 Search Your Favourite Songs")

    search_text = st.text_input(
        "Enter a song name or artist name"
    )

    if search_text:
        results = df[
            df["track_name"].astype(str).str.contains(
                search_text, case=False, na=False
            )
            |
            df["artists"].astype(str).str.contains(
                search_text, case=False, na=False
            )
        ]

        st.write(f"Found {len(results)} results.")

        st.dataframe(
            results[
                ["track_name", "artists", "track_genre", "popularity", "mood"]
            ].head(100),
            use_container_width=True
        )

# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    "<center>🎵 Spotify Music Analytics | Built using Python and Streamlit</center>",
    unsafe_allow_html=True
)