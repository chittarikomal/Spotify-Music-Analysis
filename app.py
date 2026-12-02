
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import io
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Spotify Music Insights",
    page_icon="🎧",
    layout="wide"
)

# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

if "playlist" not in st.session_state:
    st.session_state.playlist = []

if "uploaded_data" not in st.session_state:
    st.session_state.uploaded_data = None

# --------------------------------------------------
# THEME SETTINGS
# --------------------------------------------------

if st.session_state.theme == "Dark":
    bg = "#101010"
    card = "#1C1C1C"
    text = "#FFFFFF"
    muted = "#BDBDBD"
    input_bg = "#292929"
    border = "#444444"
else:
    bg = "#F5F7F5"
    card = "#FFFFFF"
    text = "#171717"
    muted = "#555555"
    input_bg = "#FFFFFF"
    border = "#CCCCCC"

accent = "#1DB954"

# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown(f"""
<style>

.stApp {{
    background-color: {bg};
    color: {text};
}}

[data-testid="stAppViewContainer"] {{
    background-color: {bg};
}}

[data-testid="stHeader"] {{
    background-color: {bg};
}}

section[data-testid="stSidebar"] {{
    background-color: {card};
}}

section[data-testid="stSidebar"] * {{
    color: {text};
}}

section[data-testid="stSidebar"] h1,
section[data-testid="stSidebar"] h2,
section[data-testid="stSidebar"] h3 {{
    color: {accent} !important;
}}

section[data-testid="stSidebar"] label,
section[data-testid="stSidebar"] p,
section[data-testid="stSidebar"] span,
section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {{
    color: {text} !important;
}}

.stMarkdown, .stMarkdown p, .stMarkdown li {{
    color: {text};
}}

h1, h2, h3, h4, h5, h6 {{
    color: {text};
}}

[data-testid="stMetric"] {{
    background-color: {card};
    border: 1px solid {border};
    padding: 15px;
    border-radius: 12px;
}}

[data-testid="stMetricLabel"],
[data-testid="stMetricValue"],
[data-testid="stMetricDelta"] {{
    color: {text} !important;
}}

input, textarea {{
    background-color: {input_bg} !important;
    color: {text} !important;
    border: 1px solid {border} !important;
}}

[data-baseweb="select"] > div {{
    background-color: {input_bg} !important;
    color: {text} !important;
    border-color: {border} !important;
}}

[data-baseweb="select"] input,
[data-baseweb="select"] span,
[data-baseweb="select"] div {{
    color: {text} !important;
}}

[data-baseweb="popover"],
[data-baseweb="menu"],
[data-baseweb="popover"] ul {{
    background-color: {card} !important;
}}

[data-baseweb="menu"] *,
[role="option"] {{
    color: {text} !important;
    background-color: {card} !important;
}}

[data-baseweb="menu"] [aria-selected="true"],
[role="option"]:hover {{
    background-color: {accent} !important;
    color: #FFFFFF !important;
}}

.stButton > button,
.stDownloadButton > button {{
    background-color: {accent};
    color: white !important;
    border: none;
    border-radius: 8px;
    font-weight: bold;
}}

.stButton > button:hover,
.stDownloadButton > button:hover {{
    background-color: #169c46;
    color: white !important;
}}

[data-testid="stDataFrame"] {{
    border: 1px solid {border};
}}

[data-testid="stSlider"] *,
[data-testid="stRadio"] *,
[data-testid="stCheckbox"] * {{
    color: {text} !important;
}}

hr {{
    border-color: {border};
}}

.spotify-title {{
    color: {accent};
    font-size: 43px;
    font-weight: 900;
    letter-spacing: 1px;
    white-space: nowrap;
}}

.small-note {{
    color: {muted};
    font-size: 13px;
}}

</style>
""", unsafe_allow_html=True)

# --------------------------------------------------
# HEADER AND THEME SELECTOR
# --------------------------------------------------

header_left, header_right = st.columns([5, 1.5])

with header_left:
    st.markdown(
        '<div class="spotify-title">🎧 Spotify Music Insights</div>',
        unsafe_allow_html=True
    )

with header_right:
    st.markdown('<div style="height: 12px"></div>',
                unsafe_allow_html=True)

    selected_theme = st.selectbox(
        "Appearance",
        ["Dark", "Light"],
        index=0 if st.session_state.theme == "Dark" else 1,
        key="appearance_selector"
    )

    if selected_theme != st.session_state.theme:
        st.session_state.theme = selected_theme
        st.rerun()

st.markdown(
    '<p class="small-note">Explore songs, artists, genres and music trends.</p>',
    unsafe_allow_html=True
)

st.divider()

# --------------------------------------------------
# DATA LOADING
# --------------------------------------------------

@st.cache_data
def load_default_data():
    return pd.read_csv("dataset.csv")

@st.cache_data
def load_uploaded_data(file_bytes):
    return pd.read_csv(io.BytesIO(file_bytes))

# --------------------------------------------------
# SIDEBAR: DATASET SETTINGS
# --------------------------------------------------

st.sidebar.title("⚙️ Dataset Settings")

data_source = st.sidebar.radio(
    "Choose Dataset Source",
    ["Default Dataset", "Upload CSV"]
)

df = None

if data_source == "Default Dataset":
    try:
        df = load_default_data()
        st.sidebar.success("Default dataset loaded!")
    except FileNotFoundError:
        st.sidebar.error(
            "dataset.csv not found. Place it in the same folder as app.py."
        )
    except Exception as e:
        st.sidebar.error(f"Could not load dataset: {e}")

else:
    uploaded_file = st.sidebar.file_uploader(
        "Upload your Spotify CSV file",
        type=["csv"]
    )

    if uploaded_file is not None:
        try:
            df = load_uploaded_data(uploaded_file.getvalue())
            st.sidebar.success("CSV uploaded successfully!")
        except Exception as e:
            st.sidebar.error(f"Upload error: {e}")

if df is None:
    st.info(
        "Please load the default dataset or upload a CSV file using the sidebar."
    )
    st.stop()

# --------------------------------------------------
# DATA CLEANING AND COLUMN PREPARATION
# --------------------------------------------------

df.columns = (
    df.columns.astype(str)
    .str.strip()
    .str.lower()
    .str.replace(" ", "_")
)

# Support common alternative column names
column_aliases = {
    "name": "track_name",
    "song_name": "track_name",
    "track": "track_name",
    "artist": "artists",
    "artist_name": "artists",
    "genre": "track_genre",
    "year": "released_year",
    "duration": "duration_ms"
}

for old_name, new_name in column_aliases.items():
    if old_name in df.columns and new_name not in df.columns:
        df.rename(columns={old_name: new_name}, inplace=True)

# Add columns if they are missing
default_columns = {
    "track_name": "Unknown Song",
    "artists": "Unknown Artist",
    "track_genre": "Unknown Genre",
    "popularity": 0,
    "energy": 0,
    "valence": 0,
    "danceability": 0,
    "tempo": 0,
    "duration_ms": 0,
    "acousticness": 0,
    "instrumentalness": 0,
    "liveness": 0,
    "speechiness": 0
}

for column, default_value in default_columns.items():
    if column not in df.columns:
        df[column] = default_value

# Clean text columns
for column in ["track_name", "artists", "track_genre"]:
    df[column] = df[column].fillna("Unknown").astype(str)

# Convert numerical columns
numeric_columns = [
    "popularity", "energy", "valence", "danceability",
    "tempo", "duration_ms", "acousticness",
    "instrumentalness", "liveness", "speechiness"
]

for column in numeric_columns:
    df[column] = pd.to_numeric(df[column], errors="coerce").fillna(0)

# Remove or retain duplicates
st.sidebar.subheader("Data Cleaning")

duplicate_option = st.sidebar.selectbox(
    "Duplicate Handling",
    ["Remove Duplicates", "Keep All Rows"]
)

if duplicate_option == "Remove Duplicates":
    df = df.drop_duplicates()

df = df.reset_index(drop=True)

# --------------------------------------------------
# ADVANCED FILTERS
# --------------------------------------------------

st.sidebar.divider()
st.sidebar.title("🔍 Advanced Filters")

min_popularity = st.sidebar.slider(
    "Minimum Popularity",
    min_value=0,
    max_value=100,
    value=0
)

available_genres = sorted(
    df["track_genre"].dropna().unique().tolist()
)

selected_genres = st.sidebar.multiselect(
    "Select Genres",
    available_genres,
    default=available_genres
)

# Apply filters
filtered_df = df[df["popularity"] >= min_popularity].copy()

if selected_genres:
    filtered_df = filtered_df[
        filtered_df["track_genre"].isin(selected_genres)
    ]

if filtered_df.empty:
    st.warning("No songs match the selected filters. Change your filters.")
    st.stop()

# --------------------------------------------------
# MOOD DETECTION
# --------------------------------------------------

def detect_mood(row):
    energy = row["energy"]
    valence = row["valence"]

    if energy >= 0.7 and valence >= 0.6:
        return "Happy & Energetic"
    elif energy >= 0.7 and valence < 0.4:
        return "Angry / Intense"
    elif energy < 0.4 and valence >= 0.6:
        return "Calm & Happy"
    elif energy < 0.4 and valence < 0.4:
        return "Sad / Relaxed"
    else:
        return "Balanced"

filtered_df["mood"] = filtered_df.apply(detect_mood, axis=1)

# --------------------------------------------------
# NAVIGATION
# --------------------------------------------------

st.markdown("### Explore Music")

pages = [
    "Dashboard",
    "Top Songs",
    "Genre Analysis",
    "Artist Analysis",
    "Mood Detection",
    "Song Recommendations",
    "Search Songs",
    "Playlist Builder",
    "Download Reports",
    "Music Insights"
]

selected_page = st.radio(
    "Navigation",
    pages,
    horizontal=True,
    label_visibility="collapsed"
)

st.divider()

# --------------------------------------------------
# 1. DASHBOARD
# --------------------------------------------------

if selected_page == "Dashboard":

    st.title("📊 Music Dashboard")
    st.write("Your complete overview of the Spotify dataset.")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Songs", f"{len(filtered_df):,}")
    col2.metric(
        "Total Artists",
        f"{filtered_df['artists'].nunique():,}"
    )
    col3.metric(
        "Total Genres",
        f"{filtered_df['track_genre'].nunique():,}"
    )
    col4.metric(
        "Average Popularity",
        f"{filtered_df['popularity'].mean():.1f}"
    )

    st.subheader("Popularity Distribution")

    fig = px.histogram(
        filtered_df,
        x="popularity",
        nbins=20,
        title="Song Popularity Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("Top Genres")

        genre_counts = (
            filtered_df["track_genre"]
            .value_counts()
            .head(10)
            .reset_index()
        )
        genre_counts.columns = ["Genre", "Songs"]

        fig = px.bar(
            genre_counts,
            x="Songs",
            y="Genre",
            orientation="h",
            title="Top 10 Genres"
        )
        st.plotly_chart(fig, use_container_width=True)

    with col2:
        st.subheader("Top Artists")

        artist_counts = (
            filtered_df["artists"]
            .value_counts()
            .head(10)
            .reset_index()
        )
        artist_counts.columns = ["Artist", "Songs"]

        fig = px.bar(
            artist_counts,
            x="Songs",
            y="Artist",
            orientation="h",
            title="Top 10 Artists"
        )
        st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# 2. TOP SONGS
# --------------------------------------------------

elif selected_page == "Top Songs":

    st.title("🔥 Top Songs")

    top_n = st.slider(
        "Number of songs to display",
        5, 50, 10
    )

    top_songs = filtered_df.sort_values(
        "popularity",
        ascending=False
    ).head(top_n)

    st.dataframe(
        top_songs[
            ["track_name", "artists", "track_genre", "popularity"]
        ],
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        top_songs,
        x="popularity",
        y="track_name",
        color="track_genre",
        orientation="h",
        title="Most Popular Songs"
    )
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# 3. GENRE ANALYSIS
# --------------------------------------------------

elif selected_page == "Genre Analysis":

    st.title("🎼 Genre Analysis")

    genre_data = (
        filtered_df.groupby("track_genre")
        .agg(
            Total_Songs=("track_name", "count"),
            Average_Popularity=("popularity", "mean"),
            Average_Energy=("energy", "mean"),
            Average_Danceability=("danceability", "mean")
        )
        .reset_index()
    )

    genre_data = genre_data.sort_values(
        "Total_Songs",
        ascending=False
    )

    st.subheader("Genre Statistics")
    st.dataframe(
        genre_data.round(2),
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        genre_data.head(15),
        x="track_genre",
        y="Total_Songs",
        color="Average_Popularity",
        title="Songs Across Genres"
    )
    st.plotly_chart(fig, use_container_width=True)

    fig = px.scatter(
        genre_data,
        x="Average_Energy",
        y="Average_Danceability",
        size="Total_Songs",
        color="track_genre",
        title="Genre Energy vs Danceability"
    )
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# 4. ARTIST ANALYSIS
# --------------------------------------------------

elif selected_page == "Artist Analysis":

    st.title("🎤 Artist Analysis")

    artist_list = sorted(
        filtered_df["artists"].dropna().unique().tolist()
    )

    selected_artist = st.selectbox(
        "Choose an Artist",
        artist_list
    )

    artist_data = filtered_df[
        filtered_df["artists"] == selected_artist
    ]

    st.subheader(f"Songs by {selected_artist}")

    col1, col2 = st.columns(2)

    col1.metric("Total Songs", len(artist_data))
    col2.metric(
        "Average Popularity",
        f"{artist_data['popularity'].mean():.1f}"
    )

    st.dataframe(
        artist_data[
            ["track_name", "track_genre", "popularity"]
        ].sort_values("popularity", ascending=False),
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        artist_data.sort_values("popularity", ascending=False).head(15),
        x="track_name",
        y="popularity",
        title=f"Popularity of Songs by {selected_artist}"
    )
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# 5. MOOD DETECTION
# --------------------------------------------------

elif selected_page == "Mood Detection":

    st.title("😊 Music Mood Detection")

    mood_list = sorted(filtered_df["mood"].unique())

    selected_mood = st.selectbox(
        "Choose a Mood",
        mood_list
    )

    mood_data = filtered_df[
        filtered_df["mood"] == selected_mood
    ]

    st.success(
        f"Found {len(mood_data)} songs for the mood: {selected_mood}"
    )

    st.dataframe(
        mood_data[
            ["track_name", "artists", "track_genre",
             "energy", "valence", "mood"]
        ].head(100),
        use_container_width=True,
        hide_index=True
    )

    fig = px.scatter(
        filtered_df,
        x="energy",
        y="valence",
        color="mood",
        hover_data=["track_name", "artists"],
        title="Music Mood Map"
    )
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# 6. SONG RECOMMENDATIONS
# --------------------------------------------------

elif selected_page == "Song Recommendations":

    st.title("✨ Song Recommendations")

    song_labels = (
        filtered_df["track_name"] + " — " + filtered_df["artists"]
    )

    song_indices = list(filtered_df.index)

    selected_song_label = st.selectbox(
        "Select a Song You Like",
        song_labels.tolist()
    )

    selected_index = song_labels[
        song_labels == selected_song_label
    ].index[0]

    feature_columns = [
        "danceability",
        "energy",
        "valence",
        "tempo",
        "acousticness",
        "instrumentalness",
        "liveness",
        "speechiness"
    ]

    features = filtered_df[feature_columns].fillna(0)

    if len(filtered_df) > 1:

        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(features)

        neighbors = NearestNeighbors(
            n_neighbors=min(6, len(filtered_df))
        )

        neighbors.fit(scaled_features)

        selected_position = filtered_df.index.get_loc(selected_index)

        distances, indices = neighbors.kneighbors(
            [scaled_features[selected_position]]
        )

        recommended_positions = [
            i for i in indices[0]
            if i != selected_position
        ]

        recommendations = filtered_df.iloc[
            recommended_positions[:5]
        ]

        st.subheader("Recommended Songs")

        st.dataframe(
            recommendations[
                ["track_name", "artists", "track_genre", "popularity"]
            ],
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("Not enough songs available for recommendations.")

# --------------------------------------------------
# 7. SEARCH SONGS
# --------------------------------------------------

elif selected_page == "Search Songs":

    st.title("🔎 Search Songs")

    search_text = st.text_input(
        "Enter a song name or artist name"
    )

    if search_text:
        search_results = filtered_df[
            filtered_df["track_name"].str.contains(
                search_text, case=False, na=False
            )
            |
            filtered_df["artists"].str.contains(
                search_text, case=False, na=False
            )
        ]

        st.write(f"Found {len(search_results)} matching songs.")

        st.dataframe(
            search_results[
                ["track_name", "artists", "track_genre", "popularity"]
            ],
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("Type a song or artist name to search.")

# --------------------------------------------------
# 8. PLAYLIST BUILDER
# --------------------------------------------------

elif selected_page == "Playlist Builder":

    st.title("🎵 Playlist Builder")

    song_labels = (
        filtered_df["track_name"] + " — " + filtered_df["artists"]
    ).tolist()

    selected_song = st.selectbox(
        "Select a Song to Add",
        song_labels
    )

    if st.button("➕ Add to Playlist"):
        if selected_song not in st.session_state.playlist:
            st.session_state.playlist.append(selected_song)
            st.success("Song added to your playlist!")
        else:
            st.warning("This song is already in your playlist.")

    st.subheader("Your Playlist")

    if st.session_state.playlist:

        for number, song in enumerate(
            st.session_state.playlist, start=1
        ):
            st.write(f"{number}. {song}")

        playlist_df = pd.DataFrame({
            "Playlist Songs": st.session_state.playlist
        })

        st.download_button(
            "⬇️ Download Playlist",
            playlist_df.to_csv(index=False),
            file_name="my_spotify_playlist.csv",
            mime="text/csv"
        )

        if st.button("🗑️ Clear Playlist"):
            st.session_state.playlist = []
            st.rerun()

    else:
        st.info("Your playlist is empty. Add some songs!")

# --------------------------------------------------
# 9. DOWNLOAD REPORTS
# --------------------------------------------------

elif selected_page == "Download Reports":

    st.title("📥 Download Reports")

    st.write(
        "Download the filtered Spotify dataset and music analysis report."
    )

    st.subheader("Download Dataset")

    csv_data = filtered_df.to_csv(index=False)

    st.download_button(
        "⬇️ Download CSV Report",
        csv_data,
        file_name="spotify_music_report.csv",
        mime="text/csv"
    )

    st.subheader("Download Text Summary")

    summary = f"""
SPOTIFY MUSIC INSIGHTS REPORT

Total Songs: {len(filtered_df)}
Total Artists: {filtered_df['artists'].nunique()}
Total Genres: {filtered_df['track_genre'].nunique()}

Average Popularity: {filtered_df['popularity'].mean():.2f}
Average Energy: {filtered_df['energy'].mean():.2f}
Average Danceability: {filtered_df['danceability'].mean():.2f}
Average Valence: {filtered_df['valence'].mean():.2f}

TOP 5 SONGS:
{filtered_df.nlargest(5, 'popularity')[['track_name', 'artists']].to_string(index=False)}

TOP 5 GENRES:
{filtered_df['track_genre'].value_counts().head(5).to_string()}
"""

    st.download_button(
        "⬇️ Download TXT Report",
        summary,
        file_name="spotify_music_summary.txt",
        mime="text/plain"
    )

# --------------------------------------------------
# 10. MUSIC INSIGHTS
# --------------------------------------------------

elif selected_page == "Music Insights":

    st.title("💡 Music Insights")

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Average Energy",
        f"{filtered_df['energy'].mean():.2f}"
    )

    col2.metric(
        "Average Danceability",
        f"{filtered_df['danceability'].mean():.2f}"
    )

    col3.metric(
        "Average Valence",
        f"{filtered_df['valence'].mean():.2f}"
    )

    st.subheader("Audio Feature Correlation")

    correlation_columns = [
        "popularity", "energy", "valence",
        "danceability", "tempo", "acousticness"
    ]

    correlation = filtered_df[
        correlation_columns
    ].corr()

    fig = px.imshow(
        correlation,
        text_auto=True,
        aspect="auto",
        title="Correlation Between Music Features"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Energy vs Popularity")

    fig = px.scatter(
        filtered_df,
        x="energy",
        y="popularity",
        color="track_genre",
        hover_data=["track_name", "artists"],
        title="Does Energy Affect Song Popularity?"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.subheader("Danceability vs Popularity")

    fig = px.scatter(
        filtered_df,
        x="danceability",
        y="popularity",
        color="track_genre",
        hover_data=["track_name", "artists"],
        title="Danceability and Popularity"
    )

    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.markdown(
    f"""
    <div style="text-align:center; color:{muted}; padding:10px;">
        🎧 Spotify Music Insights |
        Built using Python, Streamlit, Pandas and Plotly
    </div>
    """,
    unsafe_allow_html=True
)
