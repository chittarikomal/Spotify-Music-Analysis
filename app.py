
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import NearestNeighbors

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="Spotify Music Insights",
    page_icon="🎵",
    layout="wide"
)

# =====================================================
# THEME SETTINGS
# =====================================================

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

st.sidebar.title("🎧 Spotify Music Insights")

theme = st.sidebar.radio(
    "Choose Appearance",
    ["Dark", "Light"],
    index=0 if st.session_state.theme == "Dark" else 1,
    horizontal=True
)

st.session_state.theme = theme

if theme == "Dark":
    BG = "#101010"
    SIDEBAR = "#181818"
    CARD = "#202020"
    TEXT = "#FFFFFF"
    MUTED = "#BBBBBB"
    BORDER = "#383838"
    GREEN = "#1DB954"
    INPUT = "#252525"
    PLOT = "#101010"
    GRID = "#444444"
else:
    BG = "#F5F7F5"
    SIDEBAR = "#FFFFFF"
    CARD = "#FFFFFF"
    TEXT = "#202020"
    MUTED = "#666666"
    BORDER = "#DDDDDD"
    GREEN = "#168B43"
    INPUT = "#FFFFFF"
    PLOT = "#FFFFFF"
    GRID = "#E5E5E5"

# =====================================================
# GLOBAL CSS - ALL SECTIONS
# =====================================================

st.markdown(f"""
<style>

/* Main application */
.stApp {{
    background-color: {BG} !important;
    color: {TEXT} !important;
}}

/* Main content area */
[data-testid="stAppViewContainer"],
[data-testid="stMain"],
[data-testid="stMainBlockContainer"] {{
    background-color: {BG} !important;
    color: {TEXT} !important;
}}

/* General text */
.stApp p,
.stApp label,
.stApp span,
.stApp li,
.stApp small,
.stApp .stMarkdown,
.stApp [data-testid="stCaptionContainer"] {{
    color: {TEXT} !important;
}}

/* All headings */
.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6 {{
    color: {GREEN} !important;
}}

/* Sidebar */
[data-testid="stSidebar"] {{
    background-color: {SIDEBAR} !important;
}}

[data-testid="stSidebar"] * {{
    color: {TEXT} !important;
}}

/* Sidebar divider */
[data-testid="stSidebar"] hr {{
    border-color: {BORDER} !important;
}}

/* Metric cards */
[data-testid="stMetric"] {{
    background-color: {CARD} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 12px;
    padding: 18px;
}}

[data-testid="stMetricLabel"],
[data-testid="stMetricLabel"] p {{
    color: {MUTED} !important;
}}

[data-testid="stMetricValue"],
[data-testid="stMetricValue"] div {{
    color: {GREEN} !important;
}}

/* Buttons */
.stButton button {{
    background-color: {GREEN} !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px;
    font-weight: bold;
}}

.stButton button p {{
    color: #FFFFFF !important;
}}

.stButton button:hover {{
    opacity: 0.85;
}}

/* Text input */
.stTextInput input,
.stNumberInput input,
.stTextArea textarea {{
    background-color: {INPUT} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER} !important;
}}

/* Input placeholders */
.stTextInput input::placeholder,
.stTextArea textarea::placeholder {{
    color: {MUTED} !important;
}}

/* Select boxes */
[data-baseweb="select"] > div {{
    background-color: {INPUT} !important;
    color: {TEXT} !important;
    border-color: {BORDER} !important;
}}

[data-baseweb="select"] input {{
    color: {TEXT} !important;
}}

/* Dropdown menus */
[data-baseweb="popover"],
[data-baseweb="menu"],
[data-baseweb="list"] {{
    background-color: {CARD} !important;
}}

[data-baseweb="popover"] * {{
    color: {TEXT} !important;
}}

/* Radio buttons */
.stRadio label,
.stCheckbox label {{
    color: {TEXT} !important;
}}

/* Slider */
[data-testid="stSlider"] {{
    color: {GREEN} !important;
}}

/* File uploader */
[data-testid="stFileUploader"] {{
    background-color: {CARD} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 10px;
}}

[data-testid="stFileUploader"] * {{
    color: {TEXT} !important;
}}

/* Dataframes and tables */
[data-testid="stDataFrame"],
[data-testid="stTable"] {{
    background-color: {CARD} !important;
    color: {TEXT} !important;
    border: 1px solid {BORDER} !important;
}}

/* Expanders */
[data-testid="stExpander"] {{
    background-color: {CARD} !important;
    border: 1px solid {BORDER} !important;
}}

[data-testid="stExpander"] summary {{
    color: {TEXT} !important;
}}

/* Alerts */
[data-testid="stAlert"] {{
    border-radius: 10px;
}}

/* Horizontal lines */
hr {{
    border-color: {BORDER} !important;
}}

/* Links */
a {{
    color: {GREEN} !important;
}}

/* Footer */
.footer {{
    text-align: center;
    padding: 20px;
    color: {MUTED};
}}

.footer h3 {{
    color: {GREEN} !important;
}}

</style>
""", unsafe_allow_html=True)

# =====================================================
# PLOTLY THEME HELPER
# =====================================================

def style_chart(fig):

    fig.update_layout(
        paper_bgcolor=PLOT,
        plot_bgcolor=PLOT,
        font=dict(
            color=TEXT,
            size=13
        ),
        title_font=dict(
            color=GREEN,
            size=20
        ),
        legend=dict(
            font=dict(color=TEXT)
        ),
        xaxis=dict(
            color=TEXT,
            gridcolor=GRID,
            zerolinecolor=GRID
        ),
        yaxis=dict(
            color=TEXT,
            gridcolor=GRID,
            zerolinecolor=GRID
        ),
        margin=dict(
            l=20,
            r=20,
            t=60,
            b=30
        )
    )

    return fig

# =====================================================
# HEADER
# =====================================================

st.title("🎵 Spotify Music Insights")

st.markdown(
    "### Explore songs, artists, genres and music moods."
)

st.write(
    "An interactive music analysis platform using the Spotify Tracks Dataset."
)

# =====================================================
# DATA UPLOAD
# =====================================================

st.sidebar.markdown("---")
st.sidebar.subheader("📂 Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload Spotify CSV Dataset",
    type=["csv"]
)

if uploaded_file is None:

    st.info(
        "Please upload your Spotify Tracks CSV dataset using the sidebar."
    )

    st.markdown("### Dataset Information")

    st.write("Your dataset should contain columns such as:")

    st.markdown("""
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

# =====================================================
# LOAD DATA
# =====================================================

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

try:
    df = load_data(uploaded_file)
except Exception as e:
    st.error(f"Unable to read the CSV file: {e}")
    st.stop()

if df.empty:
    st.error("The uploaded dataset is empty.")
    st.stop()

# =====================================================
# DATA CLEANING
# =====================================================

df.columns = df.columns.str.strip().str.lower()

required_columns = ["track_name", "artists"]

missing_columns = [
    col for col in required_columns
    if col not in df.columns
]

if missing_columns:
    st.error(
        "Missing required columns: "
        + ", ".join(missing_columns)
    )
    st.stop()

df = df.drop_duplicates().copy()

numeric_columns = [
    "popularity",
    "danceability",
    "energy",
    "valence",
    "tempo",
    "duration_ms",
    "acousticness",
    "instrumentalness",
    "speechiness",
    "liveness",
    "loudness"
]

for col in numeric_columns:
    if col in df.columns:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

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
        median_value = df[col].median()
        if pd.isna(median_value):
            median_value = 0
        df[col] = df[col].fillna(median_value)

df["duration_min"] = df["duration_ms"] / 60000

df["track_name"] = df["track_name"].fillna("Unknown")
df["artists"] = df["artists"].fillna("Unknown")

# =====================================================
# MOOD DETECTION
# =====================================================

if "energy" not in df.columns:
    df["energy"] = 0

if "valence" not in df.columns:
    df["valence"] = 0

def detect_mood(row):

    energy = row["energy"]
    valence = row["valence"]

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

df["mood"] = df.apply(detect_mood, axis=1)

# =====================================================
# SIDEBAR NAVIGATION
# =====================================================

st.sidebar.markdown("---")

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

st.sidebar.write(
    f"🎵 Total Records: {len(df):,}"
)

# =====================================================
# 1. DASHBOARD
# =====================================================

if page == "Dashboard":

    st.header("📊 Music Dashboard")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Songs", f"{len(df):,}")
    col2.metric("Total Artists", f"{df['artists'].nunique():,}")
    col3.metric("Total Genres", f"{df['track_genre'].nunique():,}")
    col4.metric("Average Popularity", f"{df['popularity'].mean():.1f}")

    st.markdown("---")

    left, right = st.columns(2)

    with left:

        st.subheader("🔥 Top 10 Popular Songs")

        top_songs = df.nlargest(10, "popularity")

        fig = px.bar(
            top_songs,
            x="popularity",
            y="track_name",
            orientation="h",
            color="popularity",
            title="Most Popular Songs",
            color_continuous_scale=["#146B36", "#1DB954"]
        )

        fig.update_layout(
            yaxis={"categoryorder": "total ascending"}
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with right:

        st.subheader("🎼 Top 10 Genres")

        genre_counts = df["track_genre"].value_counts().head(10)

        fig = px.pie(
            values=genre_counts.values,
            names=genre_counts.index,
            title="Songs by Genre",
            hole=0.4
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.subheader("🎧 Audio Features Distribution")

    available_features = [
        col for col in [
            "danceability",
            "energy",
            "valence",
            "acousticness"
        ]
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

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

# =====================================================
# 2. TOP SONGS
# =====================================================

elif page == "Top Songs":

    st.header("🔥 Most Popular Songs")

    limit = st.slider(
        "Number of songs to display",
        5,
        50,
        10
    )

    top_songs = df.nlargest(limit, "popularity")

    st.dataframe(
        top_songs[
            [
                "track_name",
                "artists",
                "track_genre",
                "popularity",
                "duration_min"
            ]
        ].reset_index(drop=True),
        use_container_width=True,
        hide_index=True
    )

    fig = px.bar(
        top_songs,
        x="popularity",
        y="track_name",
        orientation="h",
        color="popularity",
        title="Top Songs by Popularity",
        color_continuous_scale=["#146B36", "#1DB954"]
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

# =====================================================
# 3. GENRE ANALYSIS
# =====================================================

elif page == "Genre Analysis":

    st.header("🎼 Genre Analysis")

    genre_counts = (
        df["track_genre"]
        .value_counts()
        .reset_index()
    )

    genre_counts.columns = ["Genre", "Number of Songs"]

    st.subheader("Songs in Each Genre")

    fig = px.bar(
        genre_counts.head(20),
        x="Genre",
        y="Number of Songs",
        color="Number of Songs",
        title="Top 20 Genres",
        color_continuous_scale=["#146B36", "#1DB954"]
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.subheader("Genre Popularity")

    genre_popularity = (
        df.groupby("track_genre")["popularity"]
        .mean()
        .sort_values(ascending=False)
        .head(15)
        .reset_index()
    )

    genre_popularity.columns = [
        "Genre",
        "Average Popularity"
    ]

    fig = px.bar(
        genre_popularity,
        x="Genre",
        y="Average Popularity",
        color="Average Popularity",
        title="Most Popular Genres",
        color_continuous_scale=["#146B36", "#1DB954"]
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.subheader("Explore a Genre")

    genres = sorted(df["track_genre"].dropna().unique())

    selected_genre = st.selectbox(
        "Choose Genre",
        genres
    )

    genre_songs = df[
        df["track_genre"] == selected_genre
    ]

    st.write(
        f"Total songs in {selected_genre}: {len(genre_songs)}"
    )

    st.dataframe(
        genre_songs[
            ["track_name", "artists", "popularity"]
        ].sort_values(
            "popularity",
            ascending=False
        ).head(20),
        use_container_width=True,
        hide_index=True
    )

# =====================================================
# 4. ARTIST ANALYSIS
# =====================================================

elif page == "Artist Analysis":

    st.header("🎤 Artist Analysis")

    artist_data = df.copy()

    artist_data["artist_list"] = (
        artist_data["artists"].str.split(r";|,")
    )

    artist_data = artist_data.explode("artist_list")

    artist_data["artist_list"] = (
        artist_data["artist_list"].str.strip()
    )

    artist_counts = (
        artist_data["artist_list"]
        .value_counts()
        .head(15)
    )

    st.subheader("Top 15 Artists by Number of Songs")

    fig = px.bar(
        x=artist_counts.values,
        y=artist_counts.index,
        orientation="h",
        labels={
            "x": "Number of Songs",
            "y": "Artist"
        },
        title="Artists with Most Songs",
        color=artist_counts.values,
        color_continuous_scale=["#146B36", "#1DB954"]
    )

    fig.update_layout(
        yaxis={"categoryorder": "total ascending"}
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.subheader("Explore an Artist")

    artists = sorted(
        artist_data["artist_list"].dropna().unique()
    )

    selected_artist = st.selectbox(
        "Select Artist",
        artists
    )

    selected_songs = artist_data[
        artist_data["artist_list"] == selected_artist
    ]

    st.write(
        f"Songs by {selected_artist}: {len(selected_songs)}"
    )

    st.dataframe(
        selected_songs[
            [
                "track_name",
                "artist_list",
                "popularity",
                "track_genre"
            ]
        ].head(30),
        use_container_width=True,
        hide_index=True
    )

# =====================================================
# 5. MOOD DETECTION
# =====================================================

elif page == "Mood Detection":

    st.header("😊 Music Mood Detection")

    st.write(
        "Songs are grouped into moods using their energy and valence values."
    )

    mood_counts = (
        df["mood"].value_counts().reset_index()
    )

    mood_counts.columns = [
        "Mood",
        "Number of Songs"
    ]

    fig = px.pie(
        mood_counts,
        names="Mood",
        values="Number of Songs",
        title="Music Mood Distribution",
        hole=0.4
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    selected_mood = st.selectbox(
        "Choose a Mood",
        sorted(df["mood"].unique())
    )

    mood_songs = df[
        df["mood"] == selected_mood
    ]

    st.subheader(
        f"Songs with Mood: {selected_mood}"
    )

    st.dataframe(
        mood_songs[
            [
                "track_name",
                "artists",
                "popularity",
                "energy",
                "valence"
            ]
        ].head(30),
        use_container_width=True,
        hide_index=True
    )

# =====================================================
# 6. SONG RECOMMENDATIONS
# =====================================================

elif page == "Song Recommendations":

    st.header("✨ Song Recommendation System")

    st.write(
        "Find songs with similar audio characteristics using "
        "a machine learning nearest-neighbors model."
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
        col for col in features
        if col in df.columns
    ]

    if len(available_features) < 2:

        st.warning(
            "Not enough audio feature columns are available."
        )

    elif len(df) < 2:

        st.warning(
            "At least two songs are required."
        )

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
            recommendation_df["track_name"].astype(str)
            + " — "
            + recommendation_df["artists"].astype(str)
        )

        selected_song = st.selectbox(
            "Choose a Song",
            song_options.tolist()
        )

        selected_index = song_options.tolist().index(
            selected_song
        )

        if st.button("Get Recommendations"):

            distances, indices = model.kneighbors(
                [scaled_features[selected_index]]
            )

            recommended_indices = [
                i for i in indices[0]
                if i != selected_index
            ]

            recommendations = recommendation_df.iloc[
                recommended_indices
            ].copy()

            st.subheader("🎵 Recommended Songs")

            st.dataframe(
                recommendations[
                    [
                        "track_name",
                        "artists",
                        "track_genre",
                        "popularity"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

# =====================================================
# 7. SEARCH SONGS
# =====================================================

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

        st.write(
            f"Found {len(results)} matching songs."
        )

        if not results.empty:

            st.dataframe(
                results[
                    [
                        "track_name",
                        "artists",
                        "track_genre",
                        "popularity"
                    ]
                ].head(100),
                use_container_width=True,
                hide_index=True
            )

        else:

            st.warning("No matching songs found.")

# =====================================================
# FOOTER
# =====================================================

st.markdown("---")

st.markdown(f"""
<div class="footer">
    <h3>🎵 Spotify Music Insights</h3>
    <p>Built using Python | Streamlit | Pandas | Plotly | Scikit-learn</p>
    <p>Music Data Analysis and Recommendation Platform</p>
</div>
""", unsafe_allow_html=True)
