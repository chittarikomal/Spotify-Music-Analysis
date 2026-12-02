
import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

# ==================================================
# PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Spotify Music Insights",
    page_icon="🎵",
    layout="wide"
)

# ==================================================
# THEME SETTINGS
# ==================================================

if "theme" not in st.session_state:
    st.session_state.theme = "Dark"

theme = st.sidebar.radio(
    "🎨 Choose Appearance",
    ["Dark", "Light"],
    index=0 if st.session_state.theme == "Dark" else 1
)

st.session_state.theme = theme

if theme == "Dark":
    BG = "#0E1117"
    SIDEBAR = "#161B22"
    CARD = "#1E2633"
    INPUT_BG = "#263244"
    TEXT = "#F0F2F6"
    MUTED = "#B8C0CC"
    BORDER = "#394454"
    ACCENT = "#1DB954"
    PLOT_BG = "#1E2633"
    GRID = "#394454"
else:
    BG = "#F5F7FA"
    SIDEBAR = "#FFFFFF"
    CARD = "#FFFFFF"
    INPUT_BG = "#FFFFFF"
    TEXT = "#202938"
    MUTED = "#526071"
    BORDER = "#D5DCE5"
    ACCENT = "#138A43"
    PLOT_BG = "#FFFFFF"
    GRID = "#E1E6ED"

# ==================================================
# GLOBAL CSS
# ==================================================

st.markdown(f"""
<style>

.stApp {{
    background-color: {BG};
    color: {TEXT};
}}

[data-testid="stSidebar"] {{
    background-color: {SIDEBAR};
}}

[data-testid="stSidebar"] * {{
    color: {TEXT} !important;
}}

h1, h2, h3, h4, h5, h6,
p, label, li {{
    color: {TEXT} !important;
}}

.stCaption, small {{
    color: {MUTED} !important;
}}

[data-testid="stMetric"] {{
    background-color: {CARD};
    border: 1px solid {BORDER};
    padding: 18px;
    border-radius: 12px;
}}

[data-testid="stMetricLabel"] {{
    color: {MUTED} !important;
}}

[data-testid="stMetricValue"] {{
    color: {TEXT} !important;
}}

/* File uploader */

[data-testid="stFileUploader"] {{
    background-color: {CARD} !important;
    border: 1px solid {BORDER} !important;
    border-radius: 12px;
    padding: 12px;
}}

[data-testid="stFileUploaderDropzone"] {{
    background-color: {INPUT_BG} !important;
    border: 2px dashed {ACCENT} !important;
    border-radius: 10px;
}}

[data-testid="stFileUploaderDropzone"] * {{
    color: {TEXT} !important;
}}

[data-testid="stFileUploaderDropzone"] button {{
    background-color: {ACCENT} !important;
    color: white !important;
}}

/* Inputs */

.stTextInput input,
.stNumberInput input,
[data-baseweb="select"] > div {{
    background-color: {INPUT_BG} !important;
    color: {TEXT} !important;
    border-color: {BORDER} !important;
}}

input::placeholder {{
    color: {MUTED} !important;
}}

/* Dropdown options */

[data-baseweb="popover"],
[data-baseweb="menu"] {{
    background-color: {CARD} !important;
}}

[data-baseweb="menu"] * {{
    color: {TEXT} !important;
}}

/* Buttons */

.stButton button {{
    background-color: {ACCENT};
    color: white !important;
    border: none;
    border-radius: 8px;
    font-weight: bold;
}}

.stButton button:hover {{
    opacity: 0.85;
}}

/* Tabs */

.stTabs [data-baseweb="tab"] {{
    color: {TEXT} !important;
}}

.stTabs [aria-selected="true"] {{
    color: {ACCENT} !important;
}}

hr {{
    border-color: {BORDER};
}}

</style>
""", unsafe_allow_html=True)

# ==================================================
# CHART STYLING
# ==================================================

def style_chart(fig):

    fig.update_layout(
        paper_bgcolor=PLOT_BG,
        plot_bgcolor=PLOT_BG,
        font=dict(color=TEXT, size=12),
        title_font=dict(color=TEXT, size=18),
        legend=dict(font=dict(color=TEXT)),
        xaxis=dict(
            color=TEXT,
            gridcolor=GRID,
            zerolinecolor=GRID,
            title_font=dict(color=TEXT)
        ),
        yaxis=dict(
            color=TEXT,
            gridcolor=GRID,
            zerolinecolor=GRID,
            title_font=dict(color=TEXT)
        ),
        margin=dict(l=25, r=25, t=55, b=30)
    )

    return fig


# ==================================================
# TABLE STYLING
# ==================================================

def show_table(data, height=400):

    if data.empty:
        st.info("No records available.")
        return

    styled = (
        data.style
        .format(na_rep="-")
        .set_properties(**{
            "background-color": CARD,
            "color": TEXT,
            "border-color": BORDER,
            "text-align": "left"
        })
        .set_table_styles([
            {
                "selector": "th",
                "props": [
                    ("background-color", INPUT_BG),
                    ("color", TEXT),
                    ("border-color", BORDER),
                    ("font-weight", "bold")
                ]
            },
            {
                "selector": "td",
                "props": [
                    ("border-color", BORDER),
                    ("color", TEXT)
                ]
            }
        ])
    )

    st.dataframe(
        styled,
        use_container_width=True,
        height=height,
        hide_index=True
    )


# ==================================================
# HEADER
# ==================================================

st.title("🎵 Spotify Music Insights")

st.markdown(
    "Explore songs, artists, genres, moods and personalized recommendations."
)

st.divider()

# ==================================================
# DATASET UPLOAD
# ==================================================

st.sidebar.header("📂 Upload Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload your Spotify CSV dataset",
    type=["csv"]
)

if uploaded_file is None:

    st.title("Welcome to Spotify Music Insights! 🎧")

    st.info(
        "Upload your Spotify CSV dataset using the sidebar "
        "to explore your music insights."
    )

    st.subheader("Features Available")

    st.write("📊 Dashboard – Explore overall music statistics")
    st.write("🔥 Top Songs – Discover popular songs")
    st.write("🎼 Genre Analysis – Compare music genres")
    st.write("🎤 Artist Analysis – Explore artists")
    st.write("😊 Mood Detection – Understand song moods")
    st.write("🤖 Song Recommendations – Find similar songs")
    st.write("🔍 Search Songs – Search your music dataset")

    st.stop()


# ==================================================
# LOAD DATASET
# ==================================================

try:
    df = pd.read_csv(uploaded_file)
    df.columns = df.columns.str.strip().str.lower()

except Exception as e:
    st.error(f"Unable to read dataset: {e}")
    st.stop()


required_columns = ["track_name", "artists"]

missing = [
    col for col in required_columns
    if col not in df.columns
]

if missing:
    st.error("Missing required columns: " + ", ".join(missing))
    st.stop()


# ==================================================
# DATA CLEANING
# ==================================================

df = df.dropna(
    subset=["track_name", "artists"]
).copy()

for col in df.columns:

    if col not in ["track_name", "artists", "track_genre"]:
        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

if "popularity" not in df.columns:
    df["popularity"] = 0

if "track_genre" not in df.columns:
    df["track_genre"] = "Unknown"

df["track_genre"] = df["track_genre"].fillna("Unknown")

# Keep original dataset for genre analysis.
# Remove duplicate song records for song-based sections.

songs = df.drop_duplicates(
    subset=["track_name", "artists"],
    keep="first"
).copy()

if "duration_ms" in songs.columns:
    songs["duration_minutes"] = songs["duration_ms"] / 60000


# ==================================================
# NAVIGATION
# ==================================================

st.sidebar.divider()
st.sidebar.header("📌 Navigation")

page = st.sidebar.radio(
    "Select a Section",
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

st.sidebar.divider()

st.sidebar.caption(
    f"Unique songs: {len(songs):,}"
)


# ==================================================
# DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("📊 Music Dashboard")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("🎵 Unique Songs", f"{len(songs):,}")
    c2.metric("🎤 Artists", f"{songs['artists'].nunique():,}")
    c3.metric("🎼 Genres", f"{df['track_genre'].nunique():,}")
    c4.metric(
        "⭐ Average Popularity",
        f"{songs['popularity'].mean():.1f}"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Top 10 Popular Songs")

        top = songs.nlargest(10, "popularity")

        fig = px.bar(
            top,
            x="popularity",
            y="track_name",
            orientation="h",
            title="Most Popular Songs"
        )

        fig.update_layout(
            yaxis=dict(autorange="reversed")
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    with right:

        st.subheader("Top 10 Genres")

        genres = (
            df["track_genre"]
            .value_counts()
            .head(10)
            .reset_index()
        )

        genres.columns = ["Genre", "Songs"]

        fig = px.pie(
            genres,
            names="Genre",
            values="Songs",
            title="Songs by Genre"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.subheader("Dataset Preview")

    show_table(songs.head(10))


# ==================================================
# TOP SONGS
# ==================================================

elif page == "Top Songs":

    st.header("🔥 Top Popular Songs")

    limit = st.slider(
        "Number of songs",
        5, 50, 10
    )

    top = songs.nlargest(
        limit,
        "popularity"
    )

    columns = [
        col for col in [
            "track_name",
            "artists",
            "popularity",
            "track_genre"
        ]
        if col in top.columns
    ]

    show_table(top[columns], height=450)

    st.subheader("Popularity Chart")

    fig = px.bar(
        top,
        x="track_name",
        y="popularity",
        title=f"Top {limit} Popular Songs"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )


# ==================================================
# GENRE ANALYSIS
# ==================================================

elif page == "Genre Analysis":

    st.header("🎼 Genre Analysis")

    genre_counts = (
        df["track_genre"]
        .value_counts()
        .reset_index()
    )

    genre_counts.columns = ["Genre", "Song Records"]

    fig = px.bar(
        genre_counts.head(20),
        x="Genre",
        y="Song Records",
        title="Top 20 Genres by Song Records"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    if "popularity" in df.columns:

        genre_popularity = (
            df.groupby("track_genre")["popularity"]
            .mean()
            .sort_values(ascending=False)
            .head(20)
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
            title="Average Popularity by Genre"
        )

        st.plotly_chart(
            style_chart(fig),
            use_container_width=True
        )

    st.subheader("Genre Statistics")

    show_table(genre_counts)


# ==================================================
# ARTIST ANALYSIS
# ==================================================

elif page == "Artist Analysis":

    st.header("🎤 Artist Analysis")

    artist_counts = (
        songs["artists"]
        .value_counts()
        .head(20)
        .reset_index()
    )

    artist_counts.columns = [
        "Artist",
        "Unique Songs"
    ]

    fig = px.bar(
        artist_counts,
        x="Artist",
        y="Unique Songs",
        title="Top 20 Artists"
    )

    st.plotly_chart(
        style_chart(fig),
        use_container_width=True
    )

    st.subheader("Search Artist")

    artist_search = st.text_input(
        "Enter artist name"
    )

    if artist_search:

        result = songs[
            songs["artists"].str.contains(
                artist_search,
                case=False,
                na=False,
                regex=False
            )
        ]

        if not result.empty:

            st.success(
                f"Found {len(result)} unique songs."
            )

            show_table(
                result[
                    ["track_name", "artists", "popularity", "track_genre"]
                ]
            )

        else:
            st.warning("No matching artist found.")


# ==================================================
# MOOD DETECTION
# ==================================================

elif page == "Mood Detection":

    st.header("😊 Music Mood Detection")

    if not {"energy", "valence"}.issubset(songs.columns):

        st.warning(
            "Mood detection requires energy and valence columns."
        )

    else:

        def detect_mood(row):

            energy = row["energy"]
            valence = row["valence"]

            if pd.isna(energy) or pd.isna(valence):
                return "Unknown"

            if energy >= 0.65 and valence >= 0.55:
                return "Happy & Energetic"

            elif energy >= 0.65:
                return "Angry / Intense"

            elif valence >= 0.55:
                return "Relaxed & Positive"

            else:
                return "Sad / Calm"

        songs["mood"] = songs.apply(
            detect_mood,
            axis=1
        )

        mood_counts = (
            songs["mood"]
            .value_counts()
            .reset_index()
        )

        mood_counts.columns = ["Mood", "Songs"]

        left, right = st.columns(2)

        with left:

            fig = px.pie(
                mood_counts,
                names="Mood",
                values="Songs",
                title="Mood Distribution"
            )

            st.plotly_chart(
                style_chart(fig),
                use_container_width=True
            )

        with right:

            st.subheader("Mood Statistics")
            show_table(mood_counts)

        selected = st.selectbox(
            "Choose a mood",
            mood_counts["Mood"].tolist()
        )

        result = songs[
            songs["mood"] == selected
        ]

        st.subheader(f"Songs: {selected}")

        show_table(
            result[
                ["track_name", "artists", "popularity", "mood"]
            ].head(50)
        )


# ==================================================
# SONG RECOMMENDATIONS
# ==================================================

elif page == "Song Recommendations":

    st.header("🤖 Song Recommendations")

    features = [
        "danceability",
        "energy",
        "valence",
        "tempo",
        "acousticness",
        "instrumentalness",
        "liveness",
        "speechiness"
    ]

    available = [
        col for col in features
        if col in songs.columns
    ]

    if len(available) < 2:

        st.warning(
            "At least two audio feature columns are required."
        )

    else:

        rec_data = songs.dropna(
            subset=available
        ).copy()

        if len(rec_data) < 2:

            st.warning(
                "Not enough complete song records for recommendations."
            )

        else:

            options = (
                rec_data["track_name"]
                + " — "
                + rec_data["artists"]
            ).tolist()

            selected = st.selectbox(
                "Choose a song",
                options
            )

            if st.button("🎧 Find Similar Songs"):

                index = options.index(selected)

                scaler = StandardScaler()

                scaled = scaler.fit_transform(
                    rec_data[available]
                )

                model = NearestNeighbors(
                    n_neighbors=min(6, len(rec_data)),
                    metric="euclidean"
                )

                model.fit(scaled)

                distances, indices = model.kneighbors(
                    [scaled[index]]
                )

                recommended = rec_data.iloc[
                    indices[0][1:]
                ]

                st.subheader("Recommended Songs")

                show_table(
                    recommended[
                        [
                            "track_name",
                            "artists",
                            "track_genre",
                            "popularity"
                        ]
                    ]
                )

                st.success(
                    "Recommendations generated using audio features!"
                )


# ==================================================
# SEARCH SONGS
# ==================================================

elif page == "Search Songs":

    st.header("🔍 Search Songs")

    query = st.text_input(
        "Enter song or artist name",
        placeholder="Search here..."
    )

    genre_options = [
        "All Genres"
    ] + sorted(
        songs["track_genre"].dropna().unique().tolist()
    )

    genre = st.selectbox(
        "Filter by genre",
        genre_options
    )

    result = songs.copy()

    if query:

        result = result[
            result["track_name"].str.contains(
                query,
                case=False,
                na=False,
                regex=False
            )
            |
            result["artists"].str.contains(
                query,
                case=False,
                na=False,
                regex=False
            )
        ]

    if genre != "All Genres":

        result = result[
            result["track_genre"] == genre
        ]

    st.write(
        f"### Found {len(result):,} unique songs"
    )

    display_columns = [
        col for col in [
            "track_name",
            "artists",
            "track_genre",
            "popularity",
            "danceability",
            "energy",
            "valence",
            "tempo"
        ]
        if col in result.columns
    ]

    if not result.empty:

        show_table(
            result[display_columns].head(200),
            height=500
        )

    else:

        st.warning("No matching songs found.")


# ==================================================
# FOOTER
# ==================================================

st.divider()

st.markdown(
    f"""
    <div style="text-align:center; color:{MUTED};">
        🎵 Spotify Music Insights |
        Music Data Analysis Project
    </div>
    """,
    unsafe_allow_html=True
)
