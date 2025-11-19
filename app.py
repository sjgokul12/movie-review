import streamlit as st
import pandas as pd
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler
import json

st.set_page_config(
    page_title="CineAI - Movie Recommender",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="collapsed"
)

@st.cache_data
def load_data():
    df = pd.read_csv('movies_dataset.csv')
    return df

@st.cache_resource
def build_recommendation_model(df):
    df['combined_features'] = (
        df['genres'].fillna('') + ' ' + 
        df['description'].fillna('') + ' ' + 
        df['director'].fillna('') + ' ' + 
        df['cast'].fillna('')
    )
    
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(df['combined_features'])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    return cosine_sim

@st.cache_resource
def initialize_rating_matrix(df):
    num_movies = len(df)
    synthetic_users = 30
    
    rating_matrix = np.zeros((synthetic_users, num_movies))
    
    np.random.seed(42)
    all_genres = list(set([g.strip() for genres in df['genres'].dropna() for g in genres.split('|')]))
    
    for user_id in range(synthetic_users):
        preferred_genres = np.random.choice(all_genres, size=min(3, len(all_genres)), replace=False)
        genre_set = set(preferred_genres)
        
        for idx, row in df.iterrows():
            movie_genres = set([g.strip() for g in row['genres'].split('|')])
            genre_match = len(movie_genres.intersection(genre_set))
            
            base_rating = row['rating']
            if genre_match > 0:
                rating = min(10, base_rating + genre_match * 0.5 + np.random.normal(0, 0.5))
            else:
                rating = max(1, base_rating - 1.5 + np.random.normal(0, 0.5))
            
            if np.random.random() > 0.3:
                rating_matrix[user_id, idx] = np.clip(rating, 1, 10)
    
    return rating_matrix

def get_recommendations(title, df, cosine_sim, top_n=10):
    try:
        idx = df[df['title'].str.lower() == title.lower()].index[0]
        sim_scores = list(enumerate(cosine_sim[idx]))
        sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
        sim_scores = sim_scores[1:top_n+1]
        movie_indices = [i[0] for i in sim_scores]
        return df.iloc[movie_indices]
    except:
        return pd.DataFrame()

def get_collaborative_recommendations(user_ratings, df, base_rating_matrix, top_n=10):
    if len(user_ratings) == 0:
        return df.nlargest(top_n, 'rating')
    
    rated_movies = list(user_ratings.keys())
    
    if len(rated_movies) == 0:
        return df.nlargest(top_n, 'rating')
    
    num_movies = len(df)
    
    rating_matrix = base_rating_matrix.copy()
    user_row = np.zeros(num_movies)
    
    for movie, rating in user_ratings.items():
        idx_list = df[df['title'] == movie].index
        if len(idx_list) > 0:
            user_row[idx_list[0]] = rating
    
    rating_matrix = np.vstack([rating_matrix, user_row])
    
    rated_movie_indices = [df[df['title'] == movie].index[0] for movie in rated_movies if len(df[df['title'] == movie].index) > 0]
    
    if len(rated_movie_indices) == 0:
        return df.nlargest(top_n, 'rating')
    
    num_movies = rating_matrix.shape[1]
    item_similarities = np.zeros((num_movies, num_movies))
    
    for i in range(num_movies):
        for j in range(i, num_movies):
            vec_i = rating_matrix[:, i]
            vec_j = rating_matrix[:, j]
            
            mask_i = vec_i > 0
            mask_j = vec_j > 0
            common_mask = mask_i & mask_j
            
            if common_mask.sum() < 2:
                continue
            
            common_i = vec_i[common_mask]
            common_j = vec_j[common_mask]
            
            mean_i = common_i.mean()
            mean_j = common_j.mean()
            
            centered_i = common_i - mean_i
            centered_j = common_j - mean_j
            
            norm_i = np.linalg.norm(centered_i)
            norm_j = np.linalg.norm(centered_j)
            
            if norm_i > 0 and norm_j > 0:
                sim = np.dot(centered_i, centered_j) / (norm_i * norm_j)
                item_similarities[i, j] = sim
                item_similarities[j, i] = sim
    
    predicted_ratings = np.zeros(num_movies)
    user_mean = user_row[user_row > 0].mean() if (user_row > 0).any() else 5.0
    
    for movie_idx in range(num_movies):
        if movie_idx in rated_movie_indices:
            predicted_ratings[movie_idx] = user_row[movie_idx]
            continue
        
        similarities = item_similarities[movie_idx, rated_movie_indices]
        user_movie_ratings = user_row[rated_movie_indices]
        
        valid_mask = similarities > 0
        
        if valid_mask.sum() == 0:
            predicted_ratings[movie_idx] = df.iloc[movie_idx]['rating']
            continue
        
        valid_sims = similarities[valid_mask]
        valid_ratings = user_movie_ratings[valid_mask]
        
        weighted_sum = np.dot(valid_sims, valid_ratings - user_mean)
        sim_sum = valid_sims.sum()
        
        if sim_sum > 0:
            predicted_ratings[movie_idx] = user_mean + (weighted_sum / sim_sum)
        else:
            predicted_ratings[movie_idx] = df.iloc[movie_idx]['rating']
    
    unrated_mask = ~df['title'].isin(rated_movies)
    unrated_indices = df[unrated_mask].index.tolist()
    
    recommendations_df = df.loc[unrated_indices].copy()
    recommendations_df['recommendation_score'] = predicted_ratings[unrated_indices]
    recommendations_df = recommendations_df.nlargest(top_n, 'recommendation_score')
    
    return recommendations_df.drop(columns=['recommendation_score'])

def inject_custom_css():
    st.markdown("""
    <style>
        @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;500;600;700&display=swap');
        
        * {
            font-family: 'Poppins', sans-serif;
        }
        
        [data-testid="stAppViewContainer"] {
            background: linear-gradient(135deg, #0a0e27 0%, #1a1d3a 50%, #0f1420 100%);
        }
        
        [data-testid="stHeader"] {
            background: rgba(10, 14, 39, 0.95);
            backdrop-filter: blur(10px);
        }
        
        .main-header {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            padding: 2rem;
            border-radius: 20px;
            text-align: center;
            margin-bottom: 2rem;
            box-shadow: 0 10px 40px rgba(102, 126, 234, 0.3);
        }
        
        .main-header h1 {
            color: white;
            font-size: 3.5rem;
            font-weight: 700;
            margin: 0;
            text-shadow: 2px 2px 10px rgba(0,0,0,0.3);
        }
        
        .main-header p {
            color: rgba(255,255,255,0.9);
            font-size: 1.2rem;
            margin-top: 0.5rem;
        }
        
        .nav-container {
            background: rgba(20, 24, 45, 0.8);
            backdrop-filter: blur(10px);
            padding: 1rem;
            border-radius: 15px;
            margin-bottom: 2rem;
            box-shadow: 0 5px 20px rgba(0,0,0,0.3);
        }
        
        .stButton button {
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            border: none;
            border-radius: 10px;
            padding: 0.75rem 2rem;
            font-weight: 600;
            font-size: 1rem;
            transition: all 0.3s ease;
            box-shadow: 0 4px 15px rgba(102, 126, 234, 0.4);
        }
        
        .stButton button:hover {
            transform: translateY(-2px);
            box-shadow: 0 6px 25px rgba(102, 126, 234, 0.6);
        }
        
        .movie-card {
            background: linear-gradient(145deg, rgba(30, 35, 60, 0.9), rgba(20, 24, 45, 0.9));
            border-radius: 20px;
            padding: 1.5rem;
            margin: 1rem 0;
            box-shadow: 0 10px 30px rgba(0,0,0,0.5);
            border: 1px solid rgba(102, 126, 234, 0.2);
            transition: all 0.3s ease;
        }
        
        .movie-card:hover {
            transform: translateY(-5px);
            box-shadow: 0 15px 40px rgba(102, 126, 234, 0.4);
            border-color: rgba(102, 126, 234, 0.5);
        }
        
        .movie-title {
            color: #ffffff;
            font-size: 1.5rem;
            font-weight: 600;
            margin-bottom: 0.5rem;
        }
        
        .movie-meta {
            color: #a0aec0;
            font-size: 0.9rem;
            margin-bottom: 0.5rem;
        }
        
        .movie-rating {
            display: inline-block;
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 0.3rem 0.8rem;
            border-radius: 20px;
            font-weight: 600;
            font-size: 0.9rem;
        }
        
        .movie-genre {
            display: inline-block;
            background: rgba(102, 126, 234, 0.3);
            color: #a8b5ff;
            padding: 0.3rem 0.8rem;
            border-radius: 15px;
            margin: 0.2rem;
            font-size: 0.85rem;
        }
        
        .stat-card {
            background: linear-gradient(145deg, rgba(102, 126, 234, 0.2), rgba(118, 75, 162, 0.2));
            border-radius: 15px;
            padding: 1.5rem;
            text-align: center;
            border: 1px solid rgba(102, 126, 234, 0.3);
        }
        
        .stat-number {
            color: #667eea;
            font-size: 2.5rem;
            font-weight: 700;
        }
        
        .stat-label {
            color: #a0aec0;
            font-size: 1rem;
            margin-top: 0.5rem;
        }
        
        .stSelectbox, .stMultiSelect, .stTextInput {
            color: white;
        }
        
        .stSelectbox > div > div {
            background: rgba(30, 35, 60, 0.8);
            color: white;
            border-radius: 10px;
        }
        
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0a0e27 0%, #1a1d3a 100%);
        }
        
        h1, h2, h3 {
            color: #ffffff;
        }
        
        p {
            color: #cbd5e0;
        }
        
        .hero-section {
            background: linear-gradient(135deg, rgba(102, 126, 234, 0.1) 0%, rgba(118, 75, 162, 0.1) 100%);
            border-radius: 20px;
            padding: 3rem;
            margin: 2rem 0;
            text-align: center;
            border: 1px solid rgba(102, 126, 234, 0.2);
        }
        
        .feature-box {
            background: rgba(30, 35, 60, 0.5);
            border-radius: 15px;
            padding: 2rem;
            margin: 1rem 0;
            border-left: 4px solid #667eea;
        }
        
        .dark-mode-toggle {
            position: fixed;
            top: 1rem;
            right: 1rem;
            z-index: 999;
        }
        
        .recommendation-badge {
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
            color: white;
            padding: 0.5rem 1rem;
            border-radius: 20px;
            font-weight: 600;
            display: inline-block;
            margin: 0.5rem 0;
        }
    </style>
    """, unsafe_allow_html=True)

def render_navbar():
    st.markdown("""
    <div class="main-header">
        <h1>🎬 CineAI</h1>
        <p>Your AI-Powered Movie Recommendation System</p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4, col5 = st.columns(5)
    
    with col1:
        if st.button("🏠 Home", use_container_width=True):
            st.session_state.page = "home"
    with col2:
        if st.button("🎥 Browse Movies", use_container_width=True):
            st.session_state.page = "browse"
    with col3:
        if st.button("✨ Get Recommendations", use_container_width=True):
            st.session_state.page = "recommend"
    with col4:
        if st.button("📊 Analytics", use_container_width=True):
            st.session_state.page = "analytics"
    with col5:
        if st.button("ℹ️ About", use_container_width=True):
            st.session_state.page = "about"

def render_movie_card(movie):
    st.markdown(f"""
    <div class="movie-card">
        <div class="movie-title">{movie['title']}</div>
        <div class="movie-meta">
            <span class="movie-rating">⭐ {movie['rating']}</span>
            {' '.join([f'<span class="movie-genre">{genre.strip()}</span>' for genre in movie['genres'].split('|')])}
        </div>
        <div class="movie-meta">
            🎬 {movie['director']} | 📅 {movie['year']} | ⏱️ {movie['duration']} min | 🌐 {movie['language']}
        </div>
        <p style="color: #cbd5e0; margin-top: 1rem;">{movie['description']}</p>
        <div class="movie-meta" style="margin-top: 1rem;">
            👥 Cast: {movie['cast']}
        </div>
    </div>
    """, unsafe_allow_html=True)

def home_page(df):
    st.markdown("""
    <div class="hero-section">
        <h2 style="font-size: 2.5rem; margin-bottom: 1rem;">🎯 Discover Your Next Favorite Movie</h2>
        <p style="font-size: 1.2rem; color: #a0aec0;">
            Powered by advanced AI & Machine Learning algorithms to bring you personalized movie recommendations
        </p>
    </div>
    """, unsafe_allow_html=True)
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{len(df)}</div>
            <div class="stat-label">Movies</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{len(df['genres'].str.split('|').explode().unique())}</div>
            <div class="stat-label">Genres</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{df['rating'].mean():.1f}</div>
            <div class="stat-label">Avg Rating</div>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        st.markdown(f"""
        <div class="stat-card">
            <div class="stat-number">{len(df['director'].unique())}</div>
            <div class="stat-label">Directors</div>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("### 🔥 Featured Movies")
    
    featured = df.nlargest(6, 'rating')
    
    cols = st.columns(3)
    for idx, (_, movie) in enumerate(featured.iterrows()):
        with cols[idx % 3]:
            render_movie_card(movie)
    
    st.markdown("""
    <div class="feature-box">
        <h3>🤖 How Our AI Works</h3>
        <p>CineAI uses advanced machine learning algorithms including:</p>
        <ul style="color: #cbd5e0;">
            <li><strong>Content-Based Filtering:</strong> Analyzes movie features like genres, directors, cast, and descriptions</li>
            <li><strong>TF-IDF Vectorization:</strong> Converts movie attributes into numerical representations</li>
            <li><strong>Cosine Similarity:</strong> Finds movies with similar characteristics</li>
            <li><strong>Collaborative Filtering:</strong> Learns from user ratings to provide personalized recommendations</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)

def browse_page(df):
    st.markdown("## 🎥 Browse Movies")
    
    col1, col2, col3 = st.columns([2, 2, 1])
    
    with col1:
        search = st.text_input("🔍 Search movies", placeholder="Enter movie title...")
    
    with col2:
        all_genres = sorted(list(set([genre.strip() for genres in df['genres'].dropna() for genre in genres.split('|')])))
        selected_genres = st.multiselect("🎭 Filter by Genre", all_genres)
    
    with col3:
        sort_by = st.selectbox("📊 Sort by", ["Rating", "Year", "Title"])
    
    filtered_df = df.copy()
    
    if search:
        filtered_df = filtered_df[filtered_df['title'].str.contains(search, case=False, na=False) | 
                                   filtered_df['description'].str.contains(search, case=False, na=False)]
    
    if selected_genres:
        filtered_df = filtered_df[filtered_df['genres'].apply(
            lambda x: any(genre in x for genre in selected_genres) if pd.notna(x) else False
        )]
    
    if sort_by == "Rating":
        filtered_df = filtered_df.sort_values('rating', ascending=False)
    elif sort_by == "Year":
        filtered_df = filtered_df.sort_values('year', ascending=False)
    else:
        filtered_df = filtered_df.sort_values('title')
    
    st.markdown(f"### Found {len(filtered_df)} movies")
    
    if len(filtered_df) > 0:
        cols = st.columns(2)
        for idx, (_, movie) in enumerate(filtered_df.iterrows()):
            with cols[idx % 2]:
                render_movie_card(movie)
    else:
        st.info("No movies found. Try adjusting your filters.")

def recommend_page(df, cosine_sim, rating_matrix):
    st.markdown("## ✨ Get AI-Powered Recommendations")
    
    tab1, tab2 = st.tabs(["🎯 Similar Movies", "👤 Personalized Recommendations"])
    
    with tab1:
        st.markdown("""
        <div class="feature-box">
            <h3>Find Similar Movies</h3>
            <p>Our AI analyzes movie features to find films with similar characteristics</p>
        </div>
        """, unsafe_allow_html=True)
        
        selected_movie = st.selectbox(
            "Select a movie you like:",
            options=df['title'].sort_values().tolist(),
            key="similar_movie"
        )
        
        num_recommendations = st.slider("Number of recommendations", 5, 20, 10)
        
        if st.button("🎬 Get Similar Movies", key="similar_btn"):
            recommendations = get_recommendations(selected_movie, df, cosine_sim, num_recommendations)
            
            if len(recommendations) > 0:
                st.markdown(f"""
                <div class="recommendation-badge">
                    🎯 Top {len(recommendations)} movies similar to "{selected_movie}"
                </div>
                """, unsafe_allow_html=True)
                
                cols = st.columns(2)
                for idx, (_, movie) in enumerate(recommendations.iterrows()):
                    with cols[idx % 2]:
                        render_movie_card(movie)
            else:
                st.error("Could not find recommendations. Please try another movie.")
    
    with tab2:
        st.markdown("""
        <div class="feature-box">
            <h3>Personalized Recommendations</h3>
            <p>Rate movies you've watched to get personalized AI recommendations</p>
        </div>
        """, unsafe_allow_html=True)
        
        if 'user_ratings' not in st.session_state:
            st.session_state.user_ratings = {}
        
        col1, col2 = st.columns([2, 1])
        
        with col1:
            movie_to_rate = st.selectbox(
                "Select a movie to rate:",
                options=df['title'].sort_values().tolist(),
                key="rate_movie"
            )
        
        with col2:
            rating = st.slider("Your rating", 1.0, 10.0, 5.0, 0.5, key="rating_slider")
        
        if st.button("⭐ Add Rating"):
            st.session_state.user_ratings[movie_to_rate] = rating
            st.success(f"Added rating {rating} for '{movie_to_rate}'")
        
        if len(st.session_state.user_ratings) > 0:
            st.markdown(f"### Your Ratings ({len(st.session_state.user_ratings)} movies)")
            
            cols = st.columns(3)
            for idx, (movie, rating) in enumerate(st.session_state.user_ratings.items()):
                with cols[idx % 3]:
                    st.markdown(f"""
                    <div class="movie-card" style="padding: 1rem;">
                        <strong>{movie}</strong><br>
                        <span class="movie-rating">⭐ {rating}</span>
                    </div>
                    """, unsafe_allow_html=True)
            
            if st.button("🗑️ Clear All Ratings"):
                st.session_state.user_ratings = {}
                st.rerun()
            
            st.markdown("---")
            
            num_recommendations = st.slider("Number of recommendations", 5, 20, 10, key="collab_slider")
            
            if st.button("🎯 Get Personalized Recommendations", key="collab_btn"):
                recommendations = get_collaborative_recommendations(
                    st.session_state.user_ratings, df, rating_matrix, num_recommendations
                )
                
                st.markdown(f"""
                <div class="recommendation-badge">
                    ✨ Your Personalized Recommendations
                </div>
                """, unsafe_allow_html=True)
                
                cols = st.columns(2)
                for idx, (_, movie) in enumerate(recommendations.iterrows()):
                    with cols[idx % 2]:
                        render_movie_card(movie)
        else:
            st.info("👆 Start by rating some movies to get personalized recommendations!")

def analytics_page(df):
    st.markdown("## 📊 Movie Analytics & Insights")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("### 🎭 Genre Distribution")
        genre_counts = df['genres'].str.split('|').explode().value_counts()
        st.bar_chart(genre_counts.head(10))
    
    with col2:
        st.markdown("### ⭐ Rating Distribution")
        rating_bins = pd.cut(df['rating'], bins=[0, 6, 7, 8, 9, 10], labels=['<6', '6-7', '7-8', '8-9', '9-10'])
        st.bar_chart(rating_bins.value_counts().sort_index())
    
    col3, col4 = st.columns(2)
    
    with col3:
        st.markdown("### 📅 Movies by Year")
        year_counts = df['year'].value_counts().sort_index()
        st.line_chart(year_counts)
    
    with col4:
        st.markdown("### 🎬 Top Directors")
        director_counts = df['director'].str.split('|').explode().value_counts()
        st.bar_chart(director_counts.head(10))
    
    st.markdown("### 🏆 Top Rated Movies")
    top_movies = df.nlargest(10, 'rating')[['title', 'rating', 'year', 'genres']]
    
    for _, movie in top_movies.iterrows():
        st.markdown(f"""
        <div class="movie-card" style="padding: 1rem; margin: 0.5rem 0;">
            <strong>{movie['title']}</strong> ({movie['year']}) - 
            <span class="movie-rating">⭐ {movie['rating']}</span>
            <br><small style="color: #a0aec0;">{movie['genres']}</small>
        </div>
        """, unsafe_allow_html=True)

def about_page():
    st.markdown("## ℹ️ About CineAI")
    
    st.markdown("""
    <div class="hero-section">
        <h2>🎬 Welcome to CineAI</h2>
        <p>Your intelligent movie recommendation companion powered by cutting-edge AI technology</p>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="feature-box">
        <h3>🤖 Technology Stack</h3>
        <ul style="color: #cbd5e0;">
            <li><strong>Frontend:</strong> Streamlit with custom CSS for responsive design</li>
            <li><strong>Machine Learning:</strong> Scikit-learn for recommendation algorithms</li>
            <li><strong>Data Processing:</strong> Pandas & NumPy for efficient data handling</li>
            <li><strong>Algorithms:</strong> TF-IDF, Cosine Similarity, Collaborative Filtering</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="feature-box">
        <h3>✨ Features</h3>
        <ul style="color: #cbd5e0;">
            <li>🎯 <strong>Smart Recommendations:</strong> AI-powered movie suggestions based on content similarity</li>
            <li>👤 <strong>Personalized Experience:</strong> Rate movies to get tailored recommendations</li>
            <li>🔍 <strong>Advanced Search:</strong> Find movies by title, genre, or description</li>
            <li>📊 <strong>Analytics Dashboard:</strong> Visualize movie trends and statistics</li>
            <li>🌙 <strong>Dark Mode UI:</strong> Beautiful cinema-themed dark interface</li>
            <li>📱 <strong>Responsive Design:</strong> Works seamlessly on all devices</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div class="feature-box">
        <h3>🎓 How to Use</h3>
        <ol style="color: #cbd5e0;">
            <li><strong>Browse Movies:</strong> Explore our collection of 50+ curated movies</li>
            <li><strong>Search & Filter:</strong> Find movies by title, genre, or rating</li>
            <li><strong>Get Recommendations:</strong> Choose a movie you like to find similar ones</li>
            <li><strong>Rate Movies:</strong> Build your profile for personalized suggestions</li>
            <li><strong>Explore Analytics:</strong> Discover trends and insights</li>
        </ol>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    <div style="text-align: center; margin-top: 3rem; padding: 2rem; background: rgba(102, 126, 234, 0.1); border-radius: 15px;">
        <h3 style="color: #667eea;">Made with ❤️ using Streamlit & Machine Learning</h3>
        <p style="color: #a0aec0;">Discover your next favorite movie with CineAI!</p>
    </div>
    """, unsafe_allow_html=True)

def main():
    inject_custom_css()
    
    if 'page' not in st.session_state:
        st.session_state.page = "home"
    
    df = load_data()
    cosine_sim = build_recommendation_model(df)
    rating_matrix = initialize_rating_matrix(df)
    
    render_navbar()
    
    if st.session_state.page == "home":
        home_page(df)
    elif st.session_state.page == "browse":
        browse_page(df)
    elif st.session_state.page == "recommend":
        recommend_page(df, cosine_sim, rating_matrix)
    elif st.session_state.page == "analytics":
        analytics_page(df)
    elif st.session_state.page == "about":
        about_page()

if __name__ == "__main__":
    main()
