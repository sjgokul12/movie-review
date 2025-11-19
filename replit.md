# CineAI - Movie Recommender System

## Overview

CineAI is a movie recommendation application built with Streamlit that provides personalized movie suggestions using machine learning algorithms. The system employs a hybrid recommendation approach combining content-based filtering (using TF-IDF vectorization and cosine similarity) and collaborative filtering (using synthetic user rating matrices). The application processes movie metadata including genres, descriptions, directors, and cast to generate intelligent recommendations.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

### Frontend Architecture
- **Framework**: Streamlit web framework for rapid UI development
- **Layout Strategy**: Wide layout with collapsed sidebar for immersive browsing experience
- **Data Caching**: Leverages Streamlit's built-in caching decorators (`@st.cache_data` and `@st.cache_resource`) to optimize performance by preventing redundant data loading and model training

### Recommendation Engine
- **Content-Based Filtering**: Uses TF-IDF (Term Frequency-Inverse Document Frequency) vectorization to analyze movie features
  - **Feature Engineering**: Combines multiple attributes (genres, description, director, cast) into a unified feature vector
  - **Similarity Computation**: Employs cosine similarity to measure relatedness between movies
  - **Rationale**: Content-based approach ensures recommendations work even for new users (cold start problem) and provides explainable results based on movie attributes

- **Collaborative Filtering Component**: Implements synthetic user rating matrix
  - **Synthetic User Generation**: Creates 30 virtual users with randomized genre preferences
  - **Rating Matrix**: Zero-initialized matrix structure for user-movie interactions
  - **Rationale**: Enables pattern discovery across user preferences and provides diversity in recommendations beyond simple content matching

### Data Processing
- **Data Storage**: CSV-based movie dataset (`movies_dataset.csv`)
- **Schema**: Includes fields for genres, description, director, and cast information
- **Preprocessing**: Handles missing values using pandas `fillna()` method
- **Scalability Consideration**: Current implementation loads entire dataset into memory, suitable for small to medium-sized movie catalogs

### Performance Optimization
- **Caching Strategy**: 
  - Data loading cached with `@st.cache_data` to prevent repeated file I/O
  - ML models cached with `@st.cache_resource` to avoid recomputing similarity matrices
- **Trade-off**: Memory usage vs. computation time - prioritizes speed for better user experience

## External Dependencies

### Core Libraries
- **Streamlit**: Web application framework for interactive UI
- **Pandas**: Data manipulation and CSV processing
- **NumPy**: Numerical computations and matrix operations
- **Scikit-learn**: Machine learning algorithms
  - `TfidfVectorizer`: Text feature extraction
  - `cosine_similarity`: Similarity measurement
  - `MinMaxScaler`: Feature normalization (imported but implementation incomplete)

### Data Requirements
- **movies_dataset.csv**: Primary data source containing movie metadata
  - Expected columns: genres, description, director, cast
  - Format: Pipe-delimited values for multi-value fields (e.g., genres)

### Note on Implementation Status
The current codebase appears incomplete with the `initialize_rating_matrix` function truncated. The full collaborative filtering implementation would likely include rating generation logic, matrix factorization, or neighborhood-based algorithms to complement the content-based system.