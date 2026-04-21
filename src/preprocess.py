"""
Data Preprocessing Module
Handles data cleaning, normalization, and feature vectorization.
"""
import ast
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer

def parse_list_col(col_val):
    """
    Parses stringified lists or space-separated strings.
    Handles JSON-like or space-separated formats.
    """
    if pd.isna(col_val):
        return []
    
    col_str = str(col_val).strip()
    
    if col_str.startswith('[') and col_str.endswith(']'):
        try:
            val = ast.literal_eval(col_str)
            if isinstance(val, list):
                # Handle list of dicts (like TMDB format)
                if len(val) > 0 and isinstance(val[0], dict):
                    return [str(d.get('name', '')) for d in val if 'name' in d]
                # Default case: list of strings
                return [str(v) for v in val]
        except:
            pass
            
    # Fallback to space-separated strings
    return col_str.split()

def clean_text(text):
    """Lowercases and strips text features."""
    if not isinstance(text, str):
        return ""
    return text.lower().strip()

def preprocess_data(df):
    """
    Preprocesses the data and builds TF-IDF and Count Vectorizer matrices.
    """
    # Drop rows where title or overview is null
    df = df.dropna(subset=['title', 'overview']).copy()
    df.reset_index(drop=True, inplace=True)
    
    # Fill remaining nulls
    text_cols = ['genres', 'keywords', 'cast', 'director']
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna('')
    
    def process_cast(cast_str):
        """Extract only the top 3 cast members"""
        lst = parse_list_col(cast_str)
        return lst[:3]
        
    def sanitize_names(lst):
        """Remove spaces within names to treat them as single tokens."""
        return [str(i).replace(" ", "").lower() for i in lst]

    # Parse and sanitize text fields
    for col in ['genres', 'keywords', 'director']:
        if col in df.columns:
            df[col] = df[col].apply(parse_list_col).apply(sanitize_names)
            
    if 'cast' in df.columns:
        df['cast'] = df['cast'].apply(process_cast).apply(sanitize_names)
    
    df['overview'] = df['overview'].apply(clean_text)
    
    # Create "soup" feature by combining text elements
    df['soup'] = (
        df['keywords'].apply(lambda x: " ".join(x)) + " " +
        df['cast'].apply(lambda x: " ".join(x)) + " " +
        df['director'].apply(lambda x: " ".join(x)) + " " +
        df['genres'].apply(lambda x: " ".join(x)) + " " +
        df['overview']
    )
    
    # Apply TF-IDF Vectorization
    tfidf_vec = TfidfVectorizer(stop_words='english', max_features=10000, ngram_range=(1, 2))
    tfidf_matrix = tfidf_vec.fit_transform(df['soup'])
    
    # Apply Count Vectorizer
    count_vec = CountVectorizer(stop_words='english', max_features=10000, ngram_range=(1, 2))
    count_matrix = count_vec.fit_transform(df['soup'])
    
    return df, tfidf_matrix, tfidf_vec, count_matrix, count_vec
