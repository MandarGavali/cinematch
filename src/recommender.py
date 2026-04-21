"""
Recommendation Engine Module
Implements TF-IDF, Count Vectorizer, Demographic, and Hybrid recommenders.
"""
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

class RecommendationEngine:
    def __init__(self, df, tfidf_matrix, count_matrix):
        self.df = df
        self.tfidf_matrix = tfidf_matrix
        self.count_matrix = count_matrix
        
        # Demographic parameters (IMDB formula)
        if 'vote_average' in df.columns and 'vote_count' in df.columns:
            self.C = df['vote_average'].mean()
            self.m = df['vote_count'].quantile(0.90)
        else:
            self.C = 0
            self.m = 0
            
        # Lowercased title lookup
        self.indices = pd.Series(df.index, index=df['title'].str.lower()).drop_duplicates()

    def get_index_from_title(self, title):
        title_lower = title.lower()
        if title_lower not in self.indices:
            raise ValueError(f"Movie '{title}' not found in the dataset.")
        return self.indices[title_lower]

    def _content_based_recommend(self, title, matrix, top_n=10):
        idx = self.get_index_from_title(title)
        
        sim_scores = cosine_similarity(matrix[idx], matrix).flatten()
        top_indices = sim_scores.argsort()[-(top_n + 1):][::-1]
        top_indices = [i for i in top_indices if i != idx][:top_n]
        
        results = self.df.iloc[top_indices].copy()
        results['similarity_score'] = sim_scores[top_indices]
        return results

    def recommend_tfidf(self, title, top_n=10):
        """Approach 1: Content-Based Filtering (TF-IDF + Cosine Similarity)"""
        return self._content_based_recommend(title, self.tfidf_matrix, top_n)

    def recommend_count(self, title, top_n=10):
        """Approach 2: Content-Based Filtering (Count Vectorizer + Cosine Similarity)"""
        return self._content_based_recommend(title, self.count_matrix, top_n)

    def weighted_rating(self, x):
        """IMDB Weighted Rating Formula"""
        v = x['vote_count']
        R = x['vote_average']
        return (v / (v + self.m) * R) + (self.m / (v + self.m) * self.C)

    def recommend_genre(self, genre, top_n=10):
        """Approach 3: Weighted Rating + Genre Filter (Demographic)"""
        genre_lower = str(genre).lower().replace(" ", "")
        
        def contains_genre(g_list):
            return genre_lower in [str(g).lower() for g in g_list]
            
        genre_movies = self.df[self.df['genres'].apply(contains_genre)].copy()
        
        if genre_movies.empty:
            raise ValueError(f"No movies found for genre '{genre}'.")
            
        q_movies = genre_movies[genre_movies['vote_count'] >= self.m].copy()
        if q_movies.empty:
            q_movies = genre_movies.copy()
            
        q_movies['weighted_score'] = q_movies.apply(self.weighted_rating, axis=1)
        q_movies = q_movies.sort_values('weighted_score', ascending=False)
        
        return q_movies.head(top_n)

    def recommend_hybrid(self, title, top_n=10):
        """Approach 4: Hybrid Recommendation (Content + Demographic)"""
        candidates = self._content_based_recommend(title, self.tfidf_matrix, top_n=50)
        candidates['weighted_score'] = candidates.apply(self.weighted_rating, axis=1)
        candidates = candidates.sort_values('weighted_score', ascending=False)
        return candidates.head(top_n)
