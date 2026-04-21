"""
Model Evaluation Module
Metrics evaluated: Intra-list similarity, Coverage, Popularity Bias, Genre Overlap.
"""
import sys
import os
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.utils import load_data
from src.preprocess import preprocess_data
from src.recommender import RecommendationEngine

class Evaluator:
    def __init__(self, engine):
        self.engine = engine
        self.df = engine.df
        self.tfidf_matrix = engine.tfidf_matrix
        self.avg_popularity = self.df['popularity'].mean() if 'popularity' in self.df.columns else 0

    def calculate_intra_list_similarity(self, recommendations):
        if len(recommendations) < 2:
            return 0.0
        indices = recommendations.index.tolist()
        matrix = self.tfidf_matrix[indices]
        sim_matrix = cosine_similarity(matrix)
        sim_scores = sim_matrix[np.triu_indices(len(sim_matrix), k=1)]
        return float(np.mean(sim_scores))

    def calculate_genre_overlap(self, input_title, recommendations):
        try:
            idx = self.engine.get_index_from_title(input_title)
            input_genres = set(self.df.iloc[idx]['genres'])
            
            if not input_genres:
                return 0.0
                
            overlap_count = 0
            for _, row in recommendations.iterrows():
                rec_genres = set(row['genres'])
                if input_genres.intersection(rec_genres):
                    overlap_count += 1
            return float(overlap_count / len(recommendations))
        except ValueError:
            return 0.0

    def calculate_popularity_bias(self, recommendations):
        if 'popularity' not in recommendations.columns:
            return 1.0
        rec_avg_pop = recommendations['popularity'].mean()
        return float(rec_avg_pop / self.avg_popularity) if self.avg_popularity > 0 else 1.0

    def evaluate_movie(self, title, top_n=10):
        try:
            recs = self.engine.recommend_tfidf(title, top_n)
            return {
                "movie": title,
                "intra_list_similarity": self.calculate_intra_list_similarity(recs),
                "genre_overlap_score": self.calculate_genre_overlap(title, recs),
                "popularity_bias": self.calculate_popularity_bias(recs)
            }
        except Exception as e:
            return {"movie": title, "error": str(e)}

def run_evaluation_report():
    print("Loading Models for Evaluation...")
    df = load_data()
    df, tfidf_m, _, count_m, _ = preprocess_data(df)
    engine = RecommendationEngine(df, tfidf_m, count_m)
    evaluator = Evaluator(engine)
    
    test_movies = ["The Dark Knight", "Interstellar", "The Avengers", "Inception", "Toy Story"]
    
    print("\n" + "="*60)
    print("MODEL EVALUATION REPORT (TF-IDF Method)")
    print("="*60)
    
    coverage = len(df.dropna(subset=['soup'])) / len(df) * 100
    print(f"Catalog Coverage: {coverage:.2f}%\n")
    
    for movie in test_movies:
        m = evaluator.evaluate_movie(movie)
        if "error" in m:
            print(f"[{movie}] Error: {m['error']}\n")
        else:
            print(f"Movie: {movie}")
            print(f"  Intra-list Similarity: {m['intra_list_similarity']:.4f}")
            print(f"  Genre Overlap Score  : {m['genre_overlap_score'] * 100:.2f}%")
            print(f"  Popularity Bias      : {m['popularity_bias']:.2f}x average dataset popularity")
            print("-" * 50)

if __name__ == "__main__":
    run_evaluation_report()
