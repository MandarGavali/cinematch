import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.utils import load_data
from src.preprocess import preprocess_data
from src.recommender import RecommendationEngine

def print_table(results, method):
    print(f"\nTop Recommendations ({method}):")
    print(f"{'Rank':<5} | {'Title':<40} | {'Genres':<30} | {'Score/Rating':<15}")
    print("-" * 100)
    
    for i, (_, row) in enumerate(results.iterrows(), 1):
        title = str(row['title'])[:38]
        genres = ", ".join(row['genres'])[:28] if isinstance(row['genres'], list) else str(row['genres'])[:28]
        
        if 'similarity_score' in row:
            score = f"{row['similarity_score']:.4f} (Sim)"
        elif 'weighted_score' in row:
            score = f"{row['weighted_score']:.4f} (WR)"
        else:
            score = f"{row.get('vote_average', 0)} (Rating)"
            
        print(f"{i:<5} | {title:<40} | {genres:<30} | {score:<15}")
    print("\n")

def main():
    print("Initializing CineMatch Recommendation Engine...")
    df = load_data()
    df, tfidf_m, _, count_m, _ = preprocess_data(df)
    engine = RecommendationEngine(df, tfidf_m, count_m)
    
    print(f"\nReady! Dataset contains {len(df)} movies.")
    
    while True:
        title = input("\nEnter a movie title to get recommendations (or type 'quit' to exit):\n> ").strip()
        
        if title.lower() == 'quit':
            print("Goodbye!")
            break
            
        if not title:
            continue
            
        print("\nWhich recommender?")
        print("(1) TF-IDF Content")
        print("(2) Count Vectorizer Content")
        print("(3) Genre-Based Demographic")
        print("(4) Hybrid")
        
        method_ch = input("> ").strip()
        
        genre = None
        if method_ch == '3':
            genre = input("Enter a genre (Action / Drama / Comedy / etc.):\n> ").strip()
            
        top_n_str = input("How many recommendations? (default: 10):\n> ").strip()
        top_n = 10 if not top_n_str.isdigit() else int(top_n_str)
        
        try:
            if method_ch == '1':
                res = engine.recommend_tfidf(title, top_n)
                print_table(res, "TF-IDF")
            elif method_ch == '2':
                res = engine.recommend_count(title, top_n)
                print_table(res, "Count Vectorizer")
            elif method_ch == '3':
                res = engine.recommend_genre(genre, top_n)
                print_table(res, f"Genre: {genre}")
            elif method_ch == '4':
                res = engine.recommend_hybrid(title, top_n)
                print_table(res, "Hybrid")
            else:
                print("Invalid method selected.")
        except Exception as e:
            print(f"Error: {e}")

if __name__ == "__main__":
    main()
