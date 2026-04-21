import sys
import os
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

sys.path.append(os.path.dirname(os.path.dirname(__file__)))

from src.utils import load_data
from src.preprocess import preprocess_data
from src.recommender import RecommendationEngine
from src.evaluate import Evaluator

app = Flask(__name__, static_folder="../frontend", static_url_path="/")
CORS(app)

print("Starting server and loading ML models... Please wait.")
_df = load_data()
_df, _tfidf_m, _tfidf_vec, _count_m, _count_vec = preprocess_data(_df)
engine = RecommendationEngine(_df, _tfidf_m, _count_m)
evaluator = Evaluator(engine)
print("Models loaded successfully!")

@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")

@app.route("/api/movies", methods=["GET"])
def get_movies():
    movies = _df['title'].dropna().tolist()
    return jsonify({"movies": sorted(list(set(movies)))})

@app.route("/api/genres", methods=["GET"])
def get_genres():
    all_genres = set()
    for g_list in _df['genres']:
        for g in g_list:
            all_genres.add(str(g).capitalize())
    return jsonify({"genres": sorted(list(all_genres))})

def format_records(df_result):
    records = []
    for rank, (idx, row) in enumerate(df_result.iterrows(), 1):
        rec = {
            "rank": rank,
            "title": row['title'],
            "genres": row['genres'],
            "vote_average": row.get('vote_average', 0),
            "vote_count": row.get('vote_count', 0),
            "popularity": row.get('popularity', 0)
        }
        if 'similarity_score' in row:
            rec['similarity_score'] = row['similarity_score']
        if 'weighted_score' in row:
            rec['weighted_score'] = row['weighted_score']
        records.append(rec)
    return records

@app.route("/api/recommend", methods=["POST"])
def recommend():
    data = request.json
    title = data.get("title")
    method = data.get("method", "tfidf")
    top_n = data.get("top_n", 10)
    
    try:
        if method == "tfidf":
            res = engine.recommend_tfidf(title, top_n)
        elif method == "count":
            res = engine.recommend_count(title, top_n)
        elif method == "hybrid":
            res = engine.recommend_hybrid(title, top_n)
        else:
            return jsonify({"error": "Invalid method"}), 400
            
        return jsonify({
            "input_movie": title,
            "method": method,
            "recommendations": format_records(res)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 404

@app.route("/api/recommend/genre", methods=["POST"])
def recommend_by_genre():
    data = request.json
    genre = data.get("genre")
    top_n = data.get("top_n", 10)
    
    try:
        res = engine.recommend_genre(genre, top_n)
        return jsonify({
            "genre": genre,
            "recommendations": format_records(res)
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 404
        
@app.route("/api/evaluate/<path:title>", methods=["GET"])
def evaluate_movie_api(title):
    metrics = evaluator.evaluate_movie(title)
    if "error" in metrics:
         return jsonify(metrics), 404
    return jsonify(metrics)

if __name__ == "__main__":
    app.run(debug=True, port=5000)
