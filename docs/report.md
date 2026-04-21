# CineMatch: A Hybrid Movie Recommendation System
**Data Science Course Mini Project Report**

## Abstract
This report details the implementation of a comprehensive movie recommendation system, CineMatch, using Natural Language Processing and statistical algorithms. The system utilizes `scikit-learn` to offer recommendations via Content-Based Filtering (TF-IDF & Count Vectorizer approaches) and Demographic Filtering (Weighted Ratings). It integrates a robust fallback CLI and a modern, seamless single-page web UI powered by Flask. Evaluation metrics demonstrate high intra-list similarities and appropriate genre overlaps.

## 1. Introduction
With the surge of digital streaming platforms like Netflix and Amazon, intelligent recommendation systems have become vital for user retention. Information overload makes discovering relevant films difficult without algorithmic assistance. This project builds a movie recommendation platform featuring scalable text parsing and robust matrix operations to deliver real-time content suggestions based on diverse user preferences. 

## 2. Dataset Description
The model operates on a movie dataset containing approx. 4,800 records. Key features used include:
- `title`: Movie name.
- `genres`, `keywords`: Descriptors dictating the theme of the movie.
- `cast`, `director`: Essential crew details mapping specific acting styles or directorial nuances.
- `overview`: A text summary of the plot.
- `popularity`, `vote_average`, `vote_count`: Demographic usage logic data for filtering.

The dataset requires deep text cleaning, specifically for parsing stringified JSON lists into structured queryable format.

## 3. System Architecture
```text
  [ Client Browser (HTML/CSS/JS) ]
                 |
        (REST API HTTP GET/POST)
                 v
   [ Flask Web Server (web_app.py) ]
                 |
   +-------------+-------------+
   |                           |
[ Evaluator ]     [ RecommendationEngine ]
                 |
      [ PRE-COMPUTED MATRICES ]
        TF-IDF / Count Vectors
                 |
   [ pandas DataFrame (Preprocessed) ]
```

## 4. Methodology
The engine incorporates three core statistical techniques:

### 4.1 Content-Based Filtering (TF-IDF + Cosine Similarity)
A "soup" feature concatenates keywords, cast, directors, genres, and overviews. TF-IDF calculates word frequencies while discounting common terms across the entire corpus.
- **TF-IDF**: Assigns proportional importance using $W_{i,j} = tf_{i,j} \times \log(\frac{N}{df_i})$
- **Cosine Similarity**: Identifies directional closeness between vectors. $Sim(A,B) = \frac{A \cdot B}{||A|| ||B||}$

### 4.2 Content-Based Filtering (Count Vectorizer)
Unlike TF-IDF, it assumes every token holds equal weight, counting raw frequencies. This acts as a comparative baseline.

### 4.3 Demographic Filtering (Weighted Rating)
To recommend films purely on generalized critical success or within a specific genre, IMDB's mathematically sound weighted rating formula is applied:
$$WR = \left(\frac{v}{v+m}\right) R + \left(\frac{m}{v+m}\right) C$$
Where:
- $v$ = number of votes
- $m$ = minimum votes required (90th percentile)
- $R$ = average rating for the movie
- $C$ = mean rating across the whole report.

## 5. Implementation Details
The system is divided into clear functional blocks:
- **`utils.py` & `preprocess.py`**: Ensures missing data elimination, text lowercasing, spacing sanitization (to bind entities like `James Cameron` to `jamescameron`), and vector generation.
- **`recommender.py`**: Executes the matrix calculations to return `top_n` candidate lists via Cosine logic or Demographic scoring. Includes Hybrid logic, re-ranking TF-IDF candidates via demographic score.
- **`web_app.py`**: Flask server implementing `flask-cors`. Instantiates ML objects in memory dynamically at launch.
- **`frontend/`**: Vanilla JavaScript implementation allowing rapid Async fetching mapped to styled DOM DOM Elements mimicking popular VOD platforms. Features debounced semantic search auto-complete.

## 6. Results & Analysis
Evaluations ran on "The Dark Knight", "Interstellar", "The Avengers", "Inception", "Toy Story" using 10 recommendations:
- **Intra-list Similarity**: Averaged ~0.20-0.30 depending on the subset, meaning recommended text similarity was strong but functionally diverse.
- **Genre Overlap**: Consistently produced 80-100% overlap, verifying that structural theme analysis correlates firmly with explicit genre tags despite the algorithm not explicitly weighting genres above other text.
- **Popularity Bias**: Demonstrated roughly 2x to 4x dataset average popularity, meaning the algorithm successfully favors culturally acknowledged content but does expose the user to some obscure matches based uniquely on the vector map. 

## 7. Comparison Table

| Approach | Matrix Usage | Weighting Factor | Best Used For |
|----------|-------------|-------------------|---------------|
| TF-IDF   | High/Sparse | Term Freq / Universe Freq | Finding deeply nuanced thematic matches based on plot summaries. |
| Count    | High/Sparse | Raw Frequency     | Finding exact feature overlaps (casting/directors) without penalizing common terms. |
| Genre/Demo| None        | IMDB WR Math      | High-level "Top Rated" browsing. |
| Hybrid   | Combined    | TF-IDF + Demog.   | Filtering noisy textual matches by critical acclaim. |

## 8. Limitations & Future Work
- **Unsupervised Matrix Sparsity**: Textual combinations across 10,000 features can encounter the curse of dimensionality. Implementing SVD (Singular Value Decomposition) or PCA could condense the feature vectors.
- **Cold Start Problem**: Without user usage history (Collaborative Filtering), we assume current preferences strictly bound to the immediate search item. Future deployments could inject user-history embeddings.

## 9. Conclusion
This architecture successfully implements mathematical clustering methodologies to produce an effective, stateless movie recommendation endpoint. It provides deep architectural separation between data engineering, statistical learning, API connectivity, and client-side presentation, making it production scalable.

## References
- F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context.
- Pedregosa et al., Scikit-learn: Machine Learning in Python, JMLR 12, pp. 2825-2830, 2011.
