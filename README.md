# 🎬 CineMatch — Movie Recommendation System

![Python badge](https://img.shields.io/badge/Python-3.8%2B-blue)
![scikit-learn badge](https://img.shields.io/badge/scikit--learn-latest-orange)
![Flask badge](https://img.shields.io/badge/Flask-API-green)

A production-quality Movie Recommendation System built from scratch using scikit-learn in Python. Features multiple NLP/ML recommendation approaches and a responsive web application UI.

## 🚀 Prerequisites
```bash
pip install scikit-learn pandas numpy matplotlib seaborn wordcloud flask flask-cors
```

## 📂 Project Structure
```
movie-recommender/
├── data/
│   └── movie_dataset.csv
├── notebooks/
│   └── exploration.py
├── src/
│   ├── preprocess.py
│   ├── recommender.py
│   ├── evaluate.py
│   └── utils.py
├── app/
│   ├── app.py
│   └── web_app.py
├── frontend/
│   ├── index.html
│   ├── css/styles.css
│   └── js/app.js
├── outputs/
│   ├── plots/
├── docs/
│   └── report.md
└── README.md
```

## 🛠 Running the Application

### 1. Web Application (Flask API + HTML/JS/CSS Frontend)
To run the full backend server and access the interactive web interface:
```bash
python app/web_app.py
```
Then navigate to `http://localhost:5000` in your browser. The REST API serves the static HTML/JS frontend without requiring Node.js.

### 2. CLI Fallback App
You can use the terminal-based interactive app:
```bash
python app/app.py
```

### 3. Exploratory Data Analysis (EDA)
Run the script to generate and save statistical plots of the dataset to the `outputs/plots/` folder:
```bash
python notebooks/exploration.py
```

### 4. Evaluation Report
Run internal evaluations on the content-based algorithms:
```bash
python src/evaluate.py
```

## 📊 Evaluation Metrics
- **Intra-list Similarity**: Compares how mathematically related the recommended list items are to each other using Cosine Similarity.
- **Genre Overlap**: Measures what % of results share at least one genre with the requested movie.
- **Popularity Bias**: Shows whether the model favors popular/blockbuster movies or uncovers obscure ones.

## 💻 Tech Stack
- **Data processing:** `pandas`, `numpy`
- **Machine Learning:** `scikit-learn` (TfidfVectorizer, CountVectorizer, cosine_similarity)
- **Web App:** `Flask` (Python)
- **Frontend:** Pure HTML5, CSS Grid/Flexbox, Vanilla JS
- **Visuals:** `matplotlib`, `seaborn`, `wordcloud`
