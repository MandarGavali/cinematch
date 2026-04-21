"""
Exploratory Data Analysis (EDA)
Generates visualizations and saves them to outputs/plots/
Run with: python notebooks/exploration.py
"""
import sys
import os
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import pandas as pd
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from src.utils import load_data, OUTPUT_DIR
from src.preprocess import parse_list_col

def run_eda():
    plot_dir = os.path.join(OUTPUT_DIR, "plots")
    os.makedirs(plot_dir, exist_ok=True)
    
    print("Loading data for EDA...")
    df = load_data()
    
    print("Dataset Shape:", df.shape)
    print("Data Types:\n", df.dtypes)
    
    plt.figure(figsize=(10, 6))
    sns.heatmap(df.isnull(), cbar=False, cmap='viridis', yticklabels=False)
    plt.title("Missing Values Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "missing_values_heatmap.png"))
    plt.close()
    
    genres = df['genres'].apply(parse_list_col).explode().dropna()
    keywords = df['keywords'].apply(parse_list_col).explode().dropna()
    directors = df['director'].apply(parse_list_col).explode().dropna()
    cast = df['cast'].apply(parse_list_col).explode().dropna()
    
    plt.figure(figsize=(12, 6))
    genres.value_counts().head(20).plot(kind='bar', color='skyblue')
    plt.title('Top 20 Most Frequent Genres')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "eda_genre_distribution.png"))
    plt.close()
    
    plt.figure(figsize=(12, 6))
    keywords.value_counts().head(20).plot(kind='bar', color='salmon')
    plt.title('Top 20 Most Frequent Keywords')
    plt.ylabel('Count')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "eda_keyword_distribution.png"))
    plt.close()
    
    if 'vote_average' in df.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(df['vote_average'], bins=30, kde=True, color='purple')
        plt.title('Distribution of Vote Average')
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "eda_vote_distribution.png"))
        plt.close()
    
    if 'popularity' in df.columns:
        plt.figure(figsize=(8, 5))
        sns.histplot(df['popularity'], bins=50, kde=False, color='orange')
        plt.yscale('log')
        plt.title('Distribution of Popularity (Log Scale)')
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "eda_popularity_distribution.png"))
        plt.close()
    
    plt.figure(figsize=(10, 6))
    directors.value_counts().head(10).sort_values().plot(kind='barh', color='teal')
    plt.title('Top 10 Directors by Number of Movies')
    plt.xlabel('Count')
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "eda_top_directors.png"))
    plt.close()
    
    plt.figure(figsize=(12, 6))
    cast.value_counts().head(10).plot(kind='bar', color='gold')
    plt.title('Top 10 Most Cast Actors')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(plot_dir, "eda_top_cast.png"))
    plt.close()
    
    num_cols = ['popularity', 'vote_average', 'vote_count', 'runtime', 'budget', 'revenue']
    num_cols = [c for c in num_cols if c in df.columns]
    if len(num_cols) > 1:
        plt.figure(figsize=(8, 6))
        corr = df[num_cols].corr()
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f")
        plt.title('Correlation Heatmap')
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "eda_correlation_heatmap.png"))
        plt.close()
    
    text = " ".join(df['overview'].dropna().astype(str))
    if text:
        wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
        plt.figure(figsize=(10, 5))
        plt.imshow(wordcloud, interpolation='bilinear')
        plt.axis('off')
        plt.title('Word Cloud of Movie Overviews')
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "eda_wordcloud.png"))
        plt.close()
    
    from src.preprocess import preprocess_data
    from src.recommender import RecommendationEngine
    df_clean, tfidf_m, _, count_m, _ = preprocess_data(df)
    engine = RecommendationEngine(df_clean, tfidf_m, count_m)
    
    try:
        recs = engine.recommend_tfidf("The Dark Knight", top_n=10)
        plt.figure(figsize=(10, 6))
        sns.barplot(x='similarity_score', y='title', data=recs, hue='title', legend=False, palette='viridis', orient='h')
        plt.title('Similarity Scores for "The Dark Knight" Recommendations')
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "recommendation_similarity_scores.png"))
        plt.close()
    except Exception as e:
        print("Could not generate similarity score plot:", e)
        
    try:
        top_genre = engine.recommend_genre("Action", top_n=20)
        plt.figure(figsize=(12, 6))
        sns.barplot(x='weighted_score', y='title', data=top_genre, hue='title', legend=False, palette='magma', orient='h')
        plt.title('Top 20 Action Movies by Weighted Rating')
        plt.tight_layout()
        plt.savefig(os.path.join(plot_dir, "weighted_rating_top20.png"))
        plt.close()
    except Exception as e:
        print("Could not generate weighted rating plot:", e)

    print(f"EDA Plots saved to {plot_dir}")

if __name__ == "__main__":
    run_eda()
