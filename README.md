# Complete Movie Recommendation System

This module builds a robust, end-to-end Movie Recommendation System based on content-based filtering using the Kaggle TMDB 5000 dataset.

## How it works (Why is this different from a basic script?)
- **Object-Oriented Architecture**: The training code is encapsulated in a class (`MovieRecommenderTrainer`) which makes testing and extending much easier.
- **Robust Error Handling**: JSON-like columns are parsed safely using `ast.literal_eval` with try/except blocks to avoid crashing on malformed rows.
- **TF-IDF Vectorizer**: Instead of simply counting word frequencies (`CountVectorizer`), we use Term Frequency-Inverse Document Frequency (`TfidfVectorizer`). This ensures that highly frequent but uninformative words (like "the", or common genres like "Action") do not overpower unique keywords that actually define the movie's similarity.
- **Model Serialization**: Processing 5000 movies takes a few seconds. To serve recommendations instantly on a web app, we save the resulting dataset and the similarity matrix using `pickle`.
- **Flask Web App**: We serve a beautiful UI where a user can select a movie from a dropdown list and get 5 similar recommendations.

## Setup Instructions

### 1. Download the Dataset
You need to download the TMDB 5000 Movie Dataset from Kaggle:
👉 [https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata](https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata)

Place the following two files directly into this (`movie_recommender`) directory:
1. `tmdb_5000_movies.csv`
2. `tmdb_5000_credits.csv`

### 2. Install Dependencies
Run the following command in your terminal inside this folder:
```bash
pip install -r requirements.txt
```

### 3. Process Data and Train Model
Run the setup script. This will read the CSVs, clean the text, compute the cosine similarity matrix, and generate `movies.pkl` and `similarity.pkl`.
```bash
python train_recommender.py
```

### 4. Run the Web Application
Once the `pkl` files are generated, you can start the Flask app:
```bash
python app.py
```

Open your browser and navigate to `http://127.0.0.1:5000/`. Select a movie and get your recommendations!
🔥 BOOM — real recommendations served beautifully.
