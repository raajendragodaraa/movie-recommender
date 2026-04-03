from flask import Flask, request, render_template
import pickle
import os

app = Flask(__name__)

# Load artifacts safely using absolute paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MOVIES_DF_PATH = os.path.join(BASE_DIR, "movies.pkl")
SIMILARITY_PATH = os.path.join(BASE_DIR, "similarity.pkl")

movies_df = None
similarity = None

if os.path.exists(MOVIES_DF_PATH) and os.path.exists(SIMILARITY_PATH):
    with open(MOVIES_DF_PATH, "rb") as f:
        movies_df = pickle.load(f)
    with open(SIMILARITY_PATH, "rb") as f:
        similarity = pickle.load(f)
else:
    print("Warning: movies.pkl or similarity.pkl not found! Please run train_recommender.py first.")

def recommend(movie_title):
    if movies_df is None or similarity is None:
        return ["Error: Model not trained or data missing."]
    
    try:
        # Find index of the movie
        index = movies_df[movies_df['title'] == movie_title].index[0]
        distances = similarity[index]
        
        # Get top 5 similar movies (excluding the movie itself, which has index 0 in sorted list)
        movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])[1:6]
        
        recommended_movies = []
        for i in movies_list:
            recommended_movies.append(movies_df.iloc[i[0]].title)
        
        return recommended_movies
    except IndexError:
        return ["Error: Movie not found in database."]

@app.route("/", methods=["GET", "POST"])
def home():
    recommendations = []
    selected_movie = ""
    movie_list = movies_df['title'].values if movies_df is not None else []
    
    if request.method == "POST":
        selected_movie = request.form.get("movie", "")
        if selected_movie:
            recommendations = recommend(selected_movie)
            
    return render_template("index.html", 
                           movie_list=movie_list, 
                           recommendations=recommendations,
                           selected_movie=selected_movie)

if __name__ == "__main__":
    app.run(debug=True)
