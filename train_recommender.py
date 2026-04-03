import pandas as pd
import ast
import os
import pickle

# ==========================================
# IMPORTING OUR MACHINE LEARNING TOOLS
# ==========================================

# 1. TfidfVectorizer: This is our text-to-numbers engine! 
# Machine learning models (like our recommender) cannot understand English words. They only understand math and numbers.
# We need a way to convert our 'tags' (which are English words) into mathematical numbers (vectors).
# 
# Why TF-IDF instead of standard counting (CountVectorizer)?
# Imagine a dataset of movies. The word "action" will appear thousands of times. If we just count words, 
# "action" will have a massive score, overshadowing unique words that actually help distinguish movies.
# TF-IDF stands for "Term Frequency - Inverse Document Frequency".
# It scores a word high if it appears often in ONE movie (Term Frequency), BUT it penalizes the score
# if the word appears in EVERY movie (Inverse Document Frequency). This mathematical balance helps us 
# find truly unique and descriptive keywords!
from sklearn.feature_extraction.text import TfidfVectorizer

# 2. cosine_similarity: This is our "matching" engine.
# Once TfidfVectorizer turns all our movies into unique "vectors" (lists of numbers), we need to see how close
# they are to each other. Imagine graphing two movies on a piece of paper drawing lines from the center (0,0).
# If the angle between the two lines is very small (cosine approaches 1), the movies are practically identical!
# If the angle is 90 degrees (cosine is 0), they share nothing in common. 
from sklearn.metrics.pairwise import cosine_similarity

# ==========================================
# PATH SETUP
# ==========================================

# __file__ is a special Python variable that stores the exact absolute folder path where this script lives
# We use this so that no matter where you open your terminal, the script always knows where its sibling CSV files are.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ==========================================
# OBJECT ORIENTED PROGRAMMING (OOP)
# ==========================================

# We define a 'class' named MovieRecommenderTrainer. Think of a class as a "blueprint" for a machine.
# Instead of writing messy code top-to-bottom, we build a machine (object) that holds all its own tools 
# (functions, which we call "methods" inside a class) and its own materials (data, which we call "attributes").
class MovieRecommenderTrainer:
    
    # The __init__ method is a special function that runs the exact moment you "construct" this machine.
    # It sets up all the initial materials the machine will need.
    def __init__(self, movies_path: str, credits_path: str):
        # 'self' is how the machine refers to itself. When we say 'self.movies_path', we are storing the 
        # movies_path inside the machine so ANY other function in this blueprint can access it later!
        self.movies_path = movies_path
        self.credits_path = credits_path
        self.movies_df = None           # This will carry our Pandas DataFrame (our giant Excel-like data table)
        self.similarity_matrix = None   # This will carry the final mathematical grid of all our similarity scores

    def _safe_literal_eval(self, text):
        """
        Deep Dive on this function:
        Our Kaggle CSV file saves complex JSON data (like lists and dictionaries) as plain text 'strings'.
        For example: "[{'id': 28, 'name': 'Action'}]" is technically just text. Python doesn't know it's a list.
        'ast.literal_eval' is a built-in Python tool that safely reads that text and converts it back into a real 
        Python list containing a dictionary. 
        
        We wrap this in a "try/except" block. Why? Real-world data is messy. If even ONE row out of 5000 is corrupted, 
        ast.literal_eval will crash the entire program with a ValueError. The try/except block catches that error 
        and just returns an empty list [] instead of crashing!
        """
        if pd.isna(text): # Quick check: if the cell is completely empty (NaN), return an empty list
            return []
        try:
            return ast.literal_eval(text)
        except (ValueError, SyntaxError):
            return []

    def load_and_merge_data(self):
        """Loads the raw CSV files into memory and combines them into one unified table."""
        print("Loading datasets...")
        
        if not os.path.exists(self.movies_path) or not os.path.exists(self.credits_path):
            print(f"ERROR: Dataset files not found in the current directory.")
            print("Please download them from: https://www.kaggle.com/datasets/tmdb/tmdb-movie-metadata")
            return False

        # pd.read_csv reads the flat text files into "DataFrames". 
        # A DataFrame is exactly like a digital Excel spreadsheet. You have rows (movies) and columns (features).
        movies = pd.read_csv(self.movies_path)
        credits = pd.read_csv(self.credits_path)
        
        print("Merging datasets...")
        # Since 'movies' has movie metadata (genres, overview) and 'credits' has personnel data (cast, crew), 
        # but BOTH tables share a 'title' column, we can use .merge() to stitch them side-by-side using the title!
        self.movies_df = movies.merge(credits, on='title')
        
        # We only want columns that actually help differentiate the "feel" or "content" of a movie. 
        # "revenue" or "runtime" doesn't necessarily help content-based NLP filtering, so we drop them.
        self.movies_df = self.movies_df[['movie_id', 'title', 'overview', 'genres', 'keywords', 'cast', 'crew']]
        
        # .dropna(inplace=True) destroys any row that has a completely missing value in any of those columns.
        self.movies_df.dropna(inplace=True)
        return True

    # ==========================================
    # DATA EXTRACTION HELPERS
    # ==========================================
    # These three functions are designed to loop through the dictionaries we generated using ast.literal_eval
    # and pull out only the critical string values (like 'Action', 'Johnny Depp', 'Christopher Nolan').
    
    def _extract_names(self, obj_list):
        # We use a powerful Python concept called "List Comprehension". It is a one-line 'for loop'.
        # For every dictionary 'i' in our list, it plucks out the value attached to the key "name".
        return [i['name'] for i in obj_list]

    def _extract_top_3_cast(self, obj_list):
        # Similar to above, but we append [:3] to the list. 
        # In Python, [:3] means "slice the list and only give me index 0, 1, and 2". 
        # We only care about the top 3 billed actors, we don't need all 50 background extras!
        return [i['name'] for i in obj_list[:3]]

    def _extract_director(self, obj_list):
        # The crew list contains hundreds of people (makeup, lighting).
        # We loop through every person. The exact moment we find a dictionary where i['job'] == 'Director',
        # we pull out their name and instantly return it.
        for i in obj_list:
            if i['job'] == 'Director':
                return [i['name']]
        return []

    def preprocess_data(self):
        """This function takes all the separate lists we extracted and mashes them into one giant 'tags' string."""
        print("Preprocessing JSON-like columns...")
        
        # The .apply() Pandas function is like a magical wand. You pass a function into it (like our _safe_literal_eval),
        # and Pandas instantly runs that function individually on EVERY single cell in that column, overwriting the result.
        self.movies_df['genres'] = self.movies_df['genres'].apply(self._safe_literal_eval)
        self.movies_df['keywords'] = self.movies_df['keywords'].apply(self._safe_literal_eval)
        self.movies_df['cast'] = self.movies_df['cast'].apply(self._safe_literal_eval)
        self.movies_df['crew'] = self.movies_df['crew'].apply(self._safe_literal_eval)

        # Now that the cells hold actual Python lists of dictionaries, we .apply() our extraction functions
        self.movies_df['genres'] = self.movies_df['genres'].apply(self._extract_names)
        self.movies_df['keywords'] = self.movies_df['keywords'].apply(self._extract_names)
        self.movies_df['cast'] = self.movies_df['cast'].apply(self._extract_top_3_cast)
        self.movies_df['crew'] = self.movies_df['crew'].apply(self._extract_director)

        print("Cleaning text (removing spaces)...")
        # Removing white space is a crucial Machine Learning trick!
        # If we have "Science Fiction" and "Science Documentary", the ML model breaks it into "Science", "Fiction", "Documentary".
        # It thinks the two movies are heavily related because they share the word "Science"!
        # By removing spaces, we create "ScienceFiction" and "ScienceDocumentary". Now they are 100% distinct, unique tags.
        for col in ['genres', 'keywords', 'cast', 'crew']:
            # 'lambda' is an anonymous, unnamed function in Python. It's a quick way to write a mini-function.
            # lambda x: [i.replace(" ", "") for i in x]
            # This lambda iterates through our list of strings and uses the built-in string replace method to strip out space characters.
            self.movies_df[col] = self.movies_df[col].apply(lambda x: [i.replace(" ", "") for i in x])
        
        # The overview is currently one massive paragraph string. x.split() breaks it apart into a list of individual words.
        self.movies_df['overview'] = self.movies_df['overview'].apply(lambda x: x.split())

        print("Creating unified tags column...")
        # Now every single column happens to be a neat Python list of strings!
        # Python allows you to physically add lists together.
        # e.g., ['A', 'B'] + ['C', 'D'] becomes ['A', 'B', 'C', 'D'].
        # We smash everything into a single massive 'tags' bucket.
        self.movies_df['tags'] = (
            self.movies_df['overview'] + 
            self.movies_df['genres'] + 
            self.movies_df['keywords'] + 
            self.movies_df['cast'] + 
            self.movies_df['crew']
        )

        # We drop all the clutter columns. Our new clean dataframe just needs ID, Title, and Tags.
        self.movies_df = self.movies_df[['movie_id', 'title', 'tags']]
        
        # Finally, we use Python's " ".join(list) method to convert the massive list of individual string tags
        # BACK into one long single string separated by spaces, and call .lower() to make sure everything is lowercase.
        # Lowercase ensures that 'Action' and 'action' are not treated as two different words by the ML model.
        self.movies_df['tags'] = self.movies_df['tags'].apply(lambda x: " ".join(x).lower())

    def train_model(self):
        """Converts our massive 'tags' strings into mathematical vectors and computes structural similarity."""
        print("Vectorizing tags using TF-IDF...")
        
        # max_features=5000: We instruct TF-IDF to only care about the top 5000 most common words across all 5000 movies.
        # stop_words='english': Automatically rips out words like "the", "and", "is", "a", which carry zero cinematic meaning.
        tfidf = TfidfVectorizer(max_features=5000, stop_words='english')
        
        # .fit_transform does two massive operations simultaneously:
        # 1. FIT: It reads every movie, learns the 5000-word vocabulary, and figures out the Inverse Document Frequencies.
        # 2. TRANSFORM: It takes that vocabulary map and permanently transforms all 5000 strings into 5000 lists of math values.
        # .toarray() converts the messy theoretical math format into a clean, flat 2D Python grid.
        vectors = tfidf.fit_transform(self.movies_df['tags']).toarray()

        print("Computing Cosine Similarity...")
        # We pass our 5000 arrays into cosine_similarity.
        # It takes Array 1, and mathematically compares its angles to Array 1, Array 2, Array 3... up to Array 5000.
        # It takes Array 2, and compares it to Array 1, Array 2, Array 3... up to Array 5000.
        # It outputs a massive 5000x5000 grid! If you look at row 0, column 10, the decimal number there is 
        # precisely how mathematically similar movie 0 is to movie 10!
        self.similarity_matrix = cosine_similarity(vectors)

    def save_artifacts(self, df_path='movies.pkl', sim_path='similarity.pkl'):
        """Saves the completely processed datasets to your hard drive so we don't have to wait for this math again."""
        print(f"Saving artifacts to {df_path} and {sim_path}...")
        
        # DataFrames and Matrices are complex Python memory objects. You can't just save them as a plain text string easily.
        # 'pickle' is a Python library that serializes (turns to bytes) any Python object exactly as it exists in live memory.
        # We open empty files with 'wb' (Write Binary), and dump our live objects right onto the hard drive!
        # Later, our 'app.py' will magically pluck them back to life into live memory using pickle.load().
        with open(df_path, 'wb') as f:
            pickle.dump(self.movies_df, f)
            
        with open(sim_path, 'wb') as f:
            pickle.dump(self.similarity_matrix, f)
            
        print("Training complete! Artifacts are ready for the web app.")

# ==========================================
# SCRIPT EXECUTION "MAIN" BLOCK
# ==========================================

# By placing all our execution code inside a main() function, we keep the file clean.
def main():
    movies_csv = os.path.join(BASE_DIR, "tmdb_5000_movies.csv")
    credits_csv = os.path.join(BASE_DIR, "tmdb_5000_credits.csv")
    
    # 1. Instantiate the ML machine! This runs the __init__ function defined on line 42.
    trainer = MovieRecommenderTrainer(
        movies_path=movies_csv, 
        credits_path=credits_csv
    )
    
    # 2. Command the machine to run each step of the pipeline sequentially!
    success = trainer.load_and_merge_data()
    if success:
        trainer.preprocess_data()
        trainer.train_model()
        trainer.save_artifacts(
            df_path=os.path.join(BASE_DIR, 'movies.pkl'), 
            sim_path=os.path.join(BASE_DIR, 'similarity.pkl')
        )

# 'if __name__ == "__main__":' is a famous Python safety check. 
# It means "Only run the main() function below IF the user ran this file directly from the terminal (python train_recommender.py)."
# If some other file wrote `import train_recommender`, the main() function would NOT run automatically.
if __name__ == "__main__":
    main()
