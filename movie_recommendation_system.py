# --- Content-Based Movie Recommendation System ---
# This script builds a recommendation system that suggests movies based on their
# content features, such as genre, keywords, cast, and crew.

import pandas as pd
import ast # Used to parse stringified lists/dicts from CSV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import io

# --- 1. Data Loading and Preparation ---

# In a real-world scenario, you would load data from CSV files like this:
# movies = pd.read_csv('tmdb_5000_movies.csv')
# credits = pd.read_csv('tmdb_5000_credits.csv')

# For this self-contained example, we'll use a small, representative sample
# of the TMDB 5000 dataset embedded as a string.
movie_data_string = """
movie_id,title,overview,genres,keywords
285,Pirates of the Caribbean: At World's End,"Captain Barbossa, long believed to be dead, has come back to life and is headed to the edge of the Earth with Will Turner and Elizabeth Swann. But nothing is quite as it seems.","[{""id"": 12, ""name"": ""Adventure""}, {""id"": 14, ""name"": ""Fantasy""}, {""id"": 28, ""name"": ""Action""}]","[{""id"": 270, ""name"": ""ocean""}, {""id"": 726, ""name"": ""drug abuse""}, {""id"": 911, ""name"": ""exotic island""}]"
206647,Spectre,"A cryptic message from Bond’s past sends him on a trail to uncover a sinister organization. While M battles political forces to keep the secret service alive, Bond peels back the layers of deceit to reveal the terrible truth behind SPECTRE.","[{""id"": 28, ""name"": ""Action""}, {""id"": 12, ""name"": ""Adventure""}, {""id"": 80, ""name"": ""Crime""}]","[{""id"": 470, ""name"": ""spy""}, {""id"": 818, ""name"": ""based on novel""}, {""id"": 4289, ""name"": ""secret agent""}]"
49026,The Dark Knight Rises,"Following the death of District Attorney Harvey Dent, Batman assumes responsibility for Dent's crimes to protect the late attorney's reputation and is subsequently hunted by the Gotham City Police Department. Eight years later, Batman encounters the mysterious Selina Kyle and the villainous Bane, a new terrorist leader who overwhelms Gotham's finest. Batman is forced to resurface and turn the tide of terror.","[{""id"": 28, ""name"": ""Action""}, {""id"": 80, ""name"": ""Crime""}, {""id"": 18, ""name"": ""Drama""}, {""id"": 53, ""name"": ""Thriller""}]","[{""id"": 849, ""name"": ""dc comics""}, {""id"": 853, ""name"": ""crime fighter""}, {""id"": 949, ""name"": ""terrorist""}]"
49529,John Carter,"John Carter is a war-weary, former military captain who's inexplicably transported to the mysterious and exotic planet of Barsoom (Mars) and reluctantly becomes embroiled in an epic conflict. It's a world on the brink of collapse, and Carter rediscovers his humanity when he realizes the survival of Barsoom and its people rests in his hands.","[{""id"": 28, ""name"": ""Action""}, {""id"": 12, ""name"": ""Adventure""}, {""id"": 878, ""name"": ""Science Fiction""}]","[{""id"": 818, ""name"": ""based on novel""}, {""id"": 839, ""name"": ""mars""}, {""id"": 14544, ""name"": ""medallion""}]"
19995,Avatar,"In the 22nd century, a paraplegic Marine is dispatched to the moon Pandora on a unique mission, but becomes torn between following orders and protecting the world he feels is his home.","[{""id"": 28, ""name"": ""Action""}, {""id"": 12, ""name"": ""Adventure""}, {""id"": 14, ""name"": ""Fantasy""}, {""id"": 878, ""name"": ""Science Fiction""}]","[{""id"": 1463, ""name"": ""culture clash""}, {""id"": 2964, ""name"": ""future""}, {""id"": 3386, ""name"": ""space war""}]"
"""

credits_data_string = """
movie_id,title,cast,crew
285,Pirates of the Caribbean: At World's End,"[{""cast_id"": 4, ""character"": ""Captain Jack Sparrow"", ""credit_id"": ""52fe4232c3a36847f800b50d"", ""gender"": 2, ""id"": 85, ""name"": ""Johnny Depp""}, {""cast_id"": 5, ""character"": ""Will Turner"", ""credit_id"": ""52fe4232c3a36847f800b511"", ""gender"": 2, ""id"": 114, ""name"": ""Orlando Bloom""}]","[{""credit_id"": ""52fe4232c3a36847f800b501"", ""department"": ""Directing"", ""gender"": 2, ""id"": 1704, ""job"": ""Director"", ""name"": ""Gore Verbinski""}]"
206647,Spectre,"[{""cast_id"": 1, ""character"": ""James Bond"", ""credit_id"": ""52fe4d22c3a368484e1d8d47"", ""gender"": 2, ""id"": 8784, ""name"": ""Daniel Craig""}, {""cast_id"": 8, ""character"": ""Blofeld"", ""credit_id"": ""5480586f9251416e7b002c44"", ""gender"": 2, ""id"": 27319, ""name"": ""Christoph Waltz""}]","[{""credit_id"": ""54805967c3a36829b5002c41"", ""department"": ""Directing"", ""gender"": 2, ""id"": 39, ""job"": ""Director"", ""name"": ""Sam Mendes""}]"
49026,The Dark Knight Rises,"[{""cast_id"": 2, ""character"": ""Bruce Wayne / Batman"", ""credit_id"": ""52fe4781c3a36847f8139869"", ""gender"": 2, ""id"": 3894, ""name"": ""Christian Bale""}, {""cast_id"": 3, ""character"": ""Alfred Pennyworth"", ""credit_id"": ""52fe4781c3a36847f813986d"", ""gender"": 2, ""id"": 3895, ""name"": ""Michael Caine""}]","[{""credit_id"": ""52fe4781c3a36847f8139855"", ""department"": ""Directing"", ""gender"": 2, ""id"": 525, ""job"": ""Director"", ""name"": ""Christopher Nolan""}]"
49529,John Carter,"[{""cast_id"": 5, ""character"": ""John Carter"", ""credit_id"": ""52fe479ac3a36847f813e68f"", ""gender"": 2, ""id"": 60900, ""name"": ""Taylor Kitsch""}, {""cast_id"": 7, ""character"": ""Dejah Thoris"", ""credit_id"": ""52fe479ac3a36847f813e697"", ""gender"": 1, ""id"": 21044, ""name"": ""Lynn Collins""}]","[{""credit_id"": ""52fe479ac3a36847f813e669"", ""department"": ""Directing"", ""gender"": 2, ""id"": 7, ""job"": ""Director"", ""name"": ""Andrew Stanton""}]"
19995,Avatar,"[{""cast_id"": 242, ""character"": ""Jake Sully"", ""credit_id"": ""5602a8a7c3a3685532001c9a"", ""gender"": 2, ""id"": 65731, ""name"": ""Sam Worthington""}, {""cast_id"": 3, ""character"": ""Neytiri"", ""credit_id"": ""52fe48009251416c750ac9dd"", ""gender"": 1, ""id"": 8691, ""name"": ""Zoe Saldana""}]","[{""credit_id"": ""52fe48009251416c750ac9c3"", ""department"": ""Directing"", ""gender"": 2, ""id"": 2710, ""job"": ""Director"", ""name"": ""James Cameron""}]"
"""

# Load the string data into pandas DataFrames
movies = pd.read_csv(io.StringIO(movie_data_string))
credits = pd.read_csv(io.StringIO(credits_data_string))

# Merge the two dataframes on the 'movie_id' column
movies = movies.merge(credits, on='movie_id')

# We only need a few columns for our content-based recommender
movies = movies[['movie_id', 'title_x', 'overview', 'genres', 'keywords', 'cast', 'crew']]
movies.rename(columns={'title_x': 'title'}, inplace=True)


# --- 2. Data Preprocessing and Feature Engineering ---

# Check for and handle missing data
movies.dropna(inplace=True)

# Helper function to parse the stringified JSON-like columns
def convert(obj):
    """Safely evaluates a stringified list and extracts names."""
    names = []
    try:
        for i in ast.literal_eval(obj):
            names.append(i['name'])
    except (ValueError, SyntaxError):
        pass # Ignore errors for malformed strings
    return names

# Apply the conversion function to 'genres' and 'keywords'
movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)

# Helper function to get the top 3 cast members
def get_top_cast(obj):
    """Extracts the names of the top 3 actors."""
    names = []
    counter = 0
    try:
        for i in ast.literal_eval(obj):
            if counter != 3:
                names.append(i['name'])
                counter += 1
            else:
                break
    except (ValueError, SyntaxError):
        pass
    return names

movies['cast'] = movies['cast'].apply(get_top_cast)

# Helper function to get the director's name from the crew list
def get_director(obj):
    """Extracts the director's name from the crew feature."""
    names = []
    try:
        for i in ast.literal_eval(obj):
            if i['job'] == 'Director':
                names.append(i['name'])
                break # We only need one director
    except (ValueError, SyntaxError):
        pass
    return names

movies['crew'] = movies['crew'].apply(get_director)

# The 'overview' is a string, but we want it as a list of words
movies['overview'] = movies['overview'].apply(lambda x: x.split())

# Now, we'll remove spaces from all names to create unique tags
# e.g., "Sam Worthington" becomes "SamWorthington"
def remove_spaces(word_list):
    return [i.replace(" ", "") for i in word_list]

movies['genres'] = movies['genres'].apply(remove_spaces)
movies['keywords'] = movies['keywords'].apply(remove_spaces)
movies['cast'] = movies['cast'].apply(remove_spaces)
movies['crew'] = movies['crew'].apply(remove_spaces)

# Combine all the feature columns into a single 'tags' column
movies['tags'] = movies['overview'] + movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew']

# Create a new, cleaner dataframe
new_df = movies[['movie_id', 'title', 'tags']]

# Convert the list of tags back into a single string
new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x))

# Convert tags to lowercase for consistency
new_df['tags'] = new_df['tags'].apply(lambda x: x.lower())


# --- 3. Text Vectorization ---

# We will use TF-IDF (Term Frequency-Inverse Document Frequency) to convert
# the text data in 'tags' into a numerical matrix. This helps in quantifying
# the importance of each word in the context of all movies.

# Initialize the vectorizer
# max_features: limits the number of features (words) to the top 5000
# stop_words: removes common English words like 'the', 'a', 'in'
tfidf = TfidfVectorizer(max_features=5000, stop_words='english')

# Fit and transform the 'tags' column
vectors = tfidf.fit_transform(new_df['tags']).toarray()


# --- 4. Calculating Similarity ---

# We will use cosine similarity to measure the similarity between movie vectors.
# A higher cosine similarity score means the movies are more alike in content.
similarity = cosine_similarity(vectors)


# --- 5. The Recommendation Function ---

def recommend(movie_title, num_recommendations=5):
    """
    Recommends movies similar to the one provided by the user.

    Args:
        movie_title (str): The title of the movie to get recommendations for.
        num_recommendations (int): The number of similar movies to return.

    Returns:
        list: A list of recommended movie titles.
    """
    try:
        # Find the index of the movie that matches the title
        movie_index = new_df[new_df['title'] == movie_title].index[0]

        # Get the pairwise similarity scores for this movie
        distances = similarity[movie_index]

        # Sort the movies based on the similarity scores
        # We use enumerate to keep track of the original index
        # We sort in reverse to get the highest scores first
        movies_list = sorted(list(enumerate(distances)), reverse=True, key=lambda x: x[1])

        print(f"\nRecommendations for '{movie_title}':")
        recommended_movies = []
        # We start from index 1 to skip the movie itself (which has a similarity of 1.0)
        for i in movies_list[1:num_recommendations+1]:
            recommended_title = new_df.iloc[i[0]].title
            recommended_movies.append(recommended_title)
            print(f"- {recommended_title}")
        
        return recommended_movies

    except IndexError:
        print(f"\nSorry, the movie '{movie_title}' was not found in our dataset.")
        return []

# --- 6. Example Usage ---

# Let's get recommendations for a movie from our dataset
recommend('The Dark Knight Rises', num_recommendations=3)
recommend('Avatar', num_recommendations=3)

# Example of a movie not in the dataset
recommend('Inception', num_recommendations=3)
