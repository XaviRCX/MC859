from pathlib import Path
import sqlite3
import pandas as pd

def main():
    
    # Paths
    PROJECT_DIR = Path(__file__).resolve().parent.parent
    DATA_DIR = PROJECT_DIR / "data" / "raw" / "ml-latest-small"
    DB_PATH = PROJECT_DIR / "data" / "movielens.db"

    # Checkar existencia das files
    required_files = [
        DATA_DIR / "movies.csv",
        DATA_DIR / "ratings.csv",
        DATA_DIR / "tags.csv",
        DATA_DIR / "links.csv",
    ]

    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(f"Arquivo não encontrado: {file_path}")

    # Ler CSV
    # O pandas lida bem com campos com vírgula entre aspas
    movies = pd.read_csv(DATA_DIR / "movies.csv", encoding="utf-8")
    ratings = pd.read_csv(DATA_DIR / "ratings.csv", encoding="utf-8")
    tags = pd.read_csv(DATA_DIR / "tags.csv", encoding="utf-8")
    links = pd.read_csv(DATA_DIR / "links.csv", encoding="utf-8")
    
    # Basic cleaning e type adjustments
    
    movies["movieId"] = movies["movieId"].astype(int)
    movies["title"] = movies["title"].astype(str)
    movies["genres"] = movies["genres"].astype(str)

    ratings["userId"] = ratings["userId"].astype(int)
    ratings["movieId"] = ratings["movieId"].astype(int)
    ratings["rating"] = ratings["rating"].astype(float)
    ratings["timestamp"] = ratings["timestamp"].astype(int)

    tags["userId"] = tags["userId"].astype(int)
    tags["movieId"] = tags["movieId"].astype(int)
    tags["tag"] = tags["tag"].astype(str)
    tags["timestamp"] = tags["timestamp"].astype(int)

    links["movieId"] = links["movieId"].astype(int)
    links["imdbId"] = pd.to_numeric(links["imdbId"], errors="coerce").astype("Int64")
    links["tmdbId"] = pd.to_numeric(links["tmdbId"], errors="coerce").astype("Int64")

    # Substituir <NA> por None para o SQLite aceitar NULL
    links = links.where(pd.notna(links), None)

    # Build users table from distinct userIds
    user_ids_from_ratings = set(ratings["userId"].unique())
    user_ids_from_tags = set(tags["userId"].unique())
    all_user_ids = sorted(user_ids_from_ratings.union(user_ids_from_tags))

    users = pd.DataFrame({"userId": all_user_ids})
    
    # Build das tabelas movie_genres 
    movie_genres_rows = []

    for _, row in movies.iterrows():
        movie_id = int(row["movieId"])
        genres_text = row["genres"]

        # Mesmo "(no genres listed)" será mantido como um gênero textual
        for genre in str(genres_text).split("|"):
            movie_genres_rows.append((movie_id, genre.strip()))

    movie_genres = pd.DataFrame(movie_genres_rows, columns=["movieId", "genre"])

    # Criar SQLite database
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()

    cur.execute("PRAGMA foreign_keys = ON;")

    # Apagar tabelas antigas, se existirem
    cur.executescript("""
    DROP TABLE IF EXISTS movie_genres;
    DROP TABLE IF EXISTS tags;
    DROP TABLE IF EXISTS ratings;
    DROP TABLE IF EXISTS links;
    DROP TABLE IF EXISTS users;
    DROP TABLE IF EXISTS movies;
    """)

    # Criar tabelas
    cur.executescript("""
    CREATE TABLE movies (
        movieId INTEGER PRIMARY KEY,
        title TEXT NOT NULL,
        genres TEXT NOT NULL
    );

    CREATE TABLE users (
        userId INTEGER PRIMARY KEY
    );

    CREATE TABLE ratings (
        userId INTEGER NOT NULL,
        movieId INTEGER NOT NULL,
        rating REAL NOT NULL,
        timestamp INTEGER NOT NULL,
        PRIMARY KEY (userId, movieId),
        FOREIGN KEY (userId) REFERENCES users(userId),
        FOREIGN KEY (movieId) REFERENCES movies(movieId)
    );

    CREATE TABLE tags (
        userId INTEGER NOT NULL,
        movieId INTEGER NOT NULL,
        tag TEXT,
        timestamp INTEGER,
        FOREIGN KEY (userId) REFERENCES users(userId),
        FOREIGN KEY (movieId) REFERENCES movies(movieId)
    );

    CREATE TABLE links (
        movieId INTEGER PRIMARY KEY,
        imdbId INTEGER,
        tmdbId INTEGER,
        FOREIGN KEY (movieId) REFERENCES movies(movieId)
    );

    CREATE TABLE movie_genres (
        movieId INTEGER NOT NULL,
        genre TEXT NOT NULL,
        FOREIGN KEY (movieId) REFERENCES movies(movieId)
    );
    """)

    # Insert de data   
    movies.to_sql("movies", conn, if_exists="append", index=False)
    users.to_sql("users", conn, if_exists="append", index=False)
    ratings.to_sql("ratings", conn, if_exists="append", index=False)
    tags.to_sql("tags", conn, if_exists="append", index=False)
    links.to_sql("links", conn, if_exists="append", index=False)
    movie_genres.to_sql("movie_genres", conn, if_exists="append", index=False)

    # Create indexes
    cur.executescript("""
    CREATE INDEX idx_ratings_userId ON ratings(userId);
    CREATE INDEX idx_ratings_movieId ON ratings(movieId);
    CREATE INDEX idx_tags_userId ON tags(userId);
    CREATE INDEX idx_tags_movieId ON tags(movieId);
    CREATE INDEX idx_movie_genres_movieId ON movie_genres(movieId);
    CREATE INDEX idx_movie_genres_genre ON movie_genres(genre);
    """)

    conn.commit()

    # Quick validation
    total_movies = cur.execute("SELECT COUNT(*) FROM movies").fetchone()[0]
    total_users = cur.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    total_ratings = cur.execute("SELECT COUNT(*) FROM ratings").fetchone()[0]
    total_tags = cur.execute("SELECT COUNT(*) FROM tags").fetchone()[0]
    total_links = cur.execute("SELECT COUNT(*) FROM links").fetchone()[0]
    total_movie_genres = cur.execute("SELECT COUNT(*) FROM movie_genres").fetchone()[0]

    conn.close()

    print(f"Banco criado com sucesso em: {DB_PATH}")
    print(f"movies: {total_movies}")
    print(f"users: {total_users}")
    print(f"ratings: {total_ratings}")
    print(f"tags: {total_tags}")
    print(f"links: {total_links}")
    print(f"movie_genres: {total_movie_genres}")

if __name__ == "__main__":
    main()