from pathlib import Path
import sqlite3
import pandas as pd
import numpy as np
import networkx as nx
from sklearn.metrics.pairwise import cosine_similarity

def main():
    
    # Paths
    project_dir = Path(__file__).resolve().parent.parent
    db_path = project_dir / "data" / "movielens.db"
    graphs_dir = project_dir / "data" / "graphs"
    graphs_dir.mkdir(parents=True, exist_ok=True)

    
    # Conectar com o SQLite
    conn = sqlite3.connect(db_path)

    # PART A
    # rating >= 4.0 usuário gostou do filme
    
    query_user_genre = """
    SELECT
        r.userId,
        mg.genre,
        COUNT(*) AS total_liked
    FROM ratings r
    JOIN movie_genres mg
        ON r.movieId = mg.movieId
    WHERE r.rating >= 4.0
      AND mg.genre <> '(no genres listed)'
    GROUP BY r.userId, mg.genre
    ORDER BY r.userId, mg.genre;
    """

    df_user_genre = pd.read_sql_query(query_user_genre, conn)

    if df_user_genre.empty:
        raise ValueError("A consulta retornou vazia. Verifique o banco de dados.")

    # Pivot table: rows = users, columns = genres
    user_genre_matrix = df_user_genre.pivot_table(
        index="userId",
        columns="genre",
        values="total_liked",
        fill_value=0
    )

    # Normalizar por linha para criar preferencias
    user_genre_normalized = user_genre_matrix.div(
        user_genre_matrix.sum(axis=1), axis=0
    ).fillna(0)

    # Genero favorito de cada usuário
    favorite_genre = user_genre_matrix.idxmax(axis=1)

    
    # PART B - Grafo 1: grafo bipartido user-filme
    # usando notas (rating >= 4)
    
    query_bipartite = """
    SELECT
        userId,
        movieId,
        rating
    FROM ratings
    WHERE rating >= 4.0;
    """

    df_bip = pd.read_sql_query(query_bipartite, conn)

    G_bip = nx.Graph()
    G_bip.graph["name"] = "user_movie_bipartite_liked"
    G_bip.graph["description"] = "Bipartite graph of users and positively rated movies"

    # Add nodes usuários
    user_ids = sorted(df_bip["userId"].unique())
    for user_id in user_ids:
        G_bip.add_node(
            f"user_{user_id}",
            node_type="user",
            userId=int(user_id),
            favorite_genre=str(favorite_genre.get(user_id, "Unknown"))
        )

    # Add nodes filmes
    movie_ids = sorted(df_bip["movieId"].unique())
    for movie_id in movie_ids:
        G_bip.add_node(
            f"movie_{movie_id}",
            node_type="movie",
            movieId=int(movie_id)
        )

    # Add edges
    for row in df_bip.itertuples(index=False):
        G_bip.add_edge(
            f"user_{row.userId}",
            f"movie_{row.movieId}",
            weight=float(row.rating),
            interaction="liked_rating"
        )

    bip_path = graphs_dir / "user_movie_bipartite.gexf"
    nx.write_gexf(G_bip, bip_path)

    
    # PART C - Grafo 2: Grafo de similaridades User-user
    # conectar cada usuário aos k usuários mais similares
    
    similarity_matrix = cosine_similarity(user_genre_normalized.values)
    users = user_genre_normalized.index.to_list()

    # number of nearest neighbors (k)
    k = 10

    G_user = nx.Graph()
    G_user.graph["name"] = "user_similarity_graph"
    G_user.graph["description"] = "User-user graph based on cosine similarity of genre preferences"

    # Add nodes de usuários com atributos 
    for user_id in users:
        G_user.add_node(
            str(user_id),
            userId=int(user_id),
            favorite_genre=str(favorite_genre.loc[user_id])
        )

    # Add edges para k nearest neighbors
    for i, user_i in enumerate(users):
        sims = similarity_matrix[i]

        # Juntar similaridades com index do usuário
        candidates = []
        for j, sim in enumerate(sims):
            if i == j:
                continue
            candidates.append((j, sim))

        # sort decrescente por similarity
        candidates.sort(key=lambda x: x[1], reverse=True)

        # Conectar com os top k neighbors
        for j, sim in candidates[:k]:
            user_j = users[j]

            # avoid em zero similaridades
            if sim > 0:
                G_user.add_edge(
                    str(user_i),
                    str(user_j),
                    weight=float(sim)
                )

    user_path = graphs_dir / "user_similarity_graph.gexf"
    nx.write_gexf(G_user, user_path)

    # Salvar user profiles como CSV
    profiles_path = graphs_dir / "user_genre_profiles.csv"
    user_genre_normalized.to_csv(profiles_path)

    conn.close()

    print("Grafos criados com sucesso:")
    print(f"- Bipartido: {bip_path}")
    print(f"- Similaridade entre usuários: {user_path}")
    print(f"- Perfis de gênero: {profiles_path}")
    print()
    print("Resumo:")
    print(f"Grafo bipartido -> nós: {G_bip.number_of_nodes()}, arestas: {G_bip.number_of_edges()}")
    print(f"Grafo usuário-usuário -> nós: {G_user.number_of_nodes()}, arestas: {G_user.number_of_edges()}")


if __name__ == "__main__":
    main()