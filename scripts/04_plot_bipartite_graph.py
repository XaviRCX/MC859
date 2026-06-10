from pathlib import Path
import random
import networkx as nx
import matplotlib.pyplot as plt

def main():
    
    # Paths
    project_dir = Path(__file__).resolve().parent.parent
    graph_path = project_dir / "data" / "graphs" / "user_movie_bipartite.gexf"
    figures_dir = project_dir / "figures"
    figures_dir.mkdir(parents=True, exist_ok=True)

    output_path = figures_dir / "user_movie_bipartite_layout.png"

    
    # Load grafo
    G = nx.read_gexf(graph_path)

    users = [n for n, d in G.nodes(data=True) if d.get("node_type") == "user"]
    movies = [n for n, d in G.nodes(data=True) if d.get("node_type") == "movie"]

    print(f"Usuários: {len(users)}")
    print(f"Filmes: {len(movies)}")
    print(f"O grafo é bipartido? {nx.is_bipartite(G)}")
    
    max_users = 120
    max_movies = 180

    if len(users) > max_users:
        users_sample = random.sample(users, max_users)
    else:
        users_sample = users

    connected_movies = set()
    for u in users_sample:
        connected_movies.update(G.neighbors(u))

    connected_movies = [m for m in connected_movies if m in movies]

    if len(connected_movies) > max_movies:
        movies_sample = random.sample(connected_movies, max_movies)
    else:
        movies_sample = connected_movies

    selected_nodes = set(users_sample) | set(movies_sample)
    H = G.subgraph(selected_nodes).copy()

    isolated = list(nx.isolates(H))
    H.remove_nodes_from(isolated)

    users_plot = [n for n, d in H.nodes(data=True) if d.get("node_type") == "user"]
    movies_plot = [n for n, d in H.nodes(data=True) if d.get("node_type") == "movie"]

    pos = {}

    users_sorted = sorted(users_plot)
    for i, node in enumerate(users_sorted):
        pos[node] = (0, -i)

    movies_sorted = sorted(movies_plot)
    for i, node in enumerate(movies_sorted):
        pos[node] = (1, -i)

    
    # Plotar
    
    plt.figure(figsize=(14, 10))

    nx.draw_networkx_edges(
        H,
        pos,
        alpha=0.18,
        width=0.5
    )

    nx.draw_networkx_nodes(
        H,
        pos,
        nodelist=users_sorted,
        node_size=35,
        label="Usuários"
    )

    nx.draw_networkx_nodes(
        H,
        pos,
        nodelist=movies_sorted,
        node_size=20,
        label="Filmes"
    )

    plt.title("Visualização bipartida do grafo usuário-filme")
    plt.legend()
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=250)
    plt.close()

    print(f"Imagem salva em: {output_path}")
    print(f"Nós plotados: {H.number_of_nodes()}")
    print(f"Arestas plotadas: {H.number_of_edges()}")

if __name__ == "__main__":
    main()