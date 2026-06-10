from pathlib import Path
from collections import Counter
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np

def analyze_graph(graph_path, output_prefix, directed=False):
    G = nx.read_gexf(graph_path)

    num_nodes = G.number_of_nodes()
    num_edges = G.number_of_edges()
    degrees = [deg for _, deg in G.degree()]
    avg_degree = sum(degrees) / len(degrees) if degrees else 0

    # Componentes
    if directed:
        components = list(nx.strongly_connected_components(G))
    else:
        components = list(nx.connected_components(G))

    num_components = len(components)
    component_sizes = [len(c) for c in components]

    # Salvar resumo
    summary_path = output_prefix.with_suffix(".txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Grafo: {graph_path.name}\n")
        f.write(f"Número de vértices: {num_nodes}\n")
        f.write(f"Número de arestas: {num_edges}\n")
        f.write(f"Grau médio: {avg_degree:.4f}\n")
        f.write(f"Número de componentes: {num_components}\n")
        f.write(f"Tamanho da maior componente: {max(component_sizes) if component_sizes else 0}\n")

    # Degree distribution
    plt.figure(figsize=(8, 5))
    plt.hist(degrees, bins=30)
    plt.xlabel("Grau")
    plt.ylabel("Frequência")
    plt.title(f"Distribuição dos graus - {graph_path.stem}")
    plt.tight_layout()
    plt.savefig(output_prefix.parent / f"{output_prefix.stem}_degree_distribution.png", dpi=200)
    plt.close()

    # Component size distribution
    size_counts = Counter(component_sizes)
    x = sorted(size_counts.keys())
    y = [size_counts[size] for size in x]

    plt.figure(figsize=(8, 5))
    plt.bar(x, y)
    plt.xlabel("Tamanho da componente")
    plt.ylabel("Número de componentes")
    plt.title(f"Distribuição dos tamanhos das componentes - {graph_path.stem}")
    plt.tight_layout()
    plt.savefig(output_prefix.parent / f"{output_prefix.stem}_component_sizes.png", dpi=200)
    plt.close()

    # Visualização
    plt.figure(figsize=(8, 8))
    pos = nx.spring_layout(G, seed=42)
    nx.draw(
        G,
        pos,
        node_size=20,
        width=0.2,
        with_labels=False
    )
    plt.title(f"Visualização do grafo - {graph_path.stem}")
    plt.tight_layout()
    plt.savefig(output_prefix.parent / f"{output_prefix.stem}_visualization.png", dpi=200)
    plt.close()

    print(f"Análise concluída para {graph_path.name}")
    print(f"Resumo salvo em: {summary_path}")

def main():
    project_dir = Path(__file__).resolve().parent.parent
    graphs_dir = project_dir / "data" / "graphs"
    results_dir = project_dir / "results"
    figures_dir = project_dir / "figures"

    results_dir.mkdir(exist_ok=True)
    figures_dir.mkdir(exist_ok=True)

    # Analisar grafo de similaridades de usuários
    analyze_graph(
        graph_path=graphs_dir / "user_similarity_graph.gexf",
        output_prefix=results_dir / "user_similarity_graph_summary",
        directed=False
    )

    # Analisar grafo bipartido
    analyze_graph(
        graph_path=graphs_dir / "user_movie_bipartite.gexf",
        output_prefix=results_dir / "user_movie_bipartite_summary",
        directed=False
    )

if __name__ == "__main__":
    main()