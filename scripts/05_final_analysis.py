from pathlib import Path
import json
from collections import Counter

import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from networkx.algorithms.community import greedy_modularity_communities, modularity

SEED = 42
N_SIMULACOES = 1000
ATRIBUTO = "favorite_genre"


def fracao_mesmo_genero(G):
    total = 0
    mesmo = 0

    for u, v in G.edges():
        gu = G.nodes[u].get(ATRIBUTO, "Unknown")
        gv = G.nodes[v].get(ATRIBUTO, "Unknown")

        if gu == "Unknown" or gv == "Unknown":
            continue

        total += 1
        if gu == gv:
            mesmo += 1

    return mesmo / total


def teste_nulo(G):
    rng = np.random.default_rng(SEED)
    nodes = list(G.nodes())
    generos = [G.nodes[n][ATRIBUTO] for n in nodes]

    obs_fracao = fracao_mesmo_genero(G)
    obs_assort = nx.attribute_assortativity_coefficient(G, ATRIBUTO)

    valores_fracao = []
    valores_assort = []
    H = G.copy()

    for _ in range(N_SIMULACOES):
        embaralhado = generos.copy()
        rng.shuffle(embaralhado)

        for node, genero in zip(nodes, embaralhado):
            H.nodes[node][ATRIBUTO] = genero

        valores_fracao.append(fracao_mesmo_genero(H))
        valores_assort.append(nx.attribute_assortativity_coefficient(H, ATRIBUTO))

    valores_fracao = np.array(valores_fracao)
    valores_assort = np.array(valores_assort)

    def resumo(valor_observado, valores_nulos):
        media = float(np.mean(valores_nulos))
        desvio = float(np.std(valores_nulos, ddof=1))
        z = float((valor_observado - media) / desvio)
        p = float((np.sum(valores_nulos >= valor_observado) + 1) / (len(valores_nulos) + 1))
        return media, desvio, z, p

    media_f, desvio_f, z_f, p_f = resumo(obs_fracao, valores_fracao)
    media_a, desvio_a, z_a, p_a = resumo(obs_assort, valores_assort)

    resultados = {
        "observed_same_genre_edge_fraction": float(obs_fracao),
        "null_same_genre_edge_fraction_mean": media_f,
        "null_same_genre_edge_fraction_std": desvio_f,
        "same_genre_edge_fraction_z_score": z_f,
        "same_genre_edge_fraction_empirical_p_value": p_f,
        "observed_assortativity": float(obs_assort),
        "null_assortativity_mean": media_a,
        "null_assortativity_std": desvio_a,
        "assortativity_z_score": z_a,
        "assortativity_empirical_p_value": p_a,
        "n_null_simulations": N_SIMULACOES,
    }

    dados_nulos = pd.DataFrame({
        "same_genre_edge_fraction": valores_fracao,
        "assortativity": valores_assort,
    })

    return resultados, dados_nulos


def estatisticas_comunidades(G, comunidades):
    linhas = []
    node_community = {}

    for cid, comunidade in enumerate(comunidades):
        generos = [G.nodes[n][ATRIBUTO] for n in comunidade]
        contagem = Counter(generos)
        genero_principal, qtd = contagem.most_common(1)[0]

        for node in comunidade:
            node_community[node] = cid

        linhas.append({
            "community_id": cid,
            "size": len(comunidade),
            "dominant_genre": genero_principal,
            "dominant_count": qtd,
            "purity": qtd / len(comunidade),
            "top_genres": str(contagem.most_common(5)),
        })

    return pd.DataFrame(linhas), node_community


def metricas_nos(G, node_community):
    grau = dict(G.degree())
    grau_ponderado = dict(G.degree(weight="weight"))
    centralidade_grau = nx.degree_centrality(G)
    clustering = nx.clustering(G, weight="weight")

    linhas = []
    for node in G.nodes():
        linhas.append({
            "node": node,
            "userId": G.nodes[node].get("userId", node),
            "favorite_genre": G.nodes[node].get(ATRIBUTO, "Unknown"),
            "community_id": node_community[node],
            "degree": grau[node],
            "weighted_degree": grau_ponderado[node],
            "degree_centrality": centralidade_grau[node],
            "clustering": clustering[node],
        })

    return pd.DataFrame(linhas).sort_values("degree", ascending=False)


def salvar_grafico_graus(G, caminho):
    graus = [d for _, d in G.degree()]
    plt.figure(figsize=(8, 5))
    plt.hist(graus, bins=range(min(graus), max(graus) + 2), edgecolor="black")
    plt.xlabel("Grau")
    plt.ylabel("Frequência")
    plt.title("Distribuição dos graus")
    plt.tight_layout()
    plt.savefig(caminho, dpi=250)
    plt.close()


def salvar_histograma(valores, observado, titulo, xlabel, caminho):
    plt.figure(figsize=(8, 5))
    plt.hist(valores, bins=30, edgecolor="black")
    plt.axvline(observado, linestyle="--", linewidth=2, label="Observado")
    plt.xlabel(xlabel)
    plt.ylabel("Frequência")
    plt.title(titulo)
    plt.legend()
    plt.tight_layout()
    plt.savefig(caminho, dpi=250)
    plt.close()


def main():
    project_dir = Path(__file__).resolve().parent.parent
    graph_path = project_dir / "data" / "graphs" / "user_similarity_graph.gexf"
    results_dir = project_dir / "results" / "final"
    figures_dir = project_dir / "figures" / "final"

    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    G = nx.read_gexf(graph_path)
    G = G.to_undirected()
    G.remove_edges_from(nx.selfloop_edges(G))

    graus = [d for _, d in G.degree()]
    componentes = list(nx.connected_components(G))
    maior_componente = max(componentes, key=len)
    H = G.subgraph(maior_componente).copy()

    comunidades = list(greedy_modularity_communities(G, weight="weight"))
    df_comunidades, node_community = estatisticas_comunidades(G, comunidades)
    df_nos = metricas_nos(G, node_community)
    homofilia, df_nulo = teste_nulo(G)

    metricas = {
        "graph": {
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
            "avg_degree": float(np.mean(graus)),
            "min_degree": int(min(graus)),
            "max_degree": int(max(graus)),
            "density": float(nx.density(G)),
            "n_components": len(componentes),
            "largest_component_size": len(maior_componente),
            "avg_clustering": float(nx.average_clustering(G, weight="weight")),
            "transitivity": float(nx.transitivity(G)),
            "avg_shortest_path_largest_component": float(nx.average_shortest_path_length(H)),
            "diameter_largest_component": int(nx.diameter(H)),
        },
        "communities": {
            "n_communities": len(comunidades),
            "modularity": float(modularity(G, comunidades, weight="weight")),
            "largest_community_size": int(df_comunidades["size"].max()),
            "mean_community_purity": float(df_comunidades["purity"].mean()),
        },
        "homophily": homofilia,
    }

    with open(results_dir / "final_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metricas, f, indent=4, ensure_ascii=False)

    with open(results_dir / "final_summary.txt", "w", encoding="utf-8") as f:
        f.write(json.dumps(metricas, indent=4, ensure_ascii=False))

    df_comunidades.to_csv(results_dir / "community_stats.csv", index=False)
    df_nos.to_csv(results_dir / "node_metrics.csv", index=False)
    df_nulo.to_csv(results_dir / "null_model_results.csv", index=False)

    salvar_grafico_graus(G, figures_dir / "similarity_degree_distribution.png")
    salvar_histograma(
        df_nulo["assortativity"],
        homofilia["observed_assortativity"],
        "Modelo nulo - assortatividade",
        "Assortatividade",
        figures_dir / "null_assortativity.png",
    )
    salvar_histograma(
        df_nulo["same_genre_edge_fraction"],
        homofilia["observed_same_genre_edge_fraction"],
        "Modelo nulo - arestas com mesmo gênero",
        "Fração de arestas com mesmo gênero",
        figures_dir / "null_same_genre_fraction.png",
    )

    print("Análise final concluída.")
    print(f"Resultados: {results_dir}")
    print(f"Figuras: {figures_dir}")


if __name__ == "__main__":
    main()
