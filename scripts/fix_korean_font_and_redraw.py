from pathlib import Path
from collections import Counter
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import networkx as nx

# 1) 한글 폰트 자동 선택
preferred_fonts = ["AppleGothic", "NanumGothic", "Malgun Gothic"]
available = {f.name for f in fm.fontManager.ttflist}

font_name = None
for f in preferred_fonts:
    if f in available:
        font_name = f
        break

if font_name is None:
    raise RuntimeError(
        f"한글 폰트를 찾지 못했습니다. 사용 가능한 폰트 예시: {sorted(list(available))[:30]}"
    )

plt.rcParams["font.family"] = font_name
plt.rcParams["axes.unicode_minus"] = False

print("사용 폰트:", font_name)

BASE = Path(".")
OUT = BASE / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# 2) top20_nouns 다시 그리기
noun_path = BASE / "outputs" / "tables" / "noun_top50.csv"
if noun_path.exists():
    noun_df = pd.read_csv(noun_path).head(20)
    plt.figure(figsize=(12, 6))
    plt.bar(noun_df["noun"].astype(str), noun_df["freq"])
    plt.xticks(rotation=45, ha="right")
    plt.title("IT 뉴스 말뭉치 상위 20개 명사")
    plt.tight_layout()
    plt.savefig(OUT / "top20_nouns_korean_fixed.png", dpi=200)
    plt.close()

# 3) KG 막대그래프 다시 그리기
def draw_bar(csv_path, label_col, value_col, title, out_name, topn=10):
    if not csv_path.exists():
        return
    df = pd.read_csv(csv_path).head(topn)
    plt.figure(figsize=(10, 6))
    plt.bar(df[label_col].astype(str), df[value_col])
    plt.xticks(rotation=45, ha="right")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUT / out_name, dpi=200)
    plt.close()

draw_bar(
    BASE / "materials" / "clean_results" / "top_companies_clean.csv",
    "company_norm",
    "mentions",
    "IT 뉴스 KG 상위 기업",
    "kg_top_companies_korean_fixed.png",
    topn=10,
)

draw_bar(
    BASE / "materials" / "clean_results" / "top_technologies_clean.csv",
    "technology_norm",
    "mentions",
    "IT 뉴스 KG 상위 기술",
    "kg_top_technologies_korean_fixed.png",
    topn=10,
)

draw_bar(
    BASE / "materials" / "clean_results" / "top_topics_clean.csv",
    "topic_norm",
    "mentions",
    "IT 뉴스 KG 상위 토픽",
    "kg_top_topics_korean_fixed.png",
    topn=10,
)

# 4) 동시출현 네트워크 다시 그리기
edge_path = BASE / "outputs" / "tables" / "cooccurrence_edges_top150.csv"
if edge_path.exists():
    edge_df = pd.read_csv(edge_path).head(60)

    G = nx.Graph()
    for _, r in edge_df.iterrows():
        G.add_edge(str(r["source"]), str(r["target"]), weight=float(r["weight"]))

    plt.figure(figsize=(12, 10))
    pos = nx.spring_layout(G, seed=42, k=0.8)
    weights = [G[u][v]["weight"] for u, v in G.edges()]
    nx.draw_networkx(
        G,
        pos,
        with_labels=True,
        font_size=9,
        font_family=font_name,
        node_size=900,
        width=[max(1.0, w * 0.15) for w in weights],
    )
    plt.title("단어 동시출현 네트워크")
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(OUT / "cooccurrence_network_korean_fixed.png", dpi=200)
    plt.close()

print("\n생성 완료:")
for p in sorted(OUT.glob("*korean_fixed.png")):
    print("-", p)
