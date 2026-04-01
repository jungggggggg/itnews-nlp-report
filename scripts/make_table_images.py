import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

# -----------------------------
# 한글 폰트 설정
# -----------------------------
available = {f.name for f in fm.fontManager.ttflist}
font_name = "AppleGothic" if "AppleGothic" in available else list(available)[0]
plt.rcParams["font.family"] = font_name
plt.rcParams["axes.unicode_minus"] = False

BASE = Path(".")
OUT = BASE / "outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

def clean_str(x):
    s = str(x).strip()
    s = s.strip('"').strip("'")
    return s

def render_table_image(df, out_path, col_labels=("항목", "값"), figsize=(6.2, 3.4), fontsize=12, scale=(1.2, 2.0)):
    fig, ax = plt.subplots(figsize=figsize)
    ax.axis("off")

    tbl = ax.table(
        cellText=df.values,
        colLabels=list(col_labels),
        loc="center"
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(fontsize)
    tbl.scale(*scale)

    for (r, c), cell in tbl.get_celld().items():
        cell.set_linewidth(1.5)
        if r == 0:
            cell.set_text_props(weight="bold")

    plt.tight_layout()
    plt.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close()

# -----------------------------
# 1) corpus_summary_table.png
# -----------------------------
corpus_csv = BASE / "outputs" / "tables" / "corpus_summary.csv"
corpus_df = pd.read_csv(corpus_csv)
row = corpus_df.iloc[0]

corpus_table = pd.DataFrame({
    "항목": ["기사 수", "문장 수", "어절 수", "토큰 수", "명사 수", "고유 명사 수"],
    "값": [
        f"{int(row['article_count']):,}",
        f"{int(row['sentence_count']):,}",
        f"{int(row['eojeol_count']):,}",
        f"{int(row['token_count']):,}",
        f"{int(row['noun_count']):,}",
        f"{int(row['unique_noun_count']):,}",
    ]
})

render_table_image(
    corpus_table,
    OUT / "corpus_summary_table.png",
    col_labels=("항목", "값"),
    figsize=(6.2, 3.4),
    fontsize=12,
    scale=(1.2, 2.0)
)

# -----------------------------
# 2) neo4j_summary_table.png
#    materials/raw_results/neo4j_node_counts.txt
#    materials/raw_results/neo4j_relation_counts.txt
# -----------------------------
node_txt = BASE / "materials" / "raw_results" / "neo4j_node_counts.txt"
rel_txt = BASE / "materials" / "raw_results" / "neo4j_relation_counts.txt"

node_df = pd.read_csv(node_txt, skipinitialspace=True)
node_df.columns = [clean_str(c) for c in node_df.columns]

rel_df = pd.read_csv(rel_txt, skipinitialspace=True)
rel_df.columns = [clean_str(c) for c in rel_df.columns]

# 노드 이름 정리: ["Topic"] -> Topic
def normalize_label(x):
    s = clean_str(x)
    s = s.replace('["', '').replace('"]', '')
    s = s.replace("[", "").replace("]", "")
    s = s.replace('"', "")
    return s

node_df["labels"] = node_df["labels"].apply(normalize_label)
rel_df["relation"] = rel_df["relation"].apply(clean_str)

neo4j_table = pd.DataFrame({
    "항목": list(node_df["labels"]) + list(rel_df["relation"]),
    "개수": [f"{int(x):,}" for x in list(node_df["count"]) + list(rel_df["count"])]
})

render_table_image(
    neo4j_table,
    OUT / "neo4j_summary_table.png",
    col_labels=("항목", "개수"),
    figsize=(6.2, 5.2),
    fontsize=11,
    scale=(1.2, 1.7)
)

print("완료:")
print("-", OUT / "corpus_summary_table.png")
print("-", OUT / "neo4j_summary_table.png")
