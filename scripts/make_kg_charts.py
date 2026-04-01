from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

BASE = Path(".")
CLEAN = BASE / "materials" / "clean_results"
OUT = BASE / "outputs" / "figures"

OUT.mkdir(parents=True, exist_ok=True)

def make_bar(csv_name, label_col, value_col, title, out_name, topn=10):
    df = pd.read_csv(CLEAN / csv_name).head(topn)
    plt.figure(figsize=(10, 6))
    plt.bar(df[label_col].astype(str), df[value_col])
    plt.xticks(rotation=45, ha="right")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(OUT / out_name, dpi=200)
    plt.close()

make_bar(
    "top_companies_clean.csv",
    "company_norm",
    "mentions",
    "Top Companies in IT News KG",
    "kg_top_companies.png",
    topn=10
)

make_bar(
    "top_technologies_clean.csv",
    "technology_norm",
    "mentions",
    "Top Technologies in IT News KG",
    "kg_top_technologies.png",
    topn=10
)

make_bar(
    "top_topics_clean.csv",
    "topic_norm",
    "mentions",
    "Top Topics in IT News KG",
    "kg_top_topics.png",
    topn=10
)

print("완료")
print(OUT / "kg_top_companies.png")
print(OUT / "kg_top_technologies.png")
print(OUT / "kg_top_topics.png")
