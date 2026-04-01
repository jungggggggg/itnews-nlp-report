from pathlib import Path
import pandas as pd

RAW = Path("materials/raw_results")
OUT = Path("materials/clean_results")
OUT.mkdir(parents=True, exist_ok=True)

company_map = {
    "Google": "구글",
    "MS": "마이크로소프트",
    "MS (Microsoft)": "마이크로소프트",
    "MS (마이크로소프트)": "마이크로소프트",
    "Microsoft": "마이크로소프트",
    "한국HP": "HP",
    "다음커뮤니케이션": "다음",
    "Apple": "애플",
    "Amazon": "아마존",
    "AOL (애틀랜티 온라인)": "AOL",
    "Alatavista": "AltaVista",
    "LG IBM": "LGIBM",
}

technology_map = {
    "검색 엔진": "검색엔진",
    "AI": "인공지능",
    "Artificial Intelligence": "인공지능",
    "SW": "소프트웨어",
    "PC": "개인용컴퓨터",
}

topic_map = {
    "Artificial Intelligence": "인공지능",
    "AI": "인공지능",
    "IT Industry": "IT 산업",
    "IT업계": "IT 산업",
    "IT 기업": "IT 산업",
}

def norm(x, mapping):
    x = str(x).strip()
    return mapping.get(x, x)

def read_clean_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, skipinitialspace=True)
    df.columns = [str(c).strip() for c in df.columns]
    for c in df.columns:
        if df[c].dtype == "object":
            df[c] = df[c].astype(str).str.strip().str.strip('"')
    return df

# 1) company
df = read_clean_csv(RAW / "top_companies.txt")
company_clean = (
    df.assign(company_norm=df["company"].apply(lambda x: norm(x, company_map)))
      .groupby("company_norm", as_index=False)["mentions"]
      .sum()
      .sort_values("mentions", ascending=False)
)
company_clean.to_csv(OUT / "top_companies_clean.csv", index=False, encoding="utf-8-sig")

# 2) technology
df = read_clean_csv(RAW / "top_technologies.txt")
tech_clean = (
    df.assign(technology_norm=df["technology"].apply(lambda x: norm(x, technology_map)))
      .groupby("technology_norm", as_index=False)["mentions"]
      .sum()
      .sort_values("mentions", ascending=False)
)
tech_clean.to_csv(OUT / "top_technologies_clean.csv", index=False, encoding="utf-8-sig")

# 3) topic
df = read_clean_csv(RAW / "top_topics.txt")
topic_clean = (
    df.assign(topic_norm=df["topic"].apply(lambda x: norm(x, topic_map)))
      .groupby("topic_norm", as_index=False)["mentions"]
      .sum()
      .sort_values("mentions", ascending=False)
)
topic_clean.to_csv(OUT / "top_topics_clean.csv", index=False, encoding="utf-8-sig")

# 4) company-technology pairs
df = read_clean_csv(RAW / "top_company_technology_pairs.txt")
pair_ct_clean = (
    df.assign(
        company_norm=df["company"].apply(lambda x: norm(x, company_map)),
        technology_norm=df["technology"].apply(lambda x: norm(x, technology_map)),
    )
    .groupby(["company_norm", "technology_norm"], as_index=False)["article_count"]
    .sum()
    .sort_values("article_count", ascending=False)
)
pair_ct_clean.to_csv(OUT / "top_company_technology_pairs_clean.csv", index=False, encoding="utf-8-sig")

# 5) company-topic pairs
df = read_clean_csv(RAW / "top_company_topic_pairs.txt")
pair_ctopic_clean = (
    df.assign(
        company_norm=df["company"].apply(lambda x: norm(x, company_map)),
        topic_norm=df["topic"].apply(lambda x: norm(x, topic_map)),
    )
    .groupby(["company_norm", "topic_norm"], as_index=False)["article_count"]
    .sum()
    .sort_values("article_count", ascending=False)
)
pair_ctopic_clean.to_csv(OUT / "top_company_topic_pairs_clean.csv", index=False, encoding="utf-8-sig")

print("완료")
for p in sorted(OUT.glob("*.csv")):
    print("-", p)
