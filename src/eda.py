"""Əsas vizuallaşdırma (EDA). Qrafiklər outputs/figures/ qovluğuna yazılır.

İşə salmaq:
    python src/eda.py
"""
import matplotlib

matplotlib.use("Agg")  # pəncərə açmadan faylə yazır (PyCharm-da donmur)
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from config import FIGURES_DIR, NUMERIC_FEATURES, TARGET
from data_prep import clean, load_raw

sns.set_theme(style="whitegrid")


def save(fig, name):
    path = FIGURES_DIR / name
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print("Saxlanıldı:", path)


def make_all_plots(df):
    # 1) Qiymətin paylanması (sağa əyilmiş olub-olmadığını görmək üçün log şkala da)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    sns.histplot(df[TARGET], bins=60, ax=axes[0])
    axes[0].set_title("Qiymətin paylanması (AZN)")
    sns.histplot(np.log10(df[TARGET]), bins=60, ax=axes[1])
    axes[1].set_title("log10(qiymət) paylanması")
    save(fig, "01_price_distribution.png")

    # 2) Qiymət və sahə
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.scatterplot(data=df, x="area", y=TARGET, hue="category", alpha=0.3, s=10, ax=ax)
    ax.set_title("Sahə (m²) və qiymət (AZN)")
    save(fig, "02_price_vs_area.png")

    # 3) Yeni və köhnə tikili
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.boxplot(data=df, x="category", y=TARGET, showfliers=False, ax=ax)
    ax.set_title("Tikili növünə görə qiymət")
    save(fig, "03_price_by_category.png")

    # 4) Otaq sayı
    sub = df[df["room_number"].between(1, 8)]
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.boxplot(x=sub["room_number"].astype(int), y=sub[TARGET], showfliers=False, ax=ax)
    ax.set_xlabel("Otaq sayı")
    ax.set_title("Otaq sayına görə qiymət")
    save(fig, "04_price_by_rooms.png")

    # 5) Ən çox elanı olan 15 məkan üzrə median qiymət
    top = df["location"].value_counts().head(15).index
    med = df[df["location"].isin(top)].groupby("location")[TARGET].median().sort_values()
    fig, ax = plt.subplots(figsize=(8, 6))
    med.plot.barh(ax=ax)
    ax.set_xlabel("Median qiymət (AZN)")
    ax.set_title("Ən çox elanı olan 15 məkanda median qiymət")
    save(fig, "05_median_price_by_location.png")

    # 6) Rəqəmsal sütunlar arasında korrelyasiya
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(df[NUMERIC_FEATURES + [TARGET]].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", ax=ax)
    ax.set_title("Korrelyasiya matrisi")
    save(fig, "06_correlation_heatmap.png")


if __name__ == "__main__":
    clean_df, _ = clean(load_raw())
    make_all_plots(clean_df)
    print("\nEDA bitdi.")
