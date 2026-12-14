"""Datasetin yüklənməsi və təmizlənməsi.

Tək başına işlədəndə təmizləmə hesabatını çıxarır:
    python src/data_prep.py
"""
import pandas as pd

from config import (
    CATEGORICAL_FEATURES, FEATURES, MAX_AREA, MAX_BUILDING_FLOORS, MAX_PRICE,
    MAX_PRICE_PER_M2, MAX_ROOMS, MIN_AREA, MIN_PRICE, MIN_PRICE_PER_M2,
    MIN_ROOMS, OUTPUTS_DIR, RAW_CSV, TARGET,
)

VALID_CATEGORIES = ["Yeni tikili", "Köhnə tikili"]


def load_raw(path=RAW_CSV):
    """CSV faylını olduğu kimi oxuyur."""
    if not path.exists():
        raise FileNotFoundError(f"CSV tapılmadı: {path}")
    return pd.read_csv(path, encoding="utf-8")


def parse_price(series):
    """'137 000' -> 137000.0 (rəqəm olmayan hər şey silinir)."""
    digits = series.astype("string").str.replace(r"[^0-9]", "", regex=True)
    return pd.to_numeric(digits, errors="coerce")


def parse_area(series):
    """'234.9 m²' -> 234.9 (vergül nöqtəyə çevrilir, qalan simvollar silinir)."""
    text = series.astype("string").str.replace(",", ".", regex=False)
    text = text.str.replace(r"[^0-9.]", "", regex=True)
    return pd.to_numeric(text, errors="coerce")


def clean(df_raw):
    """Xam datanı təmiz cədvələ çevirir.

    Qaytarır: (təmiz DataFrame, hesabat sətirləri siyahısı).
    Qeyd: price_1m2, url, address və title modelə verilmir.
      - price_1m2 qiymətdən hesablanır -> data leakage olardı
      - url unikal identifikatordur -> proqnoz üçün mənasızdır
      - address (10 mindən çox unikal küçə adı) çox dağınıqdır
      - title-dan yalnız məkan (metro/rayon) və lazım olsa otaq sayı çıxarılır
    """
    steps = [("Xam sətir sayı", len(df_raw))]
    df = df_raw.copy()

    # 1) Mətn sütunlarını rəqəmə çevir
    df[TARGET] = parse_price(df["price"])
    df["area"] = parse_area(df["area"])

    floors = df["floor"].astype("string").str.extract(r"(\d+)\s*/\s*(\d+)")
    df["floor_no"] = pd.to_numeric(floors[0], errors="coerce")
    df["total_floors"] = pd.to_numeric(floors[1], errors="coerce")

    # 2) Başlıqdan məkan: "... 52 m², Nəsimi r." -> "Nəsimi r."
    loc = df["title"].astype("string").str.extract(r"m²,\s*(.+?)\s*$")[0]
    df["location"] = loc.fillna("unknown")

    # 3) room_number boşdursa, başlıqdakı "3 otaqlı" ifadəsindən doldur
    rooms_title = pd.to_numeric(
        df["title"].astype("string").str.extract(r"(\d+)\s*otaqlı")[0], errors="coerce"
    ).astype("float64")
    df["room_number"] = df["room_number"].fillna(rooms_title)

    # 4) mortgage sütununda yalnız 'var' dəyəri var, qalanı boşdur.
    #    Fərziyyə: boş = elanda ipoteka qeyd olunmayıb -> 'yoxdur'
    df["mortgage"] = df["mortgage"].fillna("yoxdur")

    # 5) Əsas sahələri boş olan sətirləri sil (repair boş qala bilər,
    #    onu pipeline-dakı imputer dolduracaq)
    essential = [TARGET, "area", "floor_no", "total_floors", "category", "title_deed"]
    before = len(df)
    df = df.dropna(subset=essential)
    steps.append(("Əsas sahələri boş olan sətirlər silindi", before - len(df)))

    # 6) Yalnız 2 etibarlı tikili növü
    before = len(df)
    df = df[df["category"].isin(VALID_CATEGORIES)]
    steps.append(("Tikili növü etibarsız olan sətirlər silindi", before - len(df)))

    # 7) Təkrarlanan elanlar (url fərqli olsa da, eyni mənzil yenidən yerləşdirilə bilər)
    before = len(df)
    dup_cols = ["title", "address", "floor", TARGET, "repair", "title_deed", "mortgage"]
    df = df.drop_duplicates(subset=dup_cols)
    steps.append(("Məzmunca təkrarlanan elanlar silindi", before - len(df)))

    # 8) Kənar (qeyri-real) dəyərlər: hər qayda yalnız sətrin özünə baxır
    df["price_m2_tmp"] = df[TARGET] / df["area"]
    rules = [
        (f"Sahə {MIN_AREA}-{MAX_AREA} m² aralığından kənar",
         df["area"].between(MIN_AREA, MAX_AREA)),
        (f"Qiymət {MIN_PRICE:,}-{MAX_PRICE:,} AZN aralığından kənar".replace(",", " "),
         df[TARGET].between(MIN_PRICE, MAX_PRICE)),
        (f"1 m² qiyməti {MIN_PRICE_PER_M2}-{MAX_PRICE_PER_M2} AZN aralığından kənar",
         df["price_m2_tmp"].between(MIN_PRICE_PER_M2, MAX_PRICE_PER_M2)),
        (f"Otaq sayı {MIN_ROOMS}-{MAX_ROOMS} aralığından kənar",
         df["room_number"].isna() | df["room_number"].between(MIN_ROOMS, MAX_ROOMS)),
        ("Mərtəbə məntiqsizdir (mərtəbə > bina mərtəbəsi və ya bina > "
         f"{MAX_BUILDING_FLOORS})",
         (df["floor_no"] >= 1) & (df["floor_no"] <= df["total_floors"])
         & (df["total_floors"] <= MAX_BUILDING_FLOORS)),
    ]
    for name, mask in rules:
        mask = mask.reindex(df.index, fill_value=False)
        steps.append((name, int((~mask).sum())))
        df = df[mask]

    steps.append(("Təmiz data (sətir sayı)", len(df)))

    out = df[FEATURES + [TARGET]].reset_index(drop=True)
    for col in CATEGORICAL_FEATURES:
        out[col] = out[col].astype(object)  # sklearn üçün sadə tip
    return out, steps


def print_report(steps, df):
    lines = ["--- Təmizləmə hesabatı ---"]
    for name, n in steps:
        lines.append(f"{name}: {n}")
    lines.append("\n--- Təmiz datada boş dəyərlər ---")
    lines.append(df.isna().sum().to_string())
    lines.append("\n--- Rəqəmsal sütunların statistikası ---")
    lines.append(df.select_dtypes("number").describe().T.round(1).to_string())
    text = "\n".join(lines)
    print(text)
    (OUTPUTS_DIR / "cleaning_report.txt").write_text(text, encoding="utf-8")


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    clean_df, report = clean(load_raw())
    print_report(report, clean_df)
    clean_df.to_csv(OUTPUTS_DIR / "cleaned_listings.csv", index=False, encoding="utf-8")
    print(f"\nTəmiz data saxlanıldı: {OUTPUTS_DIR / 'cleaned_listings.csv'}")
