"""Datasetin real strukturunu yoxlayan skript.
Nəticə həm ekrana çıxır, həm də outputs/data_report.txt faylına yazılır.
"""
from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
OUT_DIR.mkdir(exist_ok=True)

lines = []


def log(text=""):
    print(text)
    lines.append(str(text))


csv_files = sorted(DATA_DIR.glob("*.csv"))
if not csv_files:
    sys.exit(f"CSV tapılmadı. Faylı bura qoy: {DATA_DIR}")

path = csv_files[0]
log(f"Fayl: {path.name} (data/ qovluğunda {len(csv_files)} CSV var)")

df = None
for enc in ("utf-8", "utf-8-sig", "cp1251", "latin-1"):
    try:
        df = pd.read_csv(path, encoding=enc)
        log(f"Oxuma uğurlu oldu, encoding: {enc}")
        break
    except Exception as e:
        log(f"{enc} alınmadı: {type(e).__name__}")
if df is None:
    sys.exit("Fayl oxuna bilmədi.")

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", None)

log(f"\nSətir sayı: {df.shape[0]}, sütun sayı: {df.shape[1]}")
log("\n--- Sütunlar, tip, boş say, unikal say ---")
info = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "bos": df.isna().sum(),
    "unikal": df.nunique(),
})
log(info.to_string())

log(f"\nTam təkrarlanan sətirlər: {df.duplicated().sum()}")

log("\n--- İlk 5 sətir ---")
log(df.head(5).to_string())

num = df.select_dtypes(include="number")
if not num.empty:
    log("\n--- Rəqəmsal sütunların statistikası ---")
    log(num.describe().T.to_string())

obj = df.select_dtypes(exclude="number")
for col in obj.columns:
    log(f"\n--- '{col}' ən çox rast gəlinən 8 dəyər ---")
    log(df[col].value_counts(dropna=False).head(8).to_string())

report = OUT_DIR / "data_report.txt"
report.write_text("\n".join(lines), encoding="utf-8")
log(f"\nHesabat saxlanıldı: {report}")
