"""Layihənin bütün ayarları bir yerdə (yollar, sütun adları, təmizləmə hədləri)."""
from pathlib import Path

# --- Yollar ---
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = ROOT / "models"
OUTPUTS_DIR = ROOT / "outputs"
FIGURES_DIR = OUTPUTS_DIR / "figures"
RAW_CSV = DATA_DIR / "house_listings.csv"

for _d in (MODELS_DIR, OUTPUTS_DIR, FIGURES_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# --- Təlim ayarları ---
RANDOM_STATE = 42
TEST_SIZE = 0.2  # 80% təlim, 20% test

# --- Hədəf və xüsusiyyətlər (yalnız datasetdə real mövcud olan sütunlar əsasında) ---
TARGET = "price"  # bina.az elanındakı satış qiyməti (AZN) -> listing/asking price

# area, room_number: birbaşa sütunlardır
# floor_no, total_floors: "floor" sütunundan ("7 / 9") ayrılır
NUMERIC_FEATURES = ["area", "room_number", "floor_no", "total_floors"]

# location: "title" sütunundan çıxarılır (məs. "..., Nəsimi r." -> "Nəsimi r.")
CATEGORICAL_FEATURES = ["category", "location", "title_deed", "repair", "mortgage"]

FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# --- Təmizləmə hədləri (hər sətirə ayrıca tətbiq olunur, test məlumatından hesablanmır) ---
# Bunlar ilkin ağlabatan hədlərdir; data_prep.py-ın çıxışına baxıb dəyişə bilərsən.
MIN_AREA, MAX_AREA = 15, 500                  # m²
MIN_PRICE, MAX_PRICE = 10_000, 3_000_000      # AZN
MIN_PRICE_PER_M2, MAX_PRICE_PER_M2 = 300, 10_000  # AZN/m² (yalnız təmizləmədə istifadə olunur)
MIN_ROOMS, MAX_ROOMS = 1, 10
MAX_BUILDING_FLOORS = 40

# Modeldə OneHot üçün: bundan az rast gələn məkanlar "nadir" qrupuna yığılır
MIN_CATEGORY_FREQUENCY = 20
# Streamlit-də məkan siyahısına düşmək üçün minimum elan sayı
MIN_LOCATION_COUNT = 20
