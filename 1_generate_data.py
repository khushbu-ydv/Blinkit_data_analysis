from pathlib import Path
import numpy as np
import pandas as pd

SEED = 42
N_ROWS = 50000
OUT = Path("data")
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(SEED)

item_types = [
    "fruits and vegetables","snack foods","household","dairy","canned",
    "baking goods","frozen foods","meat","soft drinks","health and hygiene",
    "hard drinks","breads","others","breakfast","seafood"
]
fat_contents = ["low fat","regular"]
outlet_types = ["supermarket type1","supermarket type2","supermarket type3","groccery store"]
outlet_sizes = ["small","medium","high"]
locations=["tier1","tier2","tier3"]
est_years = np.arange(1985,2023)
item_type = rng.choice(item_types, N_ROWS)
outlet_type = rng.choice(outlet_types, N_ROWS, p=[.45 ,.22, .18, .15])
item_mrp = np.round(rng.uniform(25, 270, N_ROWS),2)
item_visibility = np.round(rng.beta(2, 8, N_ROWS),4)
item_weight = np.round(rng.normal(12.5, 4.5, N_ROWS).clip(2, 30),2)
fat= rng.choice(fat_contents, N_ROWS, p=[.62, .38])
outlet_size = rng.choice(outlet_sizes, N_ROWS, p=[.28 , .5, .22])
tier= rng.choice(locations, N_ROWS, p=[.32, .38, .30])
outlet_year= rng.choice(est_years, N_ROWS)
discount= rng.choice([0, .05, .10, .15, .20, .25], N_ROWS, p=[.32, .15, .2, .15, .12, .06])
sales= item_mrp * rng.uniform(.65, 1.45, N_ROWS) * (1-discount)
sales *= np.where(outlet_type == "supermarket type3", 1.12, 1.0)
sales *= np.where(tier == "tier1", 1.08, np.where(tier == "tier3", 0.94, 1.0))
sales = np.round(sales.clip(10, 800), 2)


df = pd.DataFrame({
    "item_identifier":[f"FD{n:06d}" for n in rng.integers(1, 999999, N_ROWS)],
    "Item_type": item_type,
    "Item_fat_content":fat,
    "Item_weight": item_weight,
    "Item_visibility": item_visibility,
    "Item_MRP": item_mrp,
    "Discount_rate": discount,
    "Outlet_identifier": [f"OUT{n:03d}" for n in rng.integers(1, 101, N_ROWS)],
    "Outlet_establishment_year": outlet_year,
    "Outlet_size": outlet_size,
    "Outlet_location_type": tier,
    "Outlet_type": outlet_type,
    "Item_outlet_sales": sales
})

#intentionally add realistic data data-quality problemsfor the cleaning exercises
for col, frac in {"Item_weight": .055, "Outlet_size": 0.45, "Item_visibility": .02}.items():
    idx = rng.choice(df.index, size=int(N_ROWS * frac), replace=False)
    df.loc[idx, col]= np.nan
    
#add inconsistent category labels amd duplicate rows.
fat_idx = rng.choice(df.index, size=800, replace=False) 
df.loc[fat_idx[:270],"Item_fat_content"] = "LF"
df.loc[fat_idx[270:540], "Item_fat_content"] = "low fat"
df.loc[fat_idx[540:], "Item_fat_content"] = "reg"
df = pd.concat([df, df.sample(250, random_state=SEED)], ignore_index=True)
 
path = OUT / "blinkit_raw_data.csv"
df.to_csv(path, index=False)
print(f"Created {path.resolve()} with {len(df):,} rows and {len(df.columns)} columns.")
print("Note: data is synthetic; it is not official blinkit data.")
 