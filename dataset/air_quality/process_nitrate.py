import pandas as pd
import numpy as np
from scipy.interpolate import RBFInterpolator
import os


INPUT_FILE = '...'
OUTPUT_DIR = '...'
NITRATE_PARAM_CODE = 88306

TARGET_LAT_RANGE = (20.0, 55.0)
TARGET_LON_RANGE = (-130.0, -60.0)
LAT_BINS = np.arange(20, 55, 0.5)
LON_BINS = np.arange(-130, -60, 0.5)
LON_GRID, LAT_GRID = np.meshgrid(LON_BINS, LAT_BINS)
GRID_POINTS = np.column_stack([LON_GRID.ravel(), LAT_GRID.ravel()])

MONTHS = [1, 4, 7, 10]
DAYS_PER_MONTH = {1: 31, 4: 30, 7: 31, 10: 31}
STEPS_PER_DAY = 4

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("EPA CSN Nitrate Data Preprocessing - 2020")
print("=" * 60)

if not os.path.exists(INPUT_FILE):
    print(f"Error: {INPUT_FILE} not found!" )
    exit(1)

print("\n[1/4] Read CSV...")
df = pd.read_csv(INPUT_FILE, usecols=[
    'Parameter Code', 'Date Local', 'Latitude', 'Longitude', 'Arithmetic Mean'
], low_memory=False)

df = df[df['Parameter Code'] == NITRATE_PARAM_CODE]
df['Date Local'] = pd.to_datetime(df['Date Local'])

df = df[(df['Latitude'] >= 20) & (df['Latitude'] <= 55) &
        (df['Longitude'] >= -130) & (df['Longitude'] <= -60)]

month_filter = df['Date Local'].dt.month.isin(MONTHS)
df = df[month_filter]

df.loc[df['Arithmetic Mean'] < 0, 'Arithmetic Mean'] = 0

print(f"  Number of records: {len(df)}")
print(f"  Value range: [{df['Arithmetic Mean'].min():.4f}, {df['Arithmetic Mean'].max():.4f}] ug/m3")

print("\n[2/4] Spatial RBF interpolation...") 

date_list = []
for month in MONTHS:
    for day in range(1, DAYS_PER_MONTH[month] + 1):
        date_list.append(pd.Timestamp(2020, month, day))

daily_grids = {}
before_interp = {}

for i, date in enumerate(date_list):
    if (i + 1) % 20 == 0:
        print(f"Progress: {i+1}/{len(date_list)} day", end='\r')

    df_day = df[df['Date Local'] == date]

    if len(df_day) < 3:
        continue

    df_day = df_day.copy()
    df_day['Lat_bin'] = (df_day['Latitude'] // 0.5) * 0.5
    df_day['Lon_bin'] = (df_day['Longitude'] // 0.5) * 0.5
    grid_avg = df_day.groupby(['Lat_bin', 'Lon_bin'])['Arithmetic Mean'].mean().reset_index()

    sparse_grid = np.full((70, 140), np.nan, dtype=np.float32)
    for _, row in grid_avg.iterrows():
        lat_idx = int((row['Lat_bin'] - 20) / 0.5)
        lon_idx = int((row['Lon_bin'] + 130) / 0.5)
        if 0 <= lat_idx < 70 and 0 <= lon_idx < 140:
            sparse_grid[lat_idx, lon_idx] = row['Arithmetic Mean']
    before_interp[date] = sparse_grid

    points = grid_avg[['Lon_bin', 'Lat_bin']].values
    values = grid_avg['Arithmetic Mean'].values

    try:
        rbf = RBFInterpolator(points, values, kernel='thin_plate_spline', smoothing=0.1)
        grid = rbf(GRID_POINTS).reshape(70, 140).astype(np.float32)
        grid = np.maximum(grid, 0)
    except:
        grid = sparse_grid.copy()
        grid = np.nan_to_num(grid, 0)

    daily_grids[date] = grid

print(f"\nNumber of days with data: {len(daily_grids)}/{len(date_list)}")

print("\n[3/4]Time interpolation...")

full_daily = np.zeros((len(date_list), 70, 140), dtype=np.float32)
full_daily_before = np.full((len(date_list), 70, 140), np.nan, dtype=np.float32)

data_day_indices = []
for i, date in enumerate(date_list):
    if date in daily_grids:
        full_daily[i] = daily_grids[date]
        data_day_indices.append(i)
    if date in before_interp:
        full_daily_before[i] = before_interp[date]

for i in range(len(date_list)):
    if date_list[i] in daily_grids:
        continue

    prev_idx = None
    next_idx = None
    for di in data_day_indices:
        if di < i:
            prev_idx = di
        elif di > i:
            next_idx = di
            break

    if prev_idx is not None and next_idx is not None:
        weight = (i - prev_idx) / (next_idx - prev_idx)
        full_daily[i] = (1 - weight) * full_daily[prev_idx] + weight * full_daily[next_idx]
    elif prev_idx is not None:
        full_daily[i] = full_daily[prev_idx]
    elif next_idx is not None:
        full_daily[i] = full_daily[next_idx]

print("\n[4/4] Expanding to 6 hours and saving...") 
grids_6h = []
grids_6h_before = []
for i in range(len(date_list)):
    for _ in range(STEPS_PER_DAY):
        grids_6h.append(full_daily[i])
        grids_6h_before.append(full_daily_before[i])

result = np.array(grids_6h, dtype=np.float32)
result_before = np.array(grids_6h_before, dtype=np.float32)

print(f"Finish shap: {result.shape}")  # (492, 70, 140)

out_path = os.path.join(OUTPUT_DIR, '...')
np.save(out_path, result)
print(f"    ✓ {out_path} ({os.path.getsize(out_path)/(1024*1024):.1f} MB)")

out_path_before = os.path.join(OUTPUT_DIR, '...')
np.save(out_path_before, result_before)
print(f"    ✓ {out_path_before} ({os.path.getsize(out_path_before)/(1024*1024):.1f} MB)")

print(f"\nStatistics：")
print(f"Shape： {result.shape}")
print(f"Range： [{result.min():.4f}, {result.max():.4f}] micrograms per cubic meter")
print(f"Mean： {result.mean():.4f}")

print("\nFinish")
