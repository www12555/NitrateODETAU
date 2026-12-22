import numpy as np
import netCDF4 as nc
from scipy.interpolate import RegularGridInterpolator
import pandas as pd
import os

INPUT_FILE = '...'
OUTPUT_FILE = '...'

TARGET_LAT = np.arange(20, 55, 0.5)  # 70 bins
TARGET_LON = np.arange(-130, -60, 0.5)  # 140 bins

MONTHS = [1, 4, 7, 10]
DAYS_PER_MONTH = {1: 31, 4: 30, 7: 31, 10: 31}
STEPS_PER_DAY = 4

DIURNAL_PROFILE = np.array([0.2, 0.1, 0.5, 1.5])  # 0h, 6h, 12h, 18h

os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)

print("=" * 60)
print("OH Data Preprocessing - 2020")
print("=" * 60)
if not os.path.exists(INPUT_FILE):
    print(f"错误: {INPUT_FILE} 未找到!")
    exit(1)

# ========== Step 1: 读取NetCDF ==========
print("\n[1/5] 读取NetCDF...")
with nc.Dataset(INPUT_FILE) as f:
    print(f"Error: {INPUT_FILE} not found!" )

    lats = f.variables['lat'][:]
    lons = f.variables['lon'][:]

    if 'lev' in f.variables:
        levs = f.variables['lev'][:]
    elif 'level' in f.variables:
        levs = f.variables['level'][:]
    else:
        levs = None

    oh_var = f.variables['oh'] if 'oh' in f.variables else f.variables['OH']
    oh_data = oh_var[:]
    fill_value = getattr(oh_var, '_FillValue', None)

if fill_value is not None:
    oh_data = np.where(oh_data == fill_value, np.nan, oh_data)
    oh_data = np.where(oh_data < -1e8, np.nan, oh_data)

print(f"  Shape: {oh_data.shape}")
print(f"  Value range: [{np.nanmin(oh_data):.2e}, {np.nanmax(oh_data):.2e}]")

print("\n[2/5] Extract the surface layer...")
if levs is not None and oh_data.ndim == 4:
    surface_idx = np.argmax(levs) 
    print(f"  Using pressure layers: {levs[surface_idx]:.0f} hPa")
elif oh_data.ndim == 3:
    oh_surface = oh_data
else:
    print(f"  Error: Data dimension {oh_data.ndim} is not supported")
    exit(1)

print("\n[3/5] Cropping to the United States region...") 
lons_180 = np.where(lons > 180, lons - 360, lons)

lat_mask = (lats >= 20) & (lats <= 55)
lon_mask = (lons_180 >= -130) & (lons_180 <= -60)

us_lats = lats[lat_mask]
us_lons = lons_180[lon_mask]

print(f" Source area: Lat [{us_lats.min():.1f}, {us_lats.max():.1f}], Lon [{us_lons.min():.1f}, {us_lons.max():.1f}]")

if oh_surface.shape[0] == 12:
    monthly_indices = [m - 1 for m in MONTHS]
    oh_months = oh_surface[monthly_indices, :, :]
else:
    oh_months = oh_surface

monthly_grids = []
for month_idx in range(len(MONTHS)):
    print(f"  Interpolating month {MONTHS[month_idx]}...", end='\r')

    oh_month_us = oh_months[month_idx, :, :]
    oh_month_us = oh_month_us[lat_mask, :][:, lon_mask]

    interpolator = RegularGridInterpolator(
        (us_lats, us_lons),
        oh_month_us,
        method='linear',
        bounds_error=False,
        fill_value=np.nanmean(oh_month_us)
    )

    target_lat_grid, target_lon_grid = np.meshgrid(TARGET_LAT, TARGET_LON, indexing='ij')
    points = np.stack([target_lat_grid.ravel(), target_lon_grid.ravel()], axis=-1)
    grid = interpolator(points).reshape(70, 140).astype(np.float32)

    grid = np.maximum(grid, 1e3)  
    grid = np.log10(grid)

    monthly_grids.append(grid)

print(f"\n  Finish{len(monthly_grids)}months")

print("\n[4/5] Time expansion: month -> day -> 6 hours...") 
daily_grids = []
for month_idx, month in enumerate(MONTHS):
    days = DAYS_PER_MONTH[month]
    month_grid = monthly_grids[month_idx]

    for day in range(days):
        daily_grids.append(month_grid)

print(f"  Daily data: {len(daily_grids)} days")

grids_6h = []
diurnal_normalized = DIURNAL_PROFILE / DIURNAL_PROFILE.mean()

for grid in daily_grids:
    for diurnal_factor in diurnal_normalized:
        grid_6h = grid * diurnal_factor
        grids_6h.append(grid_6h)

result = np.array(grids_6h, dtype=np.float32)

print(f"  Final shape: {result.shape}")  # (492, 70, 140)
print(f"  Value range (log10 space): [{result.min():.2f}, {result.max():.2f}]")
print(f"  Original concentration range: [10^{result.min():.2f}, 10^{result.max():.2f}] molecules/cm^3")

print("\n[5/5] Save...")
np.save(OUTPUT_FILE, result)
size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
print(f"{OUTPUT_FILE} ({size_mb:.1f} MB)")

print("\nFinish")
