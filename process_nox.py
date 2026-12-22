import netCDF4 as nc
import numpy as np
import os


INPUT_FILE = '...'
OUTPUT_DIR = '...'
OUTPUT_FILE = os.path.join(OUTPUT_DIR, '...')

TARGET_LAT_RANGE = (20.0, 55.0)
TARGET_LON_RANGE = (-130.0, -60.0)
TARGET_LAT_SIZE = 70
TARGET_LON_SIZE = 140

MONTHS = [1, 4, 7, 10]
DAYS_PER_MONTH = {1: 31, 4: 30, 7: 31, 10: 31}
STEPS_PER_DAY = 4

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 60)
print("EDGAR NOx Emission Preprocessing - 2020")
print("=" * 60)

if not os.path.exists(INPUT_FILE):
    print(f"错误: {INPUT_FILE} cannot find")
    exit(1)

print("\n[1/4] Read EDGAR data...")
ds = nc.Dataset(INPUT_FILE, 'r')

lat = ds.variables['lat'][:]
lon = ds.variables['lon'][:]

print(f"Grid: {len(lat)} × {len(lon)}")
print(f"Latitude: {lat.min():.2f} ~ {lat.max():.2f}")
print(f"Longitude:{lon.min():.2f} ~ {lon.max():.2f}")

coord_vars = {'lat', 'lon', 'time', 'latitude', 'longitude'}
sector_vars = [v for v in ds.variables.keys() if v not in coord_vars]

if len(sector_vars) == 1:
    emission_data = ds.variables[sector_vars[0]][:]
    print(f"  Emission variables: {sector_vars[0]}")
else:
    emission_data = np.zeros((12, len(lat), len(lon)), dtype=np.float32)
    for var in sector_vars:
        data = ds.variables[var][:]
        emission_data += np.array(data, dtype=np.float32)

print(f"  Data shape: {emission_data.shape}")
print(f"  Total global emissions: {np.nansum(emission_data):.2e} tons")

ds.close()

print("\n[2/4] Crop the U.S. region...")

lat_mask = (lat >= TARGET_LAT_RANGE[0]) & (lat <= TARGET_LAT_RANGE[1])
lon_mask = (lon >= TARGET_LON_RANGE[0]) & (lon <= TARGET_LON_RANGE[1])

lat_indices = np.where(lat_mask)[0]
lon_indices = np.where(lon_mask)[0]

print(f"  Grid after cropping: {len(lat_indices)} × {len(lon_indices)}")

monthly_indices = [m - 1 for m in MONTHS]
us_emission = []
for month_idx in monthly_indices:
    emission_month = emission_data[month_idx, :, :]
    emission_us = emission_month[lat_indices[0]:lat_indices[-1]+1,
                                  lon_indices[0]:lon_indices[-1]+1]

    if emission_us.shape != (TARGET_LAT_SIZE, TARGET_LON_SIZE):
        from scipy.ndimage import zoom
        zoom_factors = (TARGET_LAT_SIZE / emission_us.shape[0],
                       TARGET_LON_SIZE / emission_us.shape[1])
        emission_us = zoom(emission_us, zoom_factors, order=1)

    us_emission.append(emission_us.astype(np.float32))

print(f"  Extracted {len(us_emission)} months")
print("\n[3/4] Time allocation: month -> day -> 6 hours...") 
nox_6h = []
for month_idx, month in enumerate(MONTHS):
    days = DAYS_PER_MONTH[month]
    step_emission = us_emission[month_idx] / (days * STEPS_PER_DAY)

    for day in range(days):
        for hour in range(STEPS_PER_DAY):
            nox_6h.append(step_emission)

result = np.array(nox_6h, dtype=np.float32)

print(f"Final shape: {result.shape}")  # (492, 70, 140)
print(f"Value range: [{result.min():.6e}, {result.max():.6e}] kg/m^2/6h")

print("\n[4/4] Save...")
np.save(OUTPUT_FILE, result)
size_mb = os.path.getsize(OUTPUT_FILE) / (1024 * 1024)
print(f"  ✓ {OUTPUT_FILE} ({size_mb:.1f} MB)")

if len(us_emission) >= 2:
    jan_mean = us_emission[0].mean()
    apr_mean = us_emission[1].mean()
    change_pct = (apr_mean - jan_mean) / jan_mean * 100
    print(f"\nCOVID-19 impact analysis:")
    print(f"  January average emissions: {jan_mean:.3e} kg/m^2/month")
    print(f"  April average emissions: {apr_mean:.3e} kg/m^2/month")
    print(f"  April change relative to January: {change_pct:+.1f}%")

print("\nFinish")
