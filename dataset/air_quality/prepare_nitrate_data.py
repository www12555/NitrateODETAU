import pandas as pd
import numpy as np
from scipy.interpolate import RBFInterpolator
from tqdm import tqdm

df_nitrate = pd.read_csv('daily_SPEC_2018.csv')
df_nitrate = df_nitrate[df_nitrate['Parameter Code'] == 88403]  # Nitrate PM2.5

df_no2 = pd.read_csv('hourly_42602_2018.csv')  # NO2
df_o3 = pd.read_csv('hourly_44201_2018.csv')   # O3

lat_bins = np.arange(20, 55, 0.5)
lon_bins = np.arange(-130, -60, 0.5)
lon_grid, lat_grid = np.meshgrid(lon_bins, lat_bins)

time_stamps = pd.date_range('2018-01-01 00:00', '2018-12-31 23:00', freq='H')

nitrate_grids = []
no2_grids = []
o3_grids = []

for timestamp in tqdm(time_stamps, desc="Processing"):
    date = timestamp.date()
    df_day = df_nitrate[df_nitrate['Date Local'] == str(date)]

    if not df_day.empty:
        points = df_day[['Longitude', 'Latitude']].values
        values = df_day['Arithmetic Mean'].values

        rbf = RBFInterpolator(points, values, kernel='thin_plate_spline')
        grid_points = np.column_stack([lon_grid.ravel(), lat_grid.ravel()])
        nitrate_grid = rbf(grid_points).reshape(lon_grid.shape)
    else:
        nitrate_grid = np.full(lon_grid.shape, np.nan)

    nitrate_grids.append(nitrate_grid)

    df_hour_no2 = df_no2[df_no2['Date Local'] + ' ' + df_no2['Time Local'] == timestamp.strftime('%Y-%m-%d %H:%M')]
    if not df_hour_no2.empty:
        points = df_hour_no2[['Longitude', 'Latitude']].values
        values = df_hour_no2['Sample Measurement'].values
        rbf = RBFInterpolator(points, values)
        no2_grid = rbf(grid_points).reshape(lon_grid.shape)
    else:
        no2_grid = np.full(lon_grid.shape, np.nan)

    no2_grids.append(no2_grid)

    df_hour_o3 = df_o3[df_o3['Date Local'] + ' ' + df_o3['Time Local'] == timestamp.strftime('%Y-%m-%d %H:%M')]
    if not df_hour_o3.empty:
        points = df_hour_o3[['Longitude', 'Latitude']].values
        values = df_hour_o3['Sample Measurement'].values
        rbf = RBFInterpolator(points, values)
        o3_grid = rbf(grid_points).reshape(lon_grid.shape)
    else:
        o3_grid = np.full(lon_grid.shape, np.nan)

    o3_grids.append(o3_grid)

np.save('nitrate_after_interpolation.npy', np.array(nitrate_grids))
np.save('NO2_after_interpolation.npy', np.array(no2_grids))
np.save('O3_after_interpolation.npy', np.array(o3_grids))

print("finish")
print(f"Nitrate data shape: {np.array(nitrate_grids).shape}")
print(f"NO2 data shape: {np.array(no2_grids).shape}")
print(f"O3 data shape: {np.array(o3_grids).shape}")
