#!/usr/bin/env python
# -*- coding: utf-8 -*-
import pandas as pd
import numpy as np
from scipy.interpolate import RBFInterpolator
import os

DATA_DIR = '...'
OUTPUT_DIR = '...'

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


def process_pollutant(csv_path, pollutant_name, unit_scale=1.0):
  
    print(f"\n{'='*60}")
    print(f"Handle {pollutant_name}: {csv_path}")
    print(f"{'='*60}")

    if not os.path.exists(csv_path):
        print(f"or: File not founErrd")
        return None

    print("  [1/3] read CSV...")
    df = pd.read_csv(csv_path, usecols=[
        'Latitude', 'Longitude', 'Date Local', 'Arithmetic Mean'
    ], low_memory=False)

    df['Date Local'] = pd.to_datetime(df['Date Local'])

    df = df[(df['Latitude'] >= 20) & (df['Latitude'] <= 55) &
            (df['Longitude'] >= -130) & (df['Longitude'] <= -60)]

    month_filter = df['Date Local'].dt.month.isin(MONTHS)
    df = df[month_filter]

    df['Arithmetic Mean'] = df['Arithmetic Mean'] * unit_scale

    df.loc[df['Arithmetic Mean'] < 0, 'Arithmetic Mean'] = 0

    n_stations = df.groupby(['Latitude', 'Longitude']).ngroups
    
    print(f"  Valid records: {len(df)}, number of stations: {n_stations}")
    print(f"  Value range: [{df['Arithmetic Mean'].min():.4f}, {df['Arithmetic Mean'].max():.4f}]")
    
    date_list = []
    for month in MONTHS:
        for day in range(1, DAYS_PER_MONTH[month] + 1):
            date_list.append(pd.Timestamp(2020, month, day))

    print("  [2/3] Spatial RBF interpolation (by day)...") 
    daily_grids = []
    missing_days = 0
    prev_grid = None

    for i, date in enumerate(date_list):
        if (i + 1) % 20 == 0:
            print(f"Progress: {i+1}/{len(date_list)} 天", end='\r')

        df_day = df[df['Date Local'] == date]

        if len(df_day) < 3:
            missing_days += 1
            if prev_grid is not None:
                daily_grids.append(prev_grid.copy())
            else:
                daily_grids.append(np.zeros((70, 140), dtype=np.float32))
            continue

        df_day = df_day.copy()
        df_day['Lat_bin'] = (df_day['Latitude'] // 0.5) * 0.5
        df_day['Lon_bin'] = (df_day['Longitude'] // 0.5) * 0.5
        grid_avg = df_day.groupby(['Lat_bin', 'Lon_bin'])['Arithmetic Mean'].mean().reset_index()

        points = grid_avg[['Lon_bin', 'Lat_bin']].values
        values = grid_avg['Arithmetic Mean'].values

        try:
            rbf = RBFInterpolator(points, values, kernel='thin_plate_spline', smoothing=0.1)
            grid = rbf(GRID_POINTS).reshape(70, 140).astype(np.float32)
            grid = np.maximum(grid, 0)
        except Exception:
            grid = np.zeros((70, 140), dtype=np.float32)
            for _, row in grid_avg.iterrows():
                lat_idx = int((row['Lat_bin'] - 20) / 0.5)
                lon_idx = int((row['Lon_bin'] + 130) / 0.5)
                if 0 <= lat_idx < 70 and 0 <= lon_idx < 140:
                    grid[lat_idx, lon_idx] = row['Arithmetic Mean']

        daily_grids.append(grid)
        prev_grid = grid

    print(f"\nComplete missing days: {missing_days}/{len(date_list)}")

    grids_6h = []
    for grid in daily_grids:
        for _ in range(STEPS_PER_DAY):
            grids_6h.append(grid)

    result = np.array(grids_6h, dtype=np.float32)
    print(f"fibish shap: {result.shape}")  # (492, 70, 140)

    return result


def main():
    print("=" * 60)
    print("=" * 60)

    no2_csv = os.path.join(DATA_DIR, '...')
    if not os.path.exists(no2_csv):
        no2_csv = os.path.join(DATA_DIR, '...')
    if not os.path.exists(no2_csv):
        no2_csv = os.path.join(DATA_DIR, '...')

    no2_data = process_pollutant(no2_csv, 'NO2', unit_scale=1.0)

    if no2_data is not None:
        out_path = os.path.join(OUTPUT_DIR, 'no2_after_interpolation.npy')
        np.save(out_path, no2_data)
        print(f"\nSave: {out_path} ({os.path.getsize(out_path)/(1024*1024):.1f} MB)")
        print(f"Shap: {no2_data.shape}")
        print(f"Scope: [{no2_data.min():.4f}, {no2_data.max():.4f}] ppb")

    o3_csv = os.path.join(DATA_DIR, '...')
    if not os.path.exists(o3_csv):
        o3_csv = os.path.join(DATA_DIR, '...')
    if not os.path.exists(o3_csv):
        o3_csv = os.path.join(DATA_DIR, '...')

    o3_data = process_pollutant(o3_csv, 'O3', unit_scale=1000.0)  # ppm -> ppb

    if o3_data is not None:
        out_path = os.path.join(OUTPUT_DIR, 'o3_after_interpolation.npy')
        np.save(out_path, o3_data)
        print(f"\nSave: {out_path} ({os.path.getsize(out_path)/(1024*1024):.1f} MB)")
        print(f"Shape: {o3_data.shape}")
        print(f" Scope: [{o3_data.min():.4f}, {o3_data.max():.4f}] ppb")

    print("\nFinish")


if __name__ == '__main__':
    main()
