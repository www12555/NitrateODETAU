# Prepare meteorological data
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from datetime import datetime, timedelta
import os
import gc

TARGET_LAT_SIZE = 70
TARGET_LON_SIZE = 140
TARGET_LAT_RANGE = (20.0, 55.0)   
TARGET_LON_RANGE = (-130.0, -60.0)  

# Number of channels (consistent with atmosphere_size[0] in cfg.py)
NUM_CHANNELS = 50

# Positions of U-wind and V-wind in the channel (this information is needed when modifying ODETAU.py)
U_WIND_CHANNEL_START = 7   # Channel Index for the U Wind at the First Level (1000 hPa)
V_WIND_CHANNEL_START = 14  # Channel Index for the V Wind at the First Level (1000 hPa)


def interpolate_to_grid(data_2d, source_lat, source_lon, target_lat, target_lon):
    """将ERA5网格插值到目标网格"""
    target_lon_query = target_lon.copy()
    if source_lon.min() >= 0 and target_lon.min() < 0:
        target_lon_query = np.where(target_lon < 0, target_lon + 360, target_lon)

    if source_lat[0] > source_lat[-1]:
        source_lat = source_lat[::-1]
        data_2d = data_2d[::-1, :]

    interpolator = RegularGridInterpolator(
        (source_lat, source_lon), data_2d,
        method='linear', bounds_error=False, fill_value=np.nan
    )
    target_lat_grid, target_lon_grid = np.meshgrid(target_lat, target_lon_query, indexing='ij')
    points = np.stack([target_lat_grid.ravel(), target_lon_grid.ravel()], axis=-1)
    result = interpolator(points).reshape(len(target_lat), len(target_lon))
    if np.any(np.isnan(result)):
        mean_val = np.nanmean(result)
        if not np.isnan(mean_val):
            result = np.nan_to_num(result, nan=mean_val)
        else:
            result = np.nan_to_num(result, nan=0.0)
    return result.astype(np.float32)


def process_nc_file(nc_file, output_dir, target_lat, target_lon):

    print(f"\nProcessing: {nc_file}")

    if not os.path.exists(nc_file):
        print(f"File does not exist, skipping")
        return 0

    ds = nc.Dataset(nc_file, 'r')
    time_var = ds.variables['valid_time']
    time_units = time_var.units  # e.g. "seconds since 1970-01-01"
    time_vals = np.array(time_var[:], dtype=np.int64)  # 只读数值
    lat = np.array(ds.variables['latitude'][:], dtype=np.float32)
    lon = np.array(ds.variables['longitude'][:], dtype=np.float32)
    pressure = np.array(ds.variables['pressure_level'][:], dtype=np.float32)
    available_vars = [v for v in ['t', 'u', 'v', 'z', 'r', 'o3'] if v in ds.variables]
    ds.close()
    gc.collect()

    import re
    match = re.match(r'(\w+)\s+since\s+(\d{4}-\d{2}-\d{2})', time_units)
    if match:
        unit_str, origin_str = match.groups()
        origin = datetime.strptime(origin_str, '%Y-%m-%d')
        if unit_str == 'seconds':
            scale = 1
        elif unit_str == 'hours':
            scale = 3600
        elif unit_str == 'days':
            scale = 86400
        else:
            scale = 1
        dates = [origin + timedelta(seconds=int(t) * scale) for t in time_vals]
    else:
        # fallback
        ds_tmp = nc.Dataset(nc_file, 'r')
        dates = nc.num2date(ds_tmp.variables['valid_time'][:], time_units)
        ds_tmp.close()
        gc.collect()

    n_times = len(dates)
    n_pressure = len(pressure)

    print(f"Time range: {dates[0]} 至 {dates[-1]}")
    print(f"Number of time steps: {n_times}")
    print(f"ERA5 grid: {len(lat)}x{len(lon)}")
    print(f"Target grid: {TARGET_LAT_SIZE}x{TARGET_LON_SIZE}")
    print(f"Pressure level: {pressure} hPa ({n_pressure}层)")
    print(f"Available variables: {available_vars}")
    print(f" Number of output channels: {NUM_CHANNELS}")

    files_created = 0
    REOPEN_INTERVAL = 5  
    ds = None

    for t_idx in range(n_times):
        dt = dates[t_idx]
        if hasattr(dt, 'year'):
            year, month, day, hour = dt.year, dt.month, dt.day, dt.hour
        else:
            dt_str = str(dt)
            dt_parsed = datetime.strptime(dt_str[:19], '%Y-%m-%d %H:%M:%S')
            year, month, day, hour = dt_parsed.year, dt_parsed.month, dt_parsed.day, dt_parsed.hour

        filename = f'gfs_4_{year:04d}{month:02d}{day:02d}_{hour:02d}00_000.npz'
        filepath = os.path.join(output_dir, filename)

        if os.path.exists(filepath):
            files_created += 1
            continue

        if ds is None or t_idx % REOPEN_INTERVAL == 0:
            if ds is not None:
                ds.close()
                gc.collect()
            ds = nc.Dataset(nc_file, 'r')

        channels = {}
        channel_idx = 0
        var_names = ['t', 'u', 'v', 'z', 'r', 'o3']

        for var_name in var_names:
            if var_name not in available_vars:
                for p_idx in range(n_pressure):
                    if channel_idx >= NUM_CHANNELS:
                        break
                    channels[f'channel_{channel_idx}'] = np.zeros(
                        (TARGET_LAT_SIZE, TARGET_LON_SIZE), dtype=np.float32
                    )
                    channel_idx += 1
                continue

            for p_idx in range(n_pressure):
                if channel_idx >= NUM_CHANNELS:
                    break

                data_2d = np.array(ds.variables[var_name][t_idx, p_idx, :, :], dtype=np.float32)

                interpolated = interpolate_to_grid(data_2d, lat, lon, target_lat, target_lon)
                channels[f'channel_{channel_idx}'] = interpolated
                channel_idx += 1
                del data_2d

        while channel_idx < NUM_CHANNELS:
            channels[f'channel_{channel_idx}'] = np.zeros(
                (TARGET_LAT_SIZE, TARGET_LON_SIZE), dtype=np.float32
            )
            channel_idx += 1

        np.savez_compressed(filepath, **channels)
        files_created += 1
        del channels
        gc.collect()

        if (t_idx + 1) % 10 == 0 or t_idx == 0:
            print(f"Progress: {t_idx + 1}/{n_times} -> {filename}")

    if ds is not None:
        ds.close()
    print(f"Finish generate {files_created}NPZ files")
    return files_created


def main():
    print("=" * 60)
    print("ERA5 -> NPZ conversion script (CTENet meteorological data)")
    print("=" * 60)
    print(f"\nConfiguration:")
    print(f"Target grid: {TARGET_LAT_SIZE} x {TARGET_LON_SIZE}")
    print(f"Number of channels: {NUM_CHANNELS}")
    print(f"Output directory: {OUTPUT_DIR}")

    available_files = [f for f in NC_FILES if os.path.exists(f)]
    if not available_files:
        print("\nError: ERA5 data file not found")
        return

    print(f"\nFound {len(available_files)} ERA5 data files:")
    for f in available_files:
        size_mb = os.path.getsize(f) / (1024 * 1024)
        print(f"  {os.path.basename(f)} ({size_mb:.0f} MB)")

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    target_lat = np.linspace(TARGET_LAT_RANGE[0], TARGET_LAT_RANGE[1], TARGET_LAT_SIZE)
    target_lon = np.linspace(TARGET_LON_RANGE[0], TARGET_LON_RANGE[1], TARGET_LON_SIZE)

    total_files = 0
    for nc_file in available_files:
        count = process_nc_file(nc_file, OUTPUT_DIR, target_lat, target_lon)
        total_files += count
        gc.collect()

    print(f"\n{'='*60}")
    print(f"Everything completed! A total of {total_files} NPZ files generated")
    print(f"{'='*60}")

    sample_file = os.path.join(OUTPUT_DIR, 'gfs_4_20180101_0000_000.npz')
    if os.path.exists(sample_file):
        with np.load(sample_file) as data:
            print(f"\nVerify the first file: {os.path.basename(sample_file)}")
            print(f"Number of channels: {len(data.keys())}")
            print(f"Shape per channel: {data['channel_0'].shape}")
            print(f"File size: {os.path.getsize(sample_file) / (1024*1024):.2f} MB")


if __name__ == '__main__':
    main()
