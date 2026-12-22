import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
import os
import calendar
from datetime import datetime, timedelta
from tqdm import tqdm

INPUT_LENGTH = 12  
OUTPUT_LENGTH = 4 
ATMOSPHERE_SIZE = 50 
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 80)
print("2020 Nitrate Forecast")
print("=" * 80)

import platform
if platform.system() == 'Linux' and os.path.exists('...'):
    FORECAST_ATMO_DIR = '...'
    FORECAST_GRID_DIR = '...'
else:
    # Local environment
    FORECAST_ATMO_DIR = '...'
    FORECAST_GRID_DIR = '...'

MODEL_CHECKPOINT = 'weights/NitrateODETAU_best.pth'  
BACKUP_CHECKPOINTS = [
    '...',
]
import glob

def find_model_file(checkpoint_list):
    for checkpoint_path in checkpoint_list:
        if '*' in checkpoint_path:
            matches = glob.glob(checkpoint_path)
            if matches:
                return sorted(matches)[-1] 
        elif os.path.exists(checkpoint_path):
            return checkpoint_path
    return None
NORM_STATS_2018 = '...'  
ATMOSPHERE_NORM_STATS = '...'  
BACKUP_NORM_STATS = [
    '.../nitrate_norm_stats.pth',
    '.../norm_stats.pth',
    'weights/nitrate_norm_stats.pth',
    'weights/norm_stats.pth',
]
BACKUP_ATMOSPHERE_STATS = [
    '.../atmosphere_norm_stats.pth',
    '.../atmo_norm_stats.pth',
]

OUTPUT_DIR = 'predictions_2020'
os.makedirs(OUTPUT_DIR, exist_ok=True)

YEAR = 2020
MONTHS = [1, 4, 7, 10]
BATCH_SIZE = 2


def select_month_data(data, year, months, filename):
    """Select chronological months from full-year, seasonal, or selected data."""
    months = sorted(set(months))
    seasonal = [1, 4, 7, 10]
    count = lambda m: calendar.monthrange(year, m)[1] * 4
    annual_length = sum(count(m) for m in range(1, 13))
    seasonal_length = sum(count(m) for m in seasonal)
    selected_length = sum(count(m) for m in months)
    if len(data) == annual_length:
        source_months = list(range(1, 13))
    elif len(data) == seasonal_length and set(months).issubset(seasonal):
        source_months = seasonal
    elif len(data) == selected_length:
        print(f"  {filename}:")
        source_months = months
    else:
        raise ValueError(
      ...
        )
    chunks = []
    offset = 0
    for month in source_months:
        end = offset + count(month)
        if month in months:
            chunks.append(data[offset:end])
        offset = end
    if isinstance(data, torch.Tensor):
        return torch.cat(chunks, dim=0)
    return np.concatenate(chunks, axis=0)


class ForecastAtmosphereDataset(Dataset):
    def __init__(self, data_path, year, months, train_data_path=None):
        self.data_path = data_path
        self.train_data_path = train_data_path
        self.file_list = []
        self.use_train_fallback = False

        if not os.path.exists(data_path):
            print(f"预测气象目录不存在: {data_path}")

        for month in months:
            days_in_month = calendar.monthrange(year, month)[1]
            for day in range(1, days_in_month + 1):
                for hour in [0, 6, 12, 18]:
                    filename = f'gfs_4_{year}{month:02d}{day:02d}_{hour:02d}00_000.npz'
                    self.file_list.append(filename)

        print(f"ForecastAtmosphereDataset: {len(self.file_list)} 文件")

    def __len__(self):
        return len(self.file_list)

    def __getitem__(self, idx):
        filename = self.file_list[idx]
        file_path = os.path.join(self.data_path, filename)

        if os.path.exists(file_path):
            with np.load(file_path) as data:
                if 'data' in data:
                    return torch.tensor(data['data'], dtype=torch.float32)
                else:
                    all_arrays = [torch.tensor(data[key], dtype=torch.float32) for key in data.keys()]
                    return torch.stack(all_arrays)
        else:
            raise FileNotFoundError(
                f"Weather data file does not exist: {file_path}\n"
                f"Please make sure to run the prediction on a server with complete data\n"
                f"Required file: {filename}"
            )


class ForecastGridDataset(Dataset):
    def __init__(self, data_dir, filename, year=None, months=None):
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        data = np.load(filepath)
        self.data = torch.tensor(data, dtype=torch.float32)

        if self.data.ndim == 3:
            self.data = self.data.unsqueeze(1)  # (T, 1, H, W)

        if year is not None and months is not None:
            self.data = select_month_data(self.data, year, months, filename)
            print(f"{filename}: {self.data.shape} (月份 {months})")
        else:
            print(f"{filename}: {self.data.shape}")

    def _get_time_range(self, year, months):
        days_per_month = {1: 31, 2: 29, 3: 31, 4: 30, 5: 31, 6: 30,
                         7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}

        start_month = min(months)
        start_idx = sum(days_per_month[m] * 4 for m in range(1, start_month))

        end_month = max(months)
        end_idx = sum(days_per_month[m] * 4 for m in range(1, end_month + 1))

        return start_idx, end_idx

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class ForecastPrecursorDataset(Dataset):
    def __init__(self, data_dir, train_data_dir=None, target_length=None, year=None, months=None):
        if train_data_dir is None:
            if platform.system() == 'Linux' and os.path.exists('...'):
                train_data_dir = '...'
            else:
                train_data_dir = '...'

        arrays = []
        for fname in files_to_load:
            fpath = os.path.join(data_dir, fname)
            if not os.path.exists(fpath):
                fpath = os.path.join(train_data_dir, fname)
                if not os.path.exists(fpath):
                    raise FileNotFoundError(f"File not found: {fname}")
            data = np.load(fpath)

            if year is not None and months is not None:
                data = select_month_data(data, year, months, fpath)

            if target_length is not None and len(data) != target_length:
                raise ValueError(f"{fpath}:Number of times in the selected month{len(data)} with nitrate data {target_length}inconsistent")

            arrays.append(data)
            print(f"Load{fname}: {data.shape}")

        no2, nh3, o3, oh = arrays

        min_length = min(len(no2), len(nh3), len(o3), len(oh))
        if target_length is not None:
            min_length = min(min_length, target_length)

        no2 = no2[:min_length]
        nh3 = nh3[:min_length]
        o3 = o3[:min_length]
        oh = oh[:min_length]

        print(f"The unified length is: {min_length}")

        nox_path = os.path.join(data_dir, '...')
        if not os.path.exists(nox_path):
            nox_path = os.path.join(train_data_dir, '...')

        if os.path.exists(nox_path):
            nox_emission = np.load(nox_path)
            if year is not None and months is not None:
                nox_emission = select_month_data(nox_emission, year, months, nox_path)
            if len(nox_emission) != min_length:
                raise ValueError(f"{nox_path}:Number of times in the selected month{len(nox_emission)}with other precursor substances{min_length}inconsistent")
            nox_emission = nox_emission[:min_length]
            stacked = np.stack([no2, nh3, o3, oh, nox_emission], axis=1)
            print(f"Precursor: 5 channels, {stacked.shape}")
        else:
            nox_emission = no2 * 0.1  # 粗略估计
            stacked = np.stack([no2, nh3, o3, oh, nox_emission], axis=1)
            print(f"Precursor: 5 channels, {stacked.shape}")

        self.data = torch.tensor(stacked, dtype=torch.float32)

    def _get_time_range(self, year, months):
        days_per_month = {1: 31, 2: 29, 3: 31, 4: 30, 5: 31, 6: 30,
                         7: 31, 8: 31, 9: 30, 10: 31, 11: 30, 12: 31}
        start_month = min(months)
        start_idx = sum(days_per_month[m] * 4 for m in range(1, start_month))
        end_month = max(months)
        end_idx = sum(days_per_month[m] * 4 for m in range(1, end_month + 1))
        return start_idx, end_idx

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class ForecastCombinedDataset(Dataset):
    def __init__(self, atmo_ds, nitrate_ds, precursor_ds, groundtruth_ds, time_length=16):
        self.atmo_ds = atmo_ds
        self.nitrate_ds = nitrate_ds
        self.precursor_ds = precursor_ds
        self.groundtruth_ds = groundtruth_ds
        self.time_length = time_length

        self.effective_length = min(len(atmo_ds), len(nitrate_ds),
                                    len(precursor_ds), len(groundtruth_ds))
        lengths = [len(atmo_ds), len(nitrate_ds), len(precursor_ds), len(groundtruth_ds)]
        if len(set(lengths)) != 1:
            raise ValueError(f"Inconsistent data time-step lengths: {lengths}")
        self.timestamps = [datetime.strptime(name[6:17], '%Y%m%d_%H')
                           for name in atmo_ds.file_list]
        self.starts = [i for i in range(max(0, self.effective_length - time_length + 1))
                       if self.timestamps[i + time_length - 1] - self.timestamps[i]
                       == timedelta(hours=6 * (time_length - 1))]
    def __len__(self):
        return len(self.starts)

    def __getitem__(self, idx):
        idx = self.starts[idx]
        atmo_seq = torch.stack([self.atmo_ds[idx + i] for i in range(self.time_length)])
        nitrate_seq = torch.stack([self.nitrate_ds[idx + i] for i in range(self.time_length)])
        precursor_seq = torch.stack([self.precursor_ds[idx + i] for i in range(self.time_length)])
        gt_seq = torch.stack([self.groundtruth_ds[idx + i] for i in range(self.time_length)])

        hour_of_day = torch.tensor([self.timestamps[idx + i].hour for i in range(self.time_length)], dtype=torch.long)
        month_of_year = torch.tensor([self.timestamps[idx + i].month - 1 for i in range(self.time_length)], dtype=torch.long)

        nitrate_seq = torch.flip(nitrate_seq, [2])
        precursor_seq = torch.flip(precursor_seq, [2])
        gt_seq = torch.flip(gt_seq, [2])

        if atmo_seq.shape[2] > 70:
            atmo_seq = atmo_seq[:, :, :70, :140]

        return atmo_seq, nitrate_seq, precursor_seq, hour_of_day, month_of_year, gt_seq


def main():
    global INPUT_LENGTH 


    print("\n[1/6] Load model checkpoint and infer configuration...")

    model_path = find_model_file(BACKUP_CHECKPOINTS)

    if model_path is None:
        print(f"Error: Model file not found, paths tried:")
        for path in BACKUP_CHECKPOINTS:
            print(f"  - {path}")
        return

    print(f"Use the model: {model_path}")

    checkpoint = torch.load(model_path, map_location=DEVICE)
    state_dict = checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint

    for key in key_params:
        if key in state_dict:
            print(f"    {key}: {state_dict[key].shape}")

    tau_related_keys = [k for k in state_dict.keys() if 'tau' in k.lower()]
    print(f"Keys in the checkpoint that contain 'tau': {tau_related_keys[:10]}")

    tau_time_attention_count = 0
    tau_keys = []
    for key in state_dict.keys():
        if key.startswith('tau_module.time_attentions.') and key.endswith('.dr_conv.weight'):
            tau_keys.append(key)
            idx = int(key.split('.')[2])
            tau_time_attention_count = max(tau_time_attention_count, idx + 1)

    print(f"The found TAU time_attention layer: {tau_keys[:5]}{'...' if len(tau_keys) > 5 else ''}")

    if tau_time_attention_count > 0:
        inferred_input_length = tau_time_attention_count + 1
        print(f"Inferred from the TAU module INPUT_LENGTH = {inferred_input_length} (time_attentions num: {tau_time_attention_count})")
        if inferred_input_length != INPUT_LENGTH:
            print(f"Warning: inferredINPUT_LENGTH ({inferred_input_length})with the configured({INPUT_LENGTH})different")
            print(f"Use inferred values: {inferred_input_length}")
            INPUT_LENGTH = inferred_input_length
    else:
        print(f"Warning: Not found TAU time_attention layer, use default INPUT_LENGTH = {INPUT_LENGTH}")

    if 'adjust_atmosphere.conv.weight' in state_dict:
        hidden_dim_minus_1 = state_dict['adjust_atmosphere.conv.weight'].shape[0]
        hidden_dim = hidden_dim_minus_1 + 1
    else:
        hidden_dim = 32
        print(f"Use default hidden_dim = {hidden_dim}")

    if 'precursor_lstm.cell_list.0.conv.weight' in state_dict:
        precursor_channels = state_dict['precursor_lstm.cell_list.0.conv.weight'].shape[1] - 8
        use_nox = (precursor_channels == 5)
        print(f" Infer from the checkpoint use_nox_emission = {use_nox} (Number of precursor substance channels: {precursor_channels})")
    else:
        use_nox = True
        print(f" Use default use_nox_emission = {use_nox}")

    print(f"\n[2/6] Load data (using INPUT_LENGTH={INPUT_LENGTH}, OUTPUT_LENGTH={OUTPUT_LENGTH}）...")

    if platform.system() == '...' and os.path.exists('...'):
        train_atmo_dir = '...'
    else:
        train_atmo_dir = '...'

    atmo_ds = ForecastAtmosphereDataset(FORECAST_ATMO_DIR, YEAR, MONTHS, train_data_path=train_atmo_dir)
    nitrate_ds = ForecastGridDataset(FORECAST_GRID_DIR, 'nitrate_after_interpolation.npy', year=YEAR, months=MONTHS)

    precursor_ds = ForecastPrecursorDataset(FORECAST_GRID_DIR, target_length=len(nitrate_ds), year=YEAR, months=MONTHS)
    groundtruth_ds = ForecastGridDataset(FORECAST_GRID_DIR, 'nitrate_before_interpolation.npy', year=YEAR, months=MONTHS)

    combined_ds = ForecastCombinedDataset(atmo_ds, nitrate_ds, precursor_ds, groundtruth_ds,
                                          time_length=INPUT_LENGTH + OUTPUT_LENGTH)

    dataloader = DataLoader(combined_ds, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    print(f"Dataset size : {len(combined_ds)} "samples)

    print("\n[3/6] Loading normalization statistics (2018 training data)...")

    atmo_stats_path = find_model_file(BACKUP_ATMOSPHERE_STATS)
    if atmo_stats_path and os.path.exists(atmo_stats_path):
        print(f" : {atmo_stats_path}")
        atmo_stats = torch.load(atmo_stats_path, map_location='cpu')
        print(f"   : {list(atmo_stats.keys())}")
        if 'atmosphere_mean' in atmo_stats:
            print(f"    atmosphere_mean shape: {atmo_stats['atmosphere_mean'].shape}")
            print(f"    atmosphere_std shape: {atmo_stats['atmosphere_std'].shape}")
    else:
        print(f" Meteorological normalization statistics file not found: {BACKUP_ATMOSPHERE_STATS}")
        atmo_stats = None

    norm_stats_path = find_model_file(BACKUP_NORM_STATS)

    if norm_stats_path is None or not os.path.exists(norm_stats_path):
        print(f"Warning: Normalization statistics file not found; will be computed from the training data")

    else:
        print(f"Use normalized statistical files: {norm_stats_path}")
        norm_stats = torch.load(norm_stats_path, map_location='cpu')

    print(f"Normalize the keys in the statistical file: {list(norm_stats.keys())}")

    if atmo_stats and 'atmosphere_mean' in atmo_stats:
        print(f"Use newly generated meteorological normalization statistics")
        norm_stats['atmosphere_mean'] = atmo_stats['atmosphere_mean']
        norm_stats['atmosphere_std'] = atmo_stats['atmosphere_std']
        ATMOSPHERE_SIZE = atmo_stats['atmosphere_mean'].shape[0]
        print(f"Update ATMOSPHERE_SIZE = {ATMOSPHERE_SIZE}")
    elif 'atmosphere_mean' not in norm_stats:
        print(f"Meteorological data is missing from the normalized statistics, and will be calculated from the training data")

    has_valid_atmo = False
    if 'atmosphere_mean' in norm_stats:
        am = norm_stats['atmosphere_mean']
        n_ch = am.shape[0] if am.dim() == 1 else am.numel()
        if atmo_stats and 'atmosphere_mean' in atmo_stats:
            has_valid_atmo = True
            print(f"Meteorological normalization statistics loaded, number of channels: {n_ch}")
        elif n_ch == ATMOSPHERE_SIZE:
            has_valid_atmo = True
        else:
            print(f" atmosphere_mean dimension={n_ch}, need {ATMOSPHERE_SIZE},will be recalculated")
    if not has_valid_atmo:
        print("Calculate meteorological normalization parameters by sampling meteorological files from training...")
        import glob as _glob
        atmo_files = sorted(_glob.glob(os.path.join(train_atmo_dir, '...')))
        if not atmo_files:
            atmo_files = sorted(_glob.glob(os.path.join(train_atmo_dir, '*.npz')))
        n_samples = min(200, len(atmo_files))
        if n_samples > 0:
            indices = np.linspace(0, len(atmo_files) - 1, n_samples, dtype=int)
            samples = []
            for idx in indices:
                with np.load(atmo_files[idx]) as d:
                    if 'data' in d:
                        samples.append(d['data'])
                    else:
                        samples.append(np.stack([d[k] for k in d]))
            stack = np.stack(samples)
            n_ch = stack.shape[1]
            atmo_mean = torch.zeros(n_ch)
            atmo_std = torch.ones(n_ch)
            for c in range(n_ch):
                ch = stack[:, c].flatten()
                valid = ch[~np.isnan(ch)]
                if len(valid) > 1:
                    atmo_mean[c] = float(np.mean(valid))
                    atmo_std[c] = float(np.std(valid))
            atmo_std[atmo_std < 1e-3] = 1.0
            norm_stats['atmosphere_mean'] = atmo_mean
            norm_stats['atmosphere_std'] = atmo_std
            print(f"Meteorological Statistics: {n_ch}passage, mean range=[{atmo_mean.min():.1f}, {atmo_mean.max():.1f}]")
            del samples, stack
        else:
            print("No training meteorological file found; meteorological data will not be normalized")

    class SimpleNormalizer:
        def __init__(self, stats):
            self.has_atmo = 'atmosphere_mean' in stats or 'atmo_mean' in stats
            if self.has_atmo:
                self.atmo_mean = stats.get('atmosphere_mean', stats.get('atmo_mean'))
                self.atmo_std = stats.get('atmosphere_std', stats.get('atmo_std'))
            else:
                self.atmo_mean = torch.zeros(50)
                self.atmo_std = torch.ones(50)
                print("If there is no meteorological statistics in the normalization file, meteorological data normalization will be skipped")

            if self.has_atmo:
                print(f"Meteorological normalization: {self.atmo_mean.shape[0]} passage")
                print(f"    Mean range: [{self.atmo_mean.min():.2f}, {self.atmo_mean.max():.2f}]")
                print(f"    Std range: [{self.atmo_std.min():.2f}, {self.atmo_std.max():.2f}]")

            self.nitrate_mean = stats.get('nitrate_mean', torch.tensor(0.0))
            self.nitrate_std = stats.get('nitrate_std', torch.tensor(1.0))

            self.precursor_mean = stats.get('precursor_mean', torch.zeros(5))
            self.precursor_std = stats.get('precursor_std', torch.ones(5))

        def __call__(self, atmo, nitrate, precursors, gt):
            device = atmo.device


            if self.has_atmo:
                atmo_channels = atmo.shape[2]
                stat_channels = self.atmo_mean.shape[0]

                if atmo_channels != stat_channels:
                    if atmo_channels < stat_channels:
                        atmo_mean = self.atmo_mean[:atmo_channels].to(device).view(1, 1, -1, 1, 1)
                        atmo_std = self.atmo_std[:atmo_channels].to(device).clamp(min=0.1).view(1, 1, -1, 1, 1)
                    else:
                        atmo_mean = torch.cat([
                            self.atmo_mean.to(device),
                            torch.zeros(atmo_channels - stat_channels, device=device)
                        ]).view(1, 1, -1, 1, 1)
                        atmo_std = torch.cat([
                            self.atmo_std.to(device),
                            torch.ones(atmo_channels - stat_channels, device=device)
                        ]).clamp(min=0.1).view(1, 1, -1, 1, 1)
                else:
                    atmo_mean = self.atmo_mean.to(device).view(1, 1, -1, 1, 1)
                    atmo_std = self.atmo_std.to(device).clamp(min=0.1).view(1, 1, -1, 1, 1)

                atmo = (atmo - atmo_mean) / atmo_std
                atmo = torch.nan_to_num(atmo, nan=0.0)

            # nitrate: (batch, time, 1, 70, 140)
            nitrate_mean = self.nitrate_mean.to(device)
            nitrate_std = self.nitrate_std.to(device)
            nitrate = (nitrate - nitrate_mean) / nitrate_std

            # precursors: (batch, time, 4或5, 70, 140)
            precursor_channels = precursors.shape[2]
            precursor_mean = self.precursor_mean[:precursor_channels].to(device).view(1, 1, -1, 1, 1)
            precursor_std = self.precursor_std[:precursor_channels].to(device).view(1, 1, -1, 1, 1)
            precursors = (precursors - precursor_mean) / precursor_std
            precursors = torch.clamp(precursors, -5, 5)

            # gt: (batch, time, 1, 70, 140)
            gt = (gt - nitrate_mean) / nitrate_std
            gt = torch.clamp(gt, -5, 5)

            return atmo, nitrate, precursors, gt

        def reverse_normalize(self, data):
            device = data.device
            nitrate_mean = self.nitrate_mean.to(device)
            nitrate_std = self.nitrate_std.to(device)
            return data * nitrate_std + nitrate_mean

    normalizer = SimpleNormalizer(norm_stats)
    print(f"Number of precursor substance channels: {normalizer.precursor_mean.shape[0]}")

    print("\n[4/6]Initialize and load the model...")
    from model.NitrateODETAU import NitrateODETAU

    model = NitrateODETAU(INPUT_LENGTH, OUTPUT_LENGTH, (ATMOSPHERE_SIZE, 70, 140),
                          hidden_dim=hidden_dim, use_nox_emission=use_nox)

    if 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
    else:
        model.load_state_dict(checkpoint)

    model = model.to(DEVICE)
    model.eval()
    print(f"Model loaded successfully, device: {DEVICE}")

    print("\n[5/6] Start predicting...")
    predictions = []
    groundtruths = []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="  Predicted progress"):
            atmo, nitrate, precursors, hour, month, gt = batch

            atmo = atmo.to(DEVICE)
            nitrate = nitrate.to(DEVICE)
            precursors = precursors.to(DEVICE)
            hour = hour.to(DEVICE)
            month = month.to(DEVICE)
            gt = gt.to(DEVICE)
            raw_gt = gt[:, -OUTPUT_LENGTH:, :, :, :]

            atmo, nitrate, precursors, gt = normalizer(atmo, nitrate, precursors, gt)

            outputs = model(atmo, nitrate, precursors, hour, month)

            if outputs.dim() == 4:
                outputs = outputs.unsqueeze(2)  # (B, T, H, W) -> (B, T, 1, H, W)

            outputs = outputs[:, -OUTPUT_LENGTH:, :, :, :]

            gt = raw_gt

            outputs = normalizer.reverse_normalize(outputs)

            predictions.append(outputs.cpu().numpy())
            groundtruths.append(gt.cpu().numpy())

    predictions = np.concatenate(predictions, axis=0)
    groundtruths = np.concatenate(groundtruths, axis=0)

    print(f"  Predicted shape: {predictions.shape}")
    print(f"  True value shape: {groundtruths.shape}")

    print("\n[6/6] Save results...")
    np.save(os.path.join(OUTPUT_DIR, 'predictions_2020.npy'), predictions)
    np.save(os.path.join(OUTPUT_DIR, 'groundtruth_2020.npy'), groundtruths)
    sample_times = np.array([combined_ds.timestamps[i + INPUT_LENGTH].isoformat()
                             for i in combined_ds.starts])
    np.save(os.path.join(OUTPUT_DIR, 'sample_times.npy'), sample_times)
    print(f" Save to {OUTPUT_DIR}/")

    print("\n" + "=" * 80)
    print("Statistics on prediction results")
    print("=" * 80)

    valid_mask = ~np.isnan(groundtruths)
    pred_valid = predictions[valid_mask]
    gt_valid = groundtruths[valid_mask]

    mae = np.mean(np.abs(pred_valid - gt_valid))
    rmse = np.sqrt(np.mean((pred_valid - gt_valid) ** 2))

    ss_res = np.sum((gt_valid - pred_valid) ** 2)
    ss_tot = np.sum((gt_valid - np.mean(gt_valid)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else np.nan

    mean_gt = np.mean(gt_valid)
    nmae = mae / mean_gt if mean_gt > 0 else np.nan

    high_conc_mask = gt_valid > 0.1
    if high_conc_mask.sum() > 0:
        relative_error = np.mean(np.abs((pred_valid[high_conc_mask] - gt_valid[high_conc_mask]) / gt_valid[high_conc_mask]))
    else:
        relative_error = np.nan

    print(f"MAE:   {mae:.4f} μg/m³")
    print(f"RMSE:  {rmse:.4f} μg/m³")
    print(f"R²:    {r2:.4f}")
    print(f"NMAE:  {nmae:.4f} ({nmae*100:.2f}%)")
    if not np.isnan(relative_error):
        print(f"Relative error (concentration > 0.1): {relative_error:.4f} ({relative_error*100:.2f}%)")
    print(f"Valid pixels: {len(pred_valid)} / {groundtruths.size}")
    print("\nFinish")


if __name__ == '__main__':
    main()
