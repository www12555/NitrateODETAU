import torch
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, Dataset
import os
from tqdm import tqdm
import glob
import platform

INPUT_LENGTH = 12  
OUTPUT_LENGTH = 4  
ATMOSPHERE_SIZE = 50  
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 80)
print("2019 Nitrate Forecast")
print("=" * 80)

if platform.system() == 'Linux' and os.path.exists('/root/autodl-tmp'):
    FORECAST_ATMO_DIR = '#Input#'
    FORECAST_GRID_DIR = '#Output#'
else:
    FORECAST_ATMO_DIR = '...'
    FORECAST_GRID_DIR = '...'
BACKUP_CHECKPOINTS = [
    'weights/...',
]

def find_model_file(checkpoint_list):
    for checkpoint_path in checkpoint_list:
        if '*' in checkpoint_path:
            matches = glob.glob(checkpoint_path)
            if matches:
                return sorted(matches)[-1]
        elif os.path.exists(checkpoint_path):
            return checkpoint_path
    return None

BACKUP_NORM_STATS = ['...']
BACKUP_ATMOSPHERE_STATS = ['...']

OUTPUT_DIR = 'predictions_2019'
os.makedirs(OUTPUT_DIR, exist_ok=True)

YEAR = 2019
MONTHS = [1, 4, 7, 10]
DAYS_PER_MONTH = {1: 31, 4: 30, 7: 31, 10: 31}

class ForecastAtmosphereDataset(Dataset):
    def __init__(self, data_path, year, months, train_data_path=None):
        self.data_path = data_path
        self.file_list = []
        for month in months:
            days_in_month = DAYS_PER_MONTH[month]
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
                keys = list(data.keys())
                if 'data' in keys:
                    arr = data['data']
                elif len(keys) == 1:
                    arr = data[keys[0]]
                else:
                    arr = np.stack([data[k] for k in keys])
                return torch.tensor(arr, dtype=torch.float32)
        else:
            raise FileNotFoundError(f"The meteorological data file does not exist: {file_path}")

class ForecastGridDataset(Dataset):
    def __init__(self, data_dir, filename, year=None, months=None):
        filepath = os.path.join(data_dir, filename)
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"File not found: {filepath}")

        data = np.load(filepath)
        self.data = torch.tensor(data, dtype=torch.float32)
        if self.data.ndim == 3:
            self.data = self.data.unsqueeze(1)
        
        print(f"{filename}: {self.data.shape} ")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

class ForecastPrecursorDataset(Dataset):
    def __init__(self, data_dir, train_data_dir=None, target_length=None, year=None, months=None):
        if train_data_dir is None:
            train_data_dir = '...' if platform.system() == 'Linux' else '...'
        
        files_to_load = ['...']
        arrays = []
        
        for fname in files_to_load:
            fpath = os.path.join(data_dir, fname)
            if not os.path.exists(fpath):
                fpath = os.path.join(train_data_dir, fname)
            data = np.load(fpath)
            
            if target_length is not None and len(data) > target_length:
                data = data[:target_length]
            arrays.append(data)
            print(f"load {fname}: {data.shape}")

        no2, nh3, o3, oh = arrays
        min_length = min(len(no2), len(nh3), len(o3), len(oh))
        if target_length is not None:
            min_length = min(min_length, target_length)

        no2, nh3, o3, oh = no2[:min_length], nh3[:min_length], o3[:min_length], oh[:min_length]

        nox_path = os.path.join(data_dir, '...')
        if not os.path.exists(nox_path):
            nox_path = os.path.join(train_data_dir, '...')

        if os.path.exists(nox_path):
            nox_emission = np.load(nox_path)[:min_length]
            stacked = np.stack([no2, nh3, o3, oh, nox_emission], axis=1)
        else:
            nox_emission = no2 * 0.1
            stacked = np.stack([no2, nh3, o3, oh, nox_emission], axis=1)

        self.data = torch.tensor(stacked, dtype=torch.float32)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

class ForecastCombinedDataset(Dataset):
    def __init__(self, atmo_ds, nitrate_ds, precursor_ds, groundtruth_ds, time_length=16):
        self.atmo_ds, self.nitrate_ds, self.precursor_ds, self.groundtruth_ds = atmo_ds, nitrate_ds, precursor_ds, groundtruth_ds
        self.time_length = time_length
        self.effective_length = min(len(atmo_ds), len(nitrate_ds), len(precursor_ds), len(groundtruth_ds))
        if self.effective_length != sum(DAYS_PER_MONTH[m] * 4 for m in MONTHS):
            raise ValueError(f'Input time steps do not match: obtained {self.effective_length}，expected{sum(DAYS_PER_MONTH[m] * 4 for m in MONTHS)}')
        self.month_ids = []
        for month in MONTHS:
            self.month_ids.extend([month - 1] * (DAYS_PER_MONTH[month] * 4))

    def __len__(self):
        return self.effective_length - self.time_length + 1

    def __getitem__(self, idx):
        atmo_seq = torch.stack([self.atmo_ds[idx + i] for i in range(self.time_length)])
        nitrate_seq = torch.stack([self.nitrate_ds[idx + i] for i in range(self.time_length)])
        precursor_seq = torch.stack([self.precursor_ds[idx + i] for i in range(self.time_length)])
        gt_seq = torch.stack([self.groundtruth_ds[idx + i] for i in range(self.time_length)])

        hour_of_day = torch.tensor([(idx + i) % 4 * 6 for i in range(self.time_length)], dtype=torch.long)
        month_of_year = torch.tensor([self.month_ids[idx + i] for i in range(self.time_length)], dtype=torch.long)

        nitrate_seq = torch.flip(nitrate_seq, [2])
        precursor_seq = torch.flip(precursor_seq, [2])
        gt_seq = torch.flip(gt_seq, [2])

        if atmo_seq.shape[2] > 70:
            atmo_seq = atmo_seq[:, :, :70, :140]

        return atmo_seq, nitrate_seq, precursor_seq, hour_of_day, month_of_year, gt_seq



def main():
    global INPUT_LENGTH

    print("\n[1/6] Load model checkpoint...")
    model_path = find_model_file(BACKUP_CHECKPOINTS)
    if model_path is None: return

    checkpoint = torch.load(model_path, map_location=DEVICE)
    state_dict = checkpoint['...'] if '...' in checkpoint else checkpoint

    tau_time_attention_count = 0
    for key in state_dict.keys():
        if key.startswith('tau_module.time_attentions.') and key.endswith('.dr_conv.weight'):
            idx = int(key.split('.')[2])
            tau_time_attention_count = max(tau_time_attention_count, idx + 1)
    if tau_time_attention_count > 0:
        INPUT_LENGTH = tau_time_attention_count + 1

    hidden_dim = state_dict['...'].shape[0] + 1 if '...' in state_dict else 32
    use_nox = ((state_dict['...'].shape[1] - 8) == 5) if '...' in state_dict else True

    print(f"\n[2/6] Load data...")
    train_atmo_dir = '/...' if platform.system() == '...' else '...'

    atmo_ds = ForecastAtmosphereDataset(FORECAST_ATMO_DIR, YEAR, MONTHS, train_data_path=train_atmo_dir)
    nitrate_ds = ForecastGridDataset(FORECAST_GRID_DIR, 'nitrate_after_interpolation.npy', year=YEAR, months=MONTHS)
    precursor_ds = ForecastPrecursorDataset(FORECAST_GRID_DIR, target_length=len(nitrate_ds), year=YEAR, months=MONTHS)
    groundtruth_ds = ForecastGridDataset(FORECAST_GRID_DIR, 'nitrate_before_interpolation.npy', year=YEAR, months=MONTHS)

    combined_ds = ForecastCombinedDataset(atmo_ds, nitrate_ds, precursor_ds, groundtruth_ds, time_length=INPUT_LENGTH + OUTPUT_LENGTH)
    dataloader = DataLoader(combined_ds, batch_size=2, shuffle=False, num_workers=0)

    print("\n[3/6] Load normalized statistics...")
    atmo_stats_path = find_model_file(BACKUP_ATMOSPHERE_STATS)
    atmo_stats = torch.load(atmo_stats_path, map_location='cpu') if atmo_stats_path else None
    
    norm_stats_path = find_model_file(BACKUP_NORM_STATS)
    if norm_stats_path:
        norm_stats = torch.load(norm_stats_path, map_location='cpu')
    else:
        norm_stats = {'nitrate_mean': torch.tensor(0.5), 'nitrate_std': torch.tensor(1.0), 'precursor_mean': torch.zeros(5), 'precursor_std': torch.ones(5)}

    if atmo_stats and 'atmosphere_mean' in atmo_stats:
        norm_stats['atmosphere_mean'] = atmo_stats['atmosphere_mean']
        norm_stats['atmosphere_std'] = atmo_stats['atmosphere_std']
        ATMOSPHERE_SIZE = atmo_stats['atmosphere_mean'].shape[0]

    class SimpleNormalizer:
        def __init__(self, stats):
            self.has_atmo = 'atmosphere_mean' in stats
            self.atmo_mean = stats.get('atmosphere_mean', torch.zeros(50))
            self.atmo_std = stats.get('atmosphere_std', torch.ones(50))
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
                    atmo_mean = self.atmo_mean[:atmo_channels].to(device).view(1, 1, -1, 1, 1) if atmo_channels < stat_channels else torch.cat([self.atmo_mean.to(device), torch.zeros(atmo_channels - stat_channels, device=device)]).view(1, 1, -1, 1, 1)
                    atmo_std = self.atmo_std[:atmo_channels].to(device).clamp(min=0.1).view(1, 1, -1, 1, 1) if atmo_channels < stat_channels else torch.cat([self.atmo_std.to(device), torch.ones(atmo_channels - stat_channels, device=device)]).clamp(min=0.1).view(1, 1, -1, 1, 1)
                else:
                    atmo_mean = self.atmo_mean.to(device).view(1, 1, -1, 1, 1)
                    atmo_std = self.atmo_std.to(device).clamp(min=0.1).view(1, 1, -1, 1, 1)
                atmo = (atmo - atmo_mean) / atmo_std
                atmo = torch.nan_to_num(atmo, nan=0.0)

            nitrate = (nitrate - self.nitrate_mean.to(device)) / self.nitrate_std.to(device)

            precursor_channels = precursors.shape[2]
            precursor_mean = self.precursor_mean[:precursor_channels].to(device).view(1, 1, -1, 1, 1)
            precursor_std = self.precursor_std[:precursor_channels].to(device).view(1, 1, -1, 1, 1)
            precursors = torch.nan_to_num(precursors, nan=0.0) # 防止前体物出现意外空值
            precursors = (precursors - precursor_mean) / precursor_std
            precursors = torch.clamp(precursors, -5, 5)

            gt = (gt - self.nitrate_mean.to(device)) / self.nitrate_std.to(device)
            gt = torch.clamp(gt, -5, 5)
            return atmo, nitrate, precursors, gt

        def reverse_normalize(self, data):
            return data * self.nitrate_std.to(data.device) + self.nitrate_mean.to(data.device)

    normalizer = SimpleNormalizer(norm_stats)

    print("\n[4/6] Initialize and load the model...")
    from model.NitrateODETAU import NitrateODETAU
    model = NitrateODETAU(INPUT_LENGTH, OUTPUT_LENGTH, (ATMOSPHERE_SIZE, 70, 140), hidden_dim=hidden_dim, use_nox_emission=use_nox)
    model.load_state_dict(checkpoint['model_state_dict'] if 'model_state_dict' in checkpoint else checkpoint)
    model = model.to(DEVICE)
    model.eval()

    print("\n[5/6] Start predicting...")
    predictions = []
    groundtruths = []

    with torch.no_grad():
        for i, batch in enumerate(tqdm(dataloader, desc="Predicted progress")):
            atmo, nitrate, precursors, hour, month, gt = batch

            if i == 0:
                print(f"\n--- Model Input Check (Batch {i}) ---")
                print(f"Meteorological data (Atmo) range: [{atmo.min().item():.4f}, {atmo.max().item():.4f}]")
                print(f"Precursors range: [{precursors.min().item():.4f}, {precursors.max().item():.4f}]")
                print(f"Historical truth(Nitrate) 范围: [{nitrate.min().item():.4f}, {nitrate.max().item():.4f}]")
                print(f"-----------------------------------\n")

            atmo, nitrate, precursors, hour, month, gt = atmo.to(DEVICE), nitrate.to(DEVICE), precursors.to(DEVICE), hour.to(DEVICE), month.to(DEVICE), gt.to(DEVICE)
            atmo, nitrate, precursors, gt = normalizer(atmo, nitrate, precursors, gt)
            outputs = model(atmo, nitrate, precursors, hour, month)

            if outputs.dim() == 4:
                outputs = outputs.unsqueeze(2)

            outputs = outputs[:, -OUTPUT_LENGTH:, :, :, :]
            gt = gt[:, -OUTPUT_LENGTH:, :, :, :]
            outputs = normalizer.reverse_normalize(outputs)
            gt = normalizer.reverse_normalize(gt)

            predictions.append(outputs.cpu().numpy())
            groundtruths.append(gt.cpu().numpy())

    predictions = np.concatenate(predictions, axis=0)
    groundtruths = np.concatenate(groundtruths, axis=0)

    print("\n[6/6] Save and calculate metrics...")
    np.save(os.path.join(OUTPUT_DIR, 'predictions_2019.npy'), predictions)
    np.save(os.path.join(OUTPUT_DIR, 'groundtruth_2019.npy'), groundtruths)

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

    print("=" * 80)
    print(f"MAE:   {mae:.4f} μg/m³")
    print(f"RMSE:  {rmse:.4f} μg/m³")
    print(f"R²:    {r2:.4f}")
    print(f"NMAE:  {nmae:.4f} ({nmae*100:.2f}%)")
    print(f"Average true value: {mean_gt:.4f} μg/m³")
    print(f"Average forecast: {np.mean(pred_valid):.4f} μg/m³")

if __name__ == '__main__':
    main()
