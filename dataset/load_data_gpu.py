import os
import torch
import logging
import numpy as np
import pandas as pd
from torch.utils.data import DataLoader, random_split, Dataset, Subset
from tqdm import tqdm
import matplotlib.pyplot as plt
from cfg import cfg
import matplotlib

matplotlib.use('Agg')

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)
import warnings

warnings.filterwarnings('ignore')


def find_available(input_indices, length=1):
    if length == 1:
        return input_indices

    indices = []

    for i in range(len(input_indices) - length + 1):
        if input_indices[i + length - 1] - input_indices[i] == length - 1:
            indices.append(input_indices[i])
    return indices


class PollutionDataset(Dataset):
    def __init__(self, data_path, if_all=0):
        self.device=cfg.device
        if cfg.dataset=='USA':
            filetail = '_after_interpolation.npy'
        if if_all:
            npy_files = sorted([os.path.join(data_path, f) for f in os.listdir(data_path) if f.endswith(filetail)])
            tensors = [torch.tensor(np.load(file), device=cfg.device, dtype=torch.float) for file in npy_files]
            self.data = torch.stack(tensors, dim=1)
        else:
            loaded_data = np.load(data_path)
            print(f"Loaded pollution data shape: {loaded_data.shape}, size: {loaded_data.size}")
            # Check if data needs reshaping
            if loaded_data.ndim == 1:
                # Data is flattened, need to reshape to (T, H, W)
                total_size = loaded_data.size
                expected_spatial_size = cfg.map_size[0] * cfg.map_size[1]
                time_steps = total_size // expected_spatial_size
                print(f"Reshaping pollution data: {time_steps} time steps")
                if total_size % expected_spatial_size != 0:
                    raise ValueError(f"Data size {total_size} is not divisible by spatial size {expected_spatial_size}")
                loaded_data = loaded_data.reshape(time_steps, cfg.map_size[0], cfg.map_size[1])
            self.data = torch.tensor(loaded_data, device=cfg.device, dtype=torch.float).unsqueeze(1)

        self.max_values = self._compute_max_values().to('cpu')
        self.num_samples = len(self.max_values)

    def _compute_max_values(self):
        # Return data as-is without aggregation
        # The data should already be at the correct temporal resolution
        # Keep the channel dimension for consistency
        return self.data  # Shape: (T, 1, H, W)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        return self.max_values[idx]


class AtmosphereDataset(Dataset):
    def __init__(self, data_path):
        self.data_path = data_path
        self.dates = pd.date_range(start='2018-01-01', end='2018-12-31', freq='D')
        self.hours = ['00', '06', '12', '18']
        self.file_list = [
            f'gfs_4_{date.strftime("%Y%m%d")}_{hour}00_000.npz'
            for date in self.dates for hour in self.hours
        ]

        # Define the preload fraction (cfg.preload ranges from 0 to 1)
        self.preload_fraction = cfg.preload
        self.num_files = len(self.file_list)

        # Calculate how many files to preload
        self.num_to_preload = int(self.num_files * self.preload_fraction)

        # If cfg.preload > 0, preload a fraction of the files
        if self.preload_fraction > 0:
            self.preloaded_data = [None] * self.num_files  # Placeholder for preloaded data

            # Preload a fraction of the dataset with a progress bar
            for idx in tqdm(range(self.num_to_preload), desc="Preloading files", unit="file"):
                filename = self.file_list[idx]
                file_path = os.path.join(self.data_path, filename)

                if os.path.exists(file_path):
                    with np.load(file_path) as data:
                        # Preload and stack all the arrays into a list
                        all_arrays = [torch.tensor(data[key], dtype=torch.float32) for key in
                                      data.keys()]
                        self.preloaded_data[idx] = torch.stack(all_arrays)  # Shape: (num_keys, 80, 130)
                else:
                    # If the file does not exist, store a tensor of zeros
                    self.preloaded_data[idx] = torch.zeros(cfg.atmosphere_size, dtype=torch.float32)
        else:
            self.preloaded_data = None  # No preloading, load on demand

    def __len__(self):
        return self.num_files

    def __getitem__(self, idx):
        # If data is preloaded for this index, return the preloaded data
        if self.preloaded_data and self.preloaded_data[idx] is not None:
            return self.preloaded_data[idx]

        # Otherwise, load the data on demand
        filename = self.file_list[idx]
        file_path = os.path.join(self.data_path, filename)

        if os.path.exists(file_path):
            with np.load(file_path) as data:
                # Extract all arrays and convert them to PyTorch tensors
                all_arrays = [torch.tensor(data[key], dtype=torch.float32) for key in data.keys()]
                return torch.stack(all_arrays)  # Stack them into a single tensor
        else:
            # If file doesn't exist, return a tensor of zeros
            return torch.zeros(cfg.atmosphere_size, dtype=torch.float32)


import torch
from torch.utils.data import Dataset


class GroundTruthDataset(Dataset):
    def __init__(self, data_path,if_all=0):
        if cfg.dataset=='USA':
            filetail = '_before_interpolation.npy'
        if if_all:
            npy_files = sorted([os.path.join(data_path, f) for f in os.listdir(data_path) if f.endswith(filetail)])
            tensors = [torch.tensor(np.load(file), device=cfg.device, dtype=torch.float) for file in npy_files]
            self.data = torch.stack(tensors, dim=1)
        else:
            loaded_data = np.load(data_path)
            print(f"Loaded pollution data shape: {loaded_data.shape}, size: {loaded_data.size}")
            # Check if data needs reshaping
            if loaded_data.ndim == 1:
                # Data is flattened, need to reshape to (T, H, W)
                total_size = loaded_data.size
                expected_spatial_size = cfg.map_size[0] * cfg.map_size[1]
                time_steps = total_size // expected_spatial_size
                print(f"Reshaping pollution data: {time_steps} time steps")
                if total_size % expected_spatial_size != 0:
                    raise ValueError(f"Data size {total_size} is not divisible by spatial size {expected_spatial_size}")
                loaded_data = loaded_data.reshape(time_steps, cfg.map_size[0], cfg.map_size[1])
            self.data = torch.tensor(loaded_data, device=cfg.device, dtype=torch.float).unsqueeze(1)
        self.aggregated_values = self._compute_aggregated_values().to('cpu')
        self.num_samples = len(self.aggregated_values)

    def _compute_aggregated_values(self):
        # Return data as-is without aggregation
        # The data should already be at the correct temporal resolution
        # Keep the channel dimension for consistency
        return self.data  # Shape: (T, 1, H, W)

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):


        return self.aggregated_values[idx]


class PrecursorDataset(Dataset):

    def __init__(self, data_dir):
        no2 = np.load(os.path.join(data_dir, 'no2_after_interpolation.npy'))
        nh3 = np.load(os.path.join(data_dir, 'nh3_after_interpolation.npy'))
        o3 = np.load(os.path.join(data_dir, 'o3_after_interpolation.npy'))
        oh = np.load(os.path.join(data_dir, 'oh_after_interpolation.npy'))

        nox_emission_path = os.path.join(data_dir, 'nox_emission_after_interpolation.npy')
        if os.path.exists(nox_emission_path):
            nox_emission = np.load(nox_emission_path)
            # Stack: (T, 5, H, W) — channel 0=NO2, 1=NH3, 2=O3, 3=OH, 4=NOx_emission
            stacked = np.stack([no2, nh3, o3, oh, nox_emission], axis=1)
            print(f"Loaded precursors: NO2={no2.shape}, NH3={nh3.shape}, O3={o3.shape}, OH={oh.shape}, NOx_emission={nox_emission.shape} -> {stacked.shape}")
        else:
            stacked = np.stack([no2, nh3, o3, oh], axis=1)
            print(f"[WARNING] NOx emission not found, using 4 channels only")
            print(f"Loaded precursors: NO2={no2.shape}, NH3={nh3.shape}, O3={o3.shape}, OH={oh.shape} -> {stacked.shape}")

        self.data = torch.tensor(stacked, device=cfg.device, dtype=torch.float).to('cpu')

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class NitrateCombinedDataset(Dataset):

    def __init__(self, atmosphere_dataset, nitrate_dataset, precursor_dataset, groundtruth_dataset, time_length=16):
        self.atmosphere_dataset = atmosphere_dataset
        self.nitrate_dataset = nitrate_dataset
        self.precursor_dataset = precursor_dataset
        self.groundtruth_dataset = groundtruth_dataset
        self.time_length = time_length

        self.effective_length = min(
            len(atmosphere_dataset), len(nitrate_dataset),
            len(precursor_dataset), len(groundtruth_dataset)
        )
        print(f"NitrateCombinedDataset: atmo={len(atmosphere_dataset)}, nitrate={len(nitrate_dataset)}, "
              f"precursor={len(precursor_dataset)}, gt={len(groundtruth_dataset)}, effective={self.effective_length}")

    def __len__(self):
        return self.effective_length - self.time_length + 1

    def __getitem__(self, idx):
        if idx + self.time_length > self.effective_length:
            raise IndexError("Index out of bounds")

        atmosphere_seq = torch.stack([self.atmosphere_dataset[idx + i] for i in range(self.time_length)])
        nitrate_seq = torch.stack([self.nitrate_dataset[idx + i] for i in range(self.time_length)])
        precursor_seq = torch.stack([self.precursor_dataset[idx + i] for i in range(self.time_length)])
        groundtruth_seq = torch.stack([self.groundtruth_dataset[idx + i] for i in range(self.time_length)])

        hour_of_day = torch.tensor([(idx + i) % 4 * 6 for i in range(self.time_length)], dtype=torch.long)

        # idx=0 -> 2018-01-01 00:00 -> month=0 (Jan)
        days_from_start = [(idx + i) // 4 for i in range(self.time_length)]
        month_of_year = torch.tensor([min(d // 30, 11) for d in days_from_start], dtype=torch.long)

        if cfg.dataset == 'USA' and atmosphere_seq.shape[2] != cfg.atmosphere_size[1]:
            atmosphere_seq = atmosphere_seq[:, :, :-1, :-1]

        if cfg.dataset == 'USA':
            nitrate_seq = torch.flip(nitrate_seq, [2])
            groundtruth_seq = torch.flip(groundtruth_seq, [2])
            precursor_seq = torch.flip(precursor_seq, [2])

        return atmosphere_seq, nitrate_seq, precursor_seq, hour_of_day, month_of_year, groundtruth_seq


class Combined_sequence_Dataset(Dataset):
    def __init__(self, atmosphere_dataset, pollution_dataset=None, groundtruth_dataset=None, time_length=2):
        self.atmosphere_dataset = atmosphere_dataset
        self.pollution_dataset = pollution_dataset
        self.groundtruth_dataset = groundtruth_dataset
        self.time_length = time_length

        # Print dataset lengths for debugging
        print(f"Dataset lengths - Atmosphere: {len(atmosphere_dataset)}, Pollution: {len(pollution_dataset)}, Groundtruth: {len(groundtruth_dataset) if groundtruth_dataset else 'N/A'}")

        # Use the minimum length to ensure all datasets are aligned
        self.effective_length = min(len(atmosphere_dataset), len(pollution_dataset))
        if self.effective_length < len(atmosphere_dataset):
            print(f"Warning: Using only first {self.effective_length} samples to match pollution/groundtruth data length")

    def __len__(self):
        # Adjust the length to return only full sequences
        return self.effective_length - self.time_length + 1

    def __getitem__(self, idx):
        if idx + self.time_length > self.effective_length:

            raise IndexError("Index out of bounds for the requested sequence length")


        atmosphere_sequence = [self.atmosphere_dataset[idx + i] for i in range(self.time_length)]
        pollution_sequence = [self.pollution_dataset[idx + i] for i in range(self.time_length)] if self.pollution_dataset else None
        groundtruth_sequence = [self.groundtruth_dataset[idx + i] for i in range(self.time_length)] if self.groundtruth_dataset else None


        atmosphere_tensor = torch.stack(atmosphere_sequence)
        pollution_tensor = torch.stack(pollution_sequence) if pollution_sequence else None
        groundtruth_tensor = torch.stack(groundtruth_sequence) if groundtruth_sequence else None
        if cfg.dataset=='USA' and atmosphere_tensor.shape[2] != cfg.atmosphere_size[1]:
            atmosphere_tensor=atmosphere_tensor[:,:,:-1,:-1]


        if atmosphere_tensor.shape[1:] != cfg.atmosphere_size:
            print(atmosphere_tensor.shape,cfg.atmosphere_size)
            raise ValueError("Atmosphere data shape mismatch")

        if pollution_tensor is not None and pollution_tensor.shape[2:] != cfg.map_size:
            raise ValueError(f"Pollution data shape mismatch {pollution_tensor.shape}")

        if cfg.dataset=='USA':

            pollution_tensor = torch.flip(pollution_tensor, [2])
            groundtruth_tensor = torch.flip(groundtruth_tensor, [2])
        return atmosphere_tensor, pollution_tensor, groundtruth_tensor


current_working_directory = os.getcwd()
if current_working_directory.split('/')[-1] == 'dataset':
    dir_ = '../'
else:
    dir_ = ''
    dir_=cfg.datadir

if cfg.dataset=='USA':
    # Map pollution type names to file names
    pollution_type_map = {
        'NO2': 'no2',
        'NOx': 'nox',
        'O3': 'o3',
        'OH': 'oh',
        'NH3': 'nh3'
    }
    file_name = pollution_type_map.get(cfg.pollution_type, cfg.pollution_type.lower())

    print("[DEBUG] Starting USA dataset initialization...", flush=True)
    print(f"[DEBUG] Model type: {cfg.model_type}", flush=True)
    print(f"[DEBUG] Data dir: {dir_}", flush=True)

    print("[DEBUG] Creating AtmosphereDataset...", flush=True)
    atmosphere_dataset = AtmosphereDataset(dir_ + 'data/atmosphere')
    print(f"[DEBUG] AtmosphereDataset created! Length: {len(atmosphere_dataset)}", flush=True)

    if cfg.model_type == 'NitrateODETAU':
        # NitrateODETAU: nitrate as target, plus precursors
        print("[DEBUG] Loading pollution_dataset (nitrate)...", flush=True)
        pollution_dataset = PollutionDataset(dir_ + 'data/air_quality/us/grid_data/nitrate_after_interpolation.npy')
        print(f"[DEBUG] pollution_dataset loaded! Shape: {pollution_dataset.data.shape}", flush=True)

        print("[DEBUG] Loading groundtruth_dataset...", flush=True)
        groundtruth_dataset = GroundTruthDataset(dir_ + 'data/air_quality/us/grid_data/nitrate_before_interpolation.npy')
        print(f"[DEBUG] groundtruth_dataset loaded! Shape: {groundtruth_dataset.data.shape}", flush=True)

        print("[DEBUG] Loading precursor_dataset...", flush=True)
        precursor_dataset = PrecursorDataset(dir_ + 'data/air_quality/us/grid_data')
        print(f"[DEBUG] precursor_dataset loaded! Shape: {precursor_dataset.data.shape}", flush=True)
        # Compute atmosphere normalization from preloaded data (sample 200 files uniformly)
        num_atmo_samples = min(200, len(atmosphere_dataset))
        sample_indices = np.linspace(0, len(atmosphere_dataset) - 1, num_atmo_samples, dtype=int)
        atmo_samples = []
        print(f"[DEBUG] Total atmosphere files: {len(atmosphere_dataset)}", flush=True)
        print(f"[DEBUG] Will sample {num_atmo_samples} files at indices: {sample_indices[:5].tolist()}...", flush=True)
        print(f"Sampling {num_atmo_samples} atmosphere files to compute normalization stats...", flush=True)
        for idx, i in enumerate(sample_indices):
            if idx == 0:
                print(f"  Loading first file (index {int(i)})...", flush=True)
            atmo_samples.append(atmosphere_dataset[int(i)])
            if (idx + 1) % 10 == 0:
                print(f"  Loaded {idx + 1}/{num_atmo_samples} files...", flush=True)
        print(f"  Loaded {num_atmo_samples}/{num_atmo_samples} files (complete)!", flush=True)
        print("Computing atmosphere statistics...", flush=True)
        atmo_stack = torch.stack(atmo_samples)  # [N, C, H, W]
        num_channels = atmo_stack.shape[1]
        atmo_mean = torch.zeros(num_channels)
        atmo_std = torch.ones(num_channels)
        for c in range(num_channels):
            ch_data = atmo_stack[:, c, :, :]
            valid = ch_data[~torch.isnan(ch_data)]
            if valid.numel() > 1:
                atmo_mean[c] = valid.mean()
                atmo_std[c] = valid.std()
            else:
                atmo_mean[c] = 0.0
                atmo_std[c] = 1.0
        # For zero-padded or near-constant channels, set mean=0 and std=1
        zero_mask = (atmo_std < 1e-3) | torch.isnan(atmo_std)
        atmo_std[zero_mask] = 1.0
        atmo_mean[zero_mask] = 0.0
        print(f"Atmo stats: nan_channels={zero_mask.sum().item()}, "
              f"mean range=[{atmo_mean.min():.2f}, {atmo_mean.max():.2f}], "
              f"std range=[{atmo_std.min():.2f}, {atmo_std.max():.2f}]")
        del atmo_samples, atmo_stack
        # Compute normalization statistics from full dataset
        # groundtruth has NaN (sparse station data) — must use nanmean/nanstd
        gt_data = groundtruth_dataset.data
        gt_valid = gt_data[~torch.isnan(gt_data)]
        gt_mean = gt_valid.mean() if gt_valid.numel() > 0 else torch.tensor(0.0)
        gt_std = gt_valid.std() if gt_valid.numel() > 1 else torch.tensor(1.0)
        # Also handle NaN in nitrate and precursor data
        nit_data = pollution_dataset.data
        nit_valid = nit_data[~torch.isnan(nit_data)]
        nit_mean = nit_valid.mean() if nit_valid.numel() > 0 else torch.tensor(0.0)
        nit_std = nit_valid.std() if nit_valid.numel() > 1 else torch.tensor(1.0)
        pre_data = precursor_dataset.data  # [T, C, H, W] where C=4 or 5
        num_precursor_channels = pre_data.shape[1]  # 动态获取通道数
        pre_mean = torch.zeros(num_precursor_channels)
        pre_std = torch.ones(num_precursor_channels)
        for c in range(num_precursor_channels):
            ch = pre_data[:, c, :, :]
            valid = ch[~torch.isnan(ch)]
            if valid.numel() > 1:
                pre_mean[c] = valid.mean()
                pre_std[c] = valid.std()
        nitrate_norm_stats = {
            'nitrate_mean': nit_mean,
            'nitrate_std': nit_std,
            'precursor_mean': pre_mean,  # [4 or 5]
            'precursor_std': pre_std,    # [4 or 5]
            'groundtruth_mean': gt_mean,
            'groundtruth_std': gt_std,
            'atmosphere_mean': atmo_mean,  # [C]
            'atmosphere_std': atmo_std,    # [C]
        }
        print(f"Nitrate norm stats: nitrate mean={nitrate_norm_stats['nitrate_mean']:.4f} "
              f"std={nitrate_norm_stats['nitrate_std']:.4f}, "
              f"gt mean={gt_mean:.4f} std={gt_std:.4f} (from {gt_valid.numel()} valid pixels), "
              f"precursor channels={num_precursor_channels}, mean={nitrate_norm_stats['precursor_mean'].tolist()}, "
              f"atmo mean shape={atmo_mean.shape}")
        _save_path = os.path.join(os.path.dirname(__file__), '..', 'checkpoints', 'nitrate_norm_stats.pth')
        os.makedirs(os.path.dirname(_save_path), exist_ok=True)
        torch.save(nitrate_norm_stats, _save_path)
        print(f"Saved nitrate_norm_stats (with atmosphere) to {_save_path}")
        combined_dataset = NitrateCombinedDataset(
            atmosphere_dataset, pollution_dataset, precursor_dataset, groundtruth_dataset, cfg.length
        )
    else:
        nitrate_norm_stats = None
        if cfg.pollution_type!='all':
            pollution_dataset = PollutionDataset(dir_ + f'data/air_quality/us/grid_data/{file_name}_after_interpolation.npy')
        else:
            pollution_dataset = PollutionDataset(dir_ + f'data/air_quality/us/grid_data', if_all=1)

        if cfg.pollution_type!='all':
            groundtruth_dataset = GroundTruthDataset(
            dir_ + f'data/air_quality/us/grid_data/{file_name}_before_interpolation.npy')
        else:
            groundtruth_dataset = GroundTruthDataset(
                dir_ + f'data/air_quality/us/grid_data',if_all=1)

        combined_dataset = Combined_sequence_Dataset(atmosphere_dataset, pollution_dataset, groundtruth_dataset, cfg.length)
num_workers=cfg.num_workers

pt = dir_ + f'dataset/saved/available_1_indices_.pt'
if cfg.dataset=='USA':
    pt = f'dataset/saved/available_1_indices_.pt'
else:
    pt = dir_ + f'dataset/saved/available_1_indices_.pt'

if os.path.exists(pt):
    loaded_indices = torch.load(pt, weights_only=True)
    # Convert to list of ints for uniform handling
    loaded_indices = loaded_indices.tolist() if hasattr(loaded_indices, 'tolist') else loaded_indices
else:
    # Generate sequential indices if file doesn't exist
    loaded_indices = list(range(combined_dataset.effective_length))
    print(f"Generated {len(loaded_indices)} sequential indices (no saved indices file)")

# Filter indices that exceed effective_length
loaded_indices = [idx for idx in loaded_indices if idx < combined_dataset.effective_length]


loaded_indices = find_available(loaded_indices, length=cfg.length)

# Filter indices to ensure they are within the effective_length bounds
max_valid_index = combined_dataset.effective_length - cfg.length
loaded_indices = [idx for idx in loaded_indices if idx <= max_valid_index]
print(f"Filtered indices: {len(loaded_indices)} valid indices (max index: {max_valid_index})")

if cfg.test:
    loaded_indices=loaded_indices[:int(0.01*len(loaded_indices))]
    num_workers=0
elif cfg.light:
    loaded_indices=loaded_indices[:int(0.3*len(loaded_indices))]
    num_workers=0  # Disable multiprocessing to avoid connection issues
else:
    num_workers=0  # Disable multiprocessing for stability

combined_dataset = Subset(combined_dataset, loaded_indices)



total_size = len(combined_dataset)
train_size = int(0.7 * total_size)
val_size = int(0.15 * total_size)
test_size = total_size - train_size - val_size
print('total valid sample:', total_size)

# Choose split method based on configuration
if cfg.temporal_split:
    # Temporal split: chronological order (no data leakage)
    print("Using TEMPORAL split (chronological order)")
    train_end = train_size
    val_end = train_size + val_size

    train_indices = list(range(0, train_end))
    val_indices = list(range(train_end, val_end))
    test_indices = list(range(val_end, total_size))

    train_dataset = Subset(combined_dataset, train_indices)
    val_dataset = Subset(combined_dataset, val_indices)
    test_dataset = Subset(combined_dataset, test_indices)

    print(f"  Train: indices [0, {train_end}), samples from early 2018")
    print(f"  Val:   indices [{train_end}, {val_end}), samples from mid 2018")
    print(f"  Test:  indices [{val_end}, {total_size}), samples from late 2018")
else:
    # Random split: original method (may have data leakage)
    print("Using RANDOM split (original method)")
    generator = torch.Generator().manual_seed(cfg.seed)
    train_dataset, val_dataset, test_dataset = random_split(combined_dataset, [train_size, val_size, test_size],
                                                            generator=generator)
    print(f"  Random seed: {cfg.seed}")

batch=cfg.batch_size

pin_memory=True
train_loader = DataLoader(train_dataset, batch_size=batch, shuffle=True, pin_memory=pin_memory,num_workers=num_workers)
val_loader = DataLoader(val_dataset, batch_size=batch, shuffle=False, pin_memory=pin_memory,num_workers=num_workers)
test_loader = DataLoader(test_dataset, batch_size=batch, shuffle=False, pin_memory=pin_memory,num_workers=num_workers)



if __name__ == '__main__':
    for atmosphere, pollution, groundtruth in train_loader:
        print(
            f'idx:,Train Batch - Inputs shape: {atmosphere.shape}, Targets shape: {pollution.shape}, Targets shape: {groundtruth.shape}')

        for t in range(16):
            atmosphere_2d = atmosphere[0, t, 250, :, :].to('cpu')
            pollution_2d = pollution[0, t, 0, :, :].to('cpu')
            groundtruth_2d = groundtruth[0, t, 0, :, :].to('cpu')

            def save_plot_2d_data(data, title, filename):
                plt.figure(figsize=(8, 6))

                im = plt.imshow(data, cmap='viridis', interpolation='nearest', vmin=0)
                plt.colorbar(label='Value', shrink=0.55)
                plt.title(title)
                plt.xlabel('Longitude Index')
                plt.ylabel('Latitude Index')
                plt.savefig(filename, dpi=1200)
                plt.close()

            save_plot_2d_data(atmosphere_2d, "Atmosphere (2D Slice)", f"img2/atmosphere_sliceUSA{t}.png")
            save_plot_2d_data(pollution_2d, f"Pollution (2D Slice)", f"img2/pollution_sliceUSA{t}.png")
            save_plot_2d_data(groundtruth_2d,
                              "PM2.5 Ground Truth at a specific time in the United States",
                              f"img2/groundtruth_sliceUSA{t}.png")

       
        break