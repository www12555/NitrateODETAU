import os
import torch
from cfg import cfg




class Apply_Normalization():
    def __init__(self, norm_params):
        self.device = cfg.device
        self.norm_params = norm_params

        # Initialize normalization parameters based on dataset
        if cfg.dataset == 'CHN':
            if norm_params is not None and 'atmosphere_mean' in norm_params:
                self.atmosphere_mean = self.norm_params['atmosphere_mean'].to(self.device)
                self.atmosphere_std = self.norm_params['atmosphere_std'].to(self.device)
            else:
                self.atmosphere_mean = torch.tensor([], device=self.device)
                self.atmosphere_std = torch.tensor([], device=self.device)

            if norm_params is not None and 'groundtruth_mean' in norm_params:
                self.groundtruth_mean = self.norm_params['groundtruth_mean'].to(self.device)
                self.groundtruth_std = self.norm_params['groundtruth_std'].to(self.device)
            else:
                self.groundtruth_mean = torch.tensor([67.0471, 0.8425, 27.4507, 65.0885, 75.4055, 39.2343, 13.7257], device=self.device)
                self.groundtruth_std = torch.tensor([51.4647, 0.5298, 20.5887, 43.9906, 96.2521, 38.5007, 16.2260], device=self.device)

        elif cfg.dataset == 'USA':
            if norm_params is not None and 'groundtruth_mean' in norm_params:
                loaded_mean = self.norm_params['groundtruth_mean'].to(self.device)
                loaded_std = self.norm_params['groundtruth_std'].to(self.device)
                # Check if spatial dimensions match
                if loaded_mean.ndim >= 2 and loaded_mean.shape[-2:] != cfg.map_size:
                    print(f"Warning: norm_params spatial size {loaded_mean.shape[-2:]} doesn't match map_size {cfg.map_size}. Using default scalar values.")
                    self.groundtruth_mean = torch.tensor([0.2688, 6.6581, 6.2562, 0.0311, 20.9838, 8.5005, 0.6970], device=self.device)
                    self.groundtruth_std = torch.tensor([0.2068, 7.5112, 12.1883, 0.0149, 35.1267, 11.1296, 2.7963], device=self.device)
                else:
                    self.groundtruth_mean = loaded_mean
                    self.groundtruth_std = loaded_std
            else:
                self.groundtruth_mean = torch.tensor([0.2688, 6.6581, 6.2562, 0.0311, 20.9838, 8.5005, 0.6970], device=self.device)
                self.groundtruth_std = torch.tensor([0.2068, 7.5112, 12.1883, 0.0149, 35.1267, 11.1296, 2.7963], device=self.device)

            if norm_params is not None and 'atmosphere_mean' in norm_params:
                self.atmosphere_mean = self.norm_params['atmosphere_mean'].to(self.device)
                self.atmosphere_std = self.norm_params['atmosphere_std'].to(self.device)
            else:
                self.atmosphere_mean = torch.tensor([], device=self.device)
                self.atmosphere_std = torch.tensor([], device=self.device)

        # If specific pollution type is selected, extract only that channel
        if cfg.pollution_type in cfg.pollution_list:
            index = cfg.pollution_list.index(cfg.pollution_type)
            # Handle different tensor shapes: [channels] or [channels, H, W]
            if self.groundtruth_mean.ndim == 1:
                # Shape: [channels] -> extract single value and reshape to [1]
                self.groundtruth_mean = self.groundtruth_mean.clone().detach()[index].view(1)
                self.groundtruth_std = self.groundtruth_std.clone().detach()[index].view(1)
            else:
                # Shape: [channels, H, W] -> extract single channel [H, W] and add channel dim [1, H, W]
                self.groundtruth_mean = self.groundtruth_mean.clone().detach()[index:index+1]
                self.groundtruth_std = self.groundtruth_std.clone().detach()[index:index+1]

        self.pollution_mean = self.groundtruth_mean
        self.pollution_std = self.groundtruth_std

    def __call__(self, atmosphere, pollution, groundtruth):

        atmosphere = atmosphere.to(self.device)
        pollution = pollution.to(self.device)
        groundtruth = groundtruth.to(self.device)
        if self.norm_params is None and cfg.dataset == 'CHN':
            print('Norm_params File Not Found')
            return atmosphere, pollution, groundtruth


        with torch.no_grad():
            if atmosphere.ndim == 5:  # [batch, time_steps, channels, H, W]
                atmosphere_mean = self.atmosphere_mean[None, None, :, None, None]
                atmosphere_std = self.atmosphere_std[None, None, :, None, None]
            else:
                raise ValueError(f"Unsupported atmosphere shape: {atmosphere.shape}")


            if pollution.ndim == 5:  # [batch, time_steps, channels, H, W]
                pollution_mean = self.pollution_mean[None, None, :, None, None]
                pollution_std = self.pollution_std[None, None, :, None, None]
            else:
                raise ValueError(f"Unsupported pollution shape: {pollution.shape}")

            if groundtruth.ndim == 5:  # [batch, time_steps, channels, H, W]
                groundtruth_mean = self.groundtruth_mean[None, None, :, None, None]
                groundtruth_std = self.groundtruth_std[None, None, :, None, None]
            else:
                raise ValueError(f"Unsupported pollution shape: {groundtruth.shape}")

            epsilon = 1e-6

            adjusted_atmosphere_std = torch.where(torch.abs(atmosphere_std) < epsilon,
                                                  torch.tensor(1.0, device=self.device, dtype=torch.float),
                                                  atmosphere_std)
            atmosphere = (atmosphere - atmosphere_mean) / adjusted_atmosphere_std

            adjusted_pollution_std = torch.where(torch.abs(pollution_std) < epsilon,
                                                 torch.tensor(1.0, device=self.device, dtype=torch.float),
                                                 pollution_std)
            pollution = (pollution - pollution_mean) / adjusted_pollution_std

            # adjusted_groundtruth_std = torch.where(torch.abs(groundtruth_std) < epsilon, torch.tensor(1.0, device=device),groundtruth_std)
            groundtruth = (groundtruth - groundtruth_mean) / groundtruth_std
            return atmosphere, pollution, groundtruth

    def reverse_normalize(self, inputs):
        mean_expanded = self.groundtruth_mean[None, None, :, None, None]
        std_expanded = self.groundtruth_std[None, None, :, None, None]

        valid_mask = ~torch.isnan(std_expanded)

        outputs = torch.where(
            valid_mask,
            inputs * std_expanded + mean_expanded,
            inputs
        )
        return outputs


def load_normalization_params(file_path):
    if os.path.exists(file_path):
        print(f"Loading normalization: {file_path}")
        return torch.load(file_path, weights_only=True)
    else:
        print(f"No normalization parameters found at {file_path}")
        return None


class NitrateNormalization:
    """Z-score normalization for NitrateODETAU inputs."""

    def __init__(self, norm_stats, atmosphere_params=None):
        self.device = cfg.device
        # Nitrate and groundtruth stats (scalars)
        self.nitrate_mean = norm_stats['nitrate_mean'].to(self.device)
        self.nitrate_std = norm_stats['nitrate_std'].to(self.device).clamp(min=1e-6)
        self.gt_mean = norm_stats['groundtruth_mean'].to(self.device)
        self.gt_std = norm_stats['groundtruth_std'].to(self.device).clamp(min=1e-6)
        # Precursor stats (shape [4或5]: NO2, NH3, O3, OH, [NOx_emission])
        self.precursor_mean = norm_stats['precursor_mean'].to(self.device)
        self.precursor_std = norm_stats['precursor_std'].to(self.device).clamp(min=1e-6)
        # Atmosphere stats: prefer from norm_stats (computed from actual data)
        self.atmo_mean = None
        self.atmo_std = None
        if 'atmosphere_mean' in norm_stats:
            am = norm_stats['atmosphere_mean'].to(self.device).float()
            astd = norm_stats['atmosphere_std'].to(self.device).float()
            # Ensure std is safe (zero-padded channels already handled upstream)
            astd = astd.clamp(min=0.1)
            self.atmo_mean = am
            self.atmo_std = astd
        elif atmosphere_params is not None:
            try:
                am = atmosphere_params.get('atmosphere_mean', None)
                astd = atmosphere_params.get('atmosphere_std', None)
                if am is not None and astd is not None:
                    am = am.to(self.device).float()
                    astd = astd.to(self.device).float().clamp(min=1e-6)
                    # Check spatial compatibility
                    if am.dim() >= 2 and am.shape[-2:] != torch.Size(cfg.map_size):
                        # Use channel-wise mean (average over spatial dims)
                        if am.dim() == 3:
                            am = am.mean(dim=(-2, -1))
                            astd = astd.mean(dim=(-2, -1))
                    # Check channel count compatibility
                    c = am.shape[0] if am.dim() >= 1 else 0
                    if c != cfg.atmosphere_size[0]:
                        am = None
                        astd = None
                    self.atmo_mean = am
                    self.atmo_std = astd
            except Exception:
                pass

        print(f"NitrateNormalization: nitrate mean={self.nitrate_mean:.4f} std={self.nitrate_std:.4f}, "
              f"precursor shape={self.precursor_mean.shape}, "
              f"atmo={'available' if self.atmo_mean is not None else 'None'}")

    def __call__(self, atmosphere, nitrate, precursors, groundtruth):
        """Normalize all inputs with z-score."""
        # Replace NaN in inputs before normalization
        atmosphere = torch.nan_to_num(atmosphere, nan=0.0)
        nitrate = torch.nan_to_num(nitrate, nan=0.0)
        precursors = torch.nan_to_num(precursors, nan=0.0)
        # Nitrate: [B, T, 1, H, W]
        nitrate = (nitrate - self.nitrate_mean) / self.nitrate_std
        # Groundtruth: [B, T, 1, H, W] (keep NaN for masking in loss)
        groundtruth = (groundtruth - self.gt_mean) / self.gt_std
        # Precursors: [B, T, 4或5, H, W] - NO2, NH3, O3, OH, [NOx_emission]
        pm = self.precursor_mean[None, None, :, None, None]
        ps = self.precursor_std[None, None, :, None, None]
        precursors = (precursors - pm) / ps
        # Clip extreme values (especially for OH and emission data)
        precursors = torch.clamp(precursors, min=-5, max=5)
        # Atmosphere: [B, T, C, H, W]
        if self.atmo_mean is not None:
            if self.atmo_mean.dim() == 1:
                am = self.atmo_mean[None, None, :, None, None]
                astd = self.atmo_std[None, None, :, None, None]
            else:
                am = self.atmo_mean[None, None, :, :, :]
                astd = self.atmo_std[None, None, :, :, :]
            atmosphere = (atmosphere - am) / astd
        # Safety: replace any NaN produced by normalization (except groundtruth)
        atmosphere = torch.nan_to_num(atmosphere, nan=0.0)
        nitrate = torch.nan_to_num(nitrate, nan=0.0)
        precursors = torch.nan_to_num(precursors, nan=0.0)
        return atmosphere, nitrate, precursors, groundtruth

    def reverse_normalize(self, outputs):
        """Reverse z-score normalization for model outputs (nitrate predictions)."""
        return outputs * self.gt_std + self.gt_mean


#  [8, 2, 80, 130]  (8, 4, 1, 80, 130) (8, 4, 1, 80, 130)
def calculate_criterion(outputs, pollution, groundtruth):
    groundtruth = groundtruth[:, cfg.input_length:].squeeze(dim=2)

    if len(outputs.shape)==5 and outputs.shape[0]==1:
        outputs=outputs.squeeze(0)
    if cfg.which_is_target!='all' and cfg.pollution_type=='all':
        index = cfg.pollution_list.index(cfg.which_is_target)
        outputs=outputs[:, :, index:index+1, :, :]
        groundtruth=groundtruth[:, :, index:index+1, :, :]

    mask = ~torch.isnan(outputs) & ~torch.isnan(groundtruth)
    return outputs[mask], groundtruth[mask]



def delete_too_much_file(weights_dir):
    for root, dirs, files in os.walk(weights_dir):
        if root != weights_dir:
            files_with_loss = []
            for file in os.listdir(root):
                if os.path.isfile(os.path.join(root, file)):
                    parts = file.split('_')
                    if len(parts) > 3:
                        try:
                            val_loss_str = float(parts[3])
                            files_with_loss.append((file, val_loss_str))
                        except ValueError:
                            print(f"val_loss_str in file {file} cannot be converted to float, skipping this file")

            files_with_loss.sort(key=lambda x: x[1])


            files_to_delete = [file for file, _ in files_with_loss[4:]]


            delete_count_by_dir = {}

            for file in files_to_delete:
                path = os.path.join(root, file)
                parent_dir = os.path.dirname(path)
                os.remove(path)
                if parent_dir in delete_count_by_dir:
                    delete_count_by_dir[parent_dir] += 1
                else:
                    delete_count_by_dir[parent_dir] = 1

            for parent_dir, count in delete_count_by_dir.items():
                print(f"Deleted {count} files under directory {parent_dir}")





def load_best_model_and_optimizer(model, optimizer=None, weights_dir='weights',forceload=0):

    if not cfg.load_optimizer and not cfg.load_best_weights and not forceload:
        return model, optimizer



    if not cfg.weight_dir:
        weights_dir = 'weights'

    best_model_path = None
    best_optimizer_path = None
    min_val_loss = float('inf')

    if not any(os.path.isdir(os.path.join(weights_dir, item)) for item in os.listdir(weights_dir)):

        for file in os.listdir(weights_dir):
            file_path = os.path.join(weights_dir, file)
            if os.path.isfile(file_path) and file.startswith(cfg.model_type) and file.endswith(
                    '.pth') and not file.endswith('optimizer.pth'):
                try:
                    parts = file.split('_')
                    val_loss_str = parts[3]
                    val_loss = float(val_loss_str)

                    if val_loss < min_val_loss:
                        min_val_loss = val_loss
                        best_model_path = file_path
                except Exception as e:

                    continue
    else:

        for root, dirs, files in os.walk(weights_dir):
            if root != weights_dir:
                for file in files:
                    file_path = os.path.join(root, file)
                    if file.startswith(cfg.model_type) and file.endswith('.pth') and not file.endswith('optimizer.pth'):
                        try:
                            parts = file.split('_')
                            val_loss_str = parts[3]
                            val_loss = float(val_loss_str)

                            if val_loss < min_val_loss:
                                min_val_loss = val_loss
                                best_model_path = file_path
                        except Exception as e:

                            continue
    if optimizer is not None and best_optimizer_path and cfg.load_optimizer:
        best_optimizer_path = best_model_path.replace('.pth', '_optimizer.pth')

    if best_model_path and cfg.load_best_weights:

        if not cfg.model_type=='TAU3':
            print(f"Loading weights: {best_model_path}")
            model.load_state_dict(torch.load(best_model_path,
                                             weights_only=True,
                                             map_location=torch.device(cfg.device)),
                                  strict=False)
        else:
            print(f"Loading weights (structure partially incompatible): {best_model_path}")
            pretrained_dict = torch.load(best_model_path,
                                                 weights_only=True,
                                                 map_location=torch.device(cfg.device))

            model_dict = model.state_dict()
            filtered_dict = {k: v for k, v in pretrained_dict.items() if k in model_dict and model_dict[k].shape == v.shape}

            model_dict.update(filtered_dict)
            model.load_state_dict(model_dict)




    if optimizer is not None and best_optimizer_path and cfg.load_optimizer:
        optimizer.load_state_dict(torch.load(best_optimizer_path,
                                             weights_only=True,
                                             map_location=torch.device(cfg.device)))
        print(f"Loading optimizer: {best_optimizer_path}")
    return model, optimizer




