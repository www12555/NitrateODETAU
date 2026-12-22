from tqdm import tqdm
from utils import *
from cfg import cfg
import time


params = load_normalization_params('...')
if cfg.model_type != 'NitrateODETAU':
    apply_normalization = Apply_Normalization(params)
else:
    apply_normalization = None
import torch

# Lazy-initialized nitrate normalizer
_nitrate_normalizer = None

def _get_nitrate_normalizer():
    global _nitrate_normalizer
    if _nitrate_normalizer is None:
        from dataset.load_data_gpu import nitrate_norm_stats
        if nitrate_norm_stats is not None:
            _nitrate_normalizer = NitrateNormalization(nitrate_norm_stats, params)
    return _nitrate_normalizer

def flow(model, loader, mode, optimizer=None):
    is_nitrate = cfg.model_type == 'NitrateODETAU'

    if mode == 'Training':
        model.train()
        total_loss = 0.0
        total_samples = 0
        for batch in tqdm(loader, desc=' '+mode, total=len(loader), position=0):
            if cfg.tik:
                print(f'Model loaded after {time.time() - cfg.tik:.1f}s')
                cfg.tik=0

            if is_nitrate:
                atmosphere, nitrate, precursors, hour_of_day, month_of_year, groundtruth = batch
                atmosphere = atmosphere.to(cfg.device)
                nitrate = nitrate.to(cfg.device)
                precursors = precursors.to(cfg.device)
                hour_of_day = hour_of_day.to(cfg.device)
                month_of_year = month_of_year.to(cfg.device)
                groundtruth = groundtruth.to(cfg.device)
                normalizer = _get_nitrate_normalizer()
                if normalizer is not None:
                    atmosphere, nitrate, precursors, groundtruth = normalizer(atmosphere, nitrate, precursors, groundtruth)
                if atmosphere.shape[0] == 1:
                    continue
                # Debug: print input stats for first batch
                if cfg.tik == 0 and total_samples == 0:
                    def _ts(t, name):
                        nan_c = torch.isnan(t).sum().item()
                        vals = t[~torch.isnan(t)]
                        print(f"  {name}: shape={t.shape}, dtype={t.dtype}, nan={nan_c}, min={vals.min().item():.4f}, max={vals.max().item():.4f}, mean={vals.mean().item():.4f}" if vals.numel() > 0 else f"  {name}: ALL NaN!")
                    print("=== First batch input stats (after normalization) ===")
                    _ts(atmosphere, 'atmosphere')
                    _ts(nitrate, 'nitrate')
                    _ts(precursors, 'precursors')
                    _ts(groundtruth, 'groundtruth')
                    print(f"  hour_of_day: shape={hour_of_day.shape}, dtype={hour_of_day.dtype}, min={hour_of_day.min().item()}, max={hour_of_day.max().item()}")
                    print(f"  month_of_year: shape={month_of_year.shape}, dtype={month_of_year.dtype}, min={month_of_year.min().item()}, max={month_of_year.max().item()}")
                optimizer.zero_grad()
                outputs, physics_loss = model(atmosphere, nitrate, precursors, hour_of_day, month_of_year)
                # Hybrid loss: station loss (sparse but accurate) + field loss (dense but approximate)
                station_result, station_ground = calculate_criterion(outputs, nitrate, groundtruth)
                if station_result.numel() > 0:
                    station_loss = cfg.criterion(station_result, station_ground)
                    # Relative error term to reduce SMAPE
                    relative_loss = (torch.abs(station_result - station_ground) / (torch.abs(station_ground) + 1e-3)).mean()
                else:
                    station_loss = torch.tensor(0.0, device=cfg.device)
                    relative_loss = torch.tensor(0.0, device=cfg.device)
                # Field loss: compare with interpolated nitrate field (all pixels)
                nitrate_target = nitrate[:, cfg.input_length:].squeeze(dim=2)
                field_loss = cfg.criterion(outputs, nitrate_target)
                # Dynamic field weight: ramp from 0.1 to 0.5 over epochs
                field_weight = min(0.1 + cfg.current_epoch * 0.005, 0.5)
                # Physics residual weight: warmup from 0 to lambda_phys_max
                lambda_phys = min(cfg.current_epoch / cfg.lambda_phys_warmup, 1.0) * cfg.lambda_phys
                loss = station_loss + field_weight * field_loss + 0.1 * relative_loss + lambda_phys * physics_loss
            else:
                atmosphere, pollution, groundtruth = batch
                if atmosphere.shape[0]==1:
                    continue
                atmosphere, pollution, groundtruth = apply_normalization(atmosphere, pollution, groundtruth)
                optimizer.zero_grad()
                outputs = model(atmosphere, pollution)
                loss = cfg.criterion(*calculate_criterion(outputs, pollution, groundtruth))

            loss.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            total_loss += loss.item() * atmosphere.shape[0]
            total_samples += atmosphere.shape[0]
        avg_loss = total_loss / total_samples if total_samples > 0 else 0.0
        return avg_loss, optimizer

    else:
        model.eval()
        squared_loss = 0.0
        absolute_loss = 0.0
        smape_loss=0
        total_number=0
        with (torch.no_grad()):
            for batch in tqdm(loader, desc=' '+mode, total=len(loader), position=0):
                if cfg.tik:
                    print(f'Model loaded after {time.time() - cfg.tik:.1f}s')
                    cfg.tik = 0

                if is_nitrate:
                    atmosphere, nitrate, precursors, hour_of_day, month_of_year, groundtruth = batch
                    atmosphere = atmosphere.to(cfg.device)
                    nitrate = nitrate.to(cfg.device)
                    precursors = precursors.to(cfg.device)
                    hour_of_day = hour_of_day.to(cfg.device)
                    month_of_year = month_of_year.to(cfg.device)
                    groundtruth = groundtruth.to(cfg.device)
                    normalizer = _get_nitrate_normalizer()
                    if normalizer is not None:
                        atmosphere, nitrate, precursors, groundtruth = normalizer(atmosphere, nitrate, precursors, groundtruth)
                    outputs = model(atmosphere, nitrate, precursors, hour_of_day, month_of_year)
                    pollution = nitrate  # for criterion compatibility
                else:
                    atmosphere, pollution, groundtruth = batch
                    atmosphere, pollution, groundtruth = apply_normalization(atmosphere, pollution, groundtruth)
                    outputs = model(atmosphere, pollution)

                if mode == 'Testing':
                    if is_nitrate:
                        normalizer = _get_nitrate_normalizer()
                        if normalizer is not None:
                            outputs = normalizer.reverse_normalize(outputs)
                            pollution = normalizer.reverse_normalize(pollution)
                            groundtruth = normalizer.reverse_normalize(groundtruth)
                    else:
                        outputs = apply_normalization.reverse_normalize(outputs)
                        pollution = apply_normalization.reverse_normalize(pollution)
                        groundtruth = apply_normalization.reverse_normalize(groundtruth)

                result,ground=calculate_criterion(outputs, pollution, groundtruth)
                if result.numel() == 0:
                    continue  # Skip batches with no valid (non-NaN) pixels
                batch_mse = cfg.criterion(result,ground).item()
                if batch_mse != batch_mse:  # NaN check
                    continue
                total_number+=groundtruth.size(0)
                squared_loss += groundtruth.size(0) * batch_mse
                if mode == 'Testing':
                    absolute_loss += groundtruth.size(0) * torch.mean(torch.abs(result - ground))
                    def smape(result, ground):
                        numerator = 2 * torch.abs(result - ground)
                        denominator = torch.abs(result) + torch.abs(ground)
                        smape_values = numerator / denominator
                        smape_values[denominator == 0] = 0
                        return torch.mean(smape_values)
                    smape_loss+= groundtruth.size(0) * smape(result, ground)

        if total_number == 0:
            print("WARNING: No valid pixels in any batch!")
            return float('nan'), None, None
        mse = squared_loss / total_number

        if mode =='Validating':
            return mse, None, None
        if mode == 'Testing':
            mae=absolute_loss/ total_number
            smape=smape_loss/ total_number
            return mse, mae,smape
