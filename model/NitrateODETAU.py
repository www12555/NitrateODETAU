import torch
import torch.nn as nn
from model.ODE import compute_advection, compute_laplacian
from model.TAU3 import TAU3
from model.convlstm2 import ConvLSTM, ChannelAdjuster


class ChemicalReactionModule(nn.Module):

    def __init__(self, use_nox_emission=True):
        super().__init__()
        self.use_nox_emission = use_nox_emission

        self.k_formation = nn.Parameter(torch.tensor(0.1))
        self.k_volatilization = nn.Parameter(torch.tensor(0.05))

        input_channels = 7 if use_nox_emission else 6
        self.reaction_net = nn.Sequential(
            nn.Conv2d(input_channels, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 1, 1)
        )

    def forward(self, NO3, NO2, NH3, O3, OH, T, RH, NOx_emission=None):
        # Inputs are already z-score normalized externally
        # Stack all inputs for the reaction network
        if self.use_nox_emission and NOx_emission is not None:
            inputs = torch.stack([NO2, NH3, O3, OH, T, RH, NOx_emission], dim=1)
        else:
            inputs = torch.stack([NO2, NH3, O3, OH, T, RH], dim=1)

        chemical_term = self.reaction_net(inputs).squeeze(1)

        volatilization = self.k_volatilization * NO3 * torch.sigmoid(-T)

        return chemical_term - volatilization


class ThermodynamicModule(nn.Module):

    def __init__(self, hidden_dim=32):
        super().__init__()
        self.partition_net = nn.Sequential(
            nn.Conv2d(3, hidden_dim, 3, padding=1),  # T, RH, NO3
            nn.ReLU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(hidden_dim, 1, 1),
            nn.Sigmoid()  
        )

    def forward(self, NO3, T, RH):
        # Inputs are already z-score normalized externally
        inputs = torch.stack([NO3, T, RH], dim=1)

        particle_fraction = self.partition_net(inputs).squeeze(1)

        return NO3 * particle_fraction


class DiurnalAttention(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.hour_embedding = nn.Embedding(24, channels)
        self.attention_conv = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x, hour_of_day):
        # x: [B, C, H, W], hour_of_day: [B]
        B, C, H, W = x.shape

        hour_emb = self.hour_embedding(hour_of_day)  # [B, C]
        hour_emb = hour_emb.unsqueeze(-1).unsqueeze(-1).expand(B, C, H, W)

        combined = torch.cat([x, hour_emb], dim=1)
        attention_weights = self.attention_conv(combined)

        return x * attention_weights


class NitrateODETAU(nn.Module):

    def __init__(self, input_length, output_length, atmosphere_size, hidden_dim=32, use_nox_emission=True):
        super().__init__()
        self.c, self.h, self.w = atmosphere_size
        self.input_length = input_length
        self.output_length = output_length
        self.hidden_dim = hidden_dim
        self.debug = False
        self.use_nox_emission = use_nox_emission

        self.k_dif = nn.Parameter(torch.tensor(0.1))  
        self.dx = 50  # km
        self.dy = 55  # km
        self.dt = 1   # normalized time step

        self.chemical_module = ChemicalReactionModule(use_nox_emission=use_nox_emission)
        self.thermodynamic_module = ThermodynamicModule(hidden_dim)
        self.diurnal_attention = DiurnalAttention(hidden_dim - 1)

        self.month_embedding = nn.Embedding(12, hidden_dim - 1)  
        self.season_attention = nn.Sequential(
            nn.Conv2d((hidden_dim - 1) * 2, hidden_dim - 1, 1),
            nn.Sigmoid()
        )

        self.adjust_atmosphere = ChannelAdjuster(self.c, hidden_dim - 1)
        self.bn_atmos = nn.BatchNorm2d(hidden_dim - 1)
        self.tau_module = TAU3(
            in_channels=hidden_dim + 4,  # +4 for physical-chemical terms
            out_channels=hidden_dim - 1,
            input_length=input_length - 1,
            output_length=1,
            hidden_dim=hidden_dim
        )

        precursor_input_dim = 5 if use_nox_emission else 4
        self.precursor_lstm = ConvLSTM(input_dim=precursor_input_dim, hidden_dim=[8, precursor_input_dim], structure='linear')
        self.wind_lstm = ConvLSTM(input_dim=2, hidden_dim=[8, 2], structure='linear')

        self.adjust_output = ChannelAdjuster(hidden_dim - 1 + 4, 1)
        self.sigmoid = nn.Sigmoid()

    def _check_nan(self, tensor, name):
        if self.debug and torch.isnan(tensor).any():
            print(f"  NaN detected in {name}, shape={tensor.shape}, "
                  f"nan_count={torch.isnan(tensor).sum().item()}, "
                  f"min={tensor[~torch.isnan(tensor)].min().item() if (~torch.isnan(tensor)).any() else 'all_nan'}, "
                  f"max={tensor[~torch.isnan(tensor)].max().item() if (~torch.isnan(tensor)).any() else 'all_nan'}")
            return True
        return False

    def calculate_physics_chemistry(self, NO3, NO2, NH3, O3, OH, T, RH, v_x, v_y, NOx_emission=None,
                                    return_unclipped=False):
        features = []

        laplacian = compute_laplacian(NO3, self.dx, self.dy)
        diffusion = self.dt * self.k_dif * laplacian
        features.append(diffusion.unsqueeze(1))

        advection = compute_advection(NO3, v_x, v_y, self.dx, self.dy)
        advection = self.dt * (-advection)
        features.append(advection.unsqueeze(1))

        chemical = self.dt * self.chemical_module(NO3, NO2, NH3, O3, OH, T, RH, NOx_emission)
        features.append(chemical.unsqueeze(1))

        thermodynamic = self.thermodynamic_module(NO3, T, RH) - NO3
        features.append(thermodynamic.unsqueeze(1))

        raw = torch.cat(features, dim=1).unsqueeze(1)
        clipped = raw.clamp(-10, 10)  # [B, 1, 4, H, W]
        return (clipped, raw) if return_unclipped else clipped

    def forward(self, atmosphere, nitrate, precursors, hour_of_day, month_of_year,
                return_diagnostics=False):
        
        if return_diagnostics and self.training:
            raise ValueError("Process diagnostics require model.eval(); training behavior is unchanged")
        diagnostics = {key: [] for key in (
            "process_terms", "process_terms_unclipped", "current_nitrate",
            "direct_process_output", "tau_output", "output_bias", "prediction_nonfinite_mask",
        )} if return_diagnostics else None
        physics_residuals = [] if self.training else None
        # Debug: check inputs
        if self.debug:
            self._check_nan(atmosphere, 'input_atmosphere')
            self._check_nan(nitrate, 'input_nitrate')
            self._check_nan(precursors, 'input_precursors')
            if torch.is_floating_point(hour_of_day):
                print(f"  WARNING: hour_of_day is float dtype={hour_of_day.dtype}, converting to long")
            print(f"  hour_of_day: min={hour_of_day.min().item()}, max={hour_of_day.max().item()}, dtype={hour_of_day.dtype}")

        # Ensure hour_of_day and month_of_year are long and clamped to valid range
        hour_of_day = hour_of_day.long().clamp(0, 23)
        month_of_year = month_of_year.long().clamp(0, 11)

        # Replace any NaN in inputs with 0
        atmosphere = torch.nan_to_num(atmosphere, nan=0.0)
        nitrate = torch.nan_to_num(nitrate, nan=0.0)
        precursors = torch.nan_to_num(precursors, nan=0.0)

        wind_u = atmosphere[:, :, 7]   
        wind_v = atmosphere[:, :, 14] 
        T = atmosphere[:, :, 0]       
        RH = atmosphere[:, :, 28]     

        NO2 = precursors[:, :, 0]
        NH3 = precursors[:, :, 1]
        O3 = precursors[:, :, 2]
        OH = precursors[:, :, 3]
        NOx_emission = precursors[:, :, 4] if precursors.shape[2] >= 5 else None

        adjusted_atmos = self.adjust_atmosphere(atmosphere)
        # Apply BatchNorm for stability
        B, T_len, C, H, W = adjusted_atmos.shape
        adjusted_atmos = self.bn_atmos(adjusted_atmos.view(B * T_len, C, H, W)).view(B, T_len, C, H, W)
        adjusted_atmos = torch.nan_to_num(adjusted_atmos, nan=0.0)
        self._check_nan(adjusted_atmos, 'adjusted_atmos (after BN)')

        current_month = month_of_year[:, 0]  # [B]
        month_emb = self.month_embedding(current_month)  # [B, C]
        month_emb = month_emb.unsqueeze(1).unsqueeze(-1).unsqueeze(-1).expand(B, T_len, C, H, W)

        combined = torch.cat([adjusted_atmos, month_emb], dim=2)  # [B, T, 2C, H, W]
        season_weights = self.season_attention(combined.view(B * T_len, -1, H, W)).view(B, T_len, C, H, W)
        adjusted_atmos = adjusted_atmos * season_weights
        total = torch.cat([adjusted_atmos, nitrate], dim=2)[:, :self.input_length]

        result_list = []
        for i in range(self.input_length - 1):
            v_x = wind_u[:, i]
            v_y = -wind_v[:, i]

            nox_emission_t = NOx_emission[:, i] if NOx_emission is not None else None

            phys_chem = self.calculate_physics_chemistry(
                nitrate[:, i].squeeze(1),
                NO2[:, i], NH3[:, i], O3[:, i], OH[:, i],
                T[:, i], RH[:, i],
                v_x, v_y, nox_emission_t
            )
            phys_chem = torch.nan_to_num(phys_chem, nan=0.0)
            result_list.append(phys_chem)

            if self.training:
                C_t = nitrate[:, i, 0]          # [B, H, W]
                C_next = nitrate[:, i + 1, 0]   # [B, H, W]
                phys_sum = phys_chem[:, 0].sum(dim=1)  
                residual = (C_next - C_t) - phys_sum
                physics_residuals.append(residual)

        result_concat = torch.cat(result_list, dim=1)
        self._check_nan(result_concat, 'result_concat (encoding)')
        total = torch.cat([result_concat, total[:, 1:self.input_length]], dim=2)

        precursor_hidden = None
        wind_hidden = None

        for i in range(self.output_length):
            precursor_out, precursor_hidden = self.precursor_lstm(
                precursors[:, -self.input_length:], precursor_hidden
            )
            precursor_next = precursor_out[-1][:, -1:]
            precursor_next = torch.nan_to_num(precursor_next, nan=0.0)
            precursors = torch.cat([precursors, precursor_next], dim=1)

            wind_input = torch.stack([wind_u, wind_v], dim=2)
            wind_out, wind_hidden = self.wind_lstm(
                wind_input[:, -self.input_length:], wind_hidden
            )
            wind_next = wind_out[-1][:, -1:]
            wind_next = torch.nan_to_num(wind_next, nan=0.0)
            wind_u = torch.cat([wind_u, wind_next[:, :, 0]], dim=1)
            wind_v = torch.cat([wind_v, wind_next[:, :, 1]], dim=1)

            NO3_current = total[:, -1, -1]

            nox_emission_pred = precursors[:, self.input_length + i, 4] if precursors.shape[2] >= 5 else None

            forecast_terms = self.calculate_physics_chemistry(
                NO3_current,
                precursors[:, self.input_length + i, 0],
                precursors[:, self.input_length + i, 1],
                precursors[:, self.input_length + i, 2],
                precursors[:, self.input_length + i, 3],
                T[:, min(i, T.shape[1] - 1)],
                RH[:, min(i, RH.shape[1] - 1)],
                wind_u[:, self.input_length + i],
                -wind_v[:, self.input_length + i],
                nox_emission_pred,
                return_unclipped=return_diagnostics,
            )
            if return_diagnostics:
                phys_chem, raw_phys_chem = forecast_terms
            else:
                phys_chem = forecast_terms
            phys_chem = torch.nan_to_num(phys_chem, nan=0.0)
            self._check_nan(phys_chem, f'phys_chem (pred step {i})')

            tau_input = total[:, -(self.input_length - 1):]
            tau_input = torch.nan_to_num(tau_input, nan=0.0)
            tau_result = self.tau_module(tau_input, None).unsqueeze(1)
            tau_result = torch.nan_to_num(tau_result, nan=0.0)
            self._check_nan(tau_result, f'tau_result (pred step {i})')

            current_hour = hour_of_day[:, self.input_length + i]
            tau_result_attended = self.diurnal_attention(
                tau_result.squeeze(1), current_hour
            ).unsqueeze(1)
            tau_result_attended = torch.nan_to_num(tau_result_attended, nan=0.0)

            concat = torch.cat([phys_chem, tau_result_attended], dim=2)
            NO3_pred = self.adjust_output(concat)
            if return_diagnostics:
                diagnostics["prediction_nonfinite_mask"].append(~torch.isfinite(NO3_pred[:, 0, 0]))
            NO3_pred = torch.nan_to_num(NO3_pred, nan=0.0)

            if return_diagnostics:
                # The final head is linear. These are direct decoder terms, not
                # causal attributions: the TAU path also depends on process features.
                head = self.adjust_output.adjust_conv
                weights = head.weight[0, :, 0, 0]
                diagnostics["process_terms"].append(phys_chem[:, 0])
                diagnostics["process_terms_unclipped"].append(raw_phys_chem[:, 0])
                diagnostics["current_nitrate"].append(NO3_current)
                diagnostics["direct_process_output"].append(
                    phys_chem[:, 0] * weights[:4].view(1, 4, 1, 1))
                diagnostics["tau_output"].append(
                    (tau_result_attended[:, 0] * weights[4:].view(1, -1, 1, 1)).sum(dim=1))
                diagnostics["output_bias"].append(
                    torch.ones_like(NO3_current) * (head.bias[0] if head.bias is not None else 0.0))

            if self.training:
                C_next = NO3_pred.squeeze(1).squeeze(1)  # [B, H, W]
                phys_sum = phys_chem[:, 0].sum(dim=1)    # [B, H, W]
                residual = (C_next - NO3_current) - phys_sum
                physics_residuals.append(residual)

            result_now = torch.cat([concat, NO3_pred], dim=2)

            total = torch.cat([total, result_now], dim=1)

        result = total[:, -self.output_length:, -1]
        self._check_nan(result, 'final_output')

        if self.training:
            residual_stack = torch.stack(physics_residuals, dim=1)  # [B, N_steps, H, W]
            physics_loss = (residual_stack ** 2).mean()
            return result, physics_loss
        if return_diagnostics:
            diagnostics = {key: torch.stack(value, dim=1) for key, value in diagnostics.items()}
            # Preserve the checkpoint's indexing, and expose it rather than silently
            # replacing historical T/RH by future weather during an analysis run.
            diagnostics["temperature_rh_indices"] = [min(i, T.shape[1] - 1) for i in range(self.output_length)]
            diagnostics["precursor_wind_indices"] = [self.input_length + i for i in range(self.output_length)]
            return result, diagnostics
        return result
