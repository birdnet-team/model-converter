"""
BirdNET+ Geomodel: multi-task neural network for species occurrence prediction.

Model definition taken from https://github.com/birdnet-team/geomodel (model/model.py),
including the size overrides ``species_bottleneck`` and ``film_dim``. The layers and their
parameter names are unchanged, so geomodel checkpoints load as they are. Three things
differ, all for export:

  - The encoder converts degrees and weeks to radians with constants that float16 holds
    without loss (see ``_to_radians``). LiteRT FP16 models, which store their constants
    as float16, are otherwise off by about 0.05 in the output probabilities instead of
    0.005. In float32 the outputs differ from the original formula by less than 0.0001.
  - ``ExportWrapper`` and ``load_checkpoint`` at the end of the file give the converter
    one input tensor and one output tensor.
  - The model is trained on encounter rates: ``ExportWrapper`` turns them into scores with
    the checkpoint's ``score_curve`` and applies its ``score_floor`` (humans and domestic
    animals) and ``score_cap`` (domestic animals stay mid-range).

Architecture uses residual blocks with pre-norm (LayerNorm → GELU) for stable
training and strong gradient flow.  The shared encoder maps raw (lat, lon, week)
inputs through circular encoding into a rich embedding that feeds two task heads:
  - Species prediction (multi-label classification)
  - Environmental reconstruction (auxiliary regression)

Input encoding is handled *inside* the model so that inference only requires
raw latitude, longitude, and week number — no external preprocessing needed.
"""

import math
import numpy as np
import torch
import torch.nn as nn
from typing import Dict, Sequence, Tuple

#: Tells the converters which script this model directory belongs to.
MODEL_TYPE = 'geomodel'

def _float16_safe_factor(factor: float) -> Tuple[float, float, float]:
    """Split ``factor`` into ``(high, low, scale)`` with ``factor == (high + low) * scale``.

    ``scale`` is a power of two that brings the factor into [1, 2); ``high`` is the float16
    value nearest to the scaled factor and ``low`` the float16 value nearest to what is
    left. All three are stored without loss as float16, and ``high + low`` is within 2e-7
    of the scaled factor.
    """
    scale = 2.0 ** math.floor(math.log2(factor))
    scaled = factor / scale
    high = float(np.float16(scaled))
    low = float(np.float16(scaled - high))
    return high, low, scale


def _to_radians(value: torch.Tensor, half_turn: float) -> torch.Tensor:
    """Return ``value * pi / half_turn``, computed so that it survives float16 constants.

    FP16 TFLite models store every constant as float16. ``pi / 180`` rounded to float16
    is off by 2e-4 of its value, which the eighth harmonic of the longitude turns into an
    angle error of 5e-3 rad and the network into probability errors of about 0.05. Here
    the factor is applied as two float16-exact multiplications and one power-of-two
    scaling, so the result matches ``value * (math.pi / half_turn)`` to float32 accuracy
    in every precision. The scaling comes last and the two products are added first:
    written the other way round, converters fold the constants back into one.
    """
    high, low, scale = _float16_safe_factor(math.pi / half_turn)
    return (value * high + value * low) * scale


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------

class CircularEncoding(nn.Module):
    """Multi-harmonic circular encoding for periodic/angular values.

    Given a scalar angle θ (in radians), produces:
        [sin(θ), cos(θ), sin(2θ), cos(2θ), …, sin(nθ), cos(nθ)]

    Output dimension = 2 * n_harmonics per input scalar.

    Reference: Tancik et al., "Fourier Features Let Networks Learn High
    Frequency Functions in Low Dimensional Domains" (NeurIPS 2020).
    """

    def __init__(self, n_harmonics: int = 1):
        """Initialize circular encoding.

        Args:
            n_harmonics: Number of harmonic frequencies to use.
        """
        super().__init__()
        self.n_harmonics = n_harmonics
        # Register harmonic indices [1, 2, ..., n] as a buffer (not a parameter)
        self.register_buffer(
            'harmonics',
            torch.arange(1, n_harmonics + 1, dtype=torch.float32),
        )

    @property
    def output_dim(self) -> int:
        return 2 * self.n_harmonics

    def forward(self, angles: torch.Tensor) -> torch.Tensor:
        """
        Parameters:
            angles: (batch,) or (batch, 1) — angles in radians

        Returns:
            (batch, 2 * n_harmonics) — [sin(θ), cos(θ), sin(2θ), cos(2θ), …]
        """
        if angles.dim() == 1:
            angles = angles.unsqueeze(1)  # (batch, 1)
        # (batch, 1) * (n_harmonics,) → (batch, n_harmonics)
        scaled = angles * self.harmonics  # broadcasting
        return torch.cat([torch.sin(scaled), torch.cos(scaled)], dim=1)


#: LayerNorm epsilon — set above the FP16 minimum normal value (~6e-5)
#: so that the epsilon remains representable with full precision after
#: FP16 quantisation.  The PyTorch default (1e-5) falls in the FP16
#: subnormal range where precision degrades.
LAYERNORM_EPS: float = 1e-4


class ResidualBlock(nn.Module):
    """Pre-norm residual block: LayerNorm → GELU → Linear → LayerNorm → GELU → Dropout → Linear."""

    def __init__(self, dim: int, dropout: float = 0.1):
        """Initialize a residual block.

        Args:
            dim: Hidden dimension (input and output are both *dim*).
            dropout: Dropout probability.
        """
        super().__init__()
        self.block = nn.Sequential(
            nn.LayerNorm(dim, eps=LAYERNORM_EPS),
            nn.GELU(),
            nn.Linear(dim, dim),
            nn.LayerNorm(dim, eps=LAYERNORM_EPS),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim, dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply residual connection: ``x + block(x)``."""
        return x + self.block(x)


# ---------------------------------------------------------------------------
# Encoder
# ---------------------------------------------------------------------------

class SpatioTemporalEncoder(nn.Module):
    """
    Shared encoder that maps raw (lat, lon, week) to an embedding via
    multi-harmonic circular encoding and FiLM temporal conditioning.

    **Spatial** features (lat, lon) are projected into *embed_dim* and
    processed by residual blocks.  **Temporal** features (week) are
    encoded separately and used to generate per-block FiLM (Feature-wise
    Linear Modulation) scale and shift parameters that modulate the
    spatial representation.  This forces the network to actively use
    temporal information rather than relying on a weak concatenated signal.

    Reference: Perez et al., "FiLM: Visual Reasoning with a General
    Conditioning Layer" (AAAI 2018).

    Inputs (all per-sample):
        lat  : float in [-90, 90]
        lon  : float in [-180, 180]
        week : int in {1, …, 48}

    Internal encoding produces:
        lat  → CircularEncoding(lat_rad)  → 2 * coord_harmonics features
        lon  → CircularEncoding(lon_rad)  → 2 * coord_harmonics features
        week → CircularEncoding(week_rad) → 2 * week_harmonics features
                → FiLM generators produce (γ, β) per residual block
    """

    def __init__(
        self,
        coord_harmonics: int = 4,
        week_harmonics: int = 4,
        embed_dim: int = 512,
        n_blocks: int = 4,
        dropout: float = 0.1,
        n_weeks: int = 48,
        film_dim: int | None = None,
    ):
        """Initialize the spatio-temporal encoder.

        Args:
            coord_harmonics: Harmonics for lat/lon circular encoding.
            week_harmonics: Harmonics for week circular encoding.
            embed_dim: Output embedding dimension.
            n_blocks: Number of residual blocks.
            dropout: Dropout probability.
            n_weeks: Total weeks in the annual cycle.
            film_dim: Hidden width of each FiLM generator (default: embed_dim).
        """
        super().__init__()
        self.coord_harmonics = coord_harmonics
        self.week_harmonics = week_harmonics
        self.n_weeks = n_weeks
        self.n_blocks = n_blocks

        self.lat_enc = CircularEncoding(coord_harmonics)
        self.lon_enc = CircularEncoding(coord_harmonics)
        self.week_enc = CircularEncoding(week_harmonics)

        spatial_dim = self.lat_enc.output_dim + self.lon_enc.output_dim
        week_dim = self.week_enc.output_dim

        self.input_proj = nn.Linear(spatial_dim, embed_dim)
        self.blocks = nn.ModuleList(
            [ResidualBlock(embed_dim, dropout) for _ in range(n_blocks)]
        )
        # FiLM: one (γ, β) pair per residual block, generated from week encoding
        self.film_generators = nn.ModuleList([
            nn.Sequential(
                nn.Linear(week_dim, film_dim or embed_dim),
                nn.GELU(),
                nn.Linear(film_dim or embed_dim, 2 * embed_dim),  # (γ, β)
            ) for _ in range(n_blocks)
        ])
        # Zero-init the FiLM output layers so γ starts at identity (tanh(0)=0
        # → γ=1) and β starts at zero.  The modulation is gradually learned
        # from data rather than producing random scale/shift at init.
        for fg in self.film_generators:
            nn.init.zeros_(fg[2].weight)
            nn.init.zeros_(fg[2].bias)
        self.norm = nn.LayerNorm(embed_dim, eps=LAYERNORM_EPS)
        self.output_dim = embed_dim

    def forward(self, lat: torch.Tensor, lon: torch.Tensor, week: torch.Tensor) -> torch.Tensor:
        """
        Parameters:
            lat:  (batch,) raw latitude in degrees [-90, 90]
            lon:  (batch,) raw longitude in degrees [-180, 180]
            week: (batch,) week number (1–48)
        """
        # Convert degrees → radians
        lat_rad = _to_radians(lat, 180.0)
        lon_rad = _to_radians(lon, 180.0)

        # Convert week → radians (2π-periodic over n_weeks)
        week_rad = _to_radians(week - 1.0, self.n_weeks / 2.0)

        lat_features = self.lat_enc(lat_rad)    # (batch, 2*coord_harmonics)
        lon_features = self.lon_enc(lon_rad)    # (batch, 2*coord_harmonics)
        week_features = self.week_enc(week_rad) # (batch, 2*week_harmonics)

        # Spatial projection
        x = torch.cat([lat_features, lon_features], dim=1)
        x = self.input_proj(x)

        # FiLM-conditioned residual blocks
        for block, film_gen in zip(self.blocks, self.film_generators):
            film = film_gen(week_features)        # (batch, 2*embed_dim)
            raw_gamma, beta = film.chunk(2, dim=1) # each (batch, embed_dim)
            # Bounded modulation: tanh keeps gamma in (0, 2), centered at
            # 1 (identity).  This prevents compound FP16 overflow through
            # deep residual stacks — with 8 blocks at model_scale=2.0,
            # worst-case compound amplification is 2^8 = 256, safely
            # within FP16 range (max 65504).  Unlike a hard clamp, tanh
            # is smooth everywhere so gradients flow cleanly.
            gamma = 1.0 + torch.tanh(raw_gamma)
            x_out = block(x)
            # FiLM modulation in float32 for numerical stability under
            # AMP, then cast back to the autocast dtype.
            x = (x_out.float() * gamma.float() + beta.float()).to(x_out.dtype)

        return self.norm(x)


# ---------------------------------------------------------------------------
# Task heads
# ---------------------------------------------------------------------------

class SpeciesPredictionHead(nn.Module):
    """Multi-label classification head with residual blocks and low-rank output.

    The final projection uses a low-rank factorization:
        hidden_dim → bottleneck → n_species
    instead of a single Linear(hidden_dim, n_species).  This reduces
    parameters dramatically when n_species is large (10K+) while learning
    a compact species-embedding space whose dimensions can be interpreted
    as latent ecological niches.
    """

    def __init__(
        self,
        input_dim: int,
        n_species: int,
        hidden_dim: int = 512,
        n_blocks: int = 2,
        dropout: float = 0.2,
        bottleneck: int = 128,
    ):
        """Initialize the species prediction head.

        Args:
            input_dim: Dimension of the encoder output.
            n_species: Number of target species (output logits).
            hidden_dim: Hidden dimension of residual blocks.
            n_blocks: Number of residual blocks.
            dropout: Dropout probability.
            bottleneck: Low-rank bottleneck dimension before the output layer.
        """
        super().__init__()
        self.n_species = n_species
        self.proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim, eps=LAYERNORM_EPS),
            nn.Linear(hidden_dim, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, n_species),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Project encoder output to species logits.

        Args:
            x: Encoder output of shape ``(batch, input_dim)``.

        Returns:
            Logits of shape ``(batch, n_species)``.
        """
        x = self.proj(x)
        x = self.blocks(x)
        return self.head(x)


class EnvironmentalPredictionHead(nn.Module):
    """Regression head for environmental feature reconstruction (auxiliary task)."""

    def __init__(
        self,
        input_dim: int,
        n_env_features: int,
        hidden_dim: int = 256,
        n_blocks: int = 1,
        dropout: float = 0.1,
    ):
        """Initialize the environmental prediction head.

        Args:
            input_dim: Dimension of the encoder output.
            n_env_features: Number of environmental features to predict.
            hidden_dim: Hidden dimension of residual blocks.
            n_blocks: Number of residual blocks.
            dropout: Dropout probability.
        """
        super().__init__()
        self.n_env_features = n_env_features
        self.proj = nn.Linear(input_dim, hidden_dim) if input_dim != hidden_dim else nn.Identity()
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim, eps=LAYERNORM_EPS),
            nn.Linear(hidden_dim, n_env_features),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict environmental features from encoder output.

        Args:
            x: Encoder output of shape ``(batch, input_dim)``.

        Returns:
            Predicted features of shape ``(batch, n_env_features)``.
        """
        x = self.proj(x)
        x = self.blocks(x)
        return self.head(x)


class HabitatSpeciesHead(nn.Module):
    """Predict species from predicted environmental features.

    Creates an explicit pathway from environmental conditions to species
    occurrence, making the habitat→species relationship directly learnable
    rather than implicit in the shared encoder.  Combined with the direct
    :class:`SpeciesPredictionHead` via a learned per-species gate, the
    model can leverage both spatial-embedding patterns and environmental
    feature associations.

    Architecture mirrors :class:`SpeciesPredictionHead` (residual blocks +
    low-rank bottleneck) but takes predicted environmental features as
    input instead of the encoder embedding.

    During training, gradients flow back through the environmental head,
    reinforcing it to produce representations that are useful for both
    regression accuracy *and* species prediction.
    """

    def __init__(
        self,
        n_env_features: int,
        n_species: int,
        hidden_dim: int = 256,
        n_blocks: int = 1,
        dropout: float = 0.1,
        bottleneck: int = 128,
    ):
        """Initialize the habitat-species head.

        Args:
            n_env_features: Number of input environmental features
                (output dim of the environmental head).
            n_species: Number of target species (output logits).
            hidden_dim: Hidden dimension of residual blocks.
            n_blocks: Number of residual blocks.
            dropout: Dropout probability.
            bottleneck: Low-rank bottleneck dimension before the output layer.
        """
        super().__init__()
        self.proj = nn.Linear(n_env_features, hidden_dim)
        self.blocks = nn.Sequential(
            *[ResidualBlock(hidden_dim, dropout) for _ in range(n_blocks)]
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim, eps=LAYERNORM_EPS),
            nn.Linear(hidden_dim, bottleneck),
            nn.GELU(),
            nn.Linear(bottleneck, n_species),
        )

    def forward(self, env_pred: torch.Tensor) -> torch.Tensor:
        """Predict species logits from environmental features.

        Args:
            env_pred: Predicted environmental features of shape
                ``(batch, n_env_features)``.

        Returns:
            Logits of shape ``(batch, n_species)``.
        """
        x = self.proj(env_pred)
        x = self.blocks(x)
        return self.head(x)


# ---------------------------------------------------------------------------
# Full model
# ---------------------------------------------------------------------------

class BirdNETGeoModel(nn.Module):
    """
    Multi-task model for bird species occurrence prediction.

    Accepts raw (lat, lon, week) inputs — encoding is handled internally.

    Training:  (lat, lon, week) → encoder → species logits + env predictions
    Inference: (lat, lon, week) → encoder → species logits only
    """

    def __init__(
        self,
        n_species: int,
        n_env_features: int,
        coord_harmonics: int = 4,
        week_harmonics: int = 4,
        embed_dim: int = 512,
        encoder_blocks: int = 4,
        species_head_dim: int = 512,
        species_head_blocks: int = 2,
        species_bottleneck: int = 128,
        env_head_dim: int = 256,
        env_head_blocks: int = 1,
        dropout: float = 0.1,
        species_dropout: float = 0.2,
        env_dropout: float = 0.1,
        habitat_head: bool = False,
        habitat_head_dim: int = 256,
        habitat_head_blocks: int = 1,
        habitat_bottleneck: int = 128,
        film_dim: int | None = None,
    ):
        """Initialize the full multi-task model.

        Args:
            n_species: Number of target species.
            n_env_features: Number of environmental features (auxiliary task).
            coord_harmonics: Harmonics for lat/lon encoding.
            week_harmonics: Harmonics for week encoding.
            embed_dim: Encoder embedding dimension.
            encoder_blocks: Number of residual blocks in the encoder.
            species_head_dim: Hidden dim for species head.
            species_head_blocks: Residual blocks in species head.
            species_bottleneck: Low-rank bottleneck size.
            env_head_dim: Hidden dim for environmental head.
            env_head_blocks: Residual blocks in environmental head.
            dropout: Encoder dropout.
            species_dropout: Species head dropout.
            env_dropout: Environmental head dropout.
            habitat_head: Enable habitat-species association head. When
                True, predicted environmental features are fed through a
                secondary species head whose logits are combined with the
                direct species head via a learned per-species gate.
            habitat_head_dim: Hidden dim for habitat-species head.
            habitat_head_blocks: Residual blocks in habitat-species head.
            habitat_bottleneck: Low-rank bottleneck for habitat-species head.
            film_dim: Hidden width of the FiLM generators (default: embed_dim).
        """
        super().__init__()
        self.n_species = n_species
        self.n_env_features = n_env_features

        self.encoder = SpatioTemporalEncoder(
            coord_harmonics=coord_harmonics, week_harmonics=week_harmonics,
            embed_dim=embed_dim, n_blocks=encoder_blocks, dropout=dropout,
            film_dim=film_dim,
        )
        self.species_head = SpeciesPredictionHead(
            input_dim=embed_dim, n_species=n_species,
            hidden_dim=species_head_dim, n_blocks=species_head_blocks,
            dropout=species_dropout, bottleneck=species_bottleneck,
        )
        self.env_head = EnvironmentalPredictionHead(
            input_dim=embed_dim, n_env_features=n_env_features,
            hidden_dim=env_head_dim, n_blocks=env_head_blocks,
            dropout=env_dropout,
        )

        # Optional habitat-species association head
        if habitat_head:
            self.habitat_species_head = HabitatSpeciesHead(
                n_env_features=n_env_features, n_species=n_species,
                hidden_dim=habitat_head_dim, n_blocks=habitat_head_blocks,
                dropout=species_dropout, bottleneck=habitat_bottleneck,
            )
            # Learned per-species gate conditioned on the encoder embedding.
            # gate = σ(W·embedding + b) ∈ (0, 1) per species.
            # Combined logits = gate * direct + (1 - gate) * habitat.
            # Bias initialised to +3 → σ(3) ≈ 0.95, so the direct head
            # strongly dominates at the start.  The habitat contribution
            # only fades in once the env head and habitat head have learned
            # useful representations.
            self.species_gate = nn.Linear(embed_dim, n_species)
            nn.init.zeros_(self.species_gate.weight)
            nn.init.constant_(self.species_gate.bias, 3.0)
        else:
            self.habitat_species_head = None
            self.species_gate = None

    def forward(
        self,
        lat: torch.Tensor,
        lon: torch.Tensor,
        week: torch.Tensor,
        return_env: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """Run the full model forward pass.

        When the habitat-species head is enabled, the environmental head
        always runs (even during inference) and its output feeds into the
        habitat head.  The final species logits are a learned gate-weighted
        combination of the direct and habitat predictions.

        Args:
            lat: Raw latitude in degrees, shape ``(batch,)``.
            lon: Raw longitude in degrees, shape ``(batch,)``.
            week: Week number (1–48), shape ``(batch,)``.
            return_env: If True, also return environmental predictions.

        Returns:
            Dict with ``'species_logits'`` and optionally ``'env_pred'``.
        """
        encoded = self.encoder(lat, lon, week)
        direct_logits = self.species_head(encoded)

        if self.habitat_species_head is not None:
            # Habitat path: env head → habitat-species head → gated combination.
            # env_pred is detached before the habitat head so species-loss
            # gradients don't flow back into the env head (prevents
            # gradient conflict with the MSE regression objective).
            # The env head thus learns clean environmental representations
            # from MSE alone, while the habitat head learns env→species
            # associations from those stable features.
            env_pred = self.env_head(encoded)
            habitat_logits = self.habitat_species_head(env_pred.detach())
            gate = torch.sigmoid(self.species_gate(encoded))
            species_logits = gate * direct_logits + (1.0 - gate) * habitat_logits
            output: Dict[str, torch.Tensor] = {'species_logits': species_logits}
            if return_env:
                output['env_pred'] = env_pred
                # Return habitat logits separately so the loss function can
                # apply an auxiliary species loss directly on the habitat
                # head (independent of the gate scaling).
                output['habitat_logits'] = habitat_logits
            return output

        output = {'species_logits': direct_logits}
        if return_env:
            output['env_pred'] = self.env_head(encoded)
        return output

    def predict_species(
        self, lat: torch.Tensor, lon: torch.Tensor, week: torch.Tensor,
        threshold: float = 0.5,
    ) -> torch.Tensor:
        """Return binary species predictions at the given threshold.

        Args:
            lat: Latitude tensor.
            lon: Longitude tensor.
            week: Week tensor.
            threshold: Probability threshold for a positive prediction.

        Returns:
            Binary tensor of shape ``(batch, n_species)``.
        """
        self.eval()
        with torch.no_grad():
            probs = torch.sigmoid(
                self(lat, lon, week, return_env=False)['species_logits']
            )
            return (probs >= threshold).float()

    def get_species_probabilities(
        self, lat: torch.Tensor, lon: torch.Tensor, week: torch.Tensor,
    ) -> torch.Tensor:
        """Return sigmoid probabilities for all species.

        Args:
            lat: Latitude tensor.
            lon: Longitude tensor.
            week: Week tensor.

        Returns:
            Probability tensor of shape ``(batch, n_species)``.
        """
        self.eval()
        with torch.no_grad():
            return torch.sigmoid(
                self(lat, lon, week, return_env=False)['species_logits']
            )


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

def create_model(
    n_species: int,
    n_env_features: int,
    model_scale: float = 1.0,
    coord_harmonics: int = 4,
    week_harmonics: int = 8,
    habitat_head: bool = False,
    species_bottleneck: int | None = None,
    film_dim: int | None = None,
) -> BirdNETGeoModel:
    """Create model with a continuous size scaling factor.

    ``model_scale=1.0`` matches the former *medium* preset
    (embed_dim=512, 4 encoder blocks, ~7 M params with 12 K species).
    Dimensions scale linearly; block counts are rounded to the nearest
    integer (minimum 1).

    Rough parameter-count landmarks (with 12 K species):

    * 0.5  → ~1.5 M  (≈ former *small*)
    * 1.0  → ~7.2 M  (≈ former *medium*)
    * 2.0  → ~47 M   (≈ former *large*)

    Args:
        n_species: Number of target species.
        n_env_features: Number of environmental features.
        model_scale: Continuous scaling factor (default 1.0).
        coord_harmonics: Harmonics for lat/lon encoding.
        week_harmonics: Harmonics for week encoding.
        habitat_head: Enable habitat-species association head.
        species_bottleneck: Width of the species output bottleneck (default: from scale).
        film_dim: Hidden width of the FiLM generators (default: embed_dim).
    """
    # Reference dimensions at scale=1.0 (former "medium")
    embed_dim = max(64, round(512 * model_scale / 64) * 64)
    species_head_dim = embed_dim
    if species_bottleneck is None:
        species_bottleneck = max(32, round(128 * model_scale / 32) * 32)
    env_head_dim = max(64, round(256 * model_scale / 64) * 64)

    encoder_blocks = max(1, round(4 * model_scale))
    species_head_blocks = max(1, round(2 * model_scale))
    env_head_blocks = max(1, round(1 * model_scale))

    # Dropout scales mildly with size
    base_dropout = 0.1 + 0.025 * (model_scale - 1.0)
    dropout = max(0.0, min(base_dropout, 0.3))
    species_dropout = max(0.0, min(base_dropout + 0.1, 0.4))
    env_dropout = max(0.0, min(base_dropout, 0.3))

    # Habitat-species head dimensions (matches env head width, species bottleneck)
    habitat_head_dim = env_head_dim
    habitat_head_blocks = max(1, round(1 * model_scale))
    habitat_bottleneck = species_bottleneck

    return BirdNETGeoModel(
        n_species=n_species, n_env_features=n_env_features,
        coord_harmonics=coord_harmonics, week_harmonics=week_harmonics,
        embed_dim=embed_dim, encoder_blocks=encoder_blocks,
        species_head_dim=species_head_dim,
        species_head_blocks=species_head_blocks,
        species_bottleneck=species_bottleneck,
        env_head_dim=env_head_dim, env_head_blocks=env_head_blocks,
        dropout=dropout, species_dropout=species_dropout,
        env_dropout=env_dropout,
        habitat_head=habitat_head,
        habitat_head_dim=habitat_head_dim,
        habitat_head_blocks=habitat_head_blocks,
        habitat_bottleneck=habitat_bottleneck,
        film_dim=film_dim,
    )


# ---------------------------------------------------------------------------
# Export interface (used by convert_geomodel.py)
# ---------------------------------------------------------------------------

class ExportWrapper(nn.Module):
    """Take one ``(batch, 3)`` tensor and return species predictions ``(batch, n_species)``.

    Column order: ``[latitude_degrees, longitude_degrees, week_number]``. With
    ``apply_sigmoid`` the output is probabilities, otherwise the raw logits.

    This model is trained on encounter rates. ``load_checkpoint`` attaches the checkpoint's
    ``score_curve``, ``score_floor`` and ``score_cap`` to the model, and the wrapper applies them:

      - score curve: the network's sigmoid output is a rate r (share of checklists that
        report the species); the score is
        ``logit(score) = logit(anchor) + steepness * (log10 r - log10 f0)``.
        A curve may carry ``f0_species``, one anchor rate per species (e.g. a lower one
        for non-birds); ``load_checkpoint`` keeps it as ``model.score_f0``.
      - score floor: a minimum score per species (humans and domestic animals, which occur
        almost everywhere); 0 means none.
      - score cap: a maximum score per species (domestic animals pass everywhere but
        should not top the list); 1 means none.

    All are applied in logit space, so the TorchScript logits carry them too.

    A model prepared with ``merge_outputs`` returns its first ``model.n_outputs`` species;
    some of them take the highest score of themselves and of species behind that range.
    """

    def __init__(self, model: nn.Module, apply_sigmoid: bool = True):
        super().__init__()
        self.model = model
        self.apply_sigmoid = apply_sigmoid
        curve = getattr(model, 'score_curve', None)
        f0 = getattr(model, 'score_f0', None)
        offset_species = None
        if curve:
            self.curve_gain = float(curve['steepness']) / math.log(10.0)
            self.curve_offset = (math.log(curve['anchor'] / (1.0 - curve['anchor']))
                                 - float(curve['steepness']) * math.log10(curve['f0']))
            if f0 is not None:
                if f0.numel() != model.n_species:
                    raise ValueError(f'score curve has {f0.numel()} per-species anchors for '
                                     f'{model.n_species} outputs')
                offset = (math.log(curve['anchor'] / (1.0 - curve['anchor']))
                          - float(curve['steepness']) * torch.log10(f0.double()))
                offset_species = offset.float()
        else:
            self.curve_gain = None
        if offset_species is not None:
            self.register_buffer('curve_offset_species', offset_species)
        else:
            self.curve_offset_species = None
        floor = getattr(model, 'score_floor', None)
        if floor is not None and bool((floor > 0).any()):
            floor = floor.float().clamp(0.0, 0.999)
            self.register_buffer('floor_logit', torch.where(
                floor > 0, torch.logit(floor.clamp_min(1e-6)), torch.full_like(floor, -1e4)))
        else:
            self.floor_logit = None
        cap = getattr(model, 'score_cap', None)
        if cap is not None and bool((cap < 1).any()):
            cap = cap.float()
            self.register_buffer('cap_logit', torch.where(
                cap < 1, torch.logit(cap.clamp(1e-6, 0.999)), torch.full_like(cap, 1e4)))
        else:
            self.cap_logit = None
        self.n_outputs = getattr(model, 'n_outputs', None)
        self.n_also = 0
        for index in getattr(model, 'score_also', None) or []:
            self.register_buffer(f'also_{self.n_also}', index.clone())
            self.n_also += 1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x[:, 0], x[:, 1], x[:, 2], return_env=False)['species_logits']
        if self.curve_gain is not None:
            # log(sigmoid(z)) = -softplus(-z), stable for any z
            offset = self.curve_offset if self.curve_offset_species is None else self.curve_offset_species
            logits = offset - self.curve_gain * nn.functional.softplus(-logits)
        if self.floor_logit is not None:
            logits = torch.maximum(logits, self.floor_logit)
        if self.cap_logit is not None:
            logits = torch.minimum(logits, self.cap_logit)
        if self.n_outputs is not None:
            every = logits
            logits = every[:, :self.n_outputs]
            for k in range(self.n_also):
                logits = torch.maximum(logits, every.index_select(1, getattr(self, f'also_{k}')))
        if self.apply_sigmoid:
            return torch.sigmoid(logits)
        return logits


def load_checkpoint(path: str) -> Tuple[BirdNETGeoModel, dict]:
    """Return the model in eval mode and the checkpoint dict it was built from.

    The checkpoint is a geomodel training checkpoint: ``model_config`` (the arguments of
    ``create_model``), ``model_state_dict`` and, optionally, ``species_vocab``. It is read
    with ``weights_only=True``, which accepts tensors and plain Python containers only.
    """
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    config = checkpoint['model_config']
    model = create_model(
        n_species=config['n_species'],
        n_env_features=config['n_env_features'],
        model_scale=config.get('model_scale', 1.0),
        # Fallbacks for old checkpoints, as in the geomodel repository's convert.py
        coord_harmonics=config.get('coord_harmonics', 8),
        week_harmonics=config.get('week_harmonics', 4),
        habitat_head=config.get('habitat_head', False),
        species_bottleneck=config.get('species_bottleneck'),
        film_dim=config.get('film_dim'),
    )
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    # Score curve, floors and caps travel with the model (see ExportWrapper) and through pruning
    curve = checkpoint.get('score_curve')
    model.score_curve = dict(curve) if curve else curve
    model.score_f0 = None
    if curve and curve.get('f0_species') is not None:
        model.score_f0 = torch.as_tensor(curve['f0_species'], dtype=torch.float64)
        if model.score_f0.numel() != model.n_species:
            raise ValueError(f'{path}: score curve has {model.score_f0.numel()} per-species anchors '
                             f'for {model.n_species} outputs')
    floor = checkpoint.get('score_floor')
    model.score_floor = (torch.as_tensor(floor, dtype=torch.float32) if floor is not None
                         else torch.zeros(model.n_species))
    cap = checkpoint.get('score_cap')
    model.score_cap = (torch.as_tensor(cap, dtype=torch.float32) if cap is not None
                       else torch.ones(model.n_species))
    if checkpoint.get('also_covers'):
        merge_outputs(model, checkpoint['n_outputs'], checkpoint['also_covers'])
    return model, checkpoint


# The converter passes classes that cover several species only to models that define this
def merge_outputs(model: BirdNETGeoModel, n_outputs: int, also_covers: dict) -> None:
    """Make the exported model return its first ``n_outputs`` species, some of them merged.

    ``also_covers`` maps the index of an output to the indices (``>= n_outputs``) of species
    whose score it also takes: the output is the highest of them. Used for a class of the
    audio model that was trained on a species the taxonomy splits.
    """
    depth = max(len(v) for v in also_covers.values())
    model.n_outputs = int(n_outputs)
    model.also_covers = {int(k): [int(i) for i in v] for k, v in also_covers.items()}
    model.score_also = []
    for k in range(depth):
        index = torch.arange(n_outputs, dtype=torch.long)
        for target, sources in model.also_covers.items():
            if k < len(sources):
                index[target] = sources[k]
        model.score_also.append(index)


def species_output_layers(model: BirdNETGeoModel) -> Sequence[nn.Linear]:
    """Return the linear layers that have one output row per species."""
    layers = [model.species_head.head[3]]
    if model.habitat_species_head is not None:
        layers += [model.habitat_species_head.head[3], model.species_gate]
    return layers


def prune_species(model: BirdNETGeoModel, keep: Sequence[int]) -> None:
    """Keep only the species outputs listed in ``keep``, in that order, in place."""
    index = torch.as_tensor(list(keep), dtype=torch.long)
    for layer in species_output_layers(model):
        layer.weight = nn.Parameter(layer.weight.data.index_select(0, index).clone())
        layer.bias = nn.Parameter(layer.bias.data.index_select(0, index).clone())
        layer.out_features = len(index)
    model.n_species = len(index)
    model.species_head.n_species = len(index)
    if getattr(model, 'score_floor', None) is not None:
        model.score_floor = model.score_floor.index_select(0, index).clone()
    if getattr(model, 'score_cap', None) is not None:
        model.score_cap = model.score_cap.index_select(0, index).clone()
    if getattr(model, 'score_f0', None) is not None:
        model.score_f0 = model.score_f0.index_select(0, index).clone()
