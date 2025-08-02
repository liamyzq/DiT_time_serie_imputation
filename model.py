# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.

# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
# --------------------------------------------------------
# References:
# GLIDE: https://github.com/openai/glide-text2im
# MAE: https://github.com/facebookresearch/mae/blob/main/models_mae.py
# --------------------------------------------------------

import torch
import torch.nn as nn
import numpy as np
import math
from timm.models.vision_transformer import PatchEmbed, Attention, Mlp # Importing necessary components from TIMM
from diffusion import create_diffusion # Importing diffusion utilities
from torch.utils.data import DataLoader # For creating data loaders during imputation


def modulate(x, shift, scale):
    """
    Applies FiLM (Feature-wise Linear Modulation) to the input tensor.
    Args:
        x (torch.Tensor): Input tensor.
        shift (torch.Tensor): Shift tensor for modulation.
        scale (torch.Tensor): Scale tensor for modulation.
    Returns:
        torch.Tensor: Modulated tensor.
    """
    return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)


#################################################################################
#                   Embedding Layers for Timesteps and Class Labels             #
#################################################################################

class TemporalPositionEmbedder(nn.Module):
    """
    Embeds scalar sequence positions into vector representations using sinusoidal embeddings followed by an MLP.
    Given position B x N, output B x N x D
    """
    def __init__(self, hidden_size, frequency_embedding_size=64):
        """
        Initializes the TemporalPositionEmbedder.
        Args:
            hidden_size (int): The dimension of the output embedding.
            frequency_embedding_size (int): The dimension of the sinusoidal frequency embedding.
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    def sequence_position_embedding(self, pos, max_period=10000):
        """
        Creates sinusoidal positional embeddings for sequences.
        Args:
            pos (torch.Tensor): Tensor of positions (B x N).
            max_period (int): Maximum period for the sinusoidal functions.
        Returns:
            torch.Tensor: Positional embeddings (B x N x frequency_embedding_size).
        """
        # Initialize a zero tensor for positional embeddings
        pe = torch.zeros(pos.shape[0], pos.shape[1], self.frequency_embedding_size).to(pos.device)
        position = pos.unsqueeze(2) # B x N x 1
        # Calculate the division term for sine and cosine functions
        div_term = 1 / torch.pow(max_period, torch.arange(0, self.frequency_embedding_size, 2).float() / self.frequency_embedding_size)
        div_term = div_term.to(pos.device)
        # Apply sine to even indices in the frequency embedding
        pe[:, :, 0::2] = torch.sin(position * div_term)
        # Apply cosine to odd indices in the frequency embedding
        pe[:, :, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, pos):
        """
        Forward pass for temporal position embedding.
        Args:
            pos (torch.Tensor): Tensor of positions (B x N).
        Returns:
            torch.Tensor: Embedded positions (B x N x hidden_size).
        """
        pos_freq = self.sequence_position_embedding(pos) # B x N x frequency_embedding_size
        pos_emb = self.mlp(pos_freq) # B x N x hidden_size
        return pos_emb


class ObservedValueEmbedder(nn.Module):
    """
    Embeds observed values along with their temporal positions and diffusion timesteps.
    Input:
        - Original Observed value: B x N_obs x K (feature_size)
        - Temporal position embedding: B x N_obs x D (hidden_size)
        - Diffusion time step embedding: B x D (hidden_size)
    Output: B x N_obs x D (hidden_size)
    """
    def __init__(self, hidden_size, feature_size):
        """
        Initializes the ObservedValueEmbedder.
        Args:
            hidden_size (int): The dimension of the output embedding.
            feature_size (int): The dimension of the input observed features (K).
        """
        super().__init__()
        # MLP to encode concatenated positional and diffusion timestep embeddings
        self.mlp_encode_inf = nn.Sequential(
            nn.Linear(2 * hidden_size, 2 * hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(2 * hidden_size, hidden_size, bias=True),
        )
        # MLP to encode the observed values
        self.mlp_encode_obs = nn.Sequential(
            nn.Linear(feature_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        # Final MLP to process the combined embedding
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    def forward(self, x, pos, diff_t):
        """
        Forward pass for observed value embedding.
        Args:
            x (torch.Tensor): Observed values (B x N_obs x K).
            pos (torch.Tensor): Temporal position embeddings for observed values (B x N_obs x D).
            diff_t (torch.Tensor): Diffusion timestep embedding (B x D).
        Returns:
            torch.Tensor: Embedded observed values (B x N_obs x D).
        """
        # Expand diffusion timestep embedding to match the number of observed points
        diff_t_expand = diff_t.unsqueeze(1).expand(-1, x.shape[1], -1) # B x N_obs x D
        # Encode positional and diffusion timestep information
        info_encode = self.mlp_encode_inf(torch.cat([pos, diff_t_expand], dim=-1)) # B x N_obs x D
        # Encode observed values
        obs_encode = self.mlp_encode_obs(x) # B x N_obs x D
        # Combine observed value encoding with informational encoding
        x = obs_encode + info_encode # B x N_obs x D
        x_emb = self.mlp(x) # B x N_obs x D
        return x_emb

class MissingValueEmbedder(nn.Module):
    """
    Embeds missing values (diffused samples) along with their temporal positions and diffusion timesteps.
    Input:
        - Original diffused samples: B x N_miss x K (feature_size)
        - Temporal position embedding: B x N_miss x D (hidden_size)
        - Diffusion time step embedding: B x D (hidden_size)
    Output: B x N_miss x D (hidden_size)
    """
    def __init__(self, hidden_size, feature_size):
        """
        Initializes the MissingValueEmbedder.
        Args:
            hidden_size (int): The dimension of the output embedding.
            feature_size (int): The dimension of the input missing value features (K).
        """
        super().__init__()
        # MLP to encode concatenated positional and diffusion timestep embeddings
        self.mlp_encode_inf = nn.Sequential(
            nn.Linear(2 * hidden_size, 2 * hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(2 * hidden_size, hidden_size, bias=True),
        )
        # MLP to encode the missing (diffused) values
        self.mlp_encode_miss = nn.Sequential(
            nn.Linear(feature_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        # Final MLP to process the combined embedding
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )

    def forward(self, x, pos, diff_t):
        """
        Forward pass for missing value embedding.
        Args:
            x (torch.Tensor): Missing (diffused) values (B x N_miss x K).
            pos (torch.Tensor): Temporal position embeddings for missing values (B x N_miss x D).
            diff_t (torch.Tensor): Diffusion timestep embedding (B x D).
        Returns:
            torch.Tensor: Embedded missing values (B x N_miss x D).
        """
        # Expand diffusion timestep embedding to match the number of missing points
        diff_t_expand = diff_t.unsqueeze(1).expand(-1, x.shape[1], -1) # B x N_miss x D
        # Encode positional and diffusion timestep information
        info_encode = self.mlp_encode_inf(torch.cat([pos, diff_t_expand], dim=-1)) # B x N_miss x D
        # Encode missing values
        miss_encode = self.mlp_encode_miss(x) # B x N_miss x D
        # Combine missing value encoding with informational encoding
        x = miss_encode + info_encode # B x N_miss x D
        x_emb = self.mlp(x) # B x N_miss x D
        return x_emb


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations using sinusoidal embeddings followed by an MLP.
    This is a standard component in diffusion models.
    """
    def __init__(self, hidden_size, frequency_embedding_size=256):
        """
        Initializes the TimestepEmbedder.
        Args:
            hidden_size (int): The dimension of the output embedding.
            frequency_embedding_size (int): The dimension of the sinusoidal frequency embedding.
        """
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.
        Args:
            t (torch.Tensor): A 1-D Tensor of N indices, one per batch element.
            dim (int): The dimension of the output.
            max_period (int): Controls the minimum frequency of the embeddings.
        Returns:
            torch.Tensor: An (B, D) Tensor of positional embeddings.
        """
        # Adapted from https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -math.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None] # (B, 1) * (1, half) -> (B, half)
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1) # (B, dim)
        if dim % 2: # Handle odd dimensions by padding with zeros
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        """
        Forward pass for timestep embedding.
        Args:
            t (torch.Tensor): Scalar timesteps (B,).
        Returns:
            torch.Tensor: Embedded timesteps (B, hidden_size).
        """
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size) # B x frequency_embedding_size
        t_emb = self.mlp(t_freq) # B x hidden_size
        return t_emb


class LabelEmbedder(nn.Module):
    """
    Embeds class labels into vector representations. Also handles label dropout for classifier-free guidance.
    """
    def __init__(self, num_classes, hidden_size, dropout_prob):
        """
        Initializes the LabelEmbedder.
        Args:
            num_classes (int): The number of distinct classes.
            hidden_size (int): The dimension of the output embedding.
            dropout_prob (float): The probability of dropping a label (for classifier-free guidance).
        """
        super().__init__()
        use_cfg_embedding = dropout_prob > 0 # Check if an extra embedding for classifier-free guidance is needed
        self.embedding_table = nn.Embedding(num_classes + int(use_cfg_embedding), hidden_size)
        self.num_classes = num_classes
        self.dropout_prob = dropout_prob

    def token_drop(self, labels, force_drop_ids=None):
        """
        Drops labels to enable classifier-free guidance by replacing them with a special 'unconditional' token.
        Args:
            labels (torch.Tensor): Input class labels.
            force_drop_ids (torch.Tensor, optional): A boolean tensor indicating which labels to drop.
        Returns:
            torch.Tensor: Labels with some potentially dropped.
        """
        if force_drop_ids is None:
            drop_ids = torch.rand(labels.shape[0], device=labels.device) < self.dropout_prob
        else:
            drop_ids = force_drop_ids == 1
        # Replace dropped labels with the 'unconditional' class index
        labels = torch.where(drop_ids, self.num_classes, labels)
        return labels

    def forward(self, labels, train, force_drop_ids=None):
        """
        Forward pass for label embedding.
        Args:
            labels (torch.Tensor): Input class labels (B,).
            train (bool): Whether the model is in training mode.
            force_drop_ids (torch.Tensor, optional): Pre-defined drop decisions.
        Returns:
            torch.Tensor: Embedded labels (B, hidden_size).
        """
        use_dropout = self.dropout_prob > 0
        if (train and use_dropout) or (force_drop_ids is not None):
            labels = self.token_drop(labels, force_drop_ids)
        embeddings = self.embedding_table(labels) # B x hidden_size
        return embeddings


#################################################################################
#                                New Attention Block                            #
#################################################################################

class ImputationGatedAttention(nn.Module):
    """
    An attention block designed for imputation tasks, capable of distinguishing between observed and missing values.
    It uses a gating mechanism based on summary statistics of observed and missing data.
    Input:
      - x_obs: Observed data embeddings (B x N_obs x D)
      - x_miss: Missing data embeddings (B x N_miss x D)
      - diff_t: Diffusion timestep embedding (B x D)
    Output:
      - x_obs_out: Processed observed data embeddings (B x N_obs x D)
      - x_miss_out: Processed missing data embeddings (B x N_miss x D)
    """
    def __init__(self, hidden_size, num_heads, gate=True):
        """
        Initializes the ImputationGatedAttention block.
        Args:
            hidden_size (int): Dimension of input and output features (D).
            num_heads (int): Number of attention heads.
            gate (bool): Whether to use the gating mechanism.
        """
        super().__init__()
        self.num_heads = num_heads
        self.hidden_size = hidden_size
        self.head_dim = hidden_size // num_heads
        assert self.head_dim * num_heads == hidden_size, "hidden_size must be divisible by num_heads"

        # Linear layer to project input to Q, K, V
        self.qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        # Output projection layer
        self.proj = nn.Linear(hidden_size, hidden_size)

        self.gate = gate
        if self.gate:
            # MLPs to compute gating scalar alpha for each head, using summary statistics.
            # Input dimension is 6 * hidden_size due to concatenation of mean, std, range for both observed and missing.
            self.alpha_mlps = nn.ModuleList([
                nn.Sequential(
                    nn.Linear(6 * hidden_size, 1, bias=True), # Each MLP outputs a single scalar
                    nn.Sigmoid() # To ensure alpha is between 0 and 1
                )
                for _ in range(num_heads)
            ])

        # Linear layer for FiLM modulation of Q, K, V using the diffusion timestep embedding
        self.diff_mod = nn.Linear(hidden_size, hidden_size * 3) # Outputs 3*D for gamma_q, gamma_k, gamma_v scales

    def forward(self, x_obs, x_miss, diff_t):
        """
        Forward pass of the ImputationGatedAttention.
        Args:
            x_obs (torch.Tensor): Observed data embeddings (B x N_obs x D).
            x_miss (torch.Tensor): Missing data embeddings (B x N_miss x D).
            diff_t (torch.Tensor): Diffusion timestep embedding (B x D).
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Processed observed and missing embeddings.
        """
        B, Nobs, D = x_obs.shape
        Nmiss = x_miss.shape[1]

        if self.gate:
            # Compute summary statistics for gating (mean, std, range)
            xobs_mean = x_obs.mean(dim=1, keepdim=True)     # B x 1 x D
            xmiss_mean = x_miss.mean(dim=1, keepdim=True)   # B x 1 x D
            xobs_std  = x_obs.std(dim=1, keepdim=True)      # B x 1 x D
            xmiss_std = x_miss.std(dim=1, keepdim=True)     # B x 1 x D
            # Calculate range (max - min)
            xobs_range  = x_obs.max(dim=1, keepdim=True)[0] - x_obs.min(dim=1, keepdim=True)[0] # B x 1 x D
            xmiss_range = x_miss.max(dim=1, keepdim=True)[0] - x_miss.min(dim=1, keepdim=True)[0]# B x 1 x D

            # Concatenate statistics and flatten for MLP input
            gating_input = torch.cat([xobs_mean, xmiss_mean, xobs_std, xmiss_std, xobs_range, xmiss_range], dim=1) # B x 6 x D
            gating_input = gating_input.view(B, 6 * D) # B x (6*D)

            # Compute alpha for each head
            alpha_list = [mlp(gating_input) for mlp in self.alpha_mlps] # List of (B x 1) tensors
            alpha = torch.cat(alpha_list, dim=1) # B x num_heads
            alpha = alpha.unsqueeze(-1).unsqueeze(-1) # Shape: B x num_heads x 1 x 1 (for broadcasting)
            one_minus_alpha = 1 - alpha

        # Concatenate observed and missing inputs along the sequence dimension
        x = torch.cat([x_obs, x_miss], dim=1) # B x (Nobs+Nmiss) x D
        N_total = Nobs + Nmiss

        # Compute Q, K, V
        qkv = self.qkv(x) # B x N_total x (3*hidden_size)
        # Reshape and permute for multi-head attention
        qkv = qkv.reshape(B, N_total, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4) # 3 x B x num_heads x N_total x head_dim

        # FiLM modulation on Q, K, V based on diff_t
        diff_mod_params = self.diff_mod(diff_t) # B x (3*hidden_size)
        # Reshape modulation parameters for broadcasting
        diff_mod_params = diff_mod_params.view(B, self.num_heads, 3, 1, self.head_dim) # B x num_heads x 3 x 1 x head_dim
        # Extract scales for Q, K, V (adding 1 to make them multiplicative factors around 1)
        gamma_q = 1 + diff_mod_params[:, :, 0, :, :] # B x num_heads x 1 x head_dim
        gamma_k = 1 + diff_mod_params[:, :, 1, :, :] # B x num_heads x 1 x head_dim
        gamma_v = 1 + diff_mod_params[:, :, 2, :, :] # B x num_heads x 1 x head_dim
        # Apply modulation
        q = q * gamma_q
        k = k * gamma_k
        v = v * gamma_v

        # Compute scaled dot-product attention logits
        attn_scores = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim)) # B x num_heads x N_total x N_total

        if self.gate:
            # Apply gating by adding log-gating factors to the raw attention logits before softmax
            log_alpha = torch.log(alpha + 1e-6) # Add small epsilon for numerical stability
            log_one_minus_alpha = torch.log(one_minus_alpha + 1e-6)

            mod_attn_scores = attn_scores.clone()
            # Modulate attention between observed-observed and missing-missing parts
            mod_attn_scores[:, :, :Nobs, :Nobs] = mod_attn_scores[:, :, :Nobs, :Nobs] + log_alpha
            mod_attn_scores[:, :, Nobs:, Nobs:] = mod_attn_scores[:, :, Nobs:, Nobs:] + log_alpha
            # Modulate attention between observed-missing and missing-observed parts
            mod_attn_scores[:, :, :Nobs, Nobs:] = mod_attn_scores[:, :, :Nobs, Nobs:] + log_one_minus_alpha
            mod_attn_scores[:, :, Nobs:, :Nobs] = mod_attn_scores[:, :, Nobs:, :Nobs] + log_one_minus_alpha
            attn_probs = mod_attn_scores.softmax(dim=-1)
        else:
            attn_probs = attn_scores.softmax(dim=-1)

        # Weighted sum over values
        out = (attn_probs @ v) # B x num_heads x N_total x head_dim
        # Transpose and reshape back to original hidden_size
        out = out.transpose(1, 2).reshape(B, N_total, D)
        out = self.proj(out) # B x N_total x D

        # Split the output back into observed and missing parts
        x_obs_out = out[:, :Nobs]   # B x Nobs x D
        x_miss_out = out[:, Nobs:] # B x Nmiss x D
        return x_obs_out, x_miss_out


#################################################################################
#                                Core DiT Model                                 #
#################################################################################

class DiTBlock(nn.Module):
    """
    A standard DiT (Diffusion Transformer) block with adaptive layer norm zero (adaLN-Zero) conditioning.
    This block is used in the original DiT model for image generation.
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, **block_kwargs):
        """
        Initializes the DiTBlock.
        Args:
            hidden_size (int): Dimension of input features.
            num_heads (int): Number of attention heads.
            mlp_ratio (float): Ratio to determine the hidden dimension of the MLP.
            **block_kwargs: Additional arguments for the Attention layer.
        """
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.attn = Attention(hidden_size, num_heads=num_heads, qkv_bias=True, **block_kwargs) # Using timm's Attention
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh") # GELU activation
        self.mlp = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        # adaLN-Zero modulation: predicts shift, scale, and gate for both MSA and MLP paths
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 6 * hidden_size, bias=True) # Outputs 6*D for 2x(shift, scale, gate)
        )

    def forward(self, x, c):
        """
        Forward pass of the DiTBlock.
        Args:
            x (torch.Tensor): Input tensor (B x T x D).
            c (torch.Tensor): Conditioning signal (e.g., timestep embedding) (B x D).
        Returns:
            torch.Tensor: Output tensor (B x T x D).
        """
        # Compute modulation parameters from conditioning signal c
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = self.adaLN_modulation(c).chunk(6, dim=1)
        # Apply MSA block with modulation and gating
        x = x + gate_msa.unsqueeze(1) * self.attn(modulate(self.norm1(x), shift_msa, scale_msa))
        # Apply MLP block with modulation and gating
        x = x + gate_mlp.unsqueeze(1) * self.mlp(modulate(self.norm2(x), shift_mlp, scale_mlp))
        return x


class DiTImputationBlock(nn.Module):
    """
    An adapted DiT block specifically for time series imputation.
    It processes observed and missing data streams separately but allows interaction via ImputationGatedAttention.
    Input:
      - x_obs: Observed data embeddings (B x N_obs x D)
      - x_miss: Missing data embeddings (B x N_miss x D)
      - diff_t: Diffusion timestep embedding (B x D)
    Output:
      - x_obs: Processed observed data embeddings (B x N_obs x D)
      - x_miss: Processed missing data embeddings (B x N_miss x D)
    """
    def __init__(self, hidden_size, num_heads, mlp_ratio=4.0, gate=True):
        """
        Initializes the DiTImputationBlock.
        Args:
            hidden_size (int): Dimension of features (D).
            num_heads (int): Number of attention heads for ImputationGatedAttention.
            mlp_ratio (float): Ratio for MLP hidden dimension.
            gate (bool): Whether the ImputationGatedAttention should use gating.
        """
        super().__init__()
        # LayerNorm for observed and missing data before attention
        self.norm1_obs = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm1_miss = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        # The specialized attention mechanism
        self.attn = ImputationGatedAttention(hidden_size, num_heads, gate)
        # LayerNorm for observed and missing data before MLP
        self.norm2_obs = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.norm2_miss = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        mlp_hidden_dim = int(hidden_size * mlp_ratio)
        approx_gelu = lambda: nn.GELU(approximate="tanh")
        # Separate MLPs for observed and missing data paths
        self.mlp_obs = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        self.mlp_miss = Mlp(in_features=hidden_size, hidden_features=mlp_hidden_dim, act_layer=approx_gelu, drop=0)
        # adaLN-Zero modulation: predicts parameters for both observed and missing paths, for MSA and MLP
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 12 * hidden_size, bias=True) # Outputs 12*D for 2x(shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp)
        )

    def forward(self, x_obs, x_miss, diff_t):
        """
        Forward pass of the DiTImputationBlock.
        Args:
            x_obs (torch.Tensor): Observed data embeddings (B x N_obs x D).
            x_miss (torch.Tensor): Missing data embeddings (B x N_miss x D).
            diff_t (torch.Tensor): Diffusion timestep embedding (B x D).
        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Processed observed and missing embeddings.
        """
        # Compute adaptive modulation parameters from diff_t
        # Parameters for observed path (msa, mlp) and missing path (msa, mlp)
        (shift_msa_obs, scale_msa_obs, gate_msa_obs,
         shift_mlp_obs, scale_mlp_obs, gate_mlp_obs,
         shift_msa_miss, scale_msa_miss, gate_msa_miss, # Renamed from shift_msa_obs_miss for clarity
         shift_mlp_miss, scale_mlp_miss, gate_mlp_miss) = self.adaLN_modulation(diff_t).chunk(12, dim=1)

        # Pre-attention modulation with adaptive LN for observed and missing data
        x_obs_mod = modulate(self.norm1_obs(x_obs), shift_msa_obs, scale_msa_obs)
        x_miss_mod = modulate(self.norm1_miss(x_miss), shift_msa_miss, scale_msa_miss) # Using _miss parameters

        # Pass modulated inputs and diff_t to the gated attention block
        x_obs_attn, x_miss_attn = self.attn(x_obs_mod, x_miss_mod, diff_t)

        # Residual connection with gating for the attention output
        x_obs = x_obs + gate_msa_obs.unsqueeze(1) * x_obs_attn
        x_miss = x_miss + gate_msa_miss.unsqueeze(1) * x_miss_attn # Using _miss gate

        # Second modulation before the MLP block
        x_obs_mod2 = modulate(self.norm2_obs(x_obs), shift_mlp_obs, scale_mlp_obs)
        x_miss_mod2 = modulate(self.norm2_miss(x_miss), shift_mlp_miss, scale_mlp_miss) # Using _miss parameters

        # MLP with residual connection and gating
        x_obs = x_obs + gate_mlp_obs.unsqueeze(1) * self.mlp_obs(x_obs_mod2)
        x_miss = x_miss + gate_mlp_miss.unsqueeze(1) * self.mlp_miss(x_miss_mod2) # Using _miss gate and mlp
        return x_obs, x_miss


class FinalLayer(nn.Module):
    """
    The final layer of the original DiT model, typically for image generation.
    It projects patch embeddings back to the image patch space.
    """
    def __init__(self, hidden_size, patch_size, out_channels):
        """
        Initializes the FinalLayer.
        Args:
            hidden_size (int): Dimension of input features.
            patch_size (int): Size of the image patches.
            out_channels (int): Number of output channels (e.g., 3 for RGB, or 2*3 if learning sigma).
        """
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_size, patch_size * patch_size * out_channels, bias=True)
        # adaLN modulation for the final layer
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True) # Outputs 2*D for shift and scale
        )

    def forward(self, x, c):
        """
        Forward pass of the FinalLayer.
        Args:
            x (torch.Tensor): Input tensor (B x T x D).
            c (torch.Tensor): Conditioning signal (B x D).
        Returns:
            torch.Tensor: Output tensor (B x T x patch_size^2 * out_channels).
        """
        shift, scale = self.adaLN_modulation(c).chunk(2, dim=1)
        x = modulate(self.norm_final(x), shift, scale)
        x = self.linear(x)
        return x

class ImputationFinalLayer(nn.Module):
    """
    The final layer for the DiT imputation model.
    It projects the processed missing data embeddings back to the original feature size K.
    Input:
        - Processed missing data (diffused samples): B x N_miss x D (hidden_size)
        - Diffusion time step embedding: B x D (hidden_size)
    Output: B x N_miss x K (feature_size) or B x N_miss x 2*K (if learning sigma)
    """
    def __init__(self, hidden_size, feature_size):
        """
        Initializes the ImputationFinalLayer.
        Args:
            hidden_size (int): Dimension of input features (D).
            feature_size (int): Dimension of the original features to be imputed (K or 2K).
        """
        super().__init__()
        self.norm_final_miss = nn.LayerNorm(hidden_size, elementwise_affine=False, eps=1e-6)
        self.linear_miss = nn.Linear(hidden_size, feature_size, bias=True) # Projects to K or 2K
        # adaLN modulation for the final layer, conditioned on diffusion timestep
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 2 * hidden_size, bias=True) # Outputs 2*D for shift and scale
        )

    def forward(self, x_miss, diff_t):
        """
        Forward pass of the ImputationFinalLayer.
        Args:
            x_miss (torch.Tensor): Processed missing data embeddings (B x N_miss x D).
            diff_t (torch.Tensor): Diffusion timestep embedding (B x D).
        Returns:
            torch.Tensor: Imputed features (B x N_miss x feature_size).
        """
        shift, scale = self.adaLN_modulation(diff_t).chunk(2, dim=1)
        x_miss = modulate(self.norm_final_miss(x_miss), shift, scale) # Apply modulation
        x_miss = self.linear_miss(x_miss) # Project to original feature dimension
        return x_miss


class DiTImputation(nn.Module):
    """
    Diffusion model with a Transformer backbone, adapted for time series imputation.
    This model takes observed and (diffused) missing parts of a time series and aims to predict the noise
    added to the missing parts, or the missing parts themselves.
    """
    def __init__(
            self,
            feature_size=8,     # K: Dimension of features at each time step
            hidden_size=128,    # D: Internal dimension of the transformer
            depth=16,           # Number of DiTImputationBlocks
            num_heads=12,       # Number of attention heads in ImputationGatedAttention
            mlp_ratio=4.0,      # MLP expansion ratio in DiTImputationBlocks
            gate=True,          # Whether to use gating in ImputationGatedAttention
            learn_sigma=False,  # Whether the model also predicts the variance (sigma)
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.feature_size = feature_size
        self.hidden_size = hidden_size
        self.num_heads = num_heads

        # Embedding layers for different inputs
        self.x_embedder_obs = ObservedValueEmbedder(hidden_size, feature_size)
        self.x_embedder_miss = MissingValueEmbedder(hidden_size, feature_size)
        self.t_embedder = TimestepEmbedder(hidden_size) # For diffusion timesteps
        self.pos_embed = TemporalPositionEmbedder(hidden_size) # For sequence positions

        # Core transformer blocks for imputation
        self.blocks = nn.ModuleList([
            DiTImputationBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio, gate=gate) for _ in range(depth)
        ])

        # Final layer to project missing data embeddings back to feature space
        # Output dimension is 2*feature_size if learning sigma (mean and variance), else feature_size (mean only)
        output_feature_size = 2 * feature_size if learn_sigma else feature_size
        self.final_layer = ImputationFinalLayer(hidden_size, output_feature_size)
        self.initialize_weights()

    def initialize_weights(self):
        """Initializes the weights of the model."""
        def _basic_init(module):
            """Basic initialization for Linear and LayerNorm layers."""
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.LayerNorm):
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
                if module.weight is not None:
                    nn.init.constant_(module.weight, 1.0)

        self.apply(_basic_init) # Apply basic init to all submodules

        # Initialize timestep embedding MLP (standard practice)
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiTImputationBlocks (important for adaLN-Zero)
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0) # Last linear layer's weight
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)   # Last linear layer's bias

        # Zero-out output layers (final_layer's modulation and linear projection)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear_miss.weight, 0)
        nn.init.constant_(self.final_layer.linear_miss.bias, 0)

    def forward(self, x_miss_input, t, x_obs_input, mask, pos):
        """
        Forward pass of the DiTImputation model.
        Args:
            x_miss_input (torch.Tensor): Diffused missing values (B x N_miss x K).
            t (torch.Tensor): Diffusion timesteps (B,). Note: original code used (B x 1)
            x_obs_input (torch.Tensor): Observed values (B x N_obs x K).
            mask (torch.Tensor): Boolean mask indicating missing (True/1) and observed (False/0) (B x N_total).
            pos (torch.Tensor): Position indices for the entire sequence (B x N_total).
        Returns:
            torch.Tensor: Predicted noise or imputed values for missing parts (B x N_miss x K or B x N_miss x 2K).
        """
        # 1. Embed positions and timesteps
        pos_embedding = self.pos_embed(pos) # B x N_total x D (hidden_size)
        t_embedding = self.t_embedder(t)    # B x D (hidden_size)
        B, N_total, D_hidden = pos_embedding.shape

        # 2. Separate positional embeddings for observed and missing parts using the mask
        # This requires careful indexing if N_obs and N_miss vary per batch item.
        # Assuming N_obs and N_miss are consistent across the batch for stack to work directly,
        # or that x_obs_input and x_miss_input are already pre-segmented.
        # The list comprehension approach correctly handles varying N_obs/N_miss.
        pos_obs_list = [pos_embedding[i][mask[i] == 0] for i in range(B)]
        pos_obs = torch.stack(pos_obs_list, dim=0)  # Shape: (B, N_obs_batch_specific, D_hidden)
                                                    # For this to stack, N_obs must be the same for all i in batch.
                                                    # The input x_obs_input already has a fixed N_obs dimension.

        pos_miss_list = [pos_embedding[i][mask[i] == 1] for i in range(B)]
        pos_miss = torch.stack(pos_miss_list, dim=0) # Shape: (B, N_miss_batch_specific, D_hidden)
                                                    # Similar constraint for N_miss.

        # 3. Embed observed and missing values
        # x_obs_input: B x N_obs x K (feature_size)
        # pos_obs: B x N_obs x D (hidden_size)
        # t_embedding: B x D (hidden_size)
        x_obs_embedded = self.x_embedder_obs(x_obs_input, pos_obs, t_embedding) # B x N_obs x D

        # x_miss_input: B x N_miss x K (feature_size)
        # pos_miss: B x N_miss x D (hidden_size)
        x_miss_embedded = self.x_embedder_miss(x_miss_input, pos_miss, t_embedding) # B x N_miss x D

        # 4. Pass through DiTImputationBlocks
        # The block's internal attention will handle interactions.
        current_x_obs = x_obs_embedded
        current_x_miss = x_miss_embedded
        for block in self.blocks:
            current_x_obs, current_x_miss = block(current_x_obs, current_x_miss, t_embedding)

        # 5. Final layer to process the missing part embeddings
        # current_x_miss: B x N_miss x D
        # t_embedding: B x D
        output_miss = self.final_layer(current_x_miss, t_embedding) # B x N_miss x (K or 2K)
        return output_miss

    def impute(self, x_obs_full, mask_full, pos_full, n_sampling_steps=250, n_sampling_times=10, test_batch_size=32, progress=False, predict_xstart=True, ddim=False):
        """
        Performs imputation given observed values, mask, and positions using the diffusion model.
        Args:
            x_obs_full (torch.Tensor): Observed values for the entire dataset (Total_Samples x N_obs_i x K).
                                     This should be a list of tensors or padded if N_obs_i varies.
                                     The original code implies it's a single tensor (B x N_obs x K),
                                     meaning N_obs is fixed for the input batch to this method.
            mask_full (torch.Tensor): Mask for the entire dataset (Total_Samples x N).
            pos_full (torch.Tensor): Positions for the entire dataset (Total_Samples x N).
            n_sampling_steps (int): Number of diffusion steps for sampling.
            n_sampling_times (int): Number of times to repeat the sampling process for each item.
            test_batch_size (int): Batch size for processing during imputation.
            progress (bool): Whether to display a progress bar during sampling.
            predict_xstart (bool): Whether the model predicts x_0 (True) or epsilon (False).
            ddim (bool): Whether to use DDIM sampling (True) or DDPM sampling (False).
        Returns:
            np.ndarray: Imputed full sequences (Total_Samples x n_sampling_times x N x K).
        """
        assert n_sampling_times > 0, "n_sampling_times must be greater than 0"
        self.eval() # Set the model to evaluation mode

        B_total, N_total_seq = pos_full.shape # Total number of samples in the dataset, total sequence length
        # x_obs_full is B_total x N_obs x K. N_obs is the number of observed points for each sample.
        # N_miss is N_total_seq - N_obs.
        _, N_obs_per_sample, K_features = x_obs_full.shape
        N_miss_per_sample = N_total_seq - N_obs_per_sample

        # Create initial random noise for the missing parts for all samples in the dataset.
        # This noise will be refined by the diffusion process.
        # Shape: (B_total, N_miss_per_sample, K_features)
        z_all = torch.randn(B_total, N_miss_per_sample, K_features).to(x_obs_full.device)

        # The diffusion process utilities
        diffusion = create_diffusion(num_steps=str(n_sampling_steps), learn_sigma=self.learn_sigma, predict_xstart=predict_xstart)

        # Prepare a dataset and DataLoader to process the imputation in batches
        # Each item in the dataset corresponds to one sample from the input `x_obs_full`.
        dataset = [{'x_obs_item': x_obs_full[i], # N_obs_per_sample x K_features
                      'mask_item': mask_full[i],    # N_total_seq
                      'pos_item': pos_full[i],      # N_total_seq
                      'z_item': z_all[i]}           # N_miss_per_sample x K_features
                     for i in range(B_total)]
        test_loader = DataLoader(dataset, batch_size=test_batch_size, shuffle=False)

        imputation_collector_all_samples = [] # To store (n_sampling_times, N_total_seq, K_features) for each batch

        with torch.no_grad():
            # Iterate over mini-batches from the test_loader
            for data_batch in test_loader:
                # Extract data for the current mini-batch
                # batch_x_obs: (current_batch_size, N_obs_per_sample, K_features)
                # batch_mask: (current_batch_size, N_total_seq)
                # batch_pos: (current_batch_size, N_total_seq)
                # batch_z_init: (current_batch_size, N_miss_per_sample, K_features)
                batch_x_obs = data_batch['x_obs_item'].to(x_obs_full.device)
                batch_mask = data_batch['mask_item'].to(x_obs_full.device)
                batch_pos = data_batch['pos_item'].to(x_obs_full.device)
                batch_z_init = data_batch['z_item'].to(x_obs_full.device)

                current_batch_size = batch_x_obs.size(0)

                # Collect imputed outputs for n_sampling_times for the current mini-batch.
                # Each element in temp_imputation_for_batch will be (current_batch_size, N_total_seq, K_features)
                temp_imputation_for_batch = []
                for _ in range(n_sampling_times):
                    # model_kwargs are passed to self.forward during the sampling loop
                    model_kwargs = dict(x_obs_input=batch_x_obs, mask=batch_mask, pos=batch_pos)

                    # Perform sampling (either DDIM or DDPM)
                    # The shape of `batch_z_init` is (current_batch_size, N_miss_per_sample, K_features)
                    # `samples` will be the imputed values for the missing parts.
                    if ddim:
                        samples_miss_only = diffusion.ddim_sample_loop(
                            self.forward,          # The model's forward function
                            batch_z_init.shape,    # Shape of the noise/output for missing parts
                            batch_z_init,          # Initial noise
                            clip_denoised=False,
                            model_kwargs=model_kwargs,
                            progress=progress,
                            device=x_obs_full.device
                        ) # samples_miss_only shape: (current_batch_size, N_miss_per_sample, K_features)
                    else:
                        samples_miss_only = diffusion.p_sample_loop(
                            self.forward,
                            batch_z_init.shape,
                            batch_z_init,
                            clip_denoised=False,
                            model_kwargs=model_kwargs,
                            progress=progress,
                            device=x_obs_full.device
                        ) # samples_miss_only shape: (current_batch_size, N_miss_per_sample, K_features)

                    # Reconstruct the full sequence for each item in the batch
                    # Output tensor for the full sequence: (current_batch_size, N_total_seq, K_features)
                    output_full_sequence = torch.zeros(current_batch_size, N_total_seq, K_features, device=x_obs_full.device)
                    for i in range(current_batch_size):
                        # Get the mask for the i-th sample in the batch ( N_total_seq )
                        m_i = batch_mask[i].bool() # True for missing, False for observed
                        # Fill in missing positions with the imputed samples
                        output_full_sequence[i, m_i] = samples_miss_only[i]
                        # Fill in observed positions with the provided observed values
                        output_full_sequence[i, ~m_i] = batch_x_obs[i]
                    temp_imputation_for_batch.append(output_full_sequence)

                # Stack the n_sampling_times outputs for the current batch
                # Shape: (current_batch_size, n_sampling_times, N_total_seq, K_features)
                stacked_batch_imputations = torch.stack(temp_imputation_for_batch, dim=1)
                imputation_collector_all_samples.append(stacked_batch_imputations)

        # Concatenate results from all mini-batches along the batch dimension
        # Final shape: (B_total, n_sampling_times, N_total_seq, K_features)
        imputed_full_dataset = torch.cat(imputation_collector_all_samples, dim=0).cpu().detach().numpy()
        return imputed_full_dataset


class DiT(nn.Module):
    """
    Original Diffusion model with a Transformer backbone (DiT), typically for image generation.
    This class is likely included for reference or as a base.
    """
    def __init__(
        self,
        input_size=32,      # Height/Width of the input image/latent
        patch_size=2,       # Size of patches to divide the input into
        in_channels=4,      # Number of input channels (e.g., for latent space)
        hidden_size=1152,   # Dimension of the transformer
        depth=28,           # Number of DiTBlocks
        num_heads=16,       # Number of attention heads in DiTBlocks
        mlp_ratio=4.0,
        class_dropout_prob=0.1, # Dropout probability for class labels (for CFG)
        num_classes=1000,       # Number of classes for conditioning
        learn_sigma=True,       # Whether to learn the variance of the diffusion process
    ):
        super().__init__()
        self.learn_sigma = learn_sigma
        self.in_channels = in_channels
        # Output channels are doubled if learning sigma (predicting both mean and variance)
        self.out_channels = in_channels * 2 if learn_sigma else in_channels
        self.patch_size = patch_size
        self.num_heads = num_heads

        # Patch embedder to convert image/latent to a sequence of tokens
        self.x_embedder = PatchEmbed(input_size, patch_size, in_channels, hidden_size, bias=True)
        # Timestep and label embedders
        self.t_embedder = TimestepEmbedder(hidden_size)
        self.y_embedder = LabelEmbedder(num_classes, hidden_size, class_dropout_prob)
        num_patches = self.x_embedder.num_patches
        # Fixed sin-cos positional embedding, not learned
        self.pos_embed = nn.Parameter(torch.zeros(1, num_patches, hidden_size), requires_grad=False)

        # Transformer blocks
        self.blocks = nn.ModuleList([
            DiTBlock(hidden_size, num_heads, mlp_ratio=mlp_ratio) for _ in range(depth)
        ])
        # Final layer to project tokens back to patch representation
        self.final_layer = FinalLayer(hidden_size, patch_size, self.out_channels)
        self.initialize_weights()

    def initialize_weights(self):
        """Initializes the weights of the DiT model."""
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
        self.apply(_basic_init)

        # Initialize (and freeze) pos_embed by sin-cos embedding
        pos_embed_data = get_2d_sincos_pos_embed(self.pos_embed.shape[-1], int(self.x_embedder.num_patches ** 0.5))
        self.pos_embed.data.copy_(torch.from_numpy(pos_embed_data).float().unsqueeze(0))

        # Initialize patch_embed like nn.Linear (instead of nn.Conv2d default)
        w = self.x_embedder.proj.weight.data
        nn.init.xavier_uniform_(w.view([w.shape[0], -1]))
        nn.init.constant_(self.x_embedder.proj.bias, 0)

        # Initialize label embedding table
        nn.init.normal_(self.y_embedder.embedding_table.weight, std=0.02)

        # Initialize timestep embedding MLP
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks
        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.final_layer.adaLN_modulation[-1].bias, 0)
        nn.init.constant_(self.final_layer.linear.weight, 0)
        nn.init.constant_(self.final_layer.linear.bias, 0)

    def unpatchify(self, x):
        """
        Converts a sequence of patch embeddings back to an image-like tensor.
        Args:
            x (torch.Tensor): Input tensor of patch embeddings (N, T, patch_size**2 * C).
        Returns:
            torch.Tensor: Reconstructed image-like tensor (N, C, H, W).
        """
        c = self.out_channels # Number of output channels
        p = self.x_embedder.patch_size[0] # Patch size
        h = w = int(x.shape[1] ** 0.5) # Number of patches in height/width
        assert h * w == x.shape[1], "Input tensor shape does not match number of patches."

        # Reshape to (N, H_patch, W_patch, Patch_H, Patch_W, C)
        x = x.reshape(shape=(x.shape[0], h, w, p, p, c))
        # Permute to (N, C, H_patch, Patch_H, W_patch, Patch_W)
        x = torch.einsum('nhwpqc->nchpwq', x)
        # Reshape to (N, C, H_img, W_img)
        imgs = x.reshape(shape=(x.shape[0], c, h * p, w * p)) # Note: original had h*p twice
        return imgs

    def forward(self, x, t, y):
        """
        Forward pass of DiT.
        Args:
            x (torch.Tensor): (N, C, H, W) tensor of spatial inputs (images or latents).
            t (torch.Tensor): (N,) tensor of diffusion timesteps.
            y (torch.Tensor): (N,) tensor of class labels.
        Returns:
            torch.Tensor: (N, out_channels, H, W) output tensor.
        """
        x = self.x_embedder(x) + self.pos_embed  # (N, T, D), T = num_patches
        t_emb = self.t_embedder(t)               # (N, D)
        y_emb = self.y_embedder(y, self.training) # (N, D)
        c = t_emb + y_emb                        # (N, D) Combined conditioning signal

        for block in self.blocks:
            x = block(x, c)                   # (N, T, D)
        x = self.final_layer(x, c)            # (N, T, patch_size^2 * out_channels)
        x = self.unpatchify(x)                # (N, out_channels, H, W)
        return x

    def forward_with_cfg(self, x, t, y, cfg_scale):
        """
        Forward pass with Classifier-Free Guidance (CFG).
        Batches the conditional and unconditional forward passes.
        Args:
            x (torch.Tensor): Input tensor.
            t (torch.Tensor): Timesteps.
            y (torch.Tensor): Class labels.
            cfg_scale (float): Guidance scale.
        Returns:
            torch.Tensor: Output tensor with CFG applied.
        """
        # https://github.com/openai/glide-text2im/blob/main/notebooks/text2im.ipynb
        half = x[: len(x) // 2] # Assumes batch is already duplicated (cond and uncond)
        combined_input = torch.cat([half, half], dim=0) # Re-combine if needed, or ensure x is already prepared
        # The `y` tensor for `self.forward` should be prepared such that
        # the first half corresponds to actual labels and the second half to unconditional labels (dropped tokens).
        # This is typically handled by the LabelEmbedder when `force_drop_ids` or training status leads to token dropping.
        model_out = self.forward(combined_input, t, y)

        # Apply CFG, typically on the noise prediction (eps) part of the output
        # The DiT paper mentions applying CFG to RGB channels if outputting image space directly.
        # Here it's hardcoded to the first 3 channels.
        eps, rest = model_out[:, :3], model_out[:, 3:] # Assumes first 3 channels are for CFG
        cond_eps, uncond_eps = torch.split(eps, len(eps) // 2, dim=0)
        # CFG formula: eps = uncond_eps + scale * (cond_eps - uncond_eps)
        half_eps = uncond_eps + cfg_scale * (cond_eps - uncond_eps)
        eps_final = torch.cat([half_eps, half_eps], dim=0) # Duplicate for consistency if batch was split
        return torch.cat([eps_final, rest], dim=1)


#################################################################################
#                   Sine/Cosine Positional Embedding Functions                  #
#################################################################################
# From MAE: https://github.com/facebookresearch/mae/blob/main/util/pos_embed.py

def get_2d_sincos_pos_embed(embed_dim, grid_size, cls_token=False, extra_tokens=0):
    """
    Generates 2D sinusoidal positional embeddings.
    Args:
        embed_dim (int): Dimension of the embedding.
        grid_size (int): Height and width of the grid (e.g., number of patches in one dimension).
        cls_token (bool): Whether to add a CLS token embedding (typically all zeros).
        extra_tokens (int): Number of extra tokens (e.g., for CLS token).
    Returns:
        np.ndarray: Positional embedding matrix [grid_size*grid_size (+ extra_tokens), embed_dim].
    """
    grid_h = np.arange(grid_size, dtype=np.float32)
    grid_w = np.arange(grid_size, dtype=np.float32)
    grid = np.meshgrid(grid_w, grid_h)  # w is first, then h
    grid = np.stack(grid, axis=0) # Shape: (2, grid_size, grid_size)

    grid = grid.reshape([2, 1, grid_size, grid_size]) # Reshape for get_2d_sincos_pos_embed_from_grid
    pos_embed = get_2d_sincos_pos_embed_from_grid(embed_dim, grid) # (grid_size*grid_size, embed_dim)
    if cls_token and extra_tokens > 0:
        # Prepend zero embeddings for CLS token or other extra tokens
        pos_embed = np.concatenate([np.zeros([extra_tokens, embed_dim]), pos_embed], axis=0)
    return pos_embed


def get_2d_sincos_pos_embed_from_grid(embed_dim, grid):
    """
    Helper function to create 2D sinusoidal embeddings from a grid.
    Args:
        embed_dim (int): Dimension of the embedding.
        grid (np.ndarray): Grid coordinates (2, 1, H, W).
    Returns:
        np.ndarray: Positional embedding matrix (H*W, embed_dim).
    """
    assert embed_dim % 2 == 0, "Embedding dimension must be even for sincos embedding."

    # Use half of dimensions to encode grid_h and half for grid_w
    emb_h = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[0])  # (H*W, D/2) from grid_h
    emb_w = get_1d_sincos_pos_embed_from_grid(embed_dim // 2, grid[1])  # (H*W, D/2) from grid_w

    emb = np.concatenate([emb_h, emb_w], axis=1) # (H*W, D)
    return emb


def get_1d_sincos_pos_embed_from_grid(embed_dim, pos):
    """
    Creates 1D sinusoidal positional embeddings.
    Args:
        embed_dim (int): Output dimension for each position (D).
        pos (np.ndarray): A list/array of positions to be encoded (M,). Input shape (1, H, W) -> flattened to (M=H*W,)
    Returns:
        np.ndarray: (M, D) positional embeddings.
    """
    assert embed_dim % 2 == 0, "Embedding dimension must be even for sincos embedding."
    # Calculate omega values for sine and cosine functions
    omega = np.arange(embed_dim // 2, dtype=np.float64)
    omega /= embed_dim / 2.
    omega = 1. / 10000**omega  # (D/2,)

    pos = pos.reshape(-1)  # Flatten positions to (M,)
    out = np.einsum('m,d->md', pos, omega)  # Outer product: (M, D/2)

    emb_sin = np.sin(out) # (M, D/2)
    emb_cos = np.cos(out) # (M, D/2)

    emb = np.concatenate([emb_sin, emb_cos], axis=1)  # (M, D)
    return emb