import math
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Callable
from lightvla.policies.lightvla.configuration_lightvla import LightVLAConfig


class PositionwiseFeedForward(nn.Module):
    """Implements FFN equation."""
    def __init__(self, config: LightVLAConfig):
        super().__init__()
        # Feed forward layers.
        self.linear1 = nn.Linear(config.dim_model, config.dim_feedforward)
        self.dropout = nn.Dropout(config.cord_dropout)
        self.linear2 = nn.Linear(config.dim_feedforward, config.dim_model)
        self.activation = get_activation_fn(config.feedforward_activation)

    def forward(self, x: Tensor) -> Tensor:
        return self.linear2(self.dropout(self.activation(self.linear1(x))))
    
class Encoder(nn.Module):
    """Convenience module for running multiple encoder layers, maybe followed by normalization."""

    def __init__(self, config: LightVLAConfig, feed_forward: PositionwiseFeedForward):
        super().__init__()
        self.layers = nn.ModuleList([EncoderLayer(config, feed_forward) for _ in range(config.n_encoder_layers)])
        self.norm = nn.LayerNorm(config.dim_model) if config.pre_norm else nn.Identity()

    def forward(
        self, x: Tensor, pos_embed: Tensor | None = None, key_padding_mask: Tensor | None = None
    ) -> Tensor:
        for layer in self.layers:
            x = layer(x, pos_embed=pos_embed, key_padding_mask=key_padding_mask)
        x = self.norm(x)
        return x

class EncoderLayer(nn.Module):
    def __init__(self, config: LightVLAConfig, feed_forward: PositionwiseFeedForward):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(config.dim_model, config.n_heads, dropout=config.cord_dropout)
        self.feed_forward = feed_forward

        self.norm1 = nn.LayerNorm(config.dim_model)
        self.norm2 = nn.LayerNorm(config.dim_model)
        self.dropout1 = nn.Dropout(config.cord_dropout)
        self.dropout2 = nn.Dropout(config.cord_dropout)

        self.pre_norm = config.pre_norm

    def forward(self, x, pos_embed: Tensor | None = None, key_padding_mask: Tensor | None = None) -> Tensor:
        """
        x: (Encoder Sequence, Batch, Channel) tensor of input tokens.
        """
        """
        Args:
            x: (Encoder Sequence, Batch, Channel) tensor of input tokens.
            pos_embed: (ES, 1, C) positional embedding for the queries.
        Returns:
            (BS, B, C) tensor of encoder output features.
        """
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        q = k = x if pos_embed is None else x + pos_embed
        x = self.self_attn(q, k, value=x, key_padding_mask=key_padding_mask)
        x = x[0]  # note: [0] to select just the output, not the attention weights
        x = skip + self.dropout1(x)
        if self.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = self.feed_forward(x)
        x = skip + self.dropout2(x)
        if not self.pre_norm:
            x = self.norm2(x)
        return x
    

        

class Decoder(nn.Module):
    def __init__(self, config: LightVLAConfig, feed_forward: PositionwiseFeedForward):
        """Convenience module for running multiple decoder layers followed by normalization."""
        super().__init__()
        self.layers = nn.ModuleList([DecoderLayer(config, feed_forward) for _ in range(config.n_decoder_layers)])
        self.norm = nn.LayerNorm(config.dim_model)

    def forward(
        self,
        x: Tensor,
        encoder_out: Tensor,
        decoder_pos_embed: Tensor | None = None,
        encoder_pos_embed: Tensor | None = None,
    ) -> Tensor:
        for layer in self.layers:
            x = layer(
                x, encoder_out, decoder_pos_embed=decoder_pos_embed, encoder_pos_embed=encoder_pos_embed
            )
        if self.norm is not None:
            x = self.norm(x)
        return x


class DecoderLayer(nn.Module):
    """Decoder is made of self-attn, src-attn, and feed forward (defined below)"""
    def __init__(self, config: LightVLAConfig, feed_forward: PositionwiseFeedForward):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(config.dim_model, config.n_heads, dropout=config.cord_dropout)
        self.multihead_attn = nn.MultiheadAttention(config.dim_model, config.n_heads, dropout=config.cord_dropout)
        self.feed_forward = feed_forward

        self.norm1 = nn.LayerNorm(config.dim_model)
        self.norm2 = nn.LayerNorm(config.dim_model)
        self.norm3 = nn.LayerNorm(config.dim_model)
        self.dropout1 = nn.Dropout(config.cord_dropout)
        self.dropout2 = nn.Dropout(config.cord_dropout)
        self.dropout3 = nn.Dropout(config.cord_dropout)

        self.pre_norm = config.pre_norm

    def maybe_add_pos_embed(self, tensor: Tensor, pos_embed: Tensor | None) -> Tensor:
        return tensor if pos_embed is None else tensor + pos_embed

    def forward(
        self,
        x: Tensor,
        encoder_out: Tensor,
        decoder_pos_embed: Tensor | None = None,
        encoder_pos_embed: Tensor | None = None,
    ) -> Tensor:
        """
        Args:
            x: (Decoder Sequence, Batch, Channel) tensor of input tokens.
            encoder_out: (Encoder Sequence, Batch, Channel) output features from the last layer of the encoder we are
                cross-attending with.
            decoder_pos_embed: (DS, 1, C) positional embedding for queries.
            encoder_pos_embed: (BS, 1, C) Positional_embedding for the keys.
        Returns:
            (DS, B, C) tensor of decoder output features.
        """
        skip = x
        if self.pre_norm:
            x = self.norm1(x)
        q = k = self.maybe_add_pos_embed(x, decoder_pos_embed)
        x = self.self_attn(q, k, value=x)[0]  # select just the output, not the attention weights
        x = skip + self.dropout1(x)
        if self.pre_norm:
            skip = x
            x = self.norm2(x)
        else:
            x = self.norm1(x)
            skip = x
        x = self.multihead_attn(
            query=self.maybe_add_pos_embed(x, decoder_pos_embed),
            key=self.maybe_add_pos_embed(encoder_out, encoder_pos_embed),
            value=encoder_out,
        )[0]  # select just the output, not the attention weights
        x = skip + self.dropout2(x)
        if self.pre_norm:
            skip = x
            x = self.norm3(x)
        else:
            x = self.norm2(x)
            skip = x
        x = self.feed_forward(x)
        x = skip + self.dropout3(x)
        if not self.pre_norm:
            x = self.norm3(x)
        return x
    
class EncoderDecoder(nn.Module):
    """
    A standard Encoder-Decoder architecture. Base for this and many other models.
    """

    def __init__(
            self, 
            encoder: Encoder, 
            decoder: Decoder, 
            generator):
        super().__init__()
        self.encoder = encoder
        self.decoder = decoder
        self.generator = generator

    def forward(
            self, 
            src, 
            tgt, 
            src_pos_embed: Tensor | None = None,
            src_key_padding_mask: Tensor | None = None,
            tgt_decoder_pos_embed: Tensor | None = None,
            tgt_encoder_pos_embed: Tensor | None = None):
        """Take in and process masked src and target sequences."""
        encoder_out = self.encoder(src, src_pos_embed, src_key_padding_mask)
        decoder_out = self.decoder(tgt, encoder_out, tgt_decoder_pos_embed, tgt_encoder_pos_embed)
        
        return self.generator(decoder_out)
    

class Transformer(nn.Module):
    def __init__(self, config: LightVLAConfig):
        super().__init__()
        feed_forward = PositionwiseFeedForward(config)
        self.model = EncoderDecoder(Encoder(config, feed_forward), 
                                    Decoder(config, feed_forward), nn.Sequential())
        
    def forward(
            self, 
            src, 
            tgt, 
            src_pos_embed: Tensor | None = None,
            src_key_padding_mask: Tensor | None = None,
            tgt_decoder_pos_embed: Tensor | None = None,
            tgt_encoder_pos_embed: Tensor | None = None):

        src_embedding = self.model.forward(tgt, src, src_pos_embed,
                                           src_key_padding_mask,
                                           tgt_decoder_pos_embed,
                                           tgt_encoder_pos_embed)
        
        outputs = {'src_embedding': src_embedding}
        
        return outputs


def get_activation_fn(activation: str) -> Callable:
    """Return an activation function given a string."""
    if activation == "relu":
        return F.relu
    if activation == "gelu":
        return F.gelu
    if activation == "glu":
        return F.glu
    raise RuntimeError(f"activation should be relu/gelu/glu, not {activation}.")



if __name__ == "__main__":
    robot_embedding_dim = LightVLAConfig.dim_model
    hand_projection = nn.Linear(12,robot_embedding_dim)
    arm_projection = nn.Linear(14,robot_embedding_dim)

    attn_hand = Transformer(LightVLAConfig)
    attn_arm = Transformer(LightVLAConfig)
    
    joint_hand = torch.zeros(6, 1, 12)
    joint_arm = torch.zeros(6, 1, 14)

    joint_hand = hand_projection(joint_hand) # (bs, h, 64)
    joint_arm = arm_projection(joint_arm) # (bs, h, 64)

    # Learnable positional embedding for the transformer's decoder (in the style of DETR object queries).
    encoder_in_pos_embed = nn.Embedding(1, LightVLAConfig.dim_model)
    decoder_pos_embed = nn.Embedding(1, LightVLAConfig.dim_model)

    # hand
    outputs = attn_hand.forward(
        src=joint_hand.permute(1, 0, 2), 
        tgt=joint_arm.permute(1, 0, 2),
        src_pos_embed=encoder_in_pos_embed.weight.unsqueeze(1),
        tgt_encoder_pos_embed=encoder_in_pos_embed.weight.unsqueeze(1),
        tgt_decoder_pos_embed=decoder_pos_embed.weight.unsqueeze(1))
    hand_embedding = outputs["src_embedding"] # (bs, h, 64)
    print('hand_embedding: ', hand_embedding.shape)
    hand_embedding_con = joint_hand + hand_embedding.permute(1,0,2) # (bs, h,64)
    print('hand_embedding_con: ', hand_embedding_con.shape)
    
