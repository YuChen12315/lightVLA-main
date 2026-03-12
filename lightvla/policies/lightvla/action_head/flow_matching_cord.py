from dataclasses import dataclass, field, asdict
import torch
import torch.nn.functional as F
from torch import nn
from torch import Tensor
from torch.distributions import Beta
from transformers import PretrainedConfig
from transformers.feature_extraction_utils import BatchFeature
from lightvla.policies.lightvla.action_head.cross_attention_dit import DiT
from lightvla.policies.lightvla.configuration_lightvla import LightVLAConfig

def swish(x):
    return x * torch.sigmoid(x)

class SinusoidalPositionalEncoding(nn.Module):
    """
    Produces a sinusoidal encoding of shape (B, T, w)
    given timesteps of shape (B, T).
    """

    def __init__(self, embedding_dim):
        super().__init__()
        self.embedding_dim = embedding_dim

    def forward(self, timesteps):
        # timesteps: shape (B, T)
        # We'll compute sin/cos frequencies across dim T
        timesteps = timesteps.float()  # ensure float

        B, T = timesteps.shape
        device = timesteps.device

        half_dim = self.embedding_dim // 2
        # typical log space frequencies for sinusoidal encoding
        exponent = -torch.arange(half_dim, dtype=torch.float, device=device) * (
            torch.log(torch.tensor(10000.0)) / half_dim
        )
        # Expand timesteps to (B, T, 1) then multiply
        freqs = timesteps.unsqueeze(-1) * exponent.exp()  # (B, T, half_dim)

        sin = torch.sin(freqs)
        cos = torch.cos(freqs)
        enc = torch.cat([sin, cos], dim=-1)  # (B, T, w)

        return enc


class CategorySpecificLinear(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim):
        super().__init__()
        self.num_categories = num_categories
        # For each category, we have separate weights and biases.
        self.W = nn.Parameter(0.02 * torch.randn(num_categories, input_dim, hidden_dim))
        self.b = nn.Parameter(torch.zeros(num_categories, hidden_dim))

    def forward(self, x, cat_ids):
        selected_W = self.W[cat_ids]
        selected_b = self.b[cat_ids]
        # import ipdb; ipdb.set_trace()
        return torch.bmm(x, selected_W) + selected_b.unsqueeze(1)


class CategorySpecificMLP(nn.Module):
    def __init__(self, num_categories, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.num_categories = num_categories
        self.layer1 = CategorySpecificLinear(num_categories, input_dim, hidden_dim)
        self.layer2 = CategorySpecificLinear(num_categories, hidden_dim, output_dim)

    def forward(self, x, cat_ids):
        hidden = F.relu(self.layer1(x, cat_ids))
        return self.layer2(hidden, cat_ids)

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim):
        super().__init__()
        self.layer1 = nn.Linear(input_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        return self.layer2(F.relu(self.layer1(x)))


class ActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size):
        super().__init__()
        self.hidden_size = hidden_size
        self.action_dim = action_dim
        self.layer1 = nn.Linear(action_dim, hidden_size)
        self.layer2 = nn.Linear(2 * hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, action, timesteps):
        """
        action:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = action.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.layer1(action)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then layer2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.layer2(x))

        # 5) Finally W3 => (B, T, w)
        x = self.layer3(x)
        return x

class MultiEmbodimentActionEncoder(nn.Module):
    def __init__(self, action_dim, hidden_size, num_embodiments):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_embodiments = num_embodiments

        # W1: R^{w x d}, W2: R^{w x 2w}, W3: R^{w x w}
        self.W1 = CategorySpecificLinear(num_embodiments, action_dim, hidden_size)  # (d -> w)
        self.W2 = CategorySpecificLinear(num_embodiments, 2 * hidden_size, hidden_size)  # (2w -> w)
        self.W3 = CategorySpecificLinear(num_embodiments, hidden_size, hidden_size)  # (w -> w)
        self.pos_encoding = SinusoidalPositionalEncoding(hidden_size)

    def forward(self, action, timesteps, cat_ids):
        """
        action:   shape (B, T, action_dim)
        timesteps: shape (B,)  -- a single scalar per batch item
        cat_ids:   shape (B,)
        returns:   shape (B, T, hidden_size)
        """
        B, T, _ = action.shape

        # 1) Expand each batch's single scalar time 'tau' across all T steps
        #    so that shape => (B, T)
        #    e.g. if timesteps is (B,), replicate across T
        if timesteps.dim() == 1 and timesteps.shape[0] == B:
            # shape (B,) => (B,T)
            timesteps = timesteps.unsqueeze(1).expand(-1, T)
        else:
            raise ValueError(
                "Expected `timesteps` to have shape (B,) so we can replicate across T."
            )

        # 2) Standard action MLP step for shape => (B, T, w)
        a_emb = self.W1(action, cat_ids)

        # 3) Get the sinusoidal encoding (B, T, w)
        tau_emb = self.pos_encoding(timesteps).to(dtype=a_emb.dtype)

        # 4) Concat along last dim => (B, T, 2w), then W2 => (B, T, w), swish
        x = torch.cat([a_emb, tau_emb], dim=-1)
        x = swish(self.W2(x, cat_ids))

        # 5) Finally W3 => (B, T, w)
        x = self.W3(x, cat_ids)
        return x


@dataclass
class FlowmatchingActionHeadConfig(PretrainedConfig):
    """NOTE: N1.5 uses XEmbFlowmatchingPolicyHeadConfig as action head"""

    add_pos_embed: bool = field(
        default=True, metadata={"help": "Whether to add positional embedding"}
    )
    diffusion_model_cfg: dict = field(
        default=None, metadata={"help": "Diffusion model configuration."}
    )
    input_embedding_dim: int = field(
        default=1536, metadata={"help": "Input embedding channel dimension."}
    )

    hidden_size: int = field(default=1024, metadata={"help": "Input embedding dimension."})
    max_seq_len: int = field(default=1024, metadata={"help": "Maxium Sequence Length"})
    action_dim: int = field(default=None, metadata={"help": "Action dimension."})
    action_horizon: int = field(default=None, metadata={"help": "Action horizon."})
    noise_beta_alpha: float = field(default=1.5, metadata={"help": ""})
    noise_beta_beta: float = field(default=1.0, metadata={"help": ""})
    noise_s: float = field(
        default=0.999, metadata={"help": "Flow matching noise Beta distribution s."}
    )
    num_timestep_buckets: int = field(
        default=1000, metadata={"help": "Number of timestep discretization buckets."}
    )
    num_inference_timesteps: int = field(
        default=None,
        metadata={"help": "Number of inference steps for noise diffusion."},
    )
    max_num_embodiments: int = field(default=32, metadata={"help": "Number of embodiments."})
    tune_projector: bool = field(default=True, metadata={"help": "Whether to tune the projector."})
    tune_diffusion_model: bool = field(
        default=True, metadata={"help": "Whether to tune the diffusion model."}
    )
    load_pretrained_det_decode_layer_path: str = field(
        default=None, metadata={"help": "Path to pretrained detection model."}
    )
    detection_coeff: float = field(default=1.0, metadata={"help": "Detection coefficient."})

    freeze_decode_layer: bool = field(default=False)
    expand_batch: int = field(default=None)
    use_vlln: bool = field(default=True)

    vl_self_attention_cfg: dict = field(default=None)
    num_target_vision_tokens: int = field(
        default=32, metadata={"help": "Number of target vision tokens."}
    )

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)


class FlowmatchingActionHead(nn.Module):
    def __init__(
        self,
        policy_cfg: LightVLAConfig,
    ):
        super().__init__()
        action_head_config = policy_cfg.action_head_config
        self.hidden_size = action_head_config.hidden_size 

        self.repeated_diffusion_steps = policy_cfg.repeated_diffusion_steps

        dit_model_cfg = policy_cfg.dit_config
        self.input_embedding_dim = dit_model_cfg.input_embedding_dim

        dit_model_cfg = asdict(dit_model_cfg)
        self.model = DiT(**dit_model_cfg)
        self.action_dim = policy_cfg.action_dim
        self.chunk_size = policy_cfg.chunk_size
        self.num_inference_timesteps = policy_cfg.num_inference_timesteps

        # self.state_encoder = MLP(
        #     input_dim=policy_cfg.obs_joint_state_dim,
        #     hidden_dim=self.hidden_size,
        #     output_dim=self.input_embedding_dim,
        # )

        self.action_encoder = ActionEncoder(
            action_dim=self.action_dim,
            hidden_size=self.input_embedding_dim,
        )
        model_output_dim = self.model.config.output_dim
        self.action_decoder = MLP(
            input_dim=model_output_dim,
            hidden_dim=self.hidden_size,
            output_dim=self.action_dim,
        )
        self.future_tokens = nn.Embedding(action_head_config.num_target_vision_tokens, self.input_embedding_dim)
        nn.init.normal_(self.future_tokens.weight, mean=0.0, std=0.02)

        self.add_pos_embed = action_head_config.add_pos_embed
        if self.add_pos_embed:
            self.position_embedding = nn.Embedding(action_head_config.max_seq_len, self.input_embedding_dim)
            nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)

        self.beta_dist = Beta(action_head_config.noise_beta_alpha, action_head_config.noise_beta_beta)
        self.num_timestep_buckets = policy_cfg.num_timestep_buckets

        self.noise_s = action_head_config.noise_s

        # task_percent_embed_decode_dim = 1 + config.chunk_size
        self.task_attention = nn.Linear(model_output_dim, 1)
        self.task_percent_head = nn.Sequential(
            nn.Linear(model_output_dim, model_output_dim),
            nn.ReLU(),
            nn.Linear(model_output_dim, 1)
        )

        # =======================================================================
        if policy_cfg.arm_state_feature:
            self.arm_emb_input_proj = nn.Linear(
                policy_cfg.dim_model, self.input_embedding_dim
            )

        if policy_cfg.chassis_state_feature:
            self.chassis_input_proj = MLP(
            input_dim=policy_cfg.chassis_state_feature.shape[0],
            hidden_dim=self.hidden_size,
            output_dim=self.input_embedding_dim,
        )

        if policy_cfg.hand_state_feature:
            self.hand_emb_input_proj = nn.Linear(
                policy_cfg.dim_model, self.input_embedding_dim
            )

    def sample_time(self, batch_size, device, dtype):
        sample = self.beta_dist.sample([batch_size]).to(device, dtype=dtype).clamp(max=self.noise_s)
        return (self.noise_s - sample) / self.noise_s

    def prepare_input(self, batch: dict) -> BatchFeature:
        return BatchFeature(data=batch)


    def forward(self, batch: dict[str, Tensor], encoder_attention_mask=None):
        """
        fused_hidden: shape (B, seq_length, feature_dim)
        action: shape (B, chunk_size, D_action)
        """
        

        fused_hidden = batch['fused_hidden'].repeat(self.repeated_diffusion_steps, 1, 1)
        action = batch['action'].repeat(self.repeated_diffusion_steps, 1, 1)
        chassis_state = batch["observation.chassis_state"].repeat(self.repeated_diffusion_steps, 1, 1)
        pred_hand_embedding = batch['pred_hand_embedding'].repeat(self.repeated_diffusion_steps, 1, 1)
        pred_arm_embedding = batch['pred_arm_embedding'].repeat(self.repeated_diffusion_steps, 1, 1)

        device = fused_hidden.device

        # Embed noised action trajectory.
        noise = torch.randn(action.shape, device=device, dtype=action.dtype)
        t = self.sample_time(action.shape[0], device=device, dtype=action.dtype)
        t = t[:, None, None]  # shape (B,1,1) for broadcast

        noisy_trajectory = (1 - t) * noise + t * action
        target_velocity = action - noise

        # Convert (continuous) t -> discrete if needed
        t_discretized = (t[:, 0, 0] * self.num_timestep_buckets).long()
        action_features = self.action_encoder(noisy_trajectory, t_discretized)

        # Maybe add position embedding.
        if self.add_pos_embed:
            pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
            pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
            action_features = action_features + pos_embs

        
        arm_state_features = self.arm_emb_input_proj(pred_arm_embedding.detach()) # (b, 1, 64) -> (b, 1, 768)
        hand_state_features = self.hand_emb_input_proj(pred_hand_embedding.detach()) # (b, 1, 64) -> (b, 1, 768)
        chassis_state_features = self.chassis_input_proj(chassis_state)

        # state and action embedding along sequence dimension.
        future_tokens = self.future_tokens.weight.unsqueeze(0).expand(fused_hidden.shape[0], -1, -1)
        sa_embs = torch.cat((arm_state_features, hand_state_features, 
                                 chassis_state_features, future_tokens, action_features), dim=1)  # [b, 1+1+1+1+100, 768]

        # Join VLM features with state and action embedding along sequence dimension.
        model_output = self.model(
            hidden_states=sa_embs,
            encoder_hidden_states=fused_hidden,
            encoder_attention_mask=encoder_attention_mask,
            timestep=t_discretized,
            return_all_hidden_states=False,  # NOTE (YL): not using flare now
        ) # [16*8, 49, 1024]
        pred = self.action_decoder(model_output)
        # Slice out only the action portion of pred
        pred_action = pred[:, -action.shape[1] :]

        # predict the task completion percent
        pred_cond = {}

        # weight pooling
        attn_weights = torch.softmax(self.task_attention(model_output), dim=1)  # [B, seq_len, 1]
        pooled = (model_output * attn_weights).sum(dim=1)  # [B, token_dim]
        pred_cond['task_percent'] = self.task_percent_head(pooled.detach()) # (b, 1)

        return pred_action, target_velocity, pred_cond

    @torch.no_grad()
    def predict_action(self, batch: dict[str, Tensor]) -> Tensor:
        # Set initial action as the sampled noise.
        fused_hidden = batch['fused_hidden']
        chassis_state = batch["observation.chassis_state"]
        pred_hand_embedding = batch['pred_hand_embedding']
        pred_arm_embedding = batch['pred_arm_embedding']

        batch_size = fused_hidden.shape[0]
        device = fused_hidden.device
        action = torch.randn( # yes, here make sure action_horizon align with data loader? or share from clinet?
            size=(batch_size, self.chunk_size, self.action_dim),
            dtype=fused_hidden.dtype,
            device=device,
        )

        num_steps = self.num_inference_timesteps
        dt = 1.0 / num_steps
        
        arm_state_features = self.arm_emb_input_proj(pred_arm_embedding.detach()) # (b, 1, 64) -> (b, 1, 768)
        hand_state_features = self.hand_emb_input_proj(pred_hand_embedding.detach()) # (b, 1, 64) -> (b, 1, 768)
        chassis_state_features = self.chassis_input_proj(chassis_state)

        # Run denoising steps.
        for t in range(num_steps):
            t_cont = t / float(num_steps)  # e.g. goes 0, 1/N, 2/N, ...
            t_discretized = int(t_cont * self.num_timestep_buckets)

            # Embed noised action trajectory.
            timesteps_tensor = torch.full(
                size=(batch_size,), fill_value=t_discretized, device=device
            )
            action_features = self.action_encoder(action, timesteps_tensor)
            # Maybe add position embedding.
            if self.add_pos_embed:
                pos_ids = torch.arange(action_features.shape[1], dtype=torch.long, device=device)
                pos_embs = self.position_embedding(pos_ids).unsqueeze(0)
                action_features = action_features + pos_embs

            # Join vision, language, state and action embedding along sequence dimension.
            future_tokens = self.future_tokens.weight.unsqueeze(0).expand(fused_hidden.shape[0], -1, -1)
            sa_embs = torch.cat((arm_state_features, hand_state_features, 
                                 chassis_state_features, future_tokens, action_features), dim=1)  # [b, 1+1+1+1+100, 768]


            # Run model forward.
            model_output = self.model(
                hidden_states=sa_embs,
                encoder_hidden_states=fused_hidden,
                timestep=timesteps_tensor,
            )
            pred = self.action_decoder(model_output)
            pred_velocity = pred[:, -self.chunk_size :]

            # predict the task completion percent
            pred_cond = {}

            # weight pooling
            attn_weights = torch.softmax(self.task_attention(model_output), dim=1)  # [B, seq_len, 1]
            pooled = (model_output * attn_weights).sum(dim=1)  # [B, token_dim]
            pred_cond['task_percent'] = self.task_percent_head(pooled.detach()) # (b, 1)

            # Update action using euler integration.
            action = action + dt * pred_velocity
        return action, pred_cond

    @property
    def device(self):
        return next(iter(self.parameters())).device

    @property
    def dtype(self):
        return next(iter(self.parameters())).dtype


