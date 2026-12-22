"""
JEPA World Model from Scratch

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - init_env_state
import torch

def init_env_state(room_size: int = 8, seed: int | None = None) -> torch.Tensor:
    # TODO: Initialize a random agent position state inside a square 2D room
    if room_size < 1:
        raise ValueError(f"room_size must be >= 1, got {room_size}")
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)
    else:
        generator = torch.default_generator     # the global CPU RNG, never None
    pos = torch.randint(0, room_size, (2,), generator=generator)
    return pos.to(torch.float32)

# Step 2 - apply_action
_ACTION_DELTAS = torch.tensor([
        [ 0.0, -1.0], # 0: up
        [ 0.0,  1.0], # 1: down
        [-1.0,  0.0], # 2: left
        [ 1.0,  0.0]  # 3: right
    ])
    
def apply_action(state: torch.Tensor, action: int, room_size: int = 8) -> torch.Tensor:
    action = int(action)
    if action not in (0, 1, 2, 3):
        raise ValueError(f"action must be in {{0, 1, 2, 3}}, got {action}")
    if room_size <  1:
        raise ValueError(f"room_size must be >= 1, got {room_size}")
    
    delta = _ACTION_DELTAS[action].to(dtype=state.dtype, device=state.device)
    next_state = state + delta
    return next_state.clamp(0, room_size - 1)

# Step 3 - render_observation
def render_observation(state: torch.Tensor, room_size: int = 8) -> torch.Tensor:
    # Render a (1, room_size, room_size) float32 obs with agent pixel 1.0...
    x, y =  int(state[0]), int(state[1]) 
    obs = torch.zeros(1, room_size, room_size, dtype=torch.float32, device=state.device)
    obs[0, y, x] = 1.0
    return obs

# Step 4 - env_reset
def env_reset(room_size: int = 8, seed: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    # Reset the environment by sampling a new state and its observation.
    state = init_env_state(room_size=room_size, seed=seed).float()
    observation = render_observation(state, room_size=room_size)
    return state, observation

# Step 5 - env_step
def env_step(state: torch.Tensor, action: int, room_size: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    # Advance the env by one action; return (next_state, next_observation).
    next_state = apply_action(state, action, room_size=room_size)
    next_observation = render_observation(next_state, room_size=room_size)
    return next_state, next_observation

# Step 6 - collect_random_transitions
def collect_random_transitions(num_transitions: int, room_size: int = 8, seed: int = 0) -> dict:
    # collect a dataset of (obs, action, next_obs, state, next_state) transitions...
    if num_transitions < 0:
        raise ValueError(f"num_transitions must be >= 0, got {num_transitions}")
    N, H, W = num_transitions, room_size, room_size
    gen = torch.Generator().manual_seed(seed)

    observations = torch.zeros(N, 1, H, W, dtype=torch.float32)
    actions = torch.zeros(N, dtype=torch.long)
    next_observations = torch.zeros(N, 1, H, W, dtype=torch.float32)
    states = torch.zeros(N, 2, dtype=torch.float32)
    next_states = torch.zeros(N, 2, dtype=torch.float32)

    state, obs = env_reset(room_size=room_size, seed=seed)[:2]

    for i in range(N):
        action = int(torch.randint(0, 4, (1,), generator=gen))
        next_state, next_obs = env_step(state, action, room_size=room_size)[:2]

        observations[i] = torch.as_tensor(obs, dtype=torch.float32).reshape(1, H, W)
        actions[i] = action
        next_observations[i] = torch.as_tensor(next_obs, dtype=torch.float32).reshape(1, H, W)
        states[i] = torch.as_tensor(state, dtype=torch.float32).reshape(2)
        next_states[i] = torch.as_tensor(next_state, dtype=torch.float32).reshape(2)

        state, obs = next_state, next_obs   # continue the random walk

    return {
        "observations": observations,           # (N, 1, H, W)
        "actions": actions,                     # (N,)
        "next_observations": next_observations, # (N, 1, H, W)
        "states": states,                       # (N, 2)
        "next_states": next_states,             # (N, 2)
    }

# Step 7 - build_transition_dataset
def build_transition_dataset(num_transitions: int = 512, room_size: int = 8, seed: int = 0) -> dict:
    # Build a JEPA training-ready transition dataset by collecting random transitions...
    data = collect_random_transitions(num_transitions, room_size=room_size, seed=seed)
    keys = ("observations", "actions", "next_observations", "states", "next_states")
    return {k: data[k] for k in keys}

# Step 8 - init_encoder_params
def init_encoder_params(obs_channels: int = 1, room_size: int = 8, latent_dim: int = 32, seed: int = 0) -> dict:
    # Initialize parameters of a small CNN encoder that maps pixel observations to latent embeddings.
    torch.manual_seed(seed)

    c1, c2, k = 16, 32, 3

    # Spatial size after each conv: out = floor((n + 2p - k) / s) + 1
    h1 = (room_size + 2 - k) + 1 # = room_size 
    h2 = (h1 + 2 - k) // 2 + 1 # = ceil(room_size / 2)
    flat_dim = c2 * h2 * h2

    def weight(*shape):
        return (0.1 * torch.randn(*shape)).requires_grad_()
    def bias(n):
        return torch.zeros(n, requires_grad=True)

    return {
        "conv1_w": weight(c1, obs_channels, k, k), # (out, in, kH, kW)
        "conv1_b": bias(c1), 
        "conv2_w": weight(c2, c1, k, k),
        "conv2_b": bias(c2),
        "fc_w":    weight(latent_dim, flat_dim), # (out, in) 
        "fc_b":    bias(latent_dim) 
    }

# Step 9 - encoder_forward
import torch.nn.functional as F

def encoder_forward(obs: torch.Tensor, encoder_params: dict) -> torch.Tensor:
    # Run a small two-layer CNN that maps pixel observations to latent embeddings.
    p = encoder_params
    x = F.relu(F.conv2d(obs, p["conv1_w"],p["conv1_b"], stride=1, padding=1)) # (B, 16, H, W)
    x = F.relu(F.conv2d(x, p["conv2_w"], p["conv2_b"], stride=2, padding=1))  # (B, 32, H/2, W/2)
    x = x.flatten(start_dim=1)
    return F.linear(x, p["fc_w"], p["fc_b"])

# Step 10 - init_target_encoder
def init_target_encoder(encoder_params: dict) -> dict:
    # Create the EMA target encoder by deep-copying the online encoder params.
    return {name: t.detach().clone() for name, t in encoder_params.items()}

# Step 11 - ema_update
def ema_update(target_params: dict, encoder_params: dict, tau: float = 0.99) -> dict:
    # Refresh target encoder params via EMA of the online encoder.
    if not 0.0 <= tau <= 1.0:
        raise ValueError(f"tau must be in [0, 1], got {tau}")
    if target_params.keys() != encoder_params.keys():
        raise ValueError(f"key mismatch: {set(target_params) ^ set(encoder_params)}")
    
    with torch.no_grad():
        return {
            k: tau * target_params[k] + (1.0 - tau) * encoder_params[k]
            for k in target_params
        }

# Step 12 - encode_batch
def encode_batch(obs: torch.Tensor, encoder_params: dict) -> torch.Tensor:
    """(B, C, H, W) observations -> (B, latent_dim) embeddings via the shared encoder."""
    if obs.dim() != 4:
        raise ValueError(f"obs must have shape (B, C, H, W), got {tuple(obs.shape)}")
    return encoder_forward(obs, encoder_params)

# Step 13 - init_predictor_params
def init_predictor_params(latent_dim: int = 32, action_dim: int = 4, hidden_dim: int = 64, seed: int = 0) -> dict:
    # Initialize and return a dict of MLP predictor parameters.
    torch.manual_seed(seed)
    w = lambda *s: (torch.randn(*s) * 0.02).requires_grad_(True)
    b = lambda n: torch.zeros(n, requires_grad = True)
    return {
        "action_embed_w": w(action_dim, latent_dim), 
        "fc1_w": w(hidden_dim, 2 * latent_dim), 
        "fc1_b": b(hidden_dim),
        "fc2_w": w(latent_dim, hidden_dim),
        "fc2_b": b(latent_dim)
    }

# Step 14 - embed_action
def embed_action(actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    # Embed discrete actions into continuous vectors via a learned action embedding table.
    W = predictor_params["action_embed_w"] # (action_dim, embed_dim)
    return W[actions] # (B, embed_dim)

# Step 15 - predictor_forward
def predictor_forward(embeddings: torch.Tensor, actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    # Implement predictor_forward, the forward pass of the action-conditioned dynamics predictor.
    p = predictor_params 
    a = embed_action(actions, p) # (B, latent_dim)
    x = torch.cat([embeddings, a], dim=-1) # (B, 2*latent_dim)
    h = F.relu(F.linear(x, p["fc1_w"], p["fc1_b"])) # (B, hidden_dim)
    return F.linear(h, p["fc2_w"], p["fc2_b"]) # (B, latent_dim)

# Step 16 - predict_next_embedding
def predict_next_embedding(embeddings: torch.Tensor, actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    # Predict the next latent embedding given current embeddings and actions...
    return predictor_forward(embeddings, actions.long(), predictor_params)

# Step 17 - prediction_loss
def prediction_loss(predicted: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    # Compute the JEPA prediction loss as mean squared error...
    return F.mse_loss(predicted, target.detach(), reduction="mean")

# Step 18 - variance_loss
def variance_loss(embeddings: torch.Tensor, gamma: float = 1.0, eps: float = 1e-4) -> torch.Tensor:
    # Compute VICReg variance hinge loss encouraging each dim std >= gamma.
    std = torch.sqrt(embeddings.var(dim=0, unbiased=True) + eps) # (D, )
    return F.relu(gamma - std).mean()

# Step 19 - covariance_loss
def covariance_loss(embeddings: torch.Tensor) -> torch.Tensor:
    # Implement `covariance_loss` to compute the VICReg covariance regularization from embeddings.
    B, D = embeddings.shape
    z = embeddings - embeddings.mean(dim=0) # center each dimension
    cov = (z.T @ z) / (B - 1) # (D, D), unbiased 
    off_diag_sq = cov.pow(2).sum() - torch.diagonal(cov).pow(2).sum()
    return off_diag_sq / D

# Step 20 - vicreg_regularizer
def vicreg_regularizer(embeddings: torch.Tensor, var_weight: float = 1.0, cov_weight: float = 0.04, gamma: float = 1.0) -> torch.Tensor:
    # Combine variance and covariance terms into the VICReg regularizer...
    return (var_weight * variance_loss(embeddings, gamma=gamma) +
            cov_weight * covariance_loss(embeddings))

# Step 21 - jepa_loss
def jepa_loss(predicted: torch.Tensor, target: torch.Tensor, online_embeddings: torch.Tensor, pred_weight: float = 1.0, var_weight: float = 1.0, cov_weight: float = 0.04) -> torch.Tensor:
    # Compose the full JEPA objective from prediction and VICReg terms...
    pred = prediction_loss(predicted, target)
    reg = vicreg_regularizer(online_embeddings, var_weight=var_weight, cov_weight=cov_weight)
    return pred_weight * pred + reg

# Step 22 - collapse_metric
def collapse_metric(embeddings: torch.Tensor) -> torch.Tensor:
    # Measure collapse as the mean of per-dimension batch stds
    return torch.std(embeddings, dim=0).mean()

# Step 23 - jepa_training_step
def jepa_training_step(batch: dict, encoder_params: dict, target_params: dict, predictor_params: dict, lr: float = 1e-3, tau: float = 0.99) -> tuple[dict, dict, dict, float, float]:
    # Perform one full JEPA gradient update on a batch of transitions
    obs = batch["observations"]
    actions = batch["actions"]
    next_obs = batch["next_observations"]

    # Forward pass
    z = encode_batch(obs, encoder_params) # online, (B, D)
    with torch.no_grad():
        z_target = encode_batch(next_obs, target_params)
    z_pred = predict_next_embedding(z, actions, predictor_params)

    loss = jepa_loss(z_pred, z_target, z)

    # Gradients w.r.t. online encoder + predictor only
    enc_keys, pred_keys = list(encoder_params), list(predictor_params)
    params = [encoder_params[k] for k in enc_keys] + [predictor_params[k] for k in pred_keys]
    grads = torch.autograd.grad(loss, params, allow_unused=True)

    # SGD: build fresh leaf tensors, don't mutate the inputs
    def sgd(p, g):
        with torch.no_grad():
            new = p - lr * g if g is not None else p.clone()
        return new.requires_grad_(True)
    
    n_enc = len(enc_keys)
    new_encoder = {k: sgd(p, g) for k, p, g in zip(enc_keys, params[:n_enc], grads[:n_enc])}
    new_predictor = {k: sgd(p, g) for k, p, g in zip(pred_keys, params[n_enc:], grads[n_enc:])}

    # EMA update of the target from the *updated* online encoder
    with torch.no_grad():
        new_target = ema_update(target_params, new_encoder, tau=tau)

    # Diagnostics as Python floats
    loss_value = loss.item()
    collapse_value = collapse_metric(z.detach()).item()

    return new_encoder, new_target, new_predictor, loss_value, collapse_value

# Step 24 - train_jepa
def train_jepa(dataset: dict, encoder_params: dict, target_params: dict, predictor_params: dict, num_steps: int = 50, batch_size: int = 32, lr: float = 1e-3, tau: float = 0.99, seed: int = 0) -> tuple[dict, dict, dict, list]:
    # Train JEPA for num_steps with collapse monitoring, return params + history
    obs = dataset["observations"]
    actions = dataset["actions"]
    next_obs = dataset["next_observations"]
    N = obs.shape[0]
    assert actions.shape[0] == N and next_obs.shape[0] == N, "dataset fields must have the same length"
    assert batch_size >= 2, "VICReg statistics need at least 2 samples per batch"

    gen = torch.Generator().manual_seed(seed)   
    history = []

    for _ in range(num_steps):
        idx = torch.randint(0, N, (batch_size,), generator=gen).to(obs.device)
        batch = {
            "observations": obs[idx],
            "actions": actions[idx],
            "next_observations": next_obs[idx],
        }

        encoder_params, target_params, predictor_params, loss_value, collapse_value = \
            jepa_training_step(batch, encoder_params, target_params, predictor_params, lr=lr, tau=tau)

        history.append({"loss": loss_value, "collapse": collapse_value})

    return encoder_params, target_params, predictor_params, history

# Step 25 - rollout_latent_dynamics
def rollout_latent_dynamics(initial_embedding: torch.Tensor, actions: torch.Tensor, predictor_params: dict) -> torch.Tensor:
    # Roll out multi-step latent dynamics via the action-conditioned predictor...
    unbatched = initial_embedding.dim() == 1
    
    z = initial_embedding.unsqueeze(0) if unbatched else initial_embedding # (B, D)
    a = actions.unsqueeze(0) if actions.dim() == 1 else actions # (B, T)
    a = a.expand(z.shape[0], -1) # share one action sequence across the batch if needed

    trajectory = [z]
    for t in range(a.shape[1]):
        z = predict_next_embedding(z, a[:, t], predictor_params) # (B, D)
        trajectory.append(z)
    
    trajectory = torch.stack(trajectory, dim=0)
    return trajectory.squeeze(1) if unbatched else trajectory

# Step 26 - multi_step_prediction_error (not yet solved)
# TODO: implement

# Step 27 - init_linear_probe (not yet solved)
# TODO: implement

# Step 28 - train_linear_probe (not yet solved)
# TODO: implement

# Step 29 - probe_state_recovery (not yet solved)
# TODO: implement

# Step 30 - encode_goal (not yet solved)
# TODO: implement

# Step 31 - latent_cost (not yet solved)
# TODO: implement

# Step 32 - sample_action_sequences (not yet solved)
# TODO: implement

# Step 33 - score_action_sequences (not yet solved)
# TODO: implement

# Step 34 - select_best_plan (not yet solved)
# TODO: implement

# Step 35 - mpc_step (not yet solved)
# TODO: implement

# Step 36 - run_mpc_episode (not yet solved)
# TODO: implement

# Step 37 - evaluate_planner (not yet solved)
# TODO: implement

# Step 38 - jepa_world_model_experiment (not yet solved)
# TODO: implement

