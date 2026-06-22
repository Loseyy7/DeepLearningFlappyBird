#!/usr/bin/env python
from __future__ import print_function

import os
import random
import time
from dataclasses import dataclass

# 训练时FLAPPY_HEADLESS设为1，不打开窗口，加快采集速度
# 测试时FLAPPY_HEADLESS设为0，打开窗口，方便观察游戏过程
if "FLAPPY_HEADLESS" not in os.environ:
    os.environ["FLAPPY_HEADLESS"] = "0"
if os.environ.get("FLAPPY_HEADLESS") == "1":
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    os.environ.setdefault("FLAPPY_FPS", "0")

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from game import wrapped_flappy_bird as game


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess_frame(frame):
    frame = cv2.cvtColor(cv2.resize(frame, (80, 80)), cv2.COLOR_BGR2GRAY)
    _, frame = cv2.threshold(frame, 1, 255, cv2.THRESH_BINARY)
    frame = frame.astype(np.float32) / 255.0
    return frame


class FlappyEnv:
    def __init__(self, frame_stack=4):
        self.frame_stack = frame_stack
        self.game_state = None
        self.frames = None
        self.reset()

    def reset(self):
        self.game_state = game.GameState()
        do_nothing = np.zeros(2, dtype=np.float32)
        do_nothing[0] = 1.0
        frame, _, _ = self.game_state.frame_step(do_nothing)
        frame = preprocess_frame(frame)
        self.frames = np.stack([frame] * self.frame_stack, axis=0)
        return self.frames.copy()

    def step(self, action_index):
        a = np.zeros(2, dtype=np.float32)
        a[int(action_index)] = 1.0
        frame, reward, done = self.game_state.frame_step(a)
        frame = preprocess_frame(frame)
        frame = frame.reshape(1, 80, 80)
        self.frames = np.concatenate([frame, self.frames[: self.frame_stack - 1]], axis=0)
        if done:
            obs = self.reset()
        else:
            obs = self.frames.copy()
        return obs, float(reward), bool(done)


class ActorCritic(nn.Module):
    def __init__(self, action_dim=2):
        super(ActorCritic, self).__init__()
        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.fc = nn.Linear(1600, 512)
        self.pi = nn.Linear(512, action_dim)
        self.v = nn.Linear(512, 1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc(x))
        logits = self.pi(x)
        value = self.v(x).squeeze(-1)
        return logits, value


@dataclass
class PPOConfig:
    seed: int = 1
    total_steps: int = 5_000_000
    n_steps: int = 2048
    minibatch_size: int = 256
    update_epochs: int = 4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.01
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    learning_rate: float = 2.5e-4
    save_every_updates: int = 50
    resume: bool = True
    checkpoint_path: str = os.path.join("saved_networks/PPO", "ppo-bird.pt")


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def compute_gae(rewards, dones, values, last_value, gamma, lam):
    advantages = np.zeros_like(rewards, dtype=np.float32)
    last_gae = 0.0
    for t in reversed(range(len(rewards))):
        next_non_terminal = 1.0 - dones[t]
        next_value = last_value if t == len(rewards) - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_value * next_non_terminal - values[t]
        last_gae = delta + gamma * lam * next_non_terminal * last_gae
        advantages[t] = last_gae
    returns = advantages + values
    return advantages, returns


def save_checkpoint(path, model, optimizer, step):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        path,
    )


def load_checkpoint(path, model, optimizer):
    checkpoint = torch.load(path, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    step = int(checkpoint.get("step", 0))
    return step


def train(cfg):
    set_seed(cfg.seed)

    env = FlappyEnv(frame_stack=4)
    model = ActorCritic(action_dim=2).to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=cfg.learning_rate, eps=1e-5)

    obs = env.reset()
    global_step = 0
    update = 0
    last_log_time = time.time()
    ep_return = 0.0
    ep_len = 0
    recent_returns = []

    if cfg.resume and os.path.exists(cfg.checkpoint_path):
        global_step = load_checkpoint(cfg.checkpoint_path, model, optimizer)
        update = global_step // cfg.n_steps

    try:
        while global_step < cfg.total_steps:
            update += 1

            obs_buf = np.zeros((cfg.n_steps, 4, 80, 80), dtype=np.float32)
            actions_buf = np.zeros((cfg.n_steps,), dtype=np.int64)
            logprobs_buf = np.zeros((cfg.n_steps,), dtype=np.float32)
            rewards_buf = np.zeros((cfg.n_steps,), dtype=np.float32)
            dones_buf = np.zeros((cfg.n_steps,), dtype=np.float32)
            values_buf = np.zeros((cfg.n_steps,), dtype=np.float32)

            for t in range(cfg.n_steps):
                global_step += 1
                obs_buf[t] = obs

                obs_t = torch.from_numpy(obs).unsqueeze(0).to(DEVICE)
                with torch.no_grad():
                    logits, value = model(obs_t)
                    dist = torch.distributions.Categorical(logits=logits)
                    action = dist.sample()
                    logprob = dist.log_prob(action)

                action_i = int(action.item())
                next_obs, reward, done = env.step(action_i)

                actions_buf[t] = action_i
                logprobs_buf[t] = float(logprob.item())
                rewards_buf[t] = float(reward)
                dones_buf[t] = 1.0 if done else 0.0
                values_buf[t] = float(value.item())

                ep_return += reward
                ep_len += 1
                if done:
                    recent_returns.append(ep_return)
                    if len(recent_returns) > 50:
                        recent_returns.pop(0)
                    ep_return = 0.0
                    ep_len = 0

                obs = next_obs

                if global_step >= cfg.total_steps:
                    break

            with torch.no_grad():
                obs_t = torch.from_numpy(obs).unsqueeze(0).to(DEVICE)
                _, last_value_t = model(obs_t)
                last_value = float(last_value_t.item())

            advantages, returns = compute_gae(
                rewards_buf,
                dones_buf,
                values_buf,
                last_value,
                cfg.gamma,
                cfg.gae_lambda,
            )
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            b_obs = torch.from_numpy(obs_buf).to(DEVICE)
            b_actions = torch.from_numpy(actions_buf).to(DEVICE)
            b_logprobs = torch.from_numpy(logprobs_buf).to(DEVICE)
            b_adv = torch.from_numpy(advantages).to(DEVICE)
            b_returns = torch.from_numpy(returns).to(DEVICE)
            b_values = torch.from_numpy(values_buf).to(DEVICE)

            batch_size = len(obs_buf)
            indices = np.arange(batch_size)

            for _ in range(cfg.update_epochs):
                np.random.shuffle(indices)
                for start in range(0, batch_size, cfg.minibatch_size):
                    end = start + cfg.minibatch_size
                    mb_idx = indices[start:end]

                    logits, value = model(b_obs[mb_idx])
                    dist = torch.distributions.Categorical(logits=logits)
                    new_logprob = dist.log_prob(b_actions[mb_idx])
                    entropy = dist.entropy().mean()

                    log_ratio = new_logprob - b_logprobs[mb_idx]
                    ratio = log_ratio.exp()

                    mb_adv = b_adv[mb_idx]
                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
                    pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                    v_pred = value
                    v_loss = 0.5 * ((b_returns[mb_idx] - v_pred) ** 2).mean()

                    loss = pg_loss - cfg.ent_coef * entropy + cfg.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

            if cfg.save_every_updates > 0 and update % cfg.save_every_updates == 0:
                save_checkpoint(cfg.checkpoint_path, model, optimizer, global_step)

            now = time.time()
            if now - last_log_time >= 5.0:
                avg_return = float(np.mean(recent_returns)) if recent_returns else 0.0
                print(
                    "UPDATE",
                    update,
                    "/ STEP",
                    global_step,
                    "/ AVG_RETURN(50ep)",
                    avg_return,
                    "/ DEVICE",
                    str(DEVICE),
                )
                last_log_time = now
    except KeyboardInterrupt:
        save_checkpoint(cfg.checkpoint_path, model, optimizer, global_step)
        print("INTERRUPTED / STEP", global_step, "/ SAVED", cfg.checkpoint_path)


def main():
    cfg = PPOConfig()
    train(cfg)


if __name__ == "__main__":
    main()
