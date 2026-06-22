#!/usr/bin/env python
# 这个代码没测试过
from __future__ import print_function

import os
import random
from collections import deque

import numpy as np
import cv2
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim

from game import wrapped_flappy_bird as game

GAME = "bird"
ACTIONS = 2
GAMMA = 0.99
OBSERVE = 10000.0
EXPLORE = 2000000.0
FINAL_EPSILON = 0.0001
INITIAL_EPSILON = 0.1
REPLAY_MEMORY = 50000
BATCH = 32
FRAME_PER_ACTION = 1
LOAD_PRETRAINED = False
MODEL_PATH = os.path.join("saved_networks", "bird-dqn.pth")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        self.conv1 = nn.Conv2d(4, 32, kernel_size=8, stride=4, padding=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=4, stride=2, padding=1)
        self.conv3 = nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1)
        self.fc1 = nn.Linear(1600, 512)
        self.fc2 = nn.Linear(512, ACTIONS)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = F.max_pool2d(x, 2)
        x = F.relu(self.conv2(x))
        x = F.relu(self.conv3(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        return self.fc2(x)


def _preprocess_frame(frame):
    frame = cv2.cvtColor(cv2.resize(frame, (80, 80)), cv2.COLOR_BGR2GRAY)
    _, frame = cv2.threshold(frame, 1, 255, cv2.THRESH_BINARY)
    return frame.astype(np.float32) / 255.0


def _stack_frames(frame):
    s = np.stack((frame, frame, frame, frame), axis=0)
    return s.astype(np.float32)


def _ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def _load_checkpoint_if_needed(model, optimizer):
    if not LOAD_PRETRAINED:
        return
    if not os.path.exists(MODEL_PATH):
        return
    checkpoint = torch.load(MODEL_PATH, map_location=DEVICE)
    model.load_state_dict(checkpoint["model_state_dict"])
    if "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])


def _save_checkpoint(model, optimizer):
    _ensure_dir(os.path.dirname(MODEL_PATH))
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
        },
        MODEL_PATH,
    )


def trainNetwork(model, optimizer):
    criterion = nn.MSELoss()
    game_state = game.GameState()
    replay = deque(maxlen=REPLAY_MEMORY)

    do_nothing = np.zeros(ACTIONS, dtype=np.float32)
    do_nothing[0] = 1.0
    x_t, _, _ = game_state.frame_step(do_nothing)
    x_t = _preprocess_frame(x_t)
    s_t = _stack_frames(x_t)

    _load_checkpoint_if_needed(model, optimizer)

    epsilon = float(INITIAL_EPSILON)
    t = 0
    while "flappy bird" != "angry bird":
        if t % FRAME_PER_ACTION == 0:
            if random.random() <= epsilon:
                action_index = random.randrange(ACTIONS)
            else:
                with torch.no_grad():
                    state_tensor = torch.from_numpy(s_t).unsqueeze(0).to(DEVICE)
                    q_values = model(state_tensor)
                    action_index = int(torch.argmax(q_values, dim=1).item())
        else:
            action_index = 0

        a_t = np.zeros([ACTIONS], dtype=np.float32)
        a_t[action_index] = 1.0

        if epsilon > FINAL_EPSILON and t > OBSERVE:
            epsilon -= (INITIAL_EPSILON - FINAL_EPSILON) / EXPLORE
            if epsilon < FINAL_EPSILON:
                epsilon = FINAL_EPSILON

        x_t1_colored, r_t, terminal = game_state.frame_step(a_t)
        x_t1 = _preprocess_frame(x_t1_colored)
        x_t1 = np.reshape(x_t1, (1, 80, 80)).astype(np.float32)
        s_t1 = np.concatenate([x_t1, s_t[:3, :, :]], axis=0)

        replay.append((s_t, a_t, float(r_t), s_t1, bool(terminal)))

        if t > OBSERVE and len(replay) >= BATCH:
            minibatch = random.sample(replay, BATCH)

            s_j_batch = np.stack([d[0] for d in minibatch]).astype(np.float32)
            a_batch = np.stack([d[1] for d in minibatch]).astype(np.float32)
            r_batch = np.array([d[2] for d in minibatch], dtype=np.float32)
            s_j1_batch = np.stack([d[3] for d in minibatch]).astype(np.float32)
            terminal_batch = np.array([d[4] for d in minibatch], dtype=np.float32)

            s_j_tensor = torch.from_numpy(s_j_batch).to(DEVICE)
            a_tensor = torch.from_numpy(a_batch).to(DEVICE)
            r_tensor = torch.from_numpy(r_batch).to(DEVICE)
            s_j1_tensor = torch.from_numpy(s_j1_batch).to(DEVICE)
            terminal_tensor = torch.from_numpy(terminal_batch).to(DEVICE)

            q_values = model(s_j_tensor)
            q_action = torch.sum(q_values * a_tensor, dim=1)

            with torch.no_grad():
                q_next = model(s_j1_tensor)
                max_q_next = torch.max(q_next, dim=1)[0]
                y = r_tensor + GAMMA * max_q_next * (1.0 - terminal_tensor)

            loss = criterion(q_action, y)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        s_t = s_t1
        t += 1

        if t % 10000 == 0:
            _save_checkpoint(model, optimizer)

        state = "train"
        if t <= OBSERVE:
            state = "observe"
        elif t <= OBSERVE + EXPLORE:
            state = "explore"

        print(
            "TIMESTEP",
            t,
            "/ STATE",
            state,
            "/ EPSILON",
            epsilon,
            "/ ACTION",
            action_index,
            "/ REWARD",
            r_t,
        )

def playGame():
    model = DQN().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=1e-6)
    trainNetwork(model, optimizer)

def main():
    playGame()

if __name__ == "__main__":
    main()
