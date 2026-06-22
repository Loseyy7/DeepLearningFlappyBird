## 📖 项目简介

本项目是对经典开源项目 [DeepLearningFlappyBird](https://github.com/yenchenlin1994/DeepLearningFlappyBird) 的PyTorch实现重构，将原有的TensorFlow框架迁移至PyTorch，并采用 **CNN+PPO（Proximal Policy Optimization）** 算法训练智能体玩Flappy Bird游戏。

PPO算法作为基于Actor-Critic架构的策略优化算法，相比原始DQN方法，具有训练稳定性更好、样本效率更高的特点

另外还支持中断后继续开始训练
