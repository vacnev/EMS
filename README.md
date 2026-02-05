### About

This repository explores the application of Safe Reinforcement Learning (SafeRL) to the control of energy management in smart grids. Unlike classical RL, SafeRL explicitly addresses safety constraints during both training and deployment, which is critical in safety-critical applications like energy systems.
The goal is to learn a policy that not only maximizes rewards (e.g., cost savings) but also respects system constraints at all times.
In particular we employ the PPO-Lagrangian algorithm. This algorithm extends Proximal Policy Optimization (PPO) by incorporating Lagrange multipliers into the learning objective to dynamically adjust the trade-off between performance and constraint satisfaction.
We use the [FSRL](https://github.com/liuzuxin/FSRL) (Fast Safe Reinforcement Learning) library to implement and train the PPO-Lagrangian agent and the [CommonPower](https://github.com/TUMcps/commonpower) EMS simulator.

### Usage

For installation, please follow the [CommonPower](https://github.com/TUMcps/commonpower) tutorials. We provide scripts for training, deployment, and visualization of safe RL agentic EMS. All provided functionality is summarized in a compact Jupyter notebook tutorial including plots with exemplary controller behavior [SafeRL_tutorial](commonpower/finetuning/SafeRL_tutorial.ipynb).

### Results

This work was done during my stay at Technical University of Munich. We managed to employ safe RL techniques to train a controller that is robust to forecast noise and achieves significantly higher cost savings compared to a precise Model Predictive Control baseline while respecting the network and user defined constraints. You can check our results as we presented them in our [Poster](poster.pdf).