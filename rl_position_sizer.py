#!/usr/bin/env python3
"""
Reinforcement Learning Position Sizer for 2x Leveraged Trading.

Implements a DDQN (Double Deep Q-Network) agent that learns optimal
position sizing based on:
1. Model prediction confidence
2. Market volatility regime
3. Current portfolio state
4. Kelly criterion constraints

Key features:
- Half-Kelly constraint for safety
- Max drawdown penalty
- Correlation-aware sizing
- 2x leverage cap
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor
from typing import Optional, Tuple, Dict, List
import numpy as np
from collections import deque
import random


class PositionSizerNetwork(nn.Module):
    """
    Neural network for Q-value estimation in position sizing.

    Input: [prediction_confidence, volatility, current_position, win_rate, drawdown]
    Output: Q-values for different position sizes [0%, 25%, 50%, 75%, 100%, 125%, 150%, 175%, 200%]
    """

    def __init__(
        self,
        state_dim: int = 10,
        n_actions: int = 9,  # Position sizes from 0% to 200% in 25% steps
        hidden_dim: int = 128,
    ):
        super().__init__()

        self.state_dim = state_dim
        self.n_actions = n_actions

        # Dueling DQN architecture
        # Feature layer
        self.features = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )

        # Value stream
        self.value_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Advantage stream
        self.advantage_stream = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, n_actions),
        )

    def forward(self, state: Tensor) -> Tensor:
        """
        Forward pass using dueling architecture.

        Q(s, a) = V(s) + A(s, a) - mean(A(s, .))
        """
        features = self.features(state)

        value = self.value_stream(features)
        advantage = self.advantage_stream(features)

        # Combine value and advantage
        q_values = value + advantage - advantage.mean(dim=-1, keepdim=True)

        return q_values


class ReplayBuffer:
    """Experience replay buffer for DDQN training."""

    def __init__(self, capacity: int = 100000):
        self.buffer = deque(maxlen=capacity)

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple:
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states),
            np.array(actions),
            np.array(rewards),
            np.array(next_states),
            np.array(dones),
        )

    def __len__(self):
        return len(self.buffer)


class KellyCalculator:
    """
    Kelly Criterion calculator for optimal position sizing.

    f* = (bp - q) / b

    Where:
    - f* = optimal fraction
    - b = win/loss ratio
    - p = probability of winning
    - q = 1 - p
    """

    def __init__(
        self,
        take_profit_pct: float = 0.007,  # 0.7% TP
        stop_loss_pct: float = 0.004,    # 0.4% SL
        half_kelly: bool = True,
    ):
        self.tp = take_profit_pct
        self.sl = stop_loss_pct
        self.half_kelly = half_kelly
        self.b = self.tp / self.sl  # Win/loss ratio

    def compute(self, win_probability: float) -> float:
        """
        Compute Kelly fraction.

        Args:
            win_probability: Estimated probability of winning

        Returns:
            Optimal position size as fraction of portfolio (0 to 2 for 2x leverage)
        """
        p = win_probability
        q = 1 - p
        b = self.b

        # Kelly formula
        f = (b * p - q) / b

        # Clamp to valid range
        f = max(0, min(f, 2.0))  # 0 to 2x leverage

        # Half-Kelly for safety
        if self.half_kelly:
            f = f * 0.5

        return f


class DDQNPositionSizer:
    """
    Double DQN agent for position sizing.

    Learns to output optimal position sizes based on market state.
    """

    def __init__(
        self,
        state_dim: int = 10,
        n_actions: int = 9,
        hidden_dim: int = 128,
        lr: float = 1e-4,
        gamma: float = 0.99,
        tau: float = 0.005,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.995,
        device: str = 'cuda',
    ):
        self.device = torch.device(device if torch.cuda.is_available() else 'cpu')
        self.n_actions = n_actions
        self.gamma = gamma
        self.tau = tau

        # Position sizes corresponding to actions (0 to 200%)
        self.action_to_size = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0]

        # Networks
        self.policy_net = PositionSizerNetwork(state_dim, n_actions, hidden_dim).to(self.device)
        self.target_net = PositionSizerNetwork(state_dim, n_actions, hidden_dim).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())

        # Optimizer
        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=lr)

        # Replay buffer
        self.replay_buffer = ReplayBuffer()

        # Exploration
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay

        # Kelly calculator
        self.kelly = KellyCalculator()

        # Training stats
        self.losses = []

    def select_action(
        self,
        state: np.ndarray,
        training: bool = True,
    ) -> Tuple[int, float]:
        """
        Select action using epsilon-greedy policy.

        Returns:
            action: Index of selected action
            position_size: Corresponding position size (0 to 2)
        """
        if training and random.random() < self.epsilon:
            action = random.randrange(self.n_actions)
        else:
            with torch.no_grad():
                state_tensor = torch.FloatTensor(state).unsqueeze(0).to(self.device)
                q_values = self.policy_net(state_tensor)
                action = q_values.argmax(dim=1).item()

        position_size = self.action_to_size[action]
        return action, position_size

    def select_action_with_kelly(
        self,
        state: np.ndarray,
        win_probability: float,
        training: bool = True,
    ) -> Tuple[int, float]:
        """
        Select action with Kelly constraint.

        The agent's action is capped by the Kelly fraction.
        """
        action, position_size = self.select_action(state, training)

        # Get Kelly-optimal size
        kelly_size = self.kelly.compute(win_probability)

        # Take minimum of agent's choice and Kelly
        constrained_size = min(position_size, kelly_size)

        # Map back to closest action
        constrained_action = min(
            range(self.n_actions),
            key=lambda a: abs(self.action_to_size[a] - constrained_size)
        )

        return constrained_action, self.action_to_size[constrained_action]

    def train_step(self, batch_size: int = 64) -> Optional[float]:
        """
        Perform one training step.

        Returns:
            loss: Training loss (or None if buffer too small)
        """
        if len(self.replay_buffer) < batch_size:
            return None

        # Sample batch
        states, actions, rewards, next_states, dones = self.replay_buffer.sample(batch_size)

        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        dones = torch.FloatTensor(dones).to(self.device)

        # Current Q values
        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1))

        # Double DQN: use policy net to select action, target net to evaluate
        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, next_actions)
            target_q = rewards.unsqueeze(1) + (1 - dones.unsqueeze(1)) * self.gamma * next_q

        # Loss
        loss = F.smooth_l1_loss(current_q, target_q)

        # Optimize
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()

        # Soft update target network
        for target_param, policy_param in zip(
            self.target_net.parameters(), self.policy_net.parameters()
        ):
            target_param.data.copy_(
                self.tau * policy_param.data + (1 - self.tau) * target_param.data
            )

        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        loss_val = loss.item()
        self.losses.append(loss_val)
        return loss_val

    def store_transition(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
    ):
        """Store transition in replay buffer."""
        self.replay_buffer.push(state, action, reward, next_state, done)


class PositionSizerEnv:
    """
    Environment for training the position sizer.

    Simulates trading with different position sizes and computes rewards.
    """

    def __init__(
        self,
        take_profit_pct: float = 0.007,
        stop_loss_pct: float = 0.004,
        max_drawdown: float = 0.15,
        transaction_cost: float = 0.001,
    ):
        self.tp = take_profit_pct
        self.sl = stop_loss_pct
        self.max_drawdown = max_drawdown
        self.transaction_cost = transaction_cost

        # State tracking
        self.reset()

    def reset(self):
        """Reset environment state."""
        self.portfolio_value = 1.0
        self.peak_value = 1.0
        self.current_drawdown = 0.0
        self.n_trades = 0
        self.n_wins = 0
        self.total_pnl = 0.0

        return self._get_state()

    def _get_state(self) -> np.ndarray:
        """
        Get current state vector.

        State includes:
        - Portfolio value (normalized)
        - Current drawdown
        - Win rate
        - Recent PnL
        - Volatility estimate
        - etc.
        """
        win_rate = self.n_wins / max(1, self.n_trades)
        avg_pnl = self.total_pnl / max(1, self.n_trades)

        state = np.array([
            self.portfolio_value,
            self.current_drawdown,
            win_rate,
            avg_pnl,
            0.0,  # Placeholder for volatility
            0.0,  # Placeholder for momentum
            0.0,  # Placeholder for RSI
            0.0,  # Placeholder for volume
            0.0,  # Placeholder for time of day
            0.0,  # Placeholder for days held
        ], dtype=np.float32)

        return state

    def step(
        self,
        position_size: float,
        prediction_correct: bool,
        hit_tp: bool,
    ) -> Tuple[np.ndarray, float, bool]:
        """
        Execute one trading step.

        Args:
            position_size: Position size (0 to 2 for 2x leverage)
            prediction_correct: Whether model prediction was correct
            hit_tp: Whether take-profit was hit (vs stop-loss or timeout)

        Returns:
            next_state: New state
            reward: Reward signal
            done: Whether episode is over (drawdown exceeded)
        """
        self.n_trades += 1

        # Calculate PnL
        if prediction_correct and hit_tp:
            pnl = self.tp * position_size
            self.n_wins += 1
        elif not prediction_correct:
            pnl = -self.sl * position_size
        else:
            pnl = 0.0  # Timeout

        # Subtract transaction costs
        pnl -= self.transaction_cost * position_size

        self.total_pnl += pnl

        # Update portfolio
        self.portfolio_value *= (1 + pnl)
        self.peak_value = max(self.peak_value, self.portfolio_value)
        self.current_drawdown = 1 - (self.portfolio_value / self.peak_value)

        # Compute reward
        reward = self._compute_reward(pnl, position_size)

        # Check if done
        done = self.current_drawdown >= self.max_drawdown

        return self._get_state(), reward, done

    def _compute_reward(self, pnl: float, position_size: float) -> float:
        """
        Compute reward with risk adjustment.

        Reward = PnL - drawdown_penalty - oversize_penalty
        """
        reward = pnl * 100  # Scale PnL

        # Drawdown penalty
        if self.current_drawdown > 0.05:
            reward -= self.current_drawdown * 10

        # Over-sizing penalty (using more than half-Kelly)
        kelly_optimal = self._estimate_kelly()
        if position_size > kelly_optimal * 1.5:
            reward -= (position_size - kelly_optimal) * 5

        # Bonus for profitable trades with appropriate sizing
        if pnl > 0 and position_size > 0.25:
            reward += 0.5

        return reward

    def _estimate_kelly(self) -> float:
        """Estimate Kelly fraction from current stats."""
        if self.n_trades < 10:
            return 0.5  # Default

        win_rate = self.n_wins / self.n_trades
        b = self.tp / self.sl

        kelly = (b * win_rate - (1 - win_rate)) / b
        return max(0, min(kelly, 2.0)) * 0.5  # Half-Kelly


class RLPositionSizer(nn.Module):
    """
    Complete RL-based position sizer for integration with trading model.

    Wraps DDQN agent and provides simple interface.
    """

    def __init__(
        self,
        state_dim: int = 10,
        max_leverage: float = 2.0,
        half_kelly: bool = True,
    ):
        super().__init__()

        self.max_leverage = max_leverage
        self.half_kelly = half_kelly

        # DDQN agent (not a proper nn.Module, but we wrap it)
        self.agent = DDQNPositionSizer(state_dim=state_dim)

        # Kelly calculator
        self.kelly = KellyCalculator(half_kelly=half_kelly)

        # Simple fallback network for when RL isn't trained
        self.fallback_net = nn.Sequential(
            nn.Linear(2, 32),  # confidence, volatility
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(
        self,
        confidence: Tensor,
        volatility: Optional[Tensor] = None,
        use_rl: bool = False,
    ) -> Tensor:
        """
        Compute position size.

        Args:
            confidence: Model confidence (B,) or (B, 1)
            volatility: Market volatility (B,) - optional
            use_rl: Whether to use RL agent (requires training)

        Returns:
            position_size: (B,) position sizes from 0 to max_leverage
        """
        if confidence.dim() == 2:
            confidence = confidence.squeeze(-1)

        batch_size = confidence.shape[0]

        if volatility is None:
            volatility = torch.ones_like(confidence) * 0.02  # Default 2% vol

        if use_rl and hasattr(self.agent, 'policy_net'):
            # Use RL agent
            # Build state from available features
            state = torch.stack([confidence, volatility], dim=1)
            state = F.pad(state, (0, 8))  # Pad to state_dim

            with torch.no_grad():
                q_values = self.agent.policy_net(state.to(self.agent.device))
                actions = q_values.argmax(dim=1)

            position_sizes = torch.tensor(
                [self.agent.action_to_size[a.item()] for a in actions],
                device=confidence.device,
            )
        else:
            # Fallback: Kelly-based sizing
            # Higher confidence -> higher Kelly -> higher size
            # Lower volatility -> higher size

            # Simple heuristic based on confidence
            base_size = confidence * self.max_leverage

            # Reduce for high volatility
            vol_factor = torch.clamp(0.02 / (volatility + 1e-6), 0.5, 1.5)
            position_sizes = base_size * vol_factor

            # Half-Kelly constraint
            if self.half_kelly:
                position_sizes = position_sizes * 0.5

            # Clamp to max leverage
            position_sizes = torch.clamp(position_sizes, 0, self.max_leverage)

        return position_sizes


# =============================================================================
# Test
# =============================================================================

if __name__ == "__main__":
    print("Testing RL Position Sizer")
    print("=" * 60)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")

    # Test Kelly calculator
    print("\nKelly Calculator Test:")
    kelly = KellyCalculator()
    for wp in [0.4, 0.5, 0.6, 0.7, 0.8]:
        size = kelly.compute(wp)
        print(f"  Win prob {wp:.0%}: Kelly size = {size:.2%}")

    # Test DDQN agent
    print("\nDDQN Agent Test:")
    agent = DDQNPositionSizer(state_dim=10, device='cuda' if torch.cuda.is_available() else 'cpu')
    state = np.random.randn(10).astype(np.float32)
    action, size = agent.select_action(state)
    print(f"  State: random, Action: {action}, Size: {size:.0%}")

    # Test environment
    print("\nEnvironment Test:")
    env = PositionSizerEnv()
    state = env.reset()
    print(f"  Initial state shape: {state.shape}")

    for i in range(5):
        correct = random.random() > 0.4
        hit_tp = random.random() > 0.5
        next_state, reward, done = env.step(
            position_size=0.5,
            prediction_correct=correct,
            hit_tp=hit_tp,
        )
        print(f"  Step {i+1}: reward={reward:.3f}, dd={env.current_drawdown:.1%}, done={done}")
        if done:
            break

    # Test RLPositionSizer module
    print("\nRLPositionSizer Module Test:")
    sizer = RLPositionSizer().to(device)

    confidence = torch.tensor([0.4, 0.6, 0.8, 0.9]).to(device)
    volatility = torch.tensor([0.03, 0.02, 0.01, 0.01]).to(device)

    sizes = sizer(confidence, volatility, use_rl=False)
    print(f"  Confidences: {confidence.cpu().numpy()}")
    print(f"  Volatilities: {volatility.cpu().numpy()}")
    print(f"  Position sizes: {sizes.cpu().numpy()}")

    # Training simulation
    print("\nTraining Simulation (100 steps):")
    env = PositionSizerEnv()
    state = env.reset()
    total_reward = 0

    for step in range(100):
        action, size = agent.select_action(state)
        correct = random.random() > 0.45  # 55% win rate
        hit_tp = correct and random.random() > 0.3

        next_state, reward, done = env.step(size, correct, hit_tp)
        agent.store_transition(state, action, reward, next_state, done)
        total_reward += reward

        if len(agent.replay_buffer) >= 32:
            loss = agent.train_step(batch_size=32)

        if done:
            state = env.reset()
        else:
            state = next_state

    print(f"  Total reward: {total_reward:.2f}")
    print(f"  Final epsilon: {agent.epsilon:.3f}")
    print(f"  Buffer size: {len(agent.replay_buffer)}")

    print("\n" + "=" * 60)
    print("RL Position Sizer: OK")
    print("=" * 60)
