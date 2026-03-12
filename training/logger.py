"""
Training Metrics Logger for MAPPO + GCN UAV Coordination.
Saves to CSV and optionally to TensorBoard.
"""
import os
import csv
import time
from typing import Optional

try:
    from torch.utils.tensorboard import SummaryWriter
    _TB_AVAILABLE = True
except ImportError:
    _TB_AVAILABLE = False


class TrainingLogger:
    """
    Logs per-episode metrics to a CSV file and optionally TensorBoard.

    Metrics recorded:
        episode, wall_time, mean_reward, min_reward, max_reward,
        actor_loss, critic_loss, mean_episode_length, total_steps
    """

    COLUMNS = [
        "episode",
        "wall_time",
        "mean_reward",
        "min_reward",
        "max_reward",
        "actor_loss",
        "critic_loss",
        "mean_episode_length",
        "total_steps",
    ]

    def __init__(self, results_dir: str = "results", use_tensorboard: bool = False):
        os.makedirs(results_dir, exist_ok=True)
        self._csv_path = os.path.join(results_dir, "training_log.csv")
        self._start_time = time.time()

        # --- CSV ---
        self._csv_file = open(self._csv_path, "w", newline="")
        self._writer = csv.DictWriter(self._csv_file, fieldnames=self.COLUMNS)
        self._writer.writeheader()

        # --- TensorBoard (optional) ---
        self._tb: Optional[SummaryWriter] = None
        if use_tensorboard and _TB_AVAILABLE:
            tb_dir = os.path.join(results_dir, "tensorboard")
            self._tb = SummaryWriter(log_dir=tb_dir)

    # ------------------------------------------------------------------

    def log(
        self,
        episode: int,
        mean_reward: float,
        min_reward: float,
        max_reward: float,
        actor_loss: float,
        critic_loss: float,
        mean_episode_length: float,
        total_steps: int,
    ):
        wall_time = round(time.time() - self._start_time, 2)

        row = {
            "episode": episode,
            "wall_time": wall_time,
            "mean_reward": round(mean_reward, 5),
            "min_reward": round(min_reward, 5),
            "max_reward": round(max_reward, 5),
            "actor_loss": round(actor_loss, 6),
            "critic_loss": round(critic_loss, 6),
            "mean_episode_length": round(mean_episode_length, 2),
            "total_steps": total_steps,
        }

        self._writer.writerow(row)
        self._csv_file.flush()

        if self._tb is not None:
            self._tb.add_scalar("reward/mean", mean_reward, episode)
            self._tb.add_scalar("reward/min",  min_reward,  episode)
            self._tb.add_scalar("reward/max",  max_reward,  episode)
            self._tb.add_scalar("loss/actor",  actor_loss,  episode)
            self._tb.add_scalar("loss/critic", critic_loss, episode)

    def print_summary(
        self,
        episode: int,
        mean_reward: float,
        actor_loss: float,
        critic_loss: float,
    ):
        elapsed = time.time() - self._start_time
        print(
            f"[Ep {episode:>5}]  "
            f"R̄={mean_reward:+.3f}  "
            f"π_loss={actor_loss:.4f}  "
            f"V_loss={critic_loss:.4f}  "
            f"({elapsed:.0f}s elapsed)"
        )

    def close(self):
        self._csv_file.close()
        if self._tb is not None:
            self._tb.close()
