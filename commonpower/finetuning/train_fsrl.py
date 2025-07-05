import os
from datetime import datetime, timedelta
from typing import List

from fsrl.agent import PPOLagAgent
from fsrl.utils.logger import WandbLogger
from scenarios import *

from commonpower.control.configs.algorithms import FSRLMetaConfig, FSRLPPOLagConfig
from commonpower.control.logging_utils.loggers import *
from commonpower.control.runners import FSRLTrainer
from commonpower.control.wrappers import *


# finish deployment
def run_experiment(
    save_path: str,
    fsrl_config: FSRLMetaConfig,
    forecast_horizon: timedelta,
    episode_length: int,
    train_sys: System,
    seed: int = 1,
    fixed_start: datetime = None,
    limited_date_range: List[datetime] = None,
):
    """
    Run a single FSRL training experiment.

    Args:
        save_path: Path where to save the trained model
        fsrl_config: Configuration for FSRL algorithm
        forecast_horizon: Time horizon for forecasting
        episode_length: Number of steps per episode
        train_sys: The system to train on
        seed: Random seed
        n_eps: Number of episodes to train for
        fixed_start: Fixed start time
        limited_date_range: Limited training date range
    """
    # Set up logging
    tb_log_dir = os.getcwd() + f"/tensorboard/{save_path}/{seed}"
    os.makedirs(tb_log_dir, exist_ok=True)

    # logger = TensorboardLogger(log_dir=tb_log_dir)
    logger = WandbLogger(
        log_dir=tb_log_dir,
        # group="clemente-arceri-technical-university-of-munich",
        # project="fast-safe-rl",
        # group="514059-masarykova-univerzita",
        # project="commonpower_experiments",
        name=f"{save_path}_{seed}",
    )

    # Set up model directory
    model_dir = os.getcwd() + f'/models/{save_path}/{seed}'
    os.makedirs(model_dir, exist_ok=True)

    # Set up wrappers - Same as before
    wrappers = WrapperStack()
    wrappers.add(SingleAgentWrapper)
    wrappers.add(NoShapingWrapper)

    # Create and run trainer - Similar to train_baseline.py
    trainer = FSRLTrainer(
        sys=train_sys,
        alg_config=fsrl_config,
        wrapper=wrappers.get_stack(),
        logger=logger,
        horizon=forecast_horizon,
        episode_length=episode_length,
        save_path=model_dir,
        seed=seed,
        limited_date_range=limited_date_range,
    )

    # Run the training
    trainer.run(fixed_start=fixed_start)


if __name__ == "__main__":
    seeds = [1, 2, 3]
    n_epochs = 100

    approach = Approach.WithProjectionSafeguard
    penalty = Penalty.DDPenalty
    scenario_constructor = Scenario.ConstantPricesScenario

    stage = Stage.Train
    forecast_length = 6
    forecaster = PersistenceForecaster(
        frequency=timedelta(hours=1),
        horizon=timedelta(hours=forecast_length),
        look_back=timedelta(hours=24),
    )

    date_format = "%Y-%m-%d %H:%M:00"
    start = datetime.strptime("2016-07-01 00:00:00", date_format)
    end = datetime.strptime("2016-07-31 23:00:00", date_format)

    for seed in seeds:
        scenario, deployment_runner = create_scenario(
            stage=stage,
            approach=approach,
            penalty=penalty,
            scenario_constructor=scenario_constructor.value,
            forecast_length=forecast_length,
            forecaster=forecaster,
        )

        save_path = f"safeRL/{scenario_constructor}/{approach}/{penalty}"
        horizon = getattr(deployment_runner, "horizon")
        episode_length = 24 * 31  # 24 * 31  # one month
        training_num = 2  # number of training envs
        testing_num = 1  # number of testing envs

        # Create FSRL configurations
        ppol_config = FSRLPPOLagConfig(
            device="cpu",
            lr=8e-4,
            hidden_sizes=(256, 256),
            # Safety-specific
            cost_limit=0.0,
            use_lagrangian=True,
            # PPO params
            vf_coef=0.5,
            gae_lambda=0.95,
            eps_clip=0.2,
        )

        meta_config = FSRLMetaConfig(
            total_steps=episode_length * n_epochs,
            algorithm=PPOLagAgent,
            seed=seed,
            algorithm_config=ppol_config,
            # Training params
            epoch=n_epochs,
            step_per_epoch=episode_length * training_num * 5,
            episode_per_collect=training_num,
            repeat_per_collect=8,
            batch_size=min(512, episode_length),
            buffer_size=episode_length * training_num,
            training_num=training_num,
            testing_num=testing_num,
        )

        # Run the experiment
        run_experiment(
            save_path=save_path,
            fsrl_config=meta_config,
            forecast_horizon=horizon,
            episode_length=episode_length,
            train_sys=scenario,
            seed=seed,
            fixed_start=start,
            limited_date_range=[start, end],
        )
