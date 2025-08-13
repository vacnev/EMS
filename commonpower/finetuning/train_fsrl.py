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
        group="514059-masarykova-univerzita",
        project="commonpower_experiments",
        name=f"{save_path}_{seed}",
    )

    # Set up model directory
    model_dir = os.getcwd() + f'/models/{save_path}/{seed}'
    os.makedirs(model_dir, exist_ok=True)

    wrappers = WrapperStack()
    wrappers.add(SingleAgentWrapper)
    wrappers.add(NoShapingWrapper)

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
    seeds = [1, 2, 3, 4, 5]
    training_num = 1  # number of training envs
    testing_num = 1  # number of testing envs

    approach = Approach.WithProjectionSafeguard
    approach.fsrl = True
    penalty = Penalty.DDPenalty
    scenario_constructor = Scenario.AddedEVScenario

    stage = Stage.Train
    forecast_length = 6
    forecaster = PersistenceForecaster(
        frequency=timedelta(hours=1),
        horizon=timedelta(hours=forecast_length),
        look_back=timedelta(hours=24),
    )

    date_format = "%Y-%m-%d %H:%M:00"

    training_type = "safeRL"

    # training configurations
    # FSRL follows the Tiansheu environment interface
    # we rollout `episode_per_collect` episodes per collect
    # and perform updates on those transitions

    year = {
        "name": "year",
        "start": datetime.strptime("2016-01-02 00:00:00", date_format),
        "end": datetime.strptime("2016-11-30 23:00:00", date_format),
        "n_epochs": 100,
        "episode_length": 24 * 31,  # month
        "episode_per_collect": 4,
        "collects_per_epoch": 5,
        "batch_size": 2048,
    }

    july = {
        "name": "July",
        "start": datetime.strptime("2016-07-01 00:00:00", date_format),
        "end": datetime.strptime("2016-07-31 23:00:00", date_format),
        "n_epochs": 100,
        "episode_length": 24 * 31,  # month
        "episode_per_collect": 1,
        "collects_per_epoch": 10,
        "batch_size": 24 * 31,
    }

    summer = {
        "name": "summer",
        "start": datetime.strptime("2016-06-01 00:00:00", date_format),
        "end": datetime.strptime("2016-08-01 23:00:00", date_format),
        "n_epochs": 100,
        "episode_length": 24 * 31,  # month
        "episode_per_collect": 2,
        "collects_per_epoch": 5,
        "batch_size": 24 * 31,
    }

    train_config = july

    training_num = train_config['episode_per_collect']

    for seed in seeds:
        scenario, deployment_runner = create_scenario(
            stage=stage,
            approach=approach,
            penalty=penalty,
            scenario_constructor=scenario_constructor.value,
            forecast_length=forecast_length,
            forecaster=forecaster,
        )

        save_path = f"{training_type}/{train_config['name']}/{scenario_constructor}/{approach}/{penalty}"
        horizon = getattr(deployment_runner, "horizon")

        # Create FSRL configurations
        ppol_config = FSRLPPOLagConfig(
            device="cpu",
            lr=5e-4,
            hidden_sizes=(256, 256, 256, 256),
            # Safety-specific
            cost_limit=0.0,  # penalty threshold
            use_lagrangian=True,
            # PPO params
            vf_coef=0.5,
            gae_lambda=0.95,
            eps_clip=0.2,
        )

        meta_config = FSRLMetaConfig(
            algorithm=PPOLagAgent,
            seed=seed,
            algorithm_config=ppol_config,
            # Training params
            epoch=train_config['n_epochs'],
            step_per_epoch=train_config['episode_length']
            * train_config['episode_per_collect']
            * train_config['collects_per_epoch'],
            episode_per_collect=train_config['episode_per_collect'],
            repeat_per_collect=8,
            batch_size=train_config['batch_size'],
            buffer_size=train_config['episode_length'] * train_config['episode_per_collect'],
            training_num=training_num,
            testing_num=testing_num,
        )

        # Run the experiment
        run_experiment(
            save_path=save_path,
            fsrl_config=meta_config,
            forecast_horizon=horizon,
            episode_length=train_config['episode_length'],
            train_sys=scenario,
            seed=seed,
            fixed_start=train_config['start'] if train_config["name"] == "July" else None,
            limited_date_range=[train_config['start'], train_config['end']],
        )
