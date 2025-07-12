import os

import pandas as pd
from fsrl.agent import PPOLagAgent
from scenarios import *
from utils import *

from commonpower.control.configs.algorithms import *
from commonpower.control.wrappers import *
from commonpower.utils.helpers import get_adjusted_cost


def compute_average_results_over_seeds(results_dir, seeds):
    for i, seed in enumerate(seeds):
        if i == 0:
            all_results = pd.read_csv(results_dir + f'/{seed}/seed_results.csv', index_col=0)
        else:
            seed_df = pd.read_csv(results_dir + f'/{seed}/seed_results.csv', index_col=0)
            all_results = pd.concat([all_results, seed_df], ignore_index=True, axis=0)

    mean_std_df = pd.DataFrame(
        columns=[
            "total_cum_reward",
            "cum_reward_mean",
            "cum_reward_std",
            "n_interventions_mean",
            "n_interventions_std",
        ],
        index=[0],
    )

    for key in all_results.keys():
        mean_std_df[key + "_mean"] = all_results[key].mean()
        mean_std_df[key + "_std"] = all_results[key].std()

    # we are also interested in the mean (over seeds) of the sum of returns over the five eval episodes
    mean_std_df["total_cum_reward"] = all_results["cum_reward"].sum() / len(seeds)

    mean_std_df.to_csv(results_dir + "/approach_results.csv")


def run_deployment(
    scenario: System,
    horizon: timedelta,
    approach: Approach,
    fsrl_config: FSRLMetaConfig,
    save_path: str,
    eval_periods: List[str],
    n_eval_steps: int,
    eval_seed: int,
):
    model_dir = os.getcwd() + f'/models/{save_path}/{fsrl_config.seed}'
    results_dir = os.getcwd() + f'/results/{save_path}/{fsrl_config.seed}'
    os.makedirs(results_dir, exist_ok=True)

    # Create results dataframe
    cum_cost_df = pd.DataFrame(
        columns=["cum_reward", "n_interventions"],
        index=[i for i in range(len(eval_periods))],
    )

    # Set up wrappers - include NoShapingWrapper for FSRL
    wrappers = WrapperStack()
    if not (approach is Approach.OptimalController):
        wrappers.add(SingleAgentWrapper)
        wrappers.add(NoShapingWrapper)

    # Set pre-trained policy path in the RL controller
    if not (approach is Approach.OptimalController):
        system_nodes = getattr(scenario, "nodes")
        rl_controller = getattr(system_nodes[0], "controller")
        setattr(rl_controller, "load_path", model_dir)

    # Evaluate for each period
    for i, eval_period in enumerate(eval_periods):
        history = ModelHistory([scenario])
        deployer = DeploymentRunner(
            sys=scenario,
            horizon=horizon,
            history=history,
            seed=eval_seed,
            alg_config=fsrl_config,
            wrapper=wrappers.get_stack(),
            continuous_control=True,
        )

        # Set start time and run deployment
        datetime_format = "%d.%m.%Y"
        deployer.set_start_time(datetime.strptime(eval_period, datetime_format))
        deployer.run(n_steps=n_eval_steps)

        # Extract results
        history.get_history_for_element(scenario.nodes[0], 'cost')
        cumulative_cost = get_adjusted_cost(history, scenario)
        print(f"Cumulative cost: {round(sum(cumulative_cost), 2)} €")
        cum_cost_df.iloc[i, 0] = round(sum(cumulative_cost), 2)

        # Get number of safety interventions
        if approach is Approach.OptimalController:
            num_interventions = 0
        else:
            controller_history = scenario.controllers["agent1"].deployment_history[0]["action_corrected"]
            num_interventions = sum([controller_history[i][1] for i in range(len(controller_history))])

        cum_cost_df.iloc[i, 1] = num_interventions

    # save history to pandas dataframe, choose appropriate folder
    history_df = history.to_df()
    history_df.to_csv(results_dir + "/history.csv", index=False)
    cum_cost_df.to_csv(results_dir + "/seed_results.csv")


if __name__ == "__main__":
    # Evaluation configuration
    approach = Approach.WithProjectionSafeguard
    approach.fsrl = True
    # approach = Approach.OptimalController
    penalty = Penalty.DDPenalty
    scenario_constructor = Scenario.AddedEVScenario

    training_type = "safeRLbig"  # BIG (512, 512, 512, 512)
    train_config = "year"  # year, July, summer

    save_path = f'{training_type}/{train_config}/{scenario_constructor}/{approach}/{penalty}'

    # Evaluation periods - one full year from 2016-01-02
    eval_periods = [
        "02.01.2016",
    ]
    n_eval_steps = 364 * 24  # one year
    eval_seed = 5

    # Forecast configuration
    stage = Stage.Deploy
    forecast_length = 6
    forecaster = PersistenceForecaster(
        frequency=timedelta(hours=1),
        horizon=timedelta(hours=forecast_length),
        look_back=timedelta(hours=24),
    )

    # Set seeds based on approach
    if approach is Approach.OptimalController:
        seeds = [1]
    else:
        seeds = [1]  # , 2, 3, 4, 5]

    # Run deployment for each seed
    for seed in seeds:
        scenario, deployment_runner = create_scenario(
            stage=stage,
            approach=approach,
            penalty=penalty,
            scenario_constructor=scenario_constructor.value,
            forecast_length=forecast_length,
            forecaster=forecaster,
        )

        # Extract horizon from deployment runner
        horizon = getattr(deployment_runner, "horizon")

        # Create FSRL configuration
        ppol_config = FSRLPPOLagConfig(
            device="cpu",
            # hidden_sizes=(256, 256),
            hidden_sizes=(256, 256, 256, 256),
            # hidden_sizes=(512, 512, 512, 512),
            lr=8e-4,
            # Safety-specific parameters
            cost_limit=0.0,
            use_lagrangian=True,
            # PPO parameters
            vf_coef=0.5,
            gae_lambda=0.95,
            eps_clip=0.2,
            # Action parameters
            action_scaling=True,
            action_bound_method="clip",
            unbounded=True,
        )

        # Create meta config
        meta_config = FSRLMetaConfig(
            total_steps=1,  # Not important for deployment
            algorithm=PPOLagAgent,
            seed=seed,
            algorithm_config=ppol_config,
        )

        # Run deployment with meta config
        run_deployment(
            scenario=scenario,
            horizon=horizon,
            approach=approach,
            fsrl_config=meta_config,
            save_path=save_path,
            eval_periods=eval_periods,
            n_eval_steps=n_eval_steps,
            eval_seed=eval_seed,
        )

    # Average results over seeds
    results_dir = os.getcwd() + f'/results/{save_path}'
    compute_average_results_over_seeds(results_dir, seeds)
