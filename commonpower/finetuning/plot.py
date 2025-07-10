import os
import pandas as pd
import matplotlib.pyplot as plt
from datetime import datetime, timedelta
from scenarios import *

seeds = [1, 2, 3]
algorithm = 'safeRL'
approach = Approach.WithProjectionSafeguard
penalty = Penalty.DDPenalty
scenario_constructor = Scenario.AddedEVScenario
training_type = "safeRLbig"
train_config = 'July'

for seed in seeds:
    history_df = pd.read_csv(os.getcwd() + f'/results/{training_type}/{train_config['name']}/{scenario_constructor}/{approach}/{penalty}/{seed}/history.csv')


    date_time_format = '%d.%m.%Y'
    test_days = [datetime(2016, 2, 20),datetime(2016, 4, 20),datetime(2016, 7, 20)]

    for test_day in test_days:

        test_day_time_stamps = pd.date_range(start=datetime.strftime(test_days[0], date_time_format), periods=25, freq=timedelta(minutes=60))


        start_hour = (test_day - datetime(test_day.year, 1, 1)).days * 24

        datetime_index = [test_day + timedelta(hours=i) for i in range(24)]

        test_day_data = history_df.loc[start_hour:start_hour + 23, ['n0.r01.p', 'n0.el02.p', 'n0.d00.p']]
        plt.figure(figsize=(7,6))
        plt.plot(datetime_index, test_day_data['n0.r01.p'], label='PV power')
        plt.plot(datetime_index, test_day_data['n0.el02.p'], label='battery power')
        plt.plot(datetime_index, test_day_data['n0.d00.p'], label='power load')

        plt.xlabel('time')
        plt.ylabel('active power [kW]')
        plt.gca().set_xticks(datetime_index)
        plt.gca().set_xticklabels([dt.strftime('%H:%M') for dt in datetime_index])
        plt.xticks(rotation=90)
        plt.title(f"Active power of household components on {test_day.strftime(date_time_format)} - {algorithm}")
        plt.legend()
        plt.savefig(os.getcwd() + f'/results/ConstantPricesScenario/WithProjectionSafeguard/DDPenalty/{seed}/{test_day.strftime(date_time_format)}.png')
        #plt.show()