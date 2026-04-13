import pandas as pd
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
import matplotlib.pyplot as plt
import os

# 例：runs/1._Baseline(NN+SGD)/seed_42 のようなパスを指定
def get_tb_data(log_dir):
    ea = EventAccumulator(log_dir)
    ea.Reload()
    # Accuracyの推移を取り出す
    times, steps, values = zip(*ea.Scalars('Accuracy/Validation'))
    return values

# これを使って、runsフォルダをループで回せばグラフが描けます！