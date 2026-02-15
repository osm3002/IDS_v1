import pandas as pd

data = pd.read_csv("Friday-WorkingHours-Afternoon-DDos.csv")
data.columns = data.columns.str.strip()

sample = data.drop("Label", axis=1).iloc[0]
print(sample.to_dict())
