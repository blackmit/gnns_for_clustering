import os

import pandas as pd

def append_dataframe_to_existing_csv(path: str, dataframe: pd.DataFrame):
    if os.path.exists(path):
        csv_dataframe = pd.read_csv(path)
        all_columns = csv_dataframe.columns.union(dataframe.columns, sort=False)
        csv_dataframe = csv_dataframe.reindex(columns=all_columns)
        dataframe = dataframe.reindex(columns=all_columns)
        pd.concat([csv_dataframe, dataframe]).to_csv(path, index=False)
    else:
        dataframe.to_csv(path, index=False)