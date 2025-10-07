# utils/collate_fn.py

from torch_geometric.data import Batch

def custom_collate(data_list):
    batch = Batch.from_data_list(data_list)
    batch.drug_id = [d.drug_id for d in data_list]
    batch.cell_id = [d.cell_id for d in data_list]
    return batch