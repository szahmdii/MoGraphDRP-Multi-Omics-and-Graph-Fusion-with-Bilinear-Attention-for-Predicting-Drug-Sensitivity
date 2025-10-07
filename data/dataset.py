# data/dataset.py

import os
import torch
import numpy as np
from torch_geometric.data import Data, InMemoryDataset
import logging

class MultiOmicsData(Data):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.drug_id = None
        self.cell_id = None

    def __cat_dim__(self, key, value, *args, **kwargs):
        if key in ('drug_id', 'cell_id'):
            return None
        return super().__cat_dim__(key, value, *args, **kwargs)

    def __inc__(self, key, value, *args, **kwargs):
        if key in ('drug_id', 'cell_id'):
            return 0
        return super().__inc__(key, value, *args, **kwargs)


class MultiOmicsDataset(InMemoryDataset):
    def __init__(self, root='data', dataset='multiomics',
                 xd=None, x_exp=None, x_mut=None, x_meth=None, x_path=None,
                 y=None, smile_graph=None, drug_ids=None, cell_ids=None,
                 transform=None, pre_transform=None):
        self.dataset     = dataset
        self.xd          = xd
        self.x_exp       = x_exp
        self.x_mut       = x_mut
        self.x_meth      = x_meth
        self.x_path      = x_path
        self.y           = y
        self.smile_graph = smile_graph
        self.drug_ids    = drug_ids
        self.cell_ids    = cell_ids

        super().__init__(root, transform, pre_transform)

        if not os.path.exists(self.processed_paths[0]):
            logging.info("Processed file not found, processing dataset...")
            self.process()
        self.data, self.slices = torch.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return []

    @property
    def processed_file_names(self):
        return [self.dataset + ".pt"]

    def download(self):
        pass

    def process(self):
        if any(param is None for param in [
            self.xd, self.x_exp, self.x_mut, self.x_meth,
            self.x_path, self.y, self.smile_graph,
            self.drug_ids, self.cell_ids
        ]):
            raise ValueError(
                "Missing parameters; need xd, x_exp, x_mut, x_meth, x_path, "
                "y, smile_graph, drug_ids, and cell_ids."
            )

        data_list = []
        for i in range(len(self.xd)):
            smile = self.xd[i]
            label = self.y[i]
            c_size, features, edge_index = self.smile_graph[smile]

            # Convert list of numpy arrays → torch tensor
            x_tensor = torch.tensor(np.array(features), dtype=torch.float32)

            # Edge index
            if len(edge_index) > 0:
                ei = torch.LongTensor(edge_index).t().contiguous()
            else:
                ei = torch.empty((2, 0), dtype=torch.long)

            data = MultiOmicsData(
                x=x_tensor,
                edge_index=ei,
                y=torch.FloatTensor([label])
            )
            data.exp     = torch.FloatTensor(self.x_exp[i]).unsqueeze(0)
            data.mut     = torch.FloatTensor(self.x_mut[i]).unsqueeze(0)
            data.meth    = torch.FloatTensor(self.x_meth[i]).unsqueeze(0)
            data.path    = torch.FloatTensor(self.x_path[i]).unsqueeze(0)
            data.drug_id = self.drug_ids[i]
            data.cell_id = self.cell_ids[i]

            data_list.append(data)

        data, slices = self.collate(data_list)

        # Ensure processed directory exists
        os.makedirs(self.processed_dir, exist_ok=True)

        # Save using legacy format to avoid zip-size issues
        torch.save(
            (data, slices),
            self.processed_paths[0],
            _use_new_zipfile_serialization=False
        )