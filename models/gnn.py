import torch
import torch.nn as nn
import torch_geometric.nn as geo_nn

from models.base import BaseModel

from loss.loss_calc import loss_calc, loss_combine


class GnnBase(BaseModel):

    def __init__(
            self, n_classes: int,
            projection_dim: int = 64, embedding_dim: int = None,
            n_sensors: int = 3, n_phases: int = 3,
            parts: list = ['clf'], dataset: str = None, use_emb: bool = False,
            domain_adap: bool = False, cnn_pre: bool = True,
            graph_type: str = 'hetero', score_axiom: bool = False,
            y_label_mapping: dict = None
    ):
        super().__init__(
            n_classes, projection_dim, embedding_dim, parts, use_emb,
            domain_adap, score_axiom, y_label_mapping
        )

        # Select the correct projection network based on the dataset
        if dataset == 'CWRU':
            self.net_proj = EncGnnCWRU(
                n_sensors, n_phases, projection_dim, cnn_pre,
                graph_type
            )
        elif dataset == 'PHM22Rockdrill':
            self.net_proj = EncGnnPHM22Rockdrill(
                n_sensors, n_phases, projection_dim, cnn_pre,
                graph_type
            )
        elif dataset == 'PHMAP23Spacecraftpropulsion':
            self.net_proj = EncGnnPHMAP23Spacecraftpropulsion(
                n_sensors, n_phases, projection_dim, cnn_pre,
                graph_type
            )
        else:
            raise NotImplementedError(
                f'Dataset {dataset} not implemented.'
            )

    def get_summary(self, input):
        input.to(next(self.parameters()).device)
        geo_nn.summary(self, input, max_depth=5)
        # Needs to be done twice, else it doesn't print the complete summary.
        print(geo_nn.summary(self, input, max_depth=5))

    def _epoch_step_body(
            self, data, device, mode, criterion_dict, criterion_weight, epoch
    ):
        data.to(device)
        out = self(data, mode)
        if mode == 'clf':
            out_emb, out_clf = None, out
        elif mode == 'embedding':
            out_emb, out_clf = out  # actually out_clf = out_score

        try:
            if isinstance(data['y_kg_emb'], torch.Tensor):
                # Correct kg embedding shape
                batch_size = len(data.y)
                data['y_kg_emb'] = data['y_kg_emb'].reshape(
                    batch_size, -1
                ).float()
        except KeyError:
            # No kg embedding
            data['y_kg_emb'] = {}

        try:
            # Only needed for LTN calculation
            rpm = data['rpm']
        except KeyError:
            rpm = None

        try:
            # Only needed for LTN calculation
            y_score = data['y_score']
        except KeyError:
            y_score = None

        try:
            # Only needed for LTN calculation
            setting = data['setting']
        except KeyError:
            setting = None

        if self.score_axiom:
            scores = {
                'bpfi': data['bpfi'],
                'bpfo': data['bpfo'],
                'bsf': data['bsf'],
                'kurtosis': data['kurtosis']
            }
        else:
            scores = None

        loss_dict = loss_calc(
            criterion_dict,
            out_clf=out_clf,
            out_emb=out_emb,
            x=data['x'],
            rpm=rpm,  # LTN
            setting=setting,  # LTN
            y=data['y'],
            y_score=y_score,  # LTN
            y_kg_emb=data['y_kg_emb'],
            scores=scores,
            criterion_weight=criterion_weight,
            y_label_mapping=self.y_label_mapping,
            epoch=epoch
        )
        loss_dict['loss_total'] = loss_combine(
            loss_dict, criterion_weight, epoch
        )
        return loss_dict, out_clf, out_emb


class EncGnnBase(torch.nn.Module):

    def __init__(
            self, n_sensors: int, n_phases: int, projection_dim: int,
            cnn_pre: bool = True, graph_type: str = 'hetero'
    ):
        super().__init__()
        self.n_sensors = n_sensors
        self.n_phases = n_phases
        self.projection_dim = projection_dim
        self.cnn_pre = cnn_pre
        self.graph_type = graph_type

        # Parts of the GNN, which are initialized in the subclasses
        self.conv_pre_mod = None
        self.gnn_1 = None
        self.gnn_1_act = None
        self.gnn_2 = None
        self.gnn_2_act = None
        self.lin_project = None

        if self.graph_type == 'homo':
            # Homogeneous graph does need to be concateanted over the phases
            # -> output dimension does not have to be multiplied by the number
            #   of phases
            self.n_phases = 1

    def init_homo_phase_layer(
            self, layer_in: int = -1, layer_out: int = 128
    ):
        gnn_layer = geo_nn.GATv2Conv(
            layer_in, layer_out, edge_dim=1,
            add_self_loops=False, share_weights=False
        )

        gnn_layer_act = nn.PReLU()

        return gnn_layer, gnn_layer_act

    def init_hetero_phase_layer(
            self, layer_in: int = -1, layer_out: int = 128
    ):
        gnn_sensor_con = {
            (f'p{p}', f'e_p{p}', f'p{p}'): geo_nn.conv.GATv2Conv(
                layer_in, layer_out, edge_dim=1,
                add_self_loops=False, share_weights=False
            ) for p in range(1, self.n_phases+1)
        }
        gnn_phase_con = {
            (f'p{p}', f'e_p{p}_p{p+1}', f'p{p+1}'): geo_nn.conv.SAGEConv(
                layer_in, layer_out
            ) for p in range(1, self.n_phases)
        }
        gnn_layer = geo_nn.HeteroConv(
            {**gnn_sensor_con, **gnn_phase_con},
            aggr='sum'
        )
        gnn_layer_act = nn.ModuleDict({
            k: nn.PReLU() for k in [f'p{p}' for p in range(1, self.n_phases+1)]
        })
        return gnn_layer, gnn_layer_act

    def forward_hetero(self, graph_batch):
        if self.cnn_pre:
            # Cnn preprocessing module for each phase and sensor
            x_phase_sensor = {
                k: {
                    str(s): self.conv_pre_mod[k][str(s)](
                        graph_batch.x_dict[k][
                            s::self.n_sensors, None, :
                        ]
                    )
                    for s in range(self.n_sensors)
                } for k in [f'p{p}' for p in range(1, self.n_phases+1)]
            }
            # Combine separate forward passes to recreate original
            # graph structure
            x_dict_pre = {}
            for p, v_p in x_phase_sensor.items():
                tmp = torch.empty((
                    v_p['0'].shape[0]*self.n_sensors,
                    v_p['0'].shape[1]
                )).to((next(self.parameters()).device))
                for s, v_s in v_p.items():
                    tmp[int(s)::self.n_sensors, :] = v_s
                x_dict_pre[p] = tmp
        else:
            x_dict_pre = graph_batch.x_dict

        # GNN module
        graph_in = [
            graph_batch.edge_index_dict, graph_batch.edge_attr_dict
        ]
        x_dict_1 = self.gnn_1(x_dict_pre, *graph_in)
        x_dict_1 = {
            k: self.gnn_1_act[k](v)
            for k, v in x_dict_1.items()
        }
        x_dict_2 = self.gnn_2(x_dict_1, *graph_in)
        x_dict_2 = {
            k: self.gnn_2_act[k](v)
            for k, v in x_dict_2.items()
        }
        gnn_out = []
        for p in x_dict_2.keys():
            gnn_out.append(geo_nn.global_add_pool(
                x_dict_2[p],
                batch=graph_batch[p].batch
            ))

        # Concatenate output of GNN
        graph_emb = torch.cat(gnn_out, dim=1)

        return self.lin_project(graph_emb)

    def forward_homo(self, graph_batch):
        if self.cnn_pre:
            # Cnn preprocessing module for each sensor
            x_pre_sensor = {
                str(s): self.conv_pre_mod[str(s)](
                    graph_batch.x[s::self.n_sensors, None, :]
                )
                for s in range(self.n_sensors)
            }
            # Combine separate forward passes to recreate original
            # graph structure
            x_pre = torch.empty((
                x_pre_sensor['0'].shape[0]*self.n_sensors,
                x_pre_sensor['0'].shape[1]
            )).to((next(self.parameters()).device))
            for s, v_s in x_pre_sensor.items():
                x_pre[int(s)::self.n_sensors, :] = v_s
        else:
            x_pre = graph_batch.x_dict

        # GNN module
        graph_in = [graph_batch.edge_index, graph_batch.edge_attr]
        x_pre_1 = self.gnn_1(x_pre, *graph_in)
        x_pre_1 = self.gnn_1_act(x_pre_1)
        x_pre_2 = self.gnn_2(x_pre_1, *graph_in)
        x_pre_2 = self.gnn_2_act(x_pre_2)
        graph_emb = geo_nn.global_add_pool(
            x_pre_2, batch=graph_batch.batch
        )

        return self.lin_project(graph_emb)

    def forward(self, graph_batch):
        if self.graph_type == 'hetero':
            return self.forward_hetero(graph_batch)
        elif self.graph_type == 'homo':
            return self.forward_homo(graph_batch)


class EncGnnCWRU(EncGnnBase):

    def __init__(
            self, n_sensors: int, n_phases: int, projection_dim: int,
            cnn_pre: bool = True, graph_type: str = 'hetero'
    ):
        super().__init__(
            n_sensors, n_phases, projection_dim, cnn_pre, graph_type
        )

        if self.cnn_pre:
            if self.graph_type == 'hetero':
                self.conv_pre_mod = nn.ModuleDict({
                    f'p{p}': nn.ModuleDict({
                        str(s): self.init_preprocessing_cnn(
                            in_channels=1
                        )
                        for s in range(self.n_sensors)
                    }) for p in range(1, self.n_phases+1)
                })
            elif self.graph_type == 'homo':
                self.conv_pre_mod = nn.ModuleDict({
                    str(s): self.init_preprocessing_cnn(
                        in_channels=1
                    )
                    for s in range(self.n_sensors)
                })

        if self.graph_type == 'hetero':
            self.gnn_1, self.gnn_1_act = self.init_hetero_phase_layer(
                layer_in=-1, layer_out=128
            )

            self.gnn_2, self.gnn_2_act = self.init_hetero_phase_layer(
                layer_in=128, layer_out=64
            )
        elif self.graph_type == 'homo':
            self.gnn_1, self.gnn_1_act = self.init_homo_phase_layer(
                layer_in=-1, layer_out=128
            )

            self.gnn_2, self.gnn_2_act = self.init_homo_phase_layer(
                layer_in=128, layer_out=64
            )

        self.lin_project = nn.Sequential(
            nn.Linear(self.n_phases*64, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, self.projection_dim)
        )

    def init_preprocessing_cnn(
            self, in_channels: int = 1
            ):
        conv_layers = [
            nn.Conv1d(in_channels, 64, 12),
            nn.Conv1d(64, 32, 12),
            nn.Conv1d(32, 16, 12),
            nn.Conv1d(16, 8, 12)
        ]
        layers = []
        for i, conv in enumerate(conv_layers):
            layers.append(conv)
            layers.append(nn.LeakyReLU(0.5))
            layers.append(nn.MaxPool1d(kernel_size=12, stride=2))
            layers.append(nn.Dropout1d(p=0.1))
        layers.append(nn.Flatten())
        return nn.Sequential(*layers)


class EncGnnPHM22Rockdrill(EncGnnBase):

    def __init__(
            self, n_sensors: int, n_phases: int, projection_dim: int,
            cnn_pre: bool = True, graph_type: str = 'hetero'
    ):
        super().__init__(
            n_sensors, n_phases, projection_dim, cnn_pre, graph_type)

        if self.cnn_pre:
            n_pooling_layers = [3, 1, 3]
            if self.graph_type == 'hetero':
                self.conv_pre_mod = nn.ModuleDict({
                    f"p{p}": nn.ModuleDict({
                        str(s): self.init_preprocessing_cnn(
                            in_channels=1,
                            n_pooling_layers=n_pooling_layers[p-1]
                        )
                        for s in range(self.n_sensors)
                    }) for p in range(1, self.n_phases+1)
                })
            elif self.graph_type == 'homo':
                self.conv_pre_mod = nn.ModuleDict({
                    str(s): self.init_preprocessing_cnn(
                        in_channels=1,
                        n_pooling_layers=max(n_pooling_layers)
                    )
                    for s in range(self.n_sensors)
                })

        if self.graph_type == 'hetero':
            self.gnn_1, self.gnn_1_act = self.init_hetero_phase_layer(
                layer_in=-1, layer_out=512
            )

            self.gnn_2, self.gnn_2_act = self.init_hetero_phase_layer(
                layer_in=512, layer_out=256
            )
        elif self.graph_type == 'homo':
            self.gnn_1, self.gnn_1_act = self.init_homo_phase_layer(
                layer_in=-1, layer_out=512
            )

            self.gnn_2, self.gnn_2_act = self.init_homo_phase_layer(
                layer_in=512, layer_out=256
            )

        self.lin_project = nn.Sequential(
            nn.Linear(self.n_phases*256, 128),
            nn.BatchNorm1d(128),
            nn.ReLU(),
            nn.Linear(128, self.projection_dim),  # 32 in original
            nn.BatchNorm1d(self.projection_dim),
            nn.ReLU()
        )

    def init_preprocessing_cnn(
            self, in_channels, n_pooling_layers=3
            ):
        # Check if n_pooling_layers is valid
        try:
            assert n_pooling_layers in [0, 1, 2, 3]
        except AssertionError:
            raise ValueError(
                "n_pooling_layers must be 0, 1, 2, or 3"
            )
        layers = [
            nn.Conv1d(in_channels, 32, 5),
            nn.ReLU()
        ]
        if n_pooling_layers == 3:
            layers.append(nn.MaxPool1d(2))
        layers.extend([
            nn.BatchNorm1d(32),
            nn.Conv1d(32, 16, 5),
            nn.ReLU()
        ])
        if n_pooling_layers >= 2:
            layers.append(nn.MaxPool1d(2))
        layers.extend([
            nn.BatchNorm1d(16),
            nn.Conv1d(16, 8, 5),
            nn.ReLU()
        ])
        if n_pooling_layers >= 1:
            layers.append(nn.MaxPool1d(2))
        layers.extend([
            nn.BatchNorm1d(8),
            nn.Conv1d(8, 1, 5),
            nn.ReLU(),
            nn.BatchNorm1d(1)
        ])
        layers.append(nn.Flatten())
        return nn.Sequential(*layers)


class EncGnnPHMAP23Spacecraftpropulsion(EncGnnBase):

    def __init__(
            self, n_sensors: int, n_phases: int, projection_dim: int,
            cnn_pre: bool = True, graph_type: str = 'hetero'
    ):
        super().__init__(
            n_sensors, n_phases, projection_dim, cnn_pre, graph_type
        )

        if self.cnn_pre:
            if self.graph_type == 'hetero':
                self.conv_pre_mod = nn.ModuleDict({
                    f"p{p}": nn.ModuleDict({
                        str(s): self.init_preprocessing_cnn_open(in_channels=1)
                        for s in range(self.n_sensors)
                    }) for p in range(1, self.n_phases+1, 2)
                })
                self.conv_pre_mod.update({
                    f"p{p}": nn.ModuleDict({
                        str(s): self.init_preprocessing_cnn_close(
                            in_channels=1
                        )
                        for s in range(self.n_sensors)
                    }) for p in range(2, self.n_phases+1, 2)
                })
            elif self.graph_type == 'homo':
                self.conv_pre_mod = nn.ModuleDict({
                    str(s): self.init_preprocessing_cnn_close(
                        in_channels=1
                    )
                    for s in range(self.n_sensors)
                })

        if self.graph_type == 'hetero':
            self.gnn_1, self.gnn_1_act = self.init_hetero_phase_layer(
                layer_in=-1, layer_out=128
            )
            self.gnn_2, self.gnn_2_act = self.init_hetero_phase_layer(
                layer_in=128, layer_out=64
            )
        elif self.graph_type == 'homo':
            self.gnn_1, self.gnn_1_act = self.init_homo_phase_layer(
                layer_in=-1, layer_out=128
            )
            self.gnn_2, self.gnn_2_act = self.init_homo_phase_layer(
                layer_in=128, layer_out=64
            )

        self.lin_project = nn.Sequential(
            nn.Linear(self.n_phases*64, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, self.projection_dim)
        )

    def init_preprocessing_cnn_open(self, in_channels=1):

        layers = [
            nn.Conv1d(in_channels, 32, 5),
            nn.ReLU(),
            nn.BatchNorm1d(32),
            nn.Conv1d(32, 16, 5),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.BatchNorm1d(16),
            nn.Conv1d(16, 8, 5),
            nn.ReLU(),
            nn.BatchNorm1d(8),
            nn.Flatten()
        ]

        return nn.Sequential(*layers)

    def init_preprocessing_cnn_close(self, in_channels=1):

        layers = [
            nn.Conv1d(in_channels, 32, 5),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.BatchNorm1d(32),
            nn.Conv1d(32, 16, 5),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.BatchNorm1d(16),
            nn.Conv1d(16, 8, 5),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.BatchNorm1d(8),
            nn.Flatten()
        ]

        return nn.Sequential(*layers)
