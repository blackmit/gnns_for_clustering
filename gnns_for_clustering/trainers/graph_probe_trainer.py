from copy import deepcopy
import os

import torch
import torch_geometric as pyg
from typing import Optional
import wandb
from wandb.sdk.wandb_run import Run
from yacs.config import CfgNode

from ..loss.compound_graph_loss import CompoundGraphLoss, CompoundGraphLossDict
from ..models.probes.probes_list import ProbesList

class GraphProbeTrainer:
    def default_forward(
        self, 
        out: torch.Tensor,
        probe: torch.nn.Module,
        data: pyg.data.Data, 
        loss_function: callable,
        output_activation_function: callable,
        return_pred: bool=False
    ) -> torch.Tensor:
        logits = probe(out, data)
        pred = output_activation_function(logits)
        loss = loss_function(pred, data)
        if return_pred:
            return loss, pred
        return loss
    
    def __init__(
        self,
        network: torch.nn.Module,
        probes: list[torch.nn.Module],
        loss_function: callable,
        output_activation_function: callable,
        validation_loss_function: Optional[callable]=None,
        evaluation_loss_function: Optional[callable]=None,
        transform: Optional[callable]=None,
        use_wandb: bool=False,
        wandb_run: Optional[Run]=None,
        name: Optional[str]=None,
        forward: Optional[callable]=None,
    ):
        self.device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
        self.network = network.to(self.device)
        self.network.eval()
        for p in self.network.parameters(): p.requires_grad=False
        self.output_activation_function = output_activation_function
        self.forward = forward if forward is not None else self.default_forward
        self.transform = transform if transform is not None else torch.nn.Identity()
        self.wandb_run = wandb_run
        self.name = name if name is not None else f"{network.__class__.__name__}_Probes"
        self.probes = ProbesList(probes).to(self.device)
        self.optimizers = [
            torch.optim.Adam(probe.parameters())
            for probe in self.probes
        ]
        self.loss_function = loss_function if isinstance(loss_function, CompoundGraphLoss) else CompoundGraphLoss([loss_function], coefficients=[1])
        validation_loss_function = validation_loss_function if validation_loss_function is not None else loss_function
        evaluation_loss_function = evaluation_loss_function if evaluation_loss_function is not None else loss_function
        self.validation_loss_function = validation_loss_function if isinstance(validation_loss_function, CompoundGraphLoss) else CompoundGraphLoss([validation_loss_function], coefficients=[1])
        self.evaluation_loss_function = evaluation_loss_function if isinstance(evaluation_loss_function, CompoundGraphLoss) else CompoundGraphLoss([evaluation_loss_function], coefficients=[1]) 
        self.best_validation_losses = [float("inf") for _ in range(len(probes))]
        self.best_network = deepcopy(self.probes)
        if use_wandb and (wandb_run is None):
            wandb_run = wandb.init(
                entity="mitchell-black",
                project="GNN Clustering",
                name=self.name
            )
        self.wandb_run = wandb_run
    
    def train_epoch(
        self, 
        loader: any,
        epoch_idx: int, 
        verbose: bool=False,
        dataset_name: str="",
        ** kwargs
    ):
        loss_dicts = [CompoundGraphLossDict() for _ in range(len(self.probes))]
        for data in loader:
            data = self.transform(data)
            data = data.to(self.device)
            outs = self.network.partial_forward(data)
            for probe_idx, (out, probe, optimizer) in enumerate(zip(outs, self.probes, self.optimizers)):
                probe.train()
                probe.zero_grad()    
                loss = self.forward(out, probe, data, self.loss_function, self.output_activation_function, **kwargs)
                loss["Total Loss"].backward()
                optimizer.step()
                loss_dicts[probe_idx] += loss
        for probe_idx, loss_dict in enumerate(loss_dicts):
            loss_dict.add_means(loader)
            if self.wandb_run:
                stats = { 
                    os.path.join("Train", dataset_name, f"Probe {probe_idx}", loss_name): loss
                    for loss_name, loss in loss_dict.items()
                }
                self.wandb_run.log(stats, step=epoch_idx)
            if verbose:
                print(f"Epoch {epoch_idx}, Probe {probe_idx}, Train Loss: {loss_dict['Total Loss']}")
        return loss_dicts
    
    @torch.no_grad()
    def test_epoch(
        self, 
        loader: any,
        epoch_idx: int, 
        verbose: bool=False,
        forward: Optional[callable]=None,
        dataset_name: str="",
        ** kwargs
    ):
        forward = forward or self.forward
        loss_dicts = [CompoundGraphLossDict() for _ in range(len(self.probes))]
        for data in loader:
            data = self.transform(data)
            data = data.to(self.device)
            outs = self.network.partial_forward(data)
            for probe_idx, (out, probe) in enumerate(zip(outs, self.probes)):
                probe.eval()
                loss_dict = self.forward(out, probe, data, self.evaluation_loss_function, self.output_activation_function, **kwargs)
                loss_dicts[probe_idx] += loss_dict
        for probe_idx, loss_dict in enumerate(loss_dicts):
            loss_dict.add_means(loader)
            if self.wandb_run:
                stats = { 
                    os.path.join("Test", dataset_name, f"Probe {probe_idx}", loss_name): loss
                    for loss_name, loss in loss_dict.items()
                }
                self.wandb_run.log(stats, step=epoch_idx)
            if verbose:
                print(f"Epoch {epoch_idx}, Probe {probe_idx}, Test Loss: {loss_dict['Total Loss']}")
        return loss_dicts


    @torch.no_grad()
    def test_epoch_best(
        self, 
        loader: any,
        epoch_idx: int, 
        verbose: bool=False,
        forward: Optional[callable]=None,
        dataset_name: str="",
        ** kwargs
    ):
        forward = forward or self.forward
        loss_dicts = [CompoundGraphLossDict() for _ in range(len(self.probes))]
        for data in loader:
            data = self.transform(data)
            data = data.to(self.device)
            outs = self.network.partial_forward(data)
            for probe_idx, (out, probe) in enumerate(zip(outs, self.best_network)):
                probe.eval()
                loss_dict = self.forward(out, probe, data, self.evaluation_loss_function, self.output_activation_function, **kwargs)
                loss_dicts[probe_idx] += loss_dict
        for probe_idx, loss_dict in enumerate(loss_dicts):
            loss_dict.add_means(loader)
            if self.wandb_run:
                stats = { 
                    os.path.join("Best", dataset_name, f"Probe {probe_idx}", loss_name): loss
                    for loss_name, loss in loss_dict.items()
                }
                self.wandb_run.log(stats, step=epoch_idx)
            if verbose:
                print(f"Epoch {epoch_idx}, Probe {probe_idx}, Test Loss: {loss_dict['Total Loss']}")
        return loss_dicts
    

    @torch.no_grad()
    def validation_epoch(
        self, 
        loaders: any,
        epoch_idx: int, 
        verbose: bool=False,
        forward: Optional[callable]=None,
        ** kwargs
    ):
        self.network.eval()
        forward = forward or self.forward
        loss_dicts = [CompoundGraphLossDict() for _ in range(len(self.probes))]
        for dataset_name, loader in loaders.items():            
            for data in loader:
                data = self.transform(data)
                data = data.to(self.device)
                outs = self.network.partial_forward(data)
                for probe_idx, (out, probe) in enumerate(zip(outs, self.probes)):
                    probe.eval()
                    loss_dict = self.forward(out, probe, data, self.validation_loss_function, self.output_activation_function, **kwargs)
                    loss_dicts[probe_idx] += loss_dict
        for probe_idx, loss_dict in enumerate(loss_dicts):
            loss_dict.add_means(loader)
            if self.wandb_run:
                stats = { 
                    os.path.join("Validation", f"Probe {probe_idx}", loss_name): loss
                    for loss_name, loss in loss_dict.items()
                }
                self.wandb_run.log(stats, step=epoch_idx)
            if verbose:
                print(f"Epoch {epoch_idx}, Probe {probe_idx}, Test Loss: {loss_dict['Total Loss']}")
        for probe_idx, (loss_dict, best_validation_loss) in enumerate(zip(loss_dicts, self.best_validation_losses)):
            total_loss = loss_dict["Total Loss"]
            if total_loss < best_validation_loss:
                self.best_validation_losses[probe_idx] = total_loss
                self.best_network.probes[probe_idx].load_state_dict(self.probes.probes[probe_idx].state_dict())
        return loss_dicts

    
    @torch.no_grad()
    def eval(
        self, 
        loader: any,
        forward: Optional[callable]=None,
        ** kwargs
    ):
        forward = forward or self.forward
        total_loss_dicts = [CompoundGraphLossDict() for _ in range(len(self.probes))]
        for data in loader:
            data = self.transform(data)
            data = data.to(self.device)
            outs = self.network.partial_forward(data)
            for probe_idx, (out, probe) in enumerate(zip(outs, self.probes)):
                probe.eval()
                iter_loss_dict = forward(out, probe, data, self.evaluation_loss_function, self.output_activation_function, **kwargs)
                total_loss_dicts[probe_idx] += iter_loss_dict
        for probe_idx, loss_dict in enumerate(total_loss_dicts):
            loss_dict.add_means(loader)
        return total_loss_dicts
    
    @torch.no_grad()
    def get_pred(self, data: pyg.data.Data, **kwargs):
        self.network.eval()
        data = data.to(self.device)
        outs = self.network.partial_forward(data)
        preds = []
        for _, (out, probe) in enumerate(zip(outs, self.probes)):
            probe.eval()
            _, pred = self.forward(out, probe, data, self.evaluation_loss_function, self.output_activation_function, return_pred=True, **kwargs)[1]
            preds.append(pred)
        return preds
    
    def get_baseline(self, loader: any):
        loss_function = self.loss_function
        for data in loader:
            loss_function(data.y, data.edge_index, data.batch)
        loss_dict = loss_function.get_loss_dict()
        loss_function.reset_loss_dict()
        return loss_dict

    def load_model(self, name: Optional[str]=None):
        name = name or self.network_name
        self.network.load_state_dict(torch.load(f"./models/{name}", weights_only=True))    

    def save_probes(self):
        os.makedirs("./models", exist_ok=True)
        torch.save(self.best_network.state_dict(), f"./models/{self.name}")

    def load_probes(self, name: Optional[str]=None):
        name = name or self.name
        self.probes.load_state_dict(torch.load(f"./models/{name}", weights_only=True))   
        self.best_network = deepcopy(self.probes)
    