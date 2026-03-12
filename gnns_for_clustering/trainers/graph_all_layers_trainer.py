from copy import deepcopy
import os
from typing import Optional, Union

import torch
import torch_geometric as pyg
import wandb
from wandb.sdk.wandb_run import Run
from yacs.config import CfgNode

from ..loss.compound_graph_loss import CompoundGraphLoss, CompoundGraphLossDict

class GraphAllLayersTrainer:
    def default_forward(
        self, 
        logits: torch.Tensor,
        data: pyg.data.Data, 
        loss_function: callable,
        output_activation_function: callable,
        return_pred: bool=False
    ) -> torch.Tensor:
        pred = output_activation_function(logits)
        loss = loss_function(pred, data)
        if return_pred:
            return loss, pred
        return loss
    
    def __init__(
        self,
        network: torch.nn.Module,
        loss_function: Union[callable,list[callable]],
        output_activation_function: callable,
        validation_loss_function: Optional[callable]=None,
        evaluation_loss_function: Optional[callable]=None,
        transform: Optional[callable]=None,
        use_wandb: bool=False,
        wandb_run: Optional[Run]=None,
        network_name: Optional[str]=None,
        name: Optional[str]=None,
        forward: Optional[callable]=None,
    ):
        self.device = torch.device("cuda") if torch.cuda.is_available() else "cpu"
        self.network = network.to(self.device)
        self.output_activation_function = output_activation_function
        self.forward = forward if forward is not None else self.default_forward
        self.transform = transform if transform is not None else torch.nn.Identity()
        self.wandb_run = wandb_run
        self.network_name = network_name
        self.name = name if name is not None else network.__class__.__name__
        self.optimizer = torch.optim.Adam(network.parameters())
        self.loss_function = loss_function if isinstance(loss_function, CompoundGraphLoss) else CompoundGraphLoss([loss_function], coefficients=[1])
        validation_loss_function = validation_loss_function if validation_loss_function is not None else loss_function
        evaluation_loss_function = evaluation_loss_function if evaluation_loss_function is not None else loss_function
        self.validation_loss_function = validation_loss_function if isinstance(validation_loss_function, CompoundGraphLoss) else CompoundGraphLoss([validation_loss_function], coefficients=[1])
        self.evaluation_loss_function = evaluation_loss_function if isinstance(evaluation_loss_function, CompoundGraphLoss) else CompoundGraphLoss([evaluation_loss_function], coefficients=[1]) 
        self.num_layers = getattr(network, "num_repeats", network.num_layers)
        self.best_validation_loss = float("inf")
        self.best_network = None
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
        self.network.train()
        loss_dicts = [CompoundGraphLossDict() for _ in range(self.num_layers)]
        for data in loader:
            data = self.transform(data)
            data = data.to(self.device)
            outs = self.network.all_layer_forward(data)
            total_loss = 0
            for idx, out in enumerate(outs):  
                loss_dict = self.forward(out, data, self.loss_function, self.output_activation_function, **kwargs)
                loss_dicts[idx] += loss_dict
                total_loss += loss_dict["Total Loss"]
            total_loss.backward()
            self.optimizer.step()
        for layer_idx, loss_dict in enumerate(loss_dicts, start=1):
            loss_dict.add_means(loader)
            is_last_layer = (layer_idx == len(loss_dicts))
            if self.wandb_run:
                stats = {os.path.join("Train", dataset_name, f"Layer_{layer_idx}", loss_name): loss for loss_name, loss in loss_dict.items()}
                self.wandb_run.log(stats, step=epoch_idx)
                if is_last_layer:
                    stats = {os.path.join("Train", dataset_name, loss_name): loss for loss_name, loss in loss_dict.items()}
                    self.wandb_run.log(stats, step=epoch_idx)
            if verbose:
                print(f"Epoch {epoch_idx}, Probe {layer_idx}, Train Loss: {loss_dict['Total Loss']}")
        return loss_dicts
    
    @torch.no_grad()
    def validation_epoch(
        self, 
        loaders: any,
        epoch_idx: int, 
        verbose: bool=False,
        dataset_name: str="",
        ** kwargs
    ):
        self.network.train()
        total_loss_dict = CompoundGraphLossDict()
        total_loss = 0
        for name, loader in loaders.items():
            for data in loader:
                data = self.transform(data)
                data = data.to(self.device)
                outs = self.network.all_layer_forward(data)
                for idx, out in enumerate(outs):  
                    loss_dict = self.forward(out, data, self.loss_function, self.output_activation_function, **kwargs)
                    total_loss_dict += loss_dict
                    total_loss += loss_dict["Total Loss"]
        if self.wandb_run:
            stats = { 
                os.path.join("Validation", loss_name): loss 
                for loss_name, loss in total_loss_dict.items()
            }
            self.wandb_run.log(stats, step=epoch_idx)
        if verbose:
            print(f"Epoch {epoch_idx}, Validation Loss: {total_loss_dict['Total Loss']}")
        if total_loss < self.best_validation_loss:
            self.best_validation_loss = total_loss
            self.best_network = deepcopy(self.network)
        if self.wandb_run:
            self.wandb_run.log({os.path.join("Validation", "Best Loss"): self.best_validation_loss}, step=epoch_idx)
    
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
        self.network.eval()
        forward = forward or self.forward
        loss_dicts = [CompoundGraphLossDict() for _ in range(self.num_layers)]
        for data in loader:
            data = self.transform(data)
            data = data.to(self.device)
            outs = self.network.all_layer_forward(data)
            for idx, out in enumerate(outs):
                loss_dicts[idx] += self.forward(out, data, self.evaluation_loss_function, self.output_activation_function, **kwargs)
        for layer_idx, loss_dict in enumerate(loss_dicts, start=1):
            loss_dict.add_means(loader)
            is_last_layer = (layer_idx == self.num_layers)
            if self.wandb_run:
                stats = {os.path.join("Test", dataset_name, f"Layer {layer_idx}", loss_name): loss for loss_name, loss in loss_dict.items()}
                self.wandb_run.log(stats, step=epoch_idx)
                if is_last_layer:
                    stats = {os.path.join("Test", dataset_name, loss_name): loss for loss_name, loss in loss_dict.items()}
                    self.wandb_run.log(stats, step=epoch_idx)
            if verbose:
                print(f"Epoch {epoch_idx}, Layer {layer_idx}, Test Loss: {loss_dict['Total Loss']}")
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
        self.network.eval()
        forward = forward or self.forward
        loss_dicts = [CompoundGraphLossDict() for _ in range(self.num_layers)]
        for data in loader:
            data = self.transform(data)
            data = data.to(self.device)
            outs = self.best_network.all_layer_forward(data)
            for idx, out in enumerate(outs):
                loss_dicts[idx] += self.forward(out, data, self.evaluation_loss_function, self.output_activation_function, **kwargs)
        for layer_idx, loss_dict in enumerate(loss_dicts, start=1):
            loss_dict.add_means(loader)
            is_last_layer = (layer_idx == self.num_layers)
            if self.wandb_run:
                stats = {os.path.join("Best", dataset_name, f"Layer {layer_idx}", loss_name): loss for loss_name, loss in loss_dict.items()}
                self.wandb_run.log(stats, step=epoch_idx)
                if is_last_layer:
                    stats = {os.path.join("Best", dataset_name, loss_name): loss for loss_name, loss in loss_dict.items()}
                    self.wandb_run.log(stats, step=epoch_idx)
            if verbose:
                print(f"Epoch {epoch_idx}, Layer {layer_idx}, Best Loss: {loss_dict['Total Loss']}")
        return loss_dicts
    
    @torch.no_grad()
    def eval(
        self, 
        loader: any,
        forward: Optional[callable]=None,
        ** kwargs
    ):
        self.network.eval()
        forward = forward or self.forward
        loss_dicts = [CompoundGraphLossDict() for _ in range(self.num_layers)]
        for data in loader:
            data = self.transform(data)
            data = data.to(self.device)
            outs = self.network.all_layer_forward(data)
            for idx, out in enumerate(outs):
                loss_dicts[idx] += self.forward(out, data, self.evaluation_loss_function, self.output_activation_function, **kwargs)
        for loss_dict in loss_dicts:
            loss_dict.add_means(loader)
        return loss_dicts

    def compute_optimal_loss(
        self, 
        loader: any,
        epoch_idx: int, 
        verbose: bool=False,
        dataset_name: str=""
    ):
        total_loss_dict = CompoundGraphLossDict()
        for data in loader:
            # Return if the data does not have ground truth labels
            if not hasattr(data, "y") or data.y is None: return           
            total_loss_dict += self.evaluation_loss_function(data.y, data)
        # self.scheduler.step()
        total_loss_dict.add_means(loader)
        if self.wandb_run:
            stats = {
                os.path.join("Optimal", dataset_name, loss_name): loss
                for loss_name, loss in total_loss_dict.items()
            }
            self.wandb_run.log(stats, step=epoch_idx)
        if verbose:
            print(f"Epoch {epoch_idx}, Test Loss: {total_loss_dict['Total Loss']}")
        return total_loss_dict["Total Loss"]
    
    @torch.no_grad()
    def get_pred(self, data: pyg.data.Data, **kwargs):
        self.network.eval()
        data = data.to(self.device)
        outs = self.network.all_layer_forward(data)
        preds = []
        for out in outs:
            _, pred = self.forward(out, data, self.loss_function, self.output_activation_function, return_pred=True, **kwargs)
            preds.append(pred)
        return preds
    
    def save_model(self):
        os.makedirs("./models", exist_ok=True)
        torch.save(self.best_network.state_dict(), f"./models/{self.network_name}")

    def load_model(self, name: Optional[str]=None):
        name = name or self.network_name
        self.network.load_state_dict(torch.load(f"./models/{name}", weights_only=True))    
    
