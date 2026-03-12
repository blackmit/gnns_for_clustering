import torch
from typing import Union

class KMeansLoss(torch.nn.Module): 
    def __init__(self):
        super(KMeansLoss, self).__init__()

    def forward(
        self, 
        X: torch.Tensor, 
        pred: torch.Tensor,
        centers: torch.Tensor,
    ) -> torch.Tensor:
        """ Compute the k-Means loss of a point set X for a center assignment pred
        
        k-Means Loss is traditionally calculated when each point is assigned to a cluster.
        This method generalizes this to the case 
        that we merely have probabilities that each point is in a given cluster.
        Specifically, pred will be the probabilities p_{ij} that point X_i is in cluster j.
        The loss is then the weighted loss
        $$
            loss = \sum_{i=1}^{n} \sum_{j=1}^{k} p_{ij}*\| X_i - C_j \|^2
        $$

        Args:
            X (torch.Tensor): A (batch size) x (num points) x dimension tensor of points
            pred (torch.Tensor): A (batch size) x (num points) x (num clusters) tensor of probabilities
            centers (torch.Tensor): A (batch size) x (num clusters) x dimension tensor of centers
        """
        distances = torch.cdist(X, centers)
        distances = distances*distances
        loss = torch.sum(distances*pred)
        return loss


if __name__ == "__main__":
    X = torch.randn(6, 100, 10)
    pred = torch.nn.functional.softmax(torch.randn(6, 100, 3), dim=1)
    centers = torch.randn(6, 3, 10)
    loss_fn = KMeansLoss()
    loss = loss_fn(X, pred, centers)
    print(loss)
    