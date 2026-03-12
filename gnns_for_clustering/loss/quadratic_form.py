import torch 
import torch_geometric as pyg 
from typing import Optional

class QuadraticForm(torch.nn.Module):
    def __init__(self):
        super(QuadraticForm, self).__init__()

    def forward(
        self,
        x: torch.Tensor,
        A_index: torch.Tensor,
        A_attr: Optional[torch.Tensor] = None,
        batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        x = pyg.utils.to_dense_batch(x, batch)[0]
        A = pyg.utils.to_dense_adj(A_index, batch, A_attr)
        return torch.einsum("bn...,bnm,bm...->b...", x, A, x) 
    
if __name__=="__main__":
    import networkx as nx
    n = 10
    G = pyg.utils.convert.from_networkx(nx.complete_graph(n))
    loader = pyg.loader.DataLoader([G, G], batch_size=2)
    loss = QuadraticForm()
    x = torch.randn(2*n)
    for batch in loader:    
        xLx_qf = loss(x, batch.edge_index, batch=batch.batch)
        print(xLx_qf)
    L = torch.ones(n, n) - torch.eye(n)
    xLx = x[:10] @ L @ x[:10]
    print(xLx)
    xLx = x[10:] @ L @ x[10:]
    print(xLx)
    
