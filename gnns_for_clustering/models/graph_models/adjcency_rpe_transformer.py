"""
    Code adapted from https://github.com/blackmit/graph_transformers/blob/main/graphgps/layer/rpe_transformer_layer.py
"""
import torch
import torch_geometric as pyg
from typing import Optional


# Permutes from (batch, node, node, head) to (batch, head, node, node)
BATCH_HEAD_NODE_NODE = (0, 3, 1, 2)

class RPEMultiHeadAttentionLayer(torch.nn.Module):
    def __init__(self, embed_dim, num_heads, dropout=0.1, use_bias=True):
        super(RPEMultiHeadAttentionLayer, self).__init__()
        
        self.embed_dim = embed_dim 
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == self.embed_dim, "embed_dim must be divisible by num_heads"
        self.dropout = torch.nn.Dropout(dropout)
        
        self.Q = torch.nn.Linear(embed_dim, embed_dim, bias=use_bias)
        self.K = torch.nn.Linear(embed_dim, embed_dim, bias=use_bias)
        self.V = torch.nn.Linear(embed_dim, embed_dim, bias=use_bias)
        self.fc_out = torch.nn.Linear(embed_dim, embed_dim, bias=use_bias)  # Final output layer

    def forward(self, X, real_nodes=None, attn_mult=None, attn_add=None):
        batch_size = X.size(0)
        
        Q_h = self.Q(X)
        K_h = self.K(X)
        V_h = self.V(X)
        
        Q_h = Q_h.view(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        K_h = K_h.view(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        V_h = V_h.view(batch_size, -1, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        
        # Attention calculation
        score = torch.matmul(Q_h, K_h.permute(0, 1, 3, 2)) / (self.head_dim ** 0.5)
        if real_nodes is not None:
            real_nodes = real_nodes.unsqueeze(1).unsqueeze(-1)
            score = score * real_nodes

        if attn_add is not None:
            score = score + attn_add
        
        score = torch.nn.functional.softmax(score, dim=-1)
        
        if attn_mult is not None:
            score = score * attn_mult
        
        score = self.dropout(score)
        
        # Output calculation
        output = torch.matmul(score, V_h)
        output = output.permute(0, 2, 1, 3).contiguous().view(batch_size, -1, self.embed_dim)
        output = self.fc_out(output)  # Final linear transformation
        
        return output

class AdjacencyRPEEncoderLayer(torch.nn.Module):
    def __init__(self, num_heads : int):
        """ Layer for encoding RPEs for RPE Transformer """
        super().__init__()
        self.embedding = torch.nn.Embedding(2, num_heads)

    def forward(self, adjacency : torch.Tensor) -> torch.Tensor:
        return self.embedding(adjacency).permute(BATCH_HEAD_NODE_NODE)
    
class AdjacencyRPETransformerLayer(torch.nn.Module):
    def __init__(
        self, 
        embed_dim : int,
        num_heads: int, 
        dropout: float,
        attention_dropout: float, 
        mlp_dropout: float,
        use_add_bias: bool,
        use_mult_bias: bool
    ):
        """ Implementation of the RPE Transformer layer.

        This layer is based on the implementation of the Graphormer at:
            https://github.com/microsoft/Graphormer/tree/v1.0
        as well as the implementation of the RPE Transformer layer at:
            https://github.com/lsj2408/Graphormer-GD

        Args:
            embed_dim: The number of hidden dimensions of the model
            distance_encoder_hidden_dim: The number of hidden dimensions of the distance encoder
            num_heads: The number of heads of the transformer model
            num_kernels : The number of Gaussian kernels for the distance encoder
            num_rpes : The number of different RPEs 
            dropout: Dropout applied after the attention and after the MLP
            attention_dropout: Dropout applied within the attention
            mlp_dropout: Dropout applied within the MLP
            use_gaussians: Whether or not to use Gaussians in the distance encoder
            use_add_bias: Whether or not to use additive bias 
            use_mult_bias: Whether or not to use mulitiplicative bias 
        """
        super().__init__()
        self.attention = RPEMultiHeadAttentionLayer(
            embed_dim,
            num_heads,
            attention_dropout,
        )
        self.use_add_bias = use_add_bias
        self.use_mult_bias = use_mult_bias
        if use_add_bias:
            self.add_bias_encoder = AdjacencyRPEEncoderLayer(num_heads)
        if use_mult_bias:
            self.mult_bias_encoder = AdjacencyRPEEncoderLayer(num_heads)
        
        self.input_norm = torch.nn.LayerNorm(embed_dim)
        self.dropout = torch.nn.Dropout(dropout)

        # We follow the GDGraphormer paper in that all hidden dims are
        # equal to the embedding dim
        self.mlp = torch.nn.Sequential(
            torch.nn.LayerNorm(embed_dim),
            torch.nn.Linear(embed_dim, embed_dim),
            torch.nn.GELU(),
            torch.nn.Dropout(mlp_dropout),
            torch.nn.Linear(embed_dim, embed_dim),
            torch.nn.Dropout(dropout),
        )

    def forward(self, X: torch.Tensor, rpe: torch.Tensor):
        mult_bias = self.mult_bias_encoder(rpe) if self.use_mult_bias else None
        add_bias = self.add_bias_encoder(rpe) if self.use_add_bias else None
        Y = self.input_norm(X)
        Y = self.attention(
            Y, 
            attn_mult=mult_bias,
            attn_add=add_bias
        )
        X = self.dropout(Y) + X
        X = self.mlp(X) + X
        return X
    
class AdjacencyRPETransformer(torch.nn.Module):
    def __init__(
        self,
        input_dim : int,
        embed_dim : int,
        output_dim : int, 
        num_heads : int,
        num_layers : int,
        dropout : float=0.0,
        use_add_bias: bool=True,
        use_mult_bias: bool=True
    ):
        super(AdjacencyRPETransformer, self).__init__()
        self.in_channels = input_dim
        self.embed_channels = embed_dim
        self.out_channels = output_dim
        self.encoder = torch.nn.Linear(input_dim, embed_dim)
        self.layers = torch.nn.ModuleList([
            AdjacencyRPETransformerLayer(
                embed_dim=embed_dim,
                num_heads=num_heads, 
                dropout=dropout,
                attention_dropout=dropout, 
                mlp_dropout=dropout,
                use_add_bias=use_add_bias,
                use_mult_bias=use_mult_bias
            )
            for _ in range(num_layers)
        ])
        self.decoder = torch.nn.Linear(embed_dim, output_dim)
    
    def forward(self, data: pyg.data.Data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x, real_nodes = pyg.utils.to_dense_batch(x, batch)
        adj = pyg.utils.to_dense_adj(edge_index, batch).long()
        x = self.encoder(x)
        for layer in self.layers:
            x = layer(x, adj)
        x = self.decoder(x)
        return x[real_nodes]
    
    def partial_forward(self, data: pyg.data.Data):
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x, real_nodes = pyg.utils.to_dense_batch(x, batch)
        adj = pyg.utils.to_dense_adj(edge_index, batch).long()
        x = self.encoder(x)
        xs = [x[real_nodes]]
        for layer in self.layers:
            x = layer(x, adj)
            xs.append(x[real_nodes])
        return xs