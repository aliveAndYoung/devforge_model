import torch
from torch import nn
import torch.nn.functional as F

from src.config import TASK_CLASS_MAP, TaskName


class GCNConv(nn.Module):
    """Pure-PyTorch GCNConv matching torch_geometric.nn.GCNConv state_dict keys."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.lin = nn.Linear(in_channels, out_channels, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_channels))

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        num_nodes = x.size(0)
        x = self.lin(x)

        # Add self-loops
        loop = torch.arange(num_nodes, device=x.device, dtype=edge_index.dtype)
        self_loops = torch.stack([loop, loop], dim=0)
        ei = torch.cat([edge_index, self_loops], dim=1) if edge_index.numel() > 0 else self_loops

        row, col = ei[0], ei[1]
        deg = torch.zeros(num_nodes, device=x.device, dtype=x.dtype)
        deg.index_add_(0, col, torch.ones(col.size(0), device=x.device, dtype=x.dtype))
        deg_inv_sqrt = deg.pow(-0.5)
        deg_inv_sqrt.masked_fill_(torch.isinf(deg_inv_sqrt), 0.0)
        norm = deg_inv_sqrt[row] * deg_inv_sqrt[col]

        out = torch.zeros_like(x)
        out.index_add_(0, col, x[row] * norm.unsqueeze(-1))
        return out + self.bias


def global_mean_pool(x: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    num_graphs = int(batch.max().item()) + 1 if batch.numel() > 0 else 1
    out = torch.zeros((num_graphs, x.size(-1)), device=x.device, dtype=x.dtype)
    counts = torch.zeros(num_graphs, device=x.device, dtype=x.dtype)
    out.index_add_(0, batch, x)
    counts.index_add_(0, batch, torch.ones(batch.size(0), device=x.device, dtype=x.dtype))
    return out / counts.clamp(min=1.0).unsqueeze(-1)


class GraphV1EmbLarge(nn.Module):
    """GCN-based AST classifier with learned node-type embeddings."""

    def __init__(self, task: TaskName = "a", num_node_types: int = 2**16):
        super().__init__()
        in_channels = 5
        embed_dim = 128

        self.node_type_embedding = nn.Embedding(num_node_types, embed_dim)
        in_gnn = embed_dim + in_channels - 1

        self.c1 = GCNConv(in_gnn, 2048)
        self.c2 = GCNConv(2048, 1024)
        self.c3 = GCNConv(1024, 1024)
        self.h1 = nn.Linear(1024, 1024)
        self.h2 = nn.Linear(1024, 1024)
        self.h3 = nn.Linear(1024, 512)
        self.o = nn.Linear(512, TASK_CLASS_MAP[task])
        self.dropout = 0.1

    def forward_with_embedding(self, data) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, graph_embedding) for classification and representation export."""
        x, edge_index = data.x, data.edge_index

        if hasattr(data, "batch") and data.batch is not None:
            batch = data.batch
        else:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)

        node_type_ids = x[:, 0].long()
        other_feats = x[:, 1:]

        type_emb = self.node_type_embedding(node_type_ids)
        x = torch.cat([type_emb, other_feats], dim=-1)

        x = F.relu(self.c1(x, edge_index))
        x = F.dropout(x, p=self.dropout, training=self.training)

        x = F.relu(self.c2(x, edge_index))
        x = F.relu(self.c3(x, edge_index))

        x = global_mean_pool(x, batch)
        x = F.relu(self.h1(x))
        x = F.relu(self.h2(x))
        embedding = F.relu(self.h3(x))
        logits = self.o(embedding)
        return logits, embedding

    def forward(self, data):
        logits, _ = self.forward_with_embedding(data)
        return logits
