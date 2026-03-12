import torch

class ProbesList(torch.nn.Module):
    def __init__(self, probes: list[torch.nn.Module]):
        super().__init__()
        self.probes = torch.nn.ModuleList(probes)

    def __iter__(self):
        yield from self.probes

    def __len__(self):
        return len(self.probes)