import torch

def project_onto_principal_components(X: torch.Tensor, k: torch.Tensor):
    """
    Projects an n x d tensor X onto its first k principal components along the d axis.

    Args:
        X (torch.Tensor): Input tensor of shape (n, d).
        k (int): Number of principal components to keep.

    Returns:
        torch.Tensor: The projection of X onto its first k principal components, shape (n, k).
    """
    X_centered = X - torch.mean(X, dim=0, keepdim=True)
    U, S, Vh = torch.linalg.svd(X_centered, full_matrices=False)
    principal_components = Vh[:k, :].T  # Shape: (d, k)
    X_projected = torch.matmul(X_centered, principal_components)
    return X_projected