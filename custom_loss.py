import torch

class FocalLoss(torch.nn.Module):
    """
    Credits to: https://github.com/ashawkey/FocalLoss.pytorch
    Paper: https://arxiv.org/abs/1708.02002
    """
    def __init__(self, gamma=2, weight=None, reduction="mean"):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.weight = weight
        self.reduction = reduction

    def forward(self, input, target):
        """
        input: [N, C], float32
        target: [N, ], int64
        """
        logpt = torch.nn.functional.log_softmax(input, dim=1)
        pt = torch.exp(logpt)
        logpt = (1-pt)**self.gamma * logpt
        loss = torch.nn.functional.nll_loss(logpt, target, self.weight)
        return loss