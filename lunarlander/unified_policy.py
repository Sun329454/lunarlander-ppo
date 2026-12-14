"""Guard frozen inference and preserve the trained policy computation."""
import numpy as np
import torch

def actor(model):
    """Single-env frozen inference without per-step Torch dispatch."""
    layers=[(layer.weight.detach().numpy().T.copy(),layer.bias.detach().numpy().copy())
            for layer in [*model.policy.mlp_extractor.policy_net,model.policy.action_net]
            if isinstance(layer,torch.nn.Linear)]
    def predict(x):
        if not np.isfinite(x).all():raise ValueError('Nonfinite policy observation')
        for w,b in layers[:-1]:
            x=np.tanh(x@w+b)
            if not np.isfinite(x).all():raise ValueError('Nonfinite policy hidden state')
        w,b=layers[-1]
        logits=x@w+b
        if not np.isfinite(logits).all():raise ValueError('Nonfinite policy logits')
        return int(np.argmax(logits))
    return predict

