import torch
import torchvision.transforms.functional as F
from torchvision.models.optical_flow import raft_small, Raft_Small_Weights
import numpy as np

def test_raft():
    weights = Raft_Small_Weights.DEFAULT
    transforms = weights.transforms()
    
    # Create dummy images (RGB, H, W)
    img1 = torch.rand(3, 180, 320)
    img2 = torch.rand(3, 180, 320)
    
    model = raft_small(weights=weights, progress=False).eval()
    
    img1_batch, img2_batch = transforms(img1, img2)
    with torch.no_grad():
        flow_predictions = model(img1_batch.unsqueeze(0), img2_batch.unsqueeze(0))
        
    flow = flow_predictions[-1][0].numpy().transpose(1, 2, 0) # (H, W, 2)
    print("Flow shape:", flow.shape)
    print("Done!")

if __name__ == "__main__":
    test_raft()
