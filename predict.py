import argparse, csv, torch, timm
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image
from pathlib import Path

CLASSES  = ["buildings","forest","glacier","mountain","sea","street"]
IMG_SIZE = 224
MEAN     = [0.485, 0.456, 0.406]
STD      = [0.229, 0.224, 0.225]
DEVICE   = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class IntelSceneNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = timm.create_model("efficientnet_b3", pretrained=False,
                                          num_classes=0, global_pool="")
        with torch.no_grad():
            fd = self.backbone(torch.zeros(1,3,IMG_SIZE,IMG_SIZE)).shape[1]
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.3),
            nn.Linear(fd,512), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
            nn.Dropout(0.2), nn.Linear(512,6))
    def forward(self, x):
        return self.head(self.pool(self.backbone(x)))

tf = T.Compose([T.Resize((IMG_SIZE,IMG_SIZE)), T.ToTensor(), T.Normalize(MEAN,STD)])
fl = T.Compose([T.Resize((IMG_SIZE,IMG_SIZE)), T.RandomHorizontalFlip(p=1.0),
                T.ToTensor(), T.Normalize(MEAN,STD)])

@torch.no_grad()
def predict(model, path):
    img  = Image.open(path).convert("RGB")
    p    = (F.softmax(model(tf(img).unsqueeze(0).to(DEVICE)), dim=1) +
            F.softmax(model(fl(img).unsqueeze(0).to(DEVICE)), dim=1)) / 2
    idx  = p.argmax(1).item()
    return CLASSES[idx], p[0, idx].item()

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",  required=True)
    ap.add_argument("--input",  required=True)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    m = IntelSceneNet().to(DEVICE)
    m.load_state_dict(torch.load(args.model, map_location=DEVICE))
    m.eval()
    with open(args.input) as f:
        rows = list(csv.DictReader(f))
    out = []
    for row in rows:
        cls, conf = predict(m, row["path"])
        out.append({"path": row["path"], "predicted_class": cls,
                    "confidence": f"{conf:.4f}"})
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path","predicted_class","confidence"])
        w.writeheader(); w.writerows(out)
    print(f"Saved {len(out)} predictions to {args.output}")

if __name__ == "__main__":
    main()
