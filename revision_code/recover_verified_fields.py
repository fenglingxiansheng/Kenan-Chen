"""Re-evaluate archived model weights; publish fields only if the legacy raster agrees."""
from pathlib import Path

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "appliedmath_submission/editor_revision_source"


def load_model(folder, index):
    path = folder / f"net{index}.pth"
    if not path.is_file():
        path = folder / f"net{index}{index}.pth"
    sd = torch.load(path, map_location="cpu", weights_only=True)
    weights = [(n, a) for n, a in sd.items() if n.startswith("net.") and n.endswith(".weight")]
    weights.sort(key=lambda t: int(t[0].split(".")[1]))
    layers = []
    for _, weight in weights:
        if layers:
            layers.append(nn.Tanh())
        layers.append(nn.Linear(weight.shape[1], weight.shape[0]))
    model = nn.Module()
    model.net = nn.Sequential(*layers).to(weights[0][1].dtype)
    model.load_state_dict(sd)
    return model.net.eval()


@torch.no_grad()
def fields(folder, sunflower):
    nets = [load_model(folder, i) for i in (1, 2)]
    lo, n = (-1, 200) if sunflower else (0, 100)
    axis = torch.linspace(lo, 1, n, dtype=next(nets[0].parameters()).dtype)
    x, y = torch.meshgrid(axis, axis, indexing="ij")
    if sunflower:
        r = (x*x+y*y).sqrt()
        mask = r > 0.5 + torch.sin(10*torch.atan2(y, x))/7
        exact = r.square()
        exact[mask] = (r[mask]**4 + 0.1*torch.log(2*r[mask]))/10
    else:
        mask = x < .5
        exact = torch.sin(2*torch.pi*x)*(torch.cos(2*torch.pi*y)-1)
        exact[mask] /= 1000
    result = torch.empty_like(exact)
    for net, region in zip(nets, [mask, ~mask]):
        result[region] = net(torch.stack((x[region], y[region]), dim=-1)).squeeze(-1)
    return axis.numpy(), result.numpy(), exact.numpy()


def compare_raster(error, png, box):
    # Verify the original imshow field against the rendered colors, allowing for
    # legacy matrix orientation and interpolation at the pixel boundaries.
    rgb = np.asarray(Image.open(png).convert("RGB").crop(box))/255
    h, w = rgb.shape[:2]
    best = None
    for data in (error, error.T):
        data = (data-data.min())/(data.max()-data.min())
        for values in (data, data[::-1], data[:,::-1], data[::-1,::-1]):
            yr = ((np.arange(h)+.5)*len(values)/h).astype(int)
            xr = ((np.arange(w)+.5)*len(values)/w).astype(int)
            rendered = colormaps["viridis"](values[np.ix_(yr, xr)])[...,:3]
            diff = np.abs(rgb[3:-3,3:-3] - rendered[3:-3,3:-3])
            score = float(diff.mean())
            best = score if best is None else min(best, score)
    return best


def main():
    torch.set_num_threads(2)
    specs = [
        (6, "results-ex3-PINN-PDF_20250901_112954", "model/PINN2.png", (1258,36,1674,542), True),
        (9, "results1_20250822_202404", "ex-1-PINN-pre/PINN-2_results.png", (1243,36,1660,542), False),
        (10, "results-PDF_20250830_163734", "ex-1-ORDM/ORDM.png", (1243,36,1660,542), False),
        (11, "results-HCP_20250826_065359", "ex-1-PINN/OCHRDM.png", (1243,36,1660,542), False),
        (14, "results-ex3-HCP-pre(no_sample)", "ex-3-PINN-pre/domain_PINN3.png", (1258,36,1674,542), True),
        (15, "results-ex3-PINN_20250825_174311", "ex-3-PINN/PINN.png", (1257,36,1662,542), True),
        (16, "results-ex3-HCP_20250827_140934", "ex-3-PINN/domain_HCP3.png", (1258,36,1674,542), True),
    ]
    for num, folder, png, box, sunflower in specs:
        xy, pred, exact = fields(ROOT / folder, sunflower)
        error = np.abs(pred-exact)
        score = compare_raster(error, SOURCE / png, box)
        print(f"Figure {num}: normalized RGB disagreement={score:.4f}; max_abs_error={error.max():.7g}")
        # Conservative visual screen, not proof of bit-for-bit identity.
        if score < 0.015:
            np.savez(Path(__file__).with_name(f"verified_fig_{num:02}.npz"),
                     axis=xy, predicted=pred, exact=exact, error=error,
                     raster_rgb_disagreement=score)
        else:
            print("  Unverified; retain original pixels.")


if __name__ == "__main__":
    main()
