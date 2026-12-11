"""Exercise the branch-content network and DDIM on an artificial three-branch tree."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from hibranch import content_diffusion as cd


def synthetic_batch():
    topology = cd.stream_to_gen(np.array([-1, 0, 0]))
    numbers = ("nchild", "gpar", "depth", "sib", "rootid")
    batch = {key: torch.from_numpy(topology[key])[None] for key in numbers}
    batch["valid"] = torch.ones(1, 4, dtype=torch.bool)
    batch["em"] = torch.ones(1, 4, 17, dtype=torch.bool)
    batch["em"][:, 0] = False
    batch["em"][:, 2:, 9:12] = False
    batch["an"] = batch["ds"] = torch.zeros(1, dtype=torch.long)
    batch["Fr"] = torch.eye(3).unsqueeze(0)
    batch["pose"] = torch.cat([batch["Fr"].flatten(), torch.zeros(4)])[None]
    features, _ = cd.sf_raw(topology["nchild"], topology["gpar"])
    batch["sf"] = torch.tensor(features, dtype=torch.float32)[None]
    return batch


def sample(configuration=None, state=None, steps=5):
    torch.manual_seed(9)
    torch.set_num_threads(1)
    # Match the research inference path with autograd disabled.
    torch.backends.mha.set_fastpath_enabled(False)
    if configuration:
        config = json.loads(Path(configuration).read_text())
        backbone = cd.Cfg(**config["cfg"])
        model = cd.DenoiserD(backbone, gcfg=config["gcfg"], **config["xcfg"])
        model.load_state_dict(
            torch.load(state, map_location="cpu", weights_only=True), strict=True
        )
    else:
        backbone = cd.Cfg(
            d=32,
            heads=4,
            n_content=2,
            d_in=16,
            n_query=0,
            n_inner=0,
            drop=0,
            anats=["synthetic"],
            datasets=[],
        )
        conditioning = dict(
            pose_cond=True,
            struct_feats=True,
            self_cond=True,
            arm="A0",
            d_g=16,
            geo_drop=0.1,
        )
        model = cd.DenoiserD(
            backbone,
            17,
            [3.0] * 17,
            conditioning,
            te_d=32,
            te_layers=1,
            te_heads=4,
            nfq=2,
            t_sin=4,
        )
    model.eval()
    kinds = ("root", "child")
    # Synthetic normalization deliberately avoids any training data or per-subject codes.
    stats = {"synthetic": {k: dict(mu=[0.0] * 12, sd=[1.0] * 12) for k in kinds}}
    decoder = cd.R12Decoder(
        np.zeros(17),
        np.ones(17),
        k=4,
        clip=model.clip.tolist(),
        rn_stats=stats,
        anats=["synthetic"],
    )
    b = synthetic_batch()
    fixed = torch.zeros(1, 4, 17)
    fixed[:, 1, 12] = 0.25
    mask = torch.zeros_like(b["em"])
    mask[:, 1, 12] = True
    result = cd.ddim(
        model,
        decoder,
        cd.Sched(torch.device("cpu")),
        b,
        torch.randn(1, 4, 17),
        steps,
        cv=cd.build_cv(model, b),
        known=fixed,
        kmask=mask,
    )
    if (
        not torch.isfinite(result).all()
        or result[0, 1, 12] != 0.25
        or result[~b["em"]].any()
    ):
        raise RuntimeError("Invalid sampled tokens or branch mask")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--configuration", help="JSON with cfg, xcfg and gcfg from the content model"
    )
    parser.add_argument(
        "--state", help="Tensor-only EMA state dict matching the architecture"
    )
    parser.add_argument(
        "--steps", type=int, default=5, choices=range(2, 1001), metavar="2..1000"
    )
    args = parser.parse_args()
    if bool(args.configuration) != bool(args.state):
        parser.error("--configuration and --state must be supplied together")
    tokens = sample(args.configuration, args.state, args.steps)
    print(
        f"Three synthetic branches, {tokens.shape[-1]} tokens per branch; constrained log-scale = {tokens[0,1,12]:.2f}."
    )
