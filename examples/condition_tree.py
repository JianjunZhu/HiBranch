"""Exercise topology generation, subtree completion and attribute guidance on synthetic inputs."""
import numpy as np
import torch

from hibranch import attributes, topology


def main():
    torch.manual_seed(23)
    torch.set_num_threads(1)
    model = topology.PriorV3(7, 1, kmax=4).double().eval()
    # Entirely synthetic leaf-count distribution, anatomy label and network parameters.
    frequency = np.ones((2, topology.NBUCKET))
    frequency[:, 0] = 3000
    lp = np.log(frequency / frequency.sum(axis=1, keepdims=True))
    widths = np.log(np.diff(topology.EDGES))
    prior = topology.Prior(model, ["synthetic"], lp, widths, {"airway": 16})

    jobs = [dict(an="airway", ai=0, di=0, i=0)]
    trees, _ = topology.sample_all3(model, jobs, 101, prior.caps, lp, widths)
    assert "error" not in trees[0]
    generated = trees[0]["nchild"]
    assert generated.sum() == len(generated) - 1

    # A bifurcating observed tree. Branch 2 is marked as a known cut interface.
    observed = np.array([1, 2, 0, 0])
    result = topology.complete(prior, observed, [2], "airway", "synthetic", [122], verify=True)
    assert result["stub_info"][2]["n_new"] >= 1
    observed_slots = result["obs_pos"]
    parents = topology.struct(result["nchild"])["gp"]
    np.testing.assert_array_equal(parents[observed_slots], observed_slots[topology.struct(observed)["gp"]])
    assert result["verify_maxdiff_sample_vs_teacher"] < 1e-8
    assert result["verify_maxdiff_posterior"] < 1e-8

    # One synthetic straight branch of length 3; the second token is its branch.
    x = torch.zeros((1, 2, 17), dtype=torch.double)
    x[0, 1, [0, 3, 6, 9]] = torch.arange(4, dtype=torch.double)
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[:, 1, :] = True
    branch = mask[:, :, 0]
    batch = dict(e4_c=torch.tensor([[-1, -1]]), e4_tgt=torch.tensor([[3.2]]), e4_sd=torch.ones((1, 1)))
    def decoder(tokens, batch, mode):
        return dict(Pl=tokens[:, :, :12].reshape(1, 2, 4, 3),
                    sb=tokens[:, :, 12].exp(), br=branch, isroot=branch)
    changed = attributes.attribute_step(decoder, batch, x, mask, ["length"], gamma=1.0)
    def length(tokens):
        return attributes.attrs_geom(**decoder(tokens, batch, "jump"), c12=batch["e4_c"])["length"].item()
    assert abs(length(changed) - 3.2) < 1e-6
    assert torch.equal(x[:, :, 13:], changed[:, :, 13:])
    assert torch.equal(x[:, 0], changed[:, 0])
    print(f"Synthetic class-conditioned topology: {len(generated)-1} branches")
    print(f"Synthetic completion: {len(observed)-1} observed, {len(result['nchild'])-len(observed)} added")
    print(f"Attribute guidance: length {length(x):.2f} to {length(changed):.2f}; pinned and surface slots preserved")


if __name__ == "__main__":
    main()
