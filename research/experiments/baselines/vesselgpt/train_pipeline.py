"""Train the two VesselGPT stages on the study's per-anatomy input lists.

The upstream repository supplies the VQ network, dataset and quantization loss.
This command implements the fixed-epoch study protocol and writes artifacts
consumed by vg_gen.py. Run once per anatomy.
"""
import argparse
from functools import partial
from pathlib import Path
import random

import vg_common


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--list", type=Path, required=True, help="One training .npy path per line")
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--gpu", required=True)
    parser.add_argument("--vq-epochs", type=int, required=True)
    parser.add_argument("--gpt-epochs", type=int, required=True)
    parser.add_argument("--max-tokens", type=int, default=3184)
    parser.add_argument("--order-seed", type=int, default=0)
    return parser.parse_args()


def train_encoder(paths, epochs, path):
    import torch
    from funciones import IntraDataset
    from Stage1.modelsMultitalk.stage1_vocaset import VQAutoEncoder
    from Stage1.metrics.loss import calc_vq_loss

    settings = vg_common.Args()
    encoder = VQAutoEncoder(settings).cuda()
    data = IntraDataset(paths, "/", mode="post_order")
    batches = torch.utils.data.DataLoader(data, shuffle=True, batch_size=1)
    optimizer = torch.optim.AdamW(encoder.parameters(), lr=settings.base_lr)
    for epoch in range(epochs):
        # The archived schedule decays at epoch 200 and freezes after 281.
        for group in optimizer.param_groups:
            group["lr"] = settings.base_lr * (settings.gamma if epoch >= 200 else 1)
        for tree in batches:
            if tree.shape[1] <= 1:
                continue
            tree = tree.cuda()
            prediction, penalty, _ = encoder(tree)
            loss, _ = calc_vq_loss(prediction, tree, quant_loss=penalty,
                                  quant_loss_weight=settings.quant_loss_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite quantizer loss")
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f"VQ epoch {epoch + 1}/{epochs}", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    vg_common.atomic_save({"model_state_dict": encoder.state_dict()}, path)
    return encoder.eval()


def write_tokens(encoder, paths, directory, max_tokens):
    import numpy as np
    import torch

    directory.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        for path in paths:
            rows = np.load(path).reshape(-1, vg_common.K)
            tree = torch.as_tensor(rows, dtype=torch.float32, device="cuda")
            _, codes = encoder.get_quant(tree.unsqueeze(0))
            sequence = codes.flatten().cpu()
            if sequence.numel() <= max_tokens:
                torch.save(sequence, directory / (Path(path).stem + ".tok"))


def train_language_model(directory, epochs, seed, output):
    import numpy as np
    import torch
    from transformers import GPT2Config, GPT2LMHeadModel, get_linear_schedule_with_warmup

    files = sorted(directory.glob("*.tok"))
    if not files:
        raise ValueError(f"No usable training sequences in {directory}")
    random.Random(seed).shuffle(files)
    boundary = torch.tensor([vg_common.EOS])
    sequences = [torch.cat([boundary, torch.load(p, map_location="cpu"), boundary]).long()
                 for p in files]
    context = max(seq.numel() for seq in sequences)
    collate = partial(torch.nn.utils.rnn.pad_sequence, batch_first=True,
                      padding_value=vg_common.PAD)
    batches = torch.utils.data.DataLoader(sequences, batch_size=4, collate_fn=collate)
    np.random.seed(12)
    torch.manual_seed(12)
    model = GPT2LMHeadModel(GPT2Config(
        vocab_size=vg_common.VOCAB, n_embd=512, n_layer=6, n_head=8,
        n_ctx=context, n_positions=context, pad_token_id=vg_common.PAD,
    )).cuda()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    schedule = get_linear_schedule_with_warmup(optimizer, 0, epochs * len(batches))
    for epoch in range(epochs):
        for batch in batches:
            batch = batch.cuda()
            optimizer.zero_grad()
            loss = model(input_ids=batch, attention_mask=batch.ne(vg_common.PAD),
                         labels=batch).loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite token prediction loss")
            loss.backward()
            optimizer.step()
            schedule.step()
        print(f"GPT epoch {epoch + 1}/{epochs}", flush=True)
    model.save_pretrained(output)


def main():
    args = parse_args()
    if min(args.vq_epochs, args.gpt_epochs, args.max_tokens) < 1:
        raise ValueError("Epoch budgets and token cap must be positive")
    vg_common.pin_gpu()
    import numpy as np
    import torch

    paths = [str(Path(line).resolve()) for line in args.list.read_text().splitlines() if line.strip()]
    if not paths or len({Path(p).stem for p in paths}) != len(paths):
        raise ValueError("Expected a nonempty training list with unique file stems")
    if args.run.exists() and any(args.run.iterdir()):
        raise ValueError("Use an empty run directory to avoid mixing training sequences")
    torch.manual_seed(12)
    np.random.seed(12)
    encoder = train_encoder(paths, args.vq_epochs, args.run / "stage1" / f"ep{args.vq_epochs}.pth")
    tokens = args.run / "tok"
    write_tokens(encoder, paths, tokens, args.max_tokens)
    del encoder
    torch.cuda.empty_cache()
    train_language_model(tokens, args.gpt_epochs, args.order_seed, args.run / "gpt2" / f"ep{args.gpt_epochs}")


if __name__ == "__main__":
    main()
