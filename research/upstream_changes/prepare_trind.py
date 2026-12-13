"""Defer the optional FID metric in the pinned TrIND checkout."""

import subprocess


def prepare(checkout):
    path = checkout / "src/utils.py"
    original = subprocess.check_output(
        ["git", "-C", checkout, "show", "HEAD:src/utils.py"], text=True
    )
    # The upstream module downloads Inception weights on import and looks up
    # PointNet in a developer directory. The study adapter never calls FID.
    source = original[:original.index("from .torchmetrics_fid import")] + original[original.index("def init_weights("):]
    start = source.index("    batch_size = 10", source.index("def calculate_fid_3d("))
    end = source.index("    point_net.load_state_dict", start)
    source = source[:start] + '''    from .torchmetrics_fid import FrechetInceptionDistance

    if not os.path.isfile(path):
        raise FileNotFoundError(path)
    fid = FrechetInceptionDistance(reset_real_features=True, feature_extractor_weights_path=path)
    batch_size = 10
    point_net = pointnet2_cls_ssg.get_model(40, normal_channel=False)
    checkpoint = torch.load(path, map_location=sample_pcs.device)
''' + source[end:]
    current = path.read_text()
    if current == source:
        return
    if current != original:
        raise ValueError(f"Preserve local edits in {path} before preparing TrIND")
    path.write_text(source)
