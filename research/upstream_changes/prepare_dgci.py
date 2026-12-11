"""Build the DGCI study overlay from the pinned author's checkout, leaving that checkout intact."""
from pathlib import Path


def prepare(repo, out):
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train", "dcinet", "training_loop_dgci", "sdf_meshing"):
        text = (repo / f"{name}.py").read_text()
        if name == "train":
            start = "sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))"
            text = text.replace(start,
                "from pathlib import Path\n"
                "here = Path(__file__).resolve().parent\n"
                f"sys.path[:0] = [str(here), {str(repo.resolve())!r}, str(here.parent / 'vendor')]")
            text = text.replace("os.environ['CUDA_VISIBLE_DEVICES'] = '0,1'",
                                "if 'DGCI_GPU' in os.environ:\n    os.environ['CUDA_VISIBLE_DEVICES'] = os.environ['DGCI_GPU']")
        elif name == "dcinet":
            text = text.replace("from pytorch3d.ops.marching_cubes import marching_cubes, marching_cubes_naive", "")
            text = text.replace("sdf_stage = self.sdf_net", "sdf_stage1 = self.sdf_net")
        elif name == "training_loop_dgci":
            text = text.replace("assert (not (has_nan))", "assert torch.isfinite(train_loss).all(), 'non-finite training loss'")
        elif name == "sdf_meshing":
            marker = "    return convert_sdf_samples_to_ply("
            text = text.replace(marker, "    if not (sdf_values.min() < level < sdf_values.max()):\n        return None, None\n" + marker)
            text = text.replace("marching_cubes_lewiner(", "marching_cubes(")
            text = text.replace("return verts", "return mesh_points, faces")
        dest = out / f"{name}.py"
        dest.write_text(text)
    (out / "modules.py").write_text("from DCI_Modules import *\n")
