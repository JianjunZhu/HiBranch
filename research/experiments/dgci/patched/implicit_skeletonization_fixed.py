"""Map world-coordinate mesh vertices onto the physical grid of a reference image."""
import numpy as np
import SimpleITK as sitk
import trimesh
from scipy.ndimage import binary_fill_holes


def implicit_skeleton_fixed(in_mesh_path, image_in_nii_path, image_out_nii_path=None,
                            subdiv=2, fill=True, mesh_is_world_mm=True):
    if not mesh_is_world_mm:
        raise ValueError("Denormalize the mesh into physical coordinates first.")
    image = sitk.ReadImage(image_in_nii_path)
    vertices_mesh = trimesh.load(in_mesh_path, process=False)
    points, faces = vertices_mesh.vertices, vertices_mesh.faces
    for _ in range(subdiv):
        points, faces = trimesh.remesh.subdivide_loop(points, faces, iterations=1)
    # The NIfTI physical transform uses xyz coordinates; array indexing uses zyx.
    direction = np.asarray(image.GetDirection()).reshape(3, 3)
    transform = direction @ np.diag(image.GetSpacing())
    xyz = np.linalg.solve(transform, (points - image.GetOrigin()).T).T
    indices = np.rint(xyz).astype(np.int64)
    inside = np.all((indices >= 0) & (indices < image.GetSize()), axis=1)
    output = np.zeros(image.GetSize()[::-1], dtype=np.uint8)
    output[tuple(indices[inside].T[::-1])] = 1
    if fill:
        output = binary_fill_holes(output).astype(np.uint8)
    if image_out_nii_path is not None:
        result = sitk.GetImageFromArray(output)
        result.CopyInformation(image)
        sitk.WriteImage(result, str(image_out_nii_path), True)
    return output
