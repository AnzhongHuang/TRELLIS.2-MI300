from typing import *

import numpy as np
import torch
import trimesh


def _optional_import(name: str):
    try:
        return __import__(name, fromlist=["__name__"])
    except ImportError:
        return None


def _to_numpy(value, dtype=None):
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu().numpy()
    elif isinstance(value, (list, tuple)):
        value = np.asarray(value)
    if dtype is not None:
        value = value.astype(dtype, copy=False)
    return value


def _normalize_volume_inputs(
    coords,
    aabb,
    voxel_size=None,
    grid_size=None,
):
    coords_np = _to_numpy(coords, np.float32)
    aabb_np = _to_numpy(aabb, np.float32)
    if voxel_size is not None:
        voxel_size_np = _to_numpy(voxel_size, np.float32).reshape(-1)
        if voxel_size_np.size == 1:
            voxel_size_np = np.repeat(voxel_size_np, 3)
        grid_size_np = np.rint((aabb_np[1] - aabb_np[0]) / voxel_size_np).astype(np.int32)
    else:
        grid_size_np = _to_numpy(grid_size, np.int32).reshape(-1)
        if grid_size_np.size == 1:
            grid_size_np = np.repeat(grid_size_np, 3)
        voxel_size_np = (aabb_np[1] - aabb_np[0]) / grid_size_np
    return coords_np, aabb_np, voxel_size_np.astype(np.float32), grid_size_np.astype(np.int32)


def _cleanup_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    mesh = mesh.copy()
    if hasattr(mesh, "remove_duplicate_faces"):
        try:
            mesh.remove_duplicate_faces()
        except Exception:
            pass
    if hasattr(mesh, "remove_degenerate_faces"):
        try:
            mesh.remove_degenerate_faces()
        except TypeError:
            mesh.remove_degenerate_faces(height=1e-8)
        except Exception:
            pass
    try:
        mesh.remove_unreferenced_vertices()
    except Exception:
        pass
    try:
        trimesh.repair.fill_holes(mesh)
    except Exception:
        pass
    try:
        trimesh.repair.fix_normals(mesh, multibody=True)
    except TypeError:
        trimesh.repair.fix_normals(mesh)
    except Exception:
        pass
    return mesh


def _simplify_mesh(mesh: trimesh.Trimesh, target_count: Optional[int]) -> trimesh.Trimesh:
    if target_count is None or target_count <= 0 or len(mesh.faces) <= target_count:
        return mesh

    simplified = None
    fast_simplification = _optional_import("fast_simplification")
    if fast_simplification is not None:
        reduction = max(0.0, min(1.0, 1.0 - float(target_count) / float(len(mesh.faces))))
        if reduction > 0:
            try:
                vertices, faces = fast_simplification.simplify(
                    mesh.vertices,
                    mesh.faces.astype(np.int32),
                    reduction,
                    target_count=int(target_count),
                )
                simplified = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
            except TypeError:
                try:
                    vertices, faces = fast_simplification.simplify(
                        mesh.vertices,
                        mesh.faces.astype(np.int32),
                        reduction,
                    )
                    simplified = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
                except Exception:
                    simplified = None
            except Exception:
                simplified = None

    if simplified is None and hasattr(mesh, "simplify_quadric_decimation"):
        try:
            simplified = mesh.simplify_quadric_decimation(face_count=int(target_count))
        except TypeError:
            try:
                simplified = mesh.simplify_quadric_decimation(int(target_count))
            except Exception:
                simplified = None
        except Exception:
            simplified = None

    return simplified if simplified is not None else mesh


def _sample_sparse_attrs_at_vertices(
    vertices: np.ndarray,
    coords: np.ndarray,
    attrs: np.ndarray,
    aabb: np.ndarray,
    voxel_size: np.ndarray,
) -> np.ndarray:
    query = (vertices - aabb[0]) / voxel_size
    query = np.clip(query, 0.0, coords.max(axis=0, keepdims=False))

    scipy_spatial = _optional_import("scipy.spatial")
    if scipy_spatial is not None and hasattr(scipy_spatial, "cKDTree"):
        tree = scipy_spatial.cKDTree(coords.astype(np.float32))
        _, indices = tree.query(query.astype(np.float32), k=1, workers=-1)
        return attrs[indices]

    coord_to_index = {tuple(coord.astype(np.int32)): i for i, coord in enumerate(coords)}
    rounded = np.rint(query).astype(np.int32)
    out = np.zeros((vertices.shape[0], attrs.shape[1]), dtype=attrs.dtype)
    for i, coord in enumerate(rounded):
        idx = coord_to_index.get(tuple(coord))
        if idx is not None:
            out[i] = attrs[idx]
    return out


def _attrs_to_vertex_colors(sampled_attrs: np.ndarray, attr_layout: Dict[str, slice]) -> np.ndarray:
    base_color = sampled_attrs[:, attr_layout["base_color"]]
    if base_color.shape[1] == 1:
        base_color = np.repeat(base_color, 3, axis=1)

    alpha_slice = attr_layout.get("alpha")
    if alpha_slice is None:
        alpha = np.ones((sampled_attrs.shape[0], 1), dtype=np.float32)
    else:
        alpha = sampled_attrs[:, alpha_slice]
        if alpha.ndim == 1:
            alpha = alpha[:, None]

    rgba = np.concatenate([base_color[:, :3], alpha[:, :1]], axis=1)
    return np.clip(rgba * 255.0, 0, 255).astype(np.uint8)


def _flip_for_glb(vertices: np.ndarray) -> np.ndarray:
    vertices = vertices.copy()
    y = vertices[:, 1].copy()
    z = vertices[:, 2].copy()
    vertices[:, 1] = z
    vertices[:, 2] = -y
    return vertices


def build_vertex_colored_mesh(
    vertices,
    faces,
    coords,
    attrs,
    attr_layout: Dict[str, slice],
    aabb,
    voxel_size=None,
    grid_size=None,
    decimation_target: Optional[int] = None,
) -> trimesh.Trimesh:
    vertices_np = _to_numpy(vertices, np.float32)
    faces_np = _to_numpy(faces, np.int64)
    attrs_np = _to_numpy(attrs, np.float32)
    coords_np, aabb_np, voxel_size_np, _ = _normalize_volume_inputs(coords, aabb, voxel_size=voxel_size, grid_size=grid_size)

    mesh = trimesh.Trimesh(vertices=vertices_np, faces=faces_np, process=False)
    mesh = _cleanup_mesh(mesh)
    mesh = _simplify_mesh(mesh, decimation_target)
    mesh = _cleanup_mesh(mesh)

    sampled_attrs = _sample_sparse_attrs_at_vertices(
        mesh.vertices.astype(np.float32),
        coords_np,
        attrs_np,
        aabb_np,
        voxel_size_np,
    )
    vertex_colors = _attrs_to_vertex_colors(sampled_attrs, attr_layout)

    out_mesh = trimesh.Trimesh(
        vertices=_flip_for_glb(mesh.vertices.astype(np.float32)),
        faces=mesh.faces.astype(np.int64),
        process=False,
    )
    out_mesh.visual = trimesh.visual.ColorVisuals(mesh=out_mesh, vertex_colors=vertex_colors)
    return out_mesh


def to_glb_cpu(
    vertices: torch.Tensor,
    faces: torch.Tensor,
    attr_volume: torch.Tensor,
    coords: torch.Tensor,
    attr_layout: Dict[str, slice],
    aabb: Union[list, tuple, np.ndarray, torch.Tensor],
    voxel_size: Union[float, list, tuple, np.ndarray, torch.Tensor] = None,
    grid_size: Union[int, list, tuple, np.ndarray, torch.Tensor] = None,
    decimation_target: int = 1000000,
    texture_size: int = 2048,
    remesh: bool = False,
    remesh_band: float = 1,
    remesh_project: float = 0.9,
    mesh_cluster_threshold_cone_half_angle_rad=np.radians(90.0),
    mesh_cluster_refine_iterations=0,
    mesh_cluster_global_iterations=1,
    mesh_cluster_smooth_strength=1,
    verbose: bool = False,
    use_tqdm: bool = False,
):
    del texture_size
    del remesh
    del remesh_band
    del remesh_project
    del mesh_cluster_threshold_cone_half_angle_rad
    del mesh_cluster_refine_iterations
    del mesh_cluster_global_iterations
    del mesh_cluster_smooth_strength
    del verbose
    del use_tqdm
    return build_vertex_colored_mesh(
        vertices=vertices,
        faces=faces,
        coords=coords,
        attrs=attr_volume,
        attr_layout=attr_layout,
        aabb=aabb,
        voxel_size=voxel_size,
        grid_size=grid_size,
        decimation_target=decimation_target,
    )
