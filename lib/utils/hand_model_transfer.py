from pathlib import Path

import numpy as np
import trimesh


def close_wrist(vertices, faces):
    """Add a triangle fan over the single open wrist boundary."""
    directed = np.concatenate((faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]))
    _, inverse, counts = np.unique(np.sort(directed, axis=1), axis=0,
                                   return_inverse=True, return_counts=True)
    boundary = directed[counts[inverse] == 1]
    if len(boundary) == 0:
        return vertices, faces, False
    degree = np.bincount(boundary.reshape(-1), minlength=len(vertices))
    if not np.all(degree[degree > 0] == 2):
        raise ValueError("Hand mesh has a non-manifold wrist boundary")
    center = vertices[np.unique(boundary)].mean(axis=0)
    cap = np.column_stack((boundary[:, 1], boundary[:, 0],
                           np.full(len(boundary), len(vertices), dtype=faces.dtype)))
    return np.vstack((vertices, center)), np.vstack((faces, cap)), True


def mano_reference():
    import torch

    from lib.utils.human_models import mano
    from lib.utils.mano_utils import change_flat_hand_mean

    hand_pose = change_flat_hand_mean(np.zeros(48), remove=True)
    with torch.no_grad():
        output = mano.layer["right"](
            betas=torch.zeros(1, 10),
            hand_pose=torch.from_numpy(hand_pose[None, 3:]).float(),
            global_orient=torch.zeros(1, 3),
            transl=torch.zeros(1, 3),
        )
    vertices = output.vertices[0].numpy()
    landmarks = output.joints[0].numpy()[[0, 15, 3, 6, 12, 9]]
    return vertices, np.asarray(mano.watertight_face["right"]), landmarks


def align_landmarks(vertices, landmarks, reference):
    source_center = landmarks.mean(axis=0)
    target_center = reference.mean(axis=0)
    source = landmarks - source_center
    target = reference - target_center
    u, singular, vt = np.linalg.svd(source.T @ target)
    correction = np.diag([1.0, 1.0, np.sign(np.linalg.det(u @ vt))])
    rotation = u @ correction @ vt
    scale = np.sum(singular * np.diag(correction)) / np.sum(source ** 2)
    return (vertices - source_center) @ rotation * scale + target_center


def load_hand_model_transfer(name, directory="data/hand_models"):
    path = Path(directory) / f"{name}_neutral.npz"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} is missing. Run bash scripts/download_demo_base_data.sh first."
        )
    with np.load(path) as data:
        vertices = data["vertices"]
        faces = data["faces"]
        landmarks = data["landmarks"]
        source_ids = data["source_ids"] if "source_ids" in data else None
        weights = data["weights"] if "weights" in data else None
    mano_vertices, mano_faces, mano_landmarks = mano_reference()
    vertices = align_landmarks(vertices, landmarks, mano_landmarks)
    if source_ids is None:
        mano_mesh = trimesh.Trimesh(vertices=mano_vertices, faces=mano_faces, process=False)
        closest, _, triangle = trimesh.proximity.closest_point(mano_mesh, vertices)
        source_ids = mano_faces[triangle]
        weights = trimesh.triangles.points_to_barycentric(mano_vertices[source_ids], closest)
        weights = np.clip(weights, 0, 1)
        weights /= weights.sum(axis=1, keepdims=True)
    vertices, faces, capped = close_wrist(vertices, faces)
    if capped:
        source_ids = np.vstack((source_ids, np.zeros((1, 3), dtype=source_ids.dtype)))
        weights = np.vstack((weights, np.zeros((1, 3), dtype=weights.dtype)))
    mesh = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
    return mesh, source_ids, weights


def transfer_contact(contact_mask, source_ids, weights):
    return (contact_mask[source_ids] * weights).sum(axis=1) >= 0.5