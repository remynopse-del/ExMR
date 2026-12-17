#!/usr/bin/env python3
"""Render an ExMR results.pt SMPL-X motion as a 360-degree orbit MP4.

Run from the ExMR repository root:
  python tools/render_360_orbit.py --results outputs/dancing_left_girl_only/results.pt --smplx checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz --output outputs/dancing_left_girl_only/orbit_360.mp4

This uses the reconstructed SMPL-X mesh, not Blender. Unobserved surface appearance is
neutral/untextured; the orbit reveals inferred geometry, not real unseen details.
"""
import argparse
import os
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

import imageio.v2 as imageio
import numpy as np
import pyrender
import torch
import trimesh
from exmr.body_models.smplx_model import SmplxModel


def camera_pose(position, target):
    forward = target - position
    forward /= np.linalg.norm(forward)
    world_up = np.array([0.0, 1.0, 0.0])
    right = np.cross(forward, world_up)
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    pose = np.eye(4, dtype=np.float32)
    pose[:3, 0], pose[:3, 1], pose[:3, 2], pose[:3, 3] = right, up, -forward, position
    return pose


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results", required=True)
    ap.add_argument("--smplx", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--view", choices=["global", "incam"], default="global")
    ap.add_argument("--fps", type=float, default=None)
    ap.add_argument("--seconds-per-turn", type=float, default=12.0)
    ap.add_argument("--width", type=int, default=720)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--elevation", type=float, default=12.0)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    if args.seconds_per_turn <= 0 or args.stride < 1:
        ap.error("seconds-per-turn must be positive and stride must be >= 1")
    data = torch.load(args.results, map_location="cpu", weights_only=False)
    params = data["smplx_global" if args.view == "global" else "smplx_incam"]
    fps = float(args.fps or data.get("fps", 30.0))
    frame_ids = np.arange(0, len(params["body_pose"]), args.stride)
    if not len(frame_ids):
        raise RuntimeError("No frames found in selected SMPL-X motion.")
    model = SmplxModel(args.smplx).eval()
    faces = model.faces.cpu().numpy()
    sample_ids = np.unique(np.linspace(0, len(params["body_pose"]) - 1,
                                       min(24, len(params["body_pose"]))).astype(int))
    sample_vertices = []
    with torch.no_grad():
        for i in sample_ids:
            p = {name: value[i:i+1] for name, value in params.items()}
            sample_vertices.append(model(**p)[0].cpu().numpy())
    sample_vertices = np.concatenate(sample_vertices, axis=0)
    lo, hi = sample_vertices.min(axis=0), sample_vertices.max(axis=0)
    center = (lo + hi) * 0.5
    extent = max(float(np.max(hi - lo)), 1.0)
    radius = extent * 2.25
    camera = pyrender.PerspectiveCamera(yfov=np.deg2rad(38.0),
        aspectRatio=args.width / args.height, znear=0.05, zfar=100.0)
    scene = pyrender.Scene(bg_color=[0.035, 0.04, 0.055, 1.0],
                           ambient_light=[0.28, 0.28, 0.3])
    camera_node = scene.add(camera, pose=camera_pose(
        center + np.array([radius, radius*np.tan(np.deg2rad(args.elevation)), 0.0]), center))
    light_node = scene.add(pyrender.DirectionalLight(color=np.ones(3), intensity=3.0),
                           pose=scene.get_pose(camera_node))
    renderer = pyrender.OffscreenRenderer(args.width, args.height)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    mesh_node = None
    total = len(frame_ids)
    try:
        with imageio.get_writer(args.output, fps=fps, codec="libx264", quality=8,
                                macro_block_size=1) as writer, torch.no_grad():
            for out_i, frame_i in enumerate(frame_ids):
                p = {name: value[frame_i:frame_i+1] for name, value in params.items()}
                vertices = model(**p)[0].cpu().numpy()
                tri = trimesh.Trimesh(vertices=vertices, faces=faces, process=False)
                material = pyrender.MetallicRoughnessMaterial(
                    baseColorFactor=[0.72, 0.74, 0.78, 1.0],
                    metallicFactor=0.0, roughnessFactor=0.78)
                mesh = pyrender.Mesh.from_trimesh(tri, material=material)
                if mesh_node is not None:
                    scene.remove_node(mesh_node)
                mesh_node = scene.add(mesh, pose=np.eye(4))
                angle = 2.0 * np.pi * out_i / max(total, 1)
                pos = center + np.array([radius*np.cos(angle),
                    radius*np.tan(np.deg2rad(args.elevation)), radius*np.sin(angle)])
                pose = camera_pose(pos, center)
                scene.set_pose(camera_node, pose)
                scene.set_pose(light_node, pose)
                color, _ = renderer.render(scene, flags=pyrender.RenderFlags.RGBA)
                writer.append_data(color[:, :, :3])
                if (out_i + 1) % 25 == 0 or out_i + 1 == total:
                    print(f"Rendered {out_i+1}/{total} frames", flush=True)
    finally:
        renderer.delete()
    print(f"Saved orbit video: {args.output}")


if __name__ == "__main__":
    main()
