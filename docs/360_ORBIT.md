# 360-degree orbit render (no Blender)

This optional tool renders an ExMR SMPL-X reconstruction from a rotating virtual camera.
It is separate from the original ExMR pipeline.

## After running ExMR

From the ExMR repository root:

```bash
python tools/render_360_orbit.py \
  --results outputs/dancing_left_girl_only/results.pt \
  --smplx checkpoints/body_models/smplx/SMPLX_NEUTRAL.npz \
  --output outputs/dancing_left_girl_only/orbit_360.mp4
```

The renderer defaults to world-frame motion and makes one complete camera orbit over
one complete 360-degree turn over the duration of the rendered clip. Use --view incam to orbit
around the camera-frame reconstruction.

## Dependencies and limitations

ExMR already lists pyrender, trimesh, imageio, and smplx. For headless Linux/Colab
rendering, the script selects EGL before importing Pyrender. The runtime needs a working
EGL/OpenGL implementation.

The output is a neutral SMPL-X mesh with lighting, not a photorealistic reconstruction
of hair, clothing, face, or unseen surface texture. The body motion comes from the input;
views hidden from the original camera are inferred by SMPL-X.
