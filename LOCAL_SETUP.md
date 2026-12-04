# Local GPU setup

Code: `/home/ubuntu/Grounded-SAM-2` (JiaheXu/Grounded-SAM-2, commit d6e646d).
Environment: `.venv`, Python 3.10, PyTorch 2.8.0 + CUDA 12.8, RTX 5090.
Models: SAM 2.1 Hiera Large in `checkpoints/`, Grounding DINO Tiny in `models/`.

## Run image segmentation

```bash
~/Grounded-SAM-2/run_image.sh
```

Results are written to `~/Grounded-SAM-2/outputs/test_sam2.1/` as annotated JPEG images and JSON with boxes and RLE masks.

To process your own image, use an absolute image path and lower-case object names ending with periods:

```bash
~/Grounded-SAM-2/run_image.sh --img-path /absolute/path/image.jpg --text-prompt 'person. car.' --output-dir /absolute/path/results
```

The launcher runs the upstream Hugging Face demo using local model files in offline mode. No API token is needed. It uses GPU inference.

For other scripts:

```bash
cd ~/Grounded-SAM-2
source .venv/bin/activate
```

Only the local Hugging Face image pipeline is configured and verified. Native Grounding DINO, Florence-2, cloud API demos, and the web demo have separate optional dependencies and are not configured.

## Source checkout

This is a shallow partial Git clone. Large assets, notebook examples (except sample images), and web-demo sample videos are excluded to reduce downloads. All training and web-demo source code is present. Retrieve excluded files when needed with `git sparse-checkout disable` (requires network).

## CUDA extension

The SAM 2 extension is built for the RTX 5090 (sm_120) with the existing CUDA 12.8 toolkit at `/home/ubuntu/miniconda3/envs/foundationpose`. Its build command is:

```bash
CUDA_HOME=/home/ubuntu/miniconda3/envs/foundationpose \
CPATH=/home/ubuntu/miniconda3/envs/foundationpose/targets/x86_64-linux/include \
TORCH_CUDA_ARCH_LIST=12.0 SAM2_BUILD_ALLOW_ERRORS=0 \
.venv/bin/python setup.py build_ext --inplace
```

Package versions are recorded in `requirements-local.txt` after installation. System Python and existing environments were not modified.
