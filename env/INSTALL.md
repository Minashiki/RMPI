# M1 install log (conda env `RMPI`, Python 3.12.16)

Run every command from the repository root. Do **not** run FPO `setup_env.sh` (it installs a private miniconda and creates `fpo_manipulation`).

```bash
REPO=$(pwd)
export PYTHONDONTWRITEBYTECODE=1
```

Hardware / driver: 2× RTX 4090, NVIDIA driver 595.71.05, CUDA driver API 13.2. Torch wheel: official `torch==2.7.1+cu128` (CUDA 12.8 runtime; compatible with this driver).

## 0. Third-party code

```bash
REPO=$(pwd)
git clone --recurse-submodules https://github.com/amazon-far/fpo-control.git third_party/fpo-control
git -C third_party/fpo-control checkout 8f460e4415a2a6debfbeb689093f5e36140bd178
git -C third_party/fpo-control submodule update --init --recursive
# fpo-control HEAD: 8f460e4415a2a6debfbeb689093f5e36140bd178

git clone https://github.com/NVlabs/dexmimicgen.git \
  third_party/fpo-control/manipulation_experiments/thirdparty/dexmimicgen
git -C third_party/fpo-control/manipulation_experiments/thirdparty/dexmimicgen \
  checkout 940e8a1b3ad70eb1925ada6b364b197de6bb2af9
# dexmimicgen HEAD: 940e8a1b3ad70eb1925ada6b364b197de6bb2af9
```

FPO's GitHub tree vendors robosuite but omits `robosuite/models/assets/textures/*.png` (0 PNG files tracked). Restore the 30 missing files from official robosuite commit `75a4c9f4d242c1b7fe7c7fc247b564ec5d8550a2` (the base commit recorded in vendored `CHANGES.txt`). No Python sources are changed.

```bash
REPO=$(pwd)
mkdir -p /tmp/rmpi_m1_fix
git clone https://github.com/ARISE-Initiative/robosuite.git /tmp/rmpi_m1_fix/robosuite
git -C /tmp/rmpi_m1_fix/robosuite checkout 75a4c9f4d242c1b7fe7c7fc247b564ec5d8550a2
DEST="$REPO/third_party/fpo-control/manipulation_experiments/thirdparty/robosuite/robosuite/models/assets/textures"
mkdir -p "$DEST"
cp /tmp/rmpi_m1_fix/robosuite/robosuite/models/assets/textures/*.png "$DEST/"
( cd "$REPO" && sha256sum -c env/robosuite_textures.sha256 )
```

`env/robosuite_textures.sha256` records the 30 PNG hashes. The check must print `OK` for every file.

## 1. Torch (retry after campus-network failure)

First attempt failed while downloading `nvidia-cufft-cu12` (`incomplete-download`). Retry after network restore succeeded and used pip cache.

```bash
~/anaconda3/envs/RMPI/bin/pip install torch==2.7.1 torchvision==0.22.1 \
  --index-url https://download.pytorch.org/whl/cu128 --resume-retries 10
```

## 2. Pin numpy, then robosuite runtime deps

Torchvision initially pulled numpy 2.5.5. FPO pins `numpy==1.26.4`, which is the version used afterwards.

```bash
~/anaconda3/envs/RMPI/bin/pip install 'numpy==1.26.4'
~/anaconda3/envs/RMPI/bin/pip install gymnasium==1.1.1
~/anaconda3/envs/RMPI/bin/pip install \
  'numba==0.61.2' 'scipy==1.15.3' 'mujoco==3.3.3' 'mink==0.0.7' \
  'qpsolvers==4.7.1' 'quadprog==0.1.13' 'opencv-python==4.11.0.86' \
  'pynput==1.8.1' 'termcolor==2.5.0' 'pytest==8.4.1' 'tqdm==4.67.1' \
  'Pillow==11.2.1' 'h5py==3.12.1' 'imageio==2.36.1' 'huggingface-hub==0.29.1'
```

## 3. Editable third-party packages (`setup_env.sh` steps, `--no-deps`)

```bash
ROOT=third_party/fpo-control/manipulation_experiments
~/anaconda3/envs/RMPI/bin/pip install -e "$ROOT/thirdparty/robosuite" --no-deps
~/anaconda3/envs/RMPI/bin/pip install -e "$ROOT/thirdparty/dexmimicgen" --no-deps
~/anaconda3/envs/RMPI/bin/pip install PyOpenGL-accelerate==3.1.9
```

`dexmimicgen` metadata pins `numpy==1.23.3` / `numba==0.56.4` / `setuptools==69.5.1`, which are not usable as-is on Python 3.12. The package was installed `--no-deps`; Square eval only needs the import in `src/dexmg_env.py`. Runtime numpy/numba stay at FPO pins `1.26.4` / `0.61.2`.

## 4. Remaining FPO / LeRobot pins

`env/lerobot_requirements.filtered.txt` is `thirdparty/lerobot_requirements.txt` minus torch/torchvision/triton/numpy/pip/setuptools/wheel and the CUDA 12.6 `nvidia-*` wheels (torch cu128 already provides CUDA libs). Installed with `--no-deps` to keep the pins.

```bash
~/anaconda3/envs/RMPI/bin/pip install -r env/lerobot_requirements.filtered.txt --no-deps
~/anaconda3/envs/RMPI/bin/pip install transformers==4.46.3
~/anaconda3/envs/RMPI/bin/pip install -e \
  third_party/fpo-control/manipulation_experiments/thirdparty/lerobot --no-deps
~/anaconda3/envs/RMPI/bin/pip install \
  matplotlib==3.11.2 seaborn==0.13.2 tyro==1.0.17 \
  gdown==5.2.0 imageio-ffmpeg==0.6.0 wandb==0.20.1
~/anaconda3/envs/RMPI/bin/pip install 'numpy==1.26.4'
```

`matplotlib` briefly upgraded numpy to 2.5.5; numpy was immediately re-pinned to 1.26.4.

## 5. ffmpeg (conda, env `RMPI` only)

```bash
conda install -n RMPI -c conda-forge ffmpeg=7.1.1 pkg-config -y
```

## 6. Checkpoints

```bash
REPO=$(pwd)
~/anaconda3/envs/RMPI/bin/gdown --folder \
  https://drive.google.com/drive/folders/1vQ3Tv-mwNZIFipp5Bv0SQlfYfIhlf8_t \
  -O checkpoints/fpo/downloaded_checkpoints --remaining-ok
ln -s downloaded_checkpoints/trc7rbt0_step_110000 checkpoints/fpo/trc7rbt0_step_110000
( cd "$REPO/checkpoints/fpo" && sha256sum -c ../../env/checkpoints.sha256 )
```

gdown 5.2.0 cannot fetch a single subfolder by name from this share, so the whole folder was downloaded. SHA256 of every downloaded file is in `env/checkpoints.sha256`. The check must print `OK` for every file.

## 7. Runtime environment variables used by M1

```bash
REPO=$(pwd)
export CUDA_VISIBLE_DEVICES=1
export MUJOCO_GL=egl
export MUJOCO_EGL_DEVICE_ID=1
export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
export WANDB_MODE=disabled
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=$REPO:$REPO/third_party/fpo-control/manipulation_experiments:$REPO/Docs/response_matched_policy_improvement
```

EGL notes: this user is not in `render`/`video` and has no ACL on `/dev/dri/renderD*`. Mesa EGL fails with `Permission denied`. Forcing the NVIDIA EGL vendor JSON keeps `MUJOCO_GL=egl` and uses GPU device 1. `MUJOCO_EGL_DEVICE_ID` must be one of the IDs listed in `CUDA_VISIBLE_DEVICES` (robosuite assertion).

## 8. Lock files

- `env/requirements-lock.txt` — `pip freeze`
- `env/third_party.lock` — git / vendored commits
- `env/checkpoints.sha256` — downloaded checkpoint hashes
- `env/robosuite_textures.sha256` — restored robosuite texture PNG hashes

## EMA 导出

```bash
REPO=$(pwd)
~/anaconda3/envs/RMPI/bin/python -B scripts/m2_export_ema.py
sha256sum -c env/ema_export.sha256
```
