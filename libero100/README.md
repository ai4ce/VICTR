# LIBERO-100: Table III reproduction

This directory collects the evaluation path for the three pi0.5 checkpoints
in Table III of [VICTR](https://arxiv.org/abs/2611.08698). It includes the
two-camera LIBERO VFE runtime, the exact task/demo split, portable launchers,
and immutable revisions of the public policy forks. Run commands from the
repository root. Linux, Bash 5.1+, NVIDIA GPUs and working MuJoCo EGL rendering
are required for rollout. Install the host OpenGL/EGL runtime libraries,
including `libGL.so.1` (needed when OpenCV is imported) and `libEGL.so.1`,
alongside the GPU driver. A bare CPU login node may fail even a client
`--help` import when these system libraries are absent. On a cluster, run
GPU commands inside a GPU allocation; these launchers do not submit jobs.

**Release status:** all four LIBERO checkpoints are public on Hugging Face.
The exact repository revisions and per-file SHA256 hashes are pinned in
`manifest.json`; download and verify them with `python libero100/download.py all`.
The existing real-robot checkpoints linked in the top-level README are separate.
CPU tests cover preprocessing, path relocation, RPC, command planning and
download integrity; this portable package has not yet been validated by
rerunning all 1,500 GPU rollouts per policy.

Source code, the task split and reproduction documentation are on the
[`IC-VFE` branch of `ai4ce/VICTR`](https://github.com/ai4ce/VICTR/tree/IC-VFE/libero100).
Model weights, cards and file checksums are distributed through Hugging Face.

## Results and checkpoint identities

| Method | Policy config | Final step directory | Successes / 1,500 |
| --- | --- | --- | --- |
| pi0.5, no context | `pi05_libero100_seed123` | `baseline/9999` | 567 (37.800%) |
| RICL-pi0.5, no action interpolation, k=1 | `pi05_ricl_libero100_dino_k1_no_action_interpolation` | `ricl/9999` | 618 (41.200%) |
| VICTR, k=1 | `pi05_victr_libero100_dino_progress_k1_4gpu` | `victr/4999` | 688 (45.867%) |

All policy runs start from the official
`gs://openpi-assets/checkpoints/pi05_base/params`, use full fine-tuning and a
10-step continuous action horizon. Baseline and no-interpolation RICL use
global BS32 for 10,000 steps. The recorded k=1 VICTR run uses BS64 for 5,000
steps, warmup 500, peak LR 2.5e-5, final LR 2.5e-6. It has the same 320,000
sample budget, but differs from the paper's blanket BS32/10k description.
Do not substitute a warm-start policy or one of the earlier context encodings.

VICTR here retrieves by the equal-weight sum of separately z-scored DINOv2
and progress distances. During policy training, progress is linear ground
truth, p(t)=t/(T-1). During rollout, context progress remains fixed and the
query progress is predicted by IC-VFE. RICL uses only DINOv2 visual distance;
both target interpolation and rollout velocity interpolation are disabled.

The separate LIBERO VFE is
`vfe_context_gemma270m_dualres_blockcausal_bs160_2gpu_lr1e5_newgt_step10000`,
**checkpoint_step_30000.pt** (the experiment name's `step10000` is historical).
Its frozen visual encoder comes from `google/gemma-3-4b-pt`; the decoder is
`google/gemma-3-270m`, trained with adapters, proprio encoder and value head,
without LoRA. It uses `agentview_rgb` and `eye_in_hand_rgb`, joint/gripper
state (9 dimensions), 104 end-anchored context slots (520-frame window,
stride 5), and dual-resolution tokens. Its supervision is per-demo linear
value from -1 to 0, with 201-bin cross-entropy; AdamW, LR 1e-5, weight decay
1e-4, global BS160, 30,000 steps. This is separate from the three-camera
Robo-Dopamine-supervised real-robot VFE described in the main paper.

## 1. Code and environments

```bash
git clone --branch IC-VFE --single-branch https://github.com/ai4ce/VICTR.git
cd VICTR
python libero100/run.py check
python libero100/run.py setup             # print the clone/checkout commands
python libero100/run.py setup --execute   # clone exact revisions
```

By default, all local artifacts are under the ignored `libero100/local/`.
Use `--work-dir /path/to/work` consistently on every command to place them
elsewhere. The two OpenPI forks use their `sub` branches, pinned as follows:

| Component | Public repository | Revision |
| --- | --- | --- |
| OpenPI / pi0.5 policy | [LewisZZZ-Zhang/openpi](https://github.com/LewisZZZ-Zhang/openpi/tree/sub) | `a3772bf59ab1325707c5a68a8e3a7467bf048343` |
| Retrieval preprocessing / LIBERO rollout client | [LewisZZZ-Zhang/ricl_openpi](https://github.com/LewisZZZ-Zhang/ricl_openpi/tree/sub) | `8e3e4a4672d0e4509fd77e4ab74907238e825b5c` |
| LIBERO | [Lifelong-Robot-Learning/LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) | `8f1084e3132a39270c3a13ebe37270a43ece2a01` |

Keep the environments separate: their Transformers, NumPy, JAX and PyTorch
versions differ. The launcher accepts explicit interpreter paths and does
not depend on any author's conda installation.

**VFE:** use Python 3.10+, a CUDA-compatible PyTorch build, and the top-level
`requirements.txt`; install this repository with `pip install --no-deps -e .`.
This environment runs `prepare-vfe`, the VFE service and the launcher itself:

```bash
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
```

For VICTR, accept Google's access terms for
[`google/gemma-3-4b-pt`](https://huggingface.co/google/gemma-3-4b-pt) and
[`google/gemma-3-270m`](https://huggingface.co/google/gemma-3-270m) using your
own Hugging Face account. The runtime initializes these backbones before
loading the released VFE checkpoint; the four experiment checkpoints alone
do not remove this requirement. Set the cache location before authenticating
and keep the same `HF_HOME` in the shell used to launch evaluation:

```bash
export HF_HOME="$PWD/libero100/local/huggingface"
hf auth login
```

The baseline and RICL do not use Gemma through VFE. All policies also fetch
the public [PaliGemma tokenizer](https://storage.googleapis.com/big_vision/paligemma_tokenizer.model).
RICL/VICTR retrieval and corpus building fetch
[DINOv2 ViT-B/14](https://github.com/facebookresearch/dinov2) through
`torch.hub`. Allow network access on the first run, or populate the same
model/tokenizer caches before running offline.

**OpenPI forks:** use Python 3.11 and `uv`. Initialize their dependencies from
each repository's lockfile:

```bash
(cd libero100/local/repos/openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen)
(cd libero100/local/repos/ricl_openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync --frozen)
```

**LIBERO client:** the recorded rollout environment used Python 3.8.13,
Torch 1.11.0+cu113, torchvision 0.12.0+cu113 and torchaudio 0.11.0+cu113.
Create a separate environment, then install the observed client dependencies
and both editable packages below. For example, with conda:

```bash
conda create -y -p "$PWD/libero100/local/venvs/libero" python=3.8.13
LIBERO_PYTHON="$PWD/libero100/local/venvs/libero/bin/python"
"$LIBERO_PYTHON" -m pip install \
  torch==1.11.0+cu113 torchvision==0.12.0+cu113 torchaudio==0.11.0+cu113 \
  --extra-index-url https://download.pytorch.org/whl/cu113
"$LIBERO_PYTHON" -m pip install -r libero100/requirements-client.txt
"$LIBERO_PYTHON" -m pip install --no-deps -e libero100/local/repos/LIBERO
"$LIBERO_PYTHON" -m pip install --no-deps -e libero100/local/repos/openpi/packages/openpi-client
```

The interpreter can instead live elsewhere: pass `--libero-python /path/to/python`.
`requirements-client.txt` lists observed package versions, not a complete
historical environment lockfile. GPU driver/EGL setup remains host-specific.
Initialize LIBERO once in an interactive terminal before launching clients
in the background. Use a separate configuration directory for this checkout,
and keep this export in the evaluation shell:

```bash
export LIBERO_CONFIG_PATH="$PWD/libero100/local/libero_config"
"$LIBERO_PYTHON" -c 'import libero.libero'
```

Answer `n` to the custom dataset directory prompt to initialize the benchmark
asset paths from the pinned checkout. The separate data download and
`--dataset-root` below select the demonstration location. This avoids using
asset paths from an unrelated LIBERO installation.

## 2. Dataset and exact split

Download LIBERO-100 demonstrations yourself from the data source linked by
the [official LIBERO repository](https://github.com/Lifelong-Robot-Learning/LIBERO).
`setup --execute` fetches that official benchmark checkout; demonstrations
are a separate download. Use its official Hugging Face mirror from the VFE
environment (which provides the `hf` command):

```bash
hf download yifengzhu-hf/LIBERO-datasets --repo-type dataset \
  --revision f13aa24a3da8c43c7225569f28c562979fa0e35a \
  --include 'libero_90/*' --include 'libero_10/*' \
  --local-dir libero100/local/datasets
```

The download source is the public
[`yifengzhu-hf/LIBERO-datasets`](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets)
repository named by the pinned benchmark's
[`download_utils.py`](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/8f1084e3132a39270c3a13ebe37270a43ece2a01/libero/libero/utils/download_utils.py).
That version of the upstream `--datasets libero_100 --use-huggingface`
helper requests `libero_100/*`, but this mirror stores `libero_90/` and
`libero_10/` directly at its root. The command above selects the actual
directories and pins the dataset revision. The recipient downloads the
data directly from the official source; this release does not redistribute
demonstrations. If changing the download location, point `--dataset-root`
below to the directory containing those two suites.
The selected 100 HDF5 files total approximately 80.4 GB (decimal), in addition
to the 40.2 GB of experiment checkpoints and space for backbones and corpora.

[`task_split.json`](task_split.json) is the exact seed-123 split, with task
names, instructions and episode IDs: 70 policy/VFE training tasks, 30 unseen
evaluation tasks; each task has 40 query demos and 10 disjoint context demos.
Task IDs enumerate `libero_90` first and `libero_10` second in the pinned task
map's order. Use the manifest, rather than regenerating a split from a seed
with another task ordering or RNG.

Generate VFE labels and machine-local data references (CPU preprocessing):

```bash
python libero100/run.py prepare-vfe \
  --dataset-root libero100/local/datasets --execute
```

This writes `local/vfe_data_splits.json` and versioned metadata/labels under
`local/processed/vfe/value_targets/per_demo_relative_progress_v1/`. Source
HDF5 files remain in place. The historical preprocessor also records legacy
45/5 per-demo metadata for all tasks; the online adapter uses `split=all` and
the **70/30 task + 40/10 query/context manifest** to select data. It does not
train or evaluate according to that legacy 45/5 metadata.

Build the retrieval corpora inside a GPU allocation:

```bash
python libero100/run.py build-corpora              # preview all three stages
python libero100/run.py build-corpora --execute
```

This first computes DINOv2 CLS embeddings for the original RICL pool, then
builds the vision-only v2 corpus and the vision+progress corpus. Query
embeddings are cached and reused. Corpora store up to four neighbors; k=1
configs select the nearest one. This preprocessing can be substantial and
may download DINOv2 weights. HDF5 images/actions stay in the source dataset;
the derived corpora therefore depend on its paths. Rebuild when moving the
dataset to another machine. The VFE service encodes raw context images once
per selected task and caches context tokens in memory, so the author's
offline context-feature cache is not required.

## 3. Download the four checkpoints

| Model | Hugging Face repository |
| --- | --- |
| pi0.5 baseline | [Lewis31231/victr-libero100-pi05-baseline](https://huggingface.co/Lewis31231/victr-libero100-pi05-baseline) |
| RICL, no interpolation, k=1 | [Lewis31231/victr-libero100-ricl-pi05-nointerp-k1](https://huggingface.co/Lewis31231/victr-libero100-ricl-pi05-nointerp-k1) |
| VICTR, k=1 | [Lewis31231/victr-libero100-victr-pi05-k1](https://huggingface.co/Lewis31231/victr-libero100-victr-pi05-k1) |
| LIBERO IC-VFE | [Lewis31231/victr-libero100-ic-vfe](https://huggingface.co/Lewis31231/victr-libero100-ic-vfe) |

After installing the VFE environment:

```bash
python libero100/download.py all
python libero100/download.py all --verify-only
```

Downloads use immutable revisions and verify every weight file against its
pinned SHA256. The three policies and VFE total about 40.2 GB (decimal).
Use `--work-dir` consistently if changing the artifact location. The downloader
creates this layout (or provide `--checkpoint` and `--vfe-checkpoint` explicitly):

```text
libero100/local/checkpoints/
  baseline/9999/{params/, assets/, _CHECKPOINT_METADATA}
  ricl/9999/{params/, assets/, _CHECKPOINT_METADATA}
  victr/4999/{params/, assets/, _CHECKPOINT_METADATA}
  vfe/checkpoint_step_30000.pt
```

Keep every file in `params/`, including Orbax metadata, and
`assets/libero100_seed123_70_30/norm_stats.json`. The policy `train_state/`
optimizer directories are unnecessary for inference. Keep the VFE `.pt`
intact: its model configuration and run metadata are required. All three
policy checkpoints contain the fine-tuned parameters; a separate download
of `pi05_base` is not needed for their inference.

Source run identities, final checkpoint steps, immutable Hugging Face revisions
and per-file checksums are recorded in `manifest.json`. The downloader does
not trust a downloaded checksum manifest in place of these pinned hashes.

## 4. Evaluate

Run from the VFE environment, with available GPUs. Commands preview their
environment and paths by default. Add `--execute` to start processes.

```bash
python libero100/run.py evaluate --method baseline --execute
python libero100/run.py evaluate --method ricl --execute
python libero100/run.py evaluate --method victr --execute
```

The defaults reproduce the recorded evaluation layout: two policy servers on
GPUs 0,1 and four LIBERO clients, 30 unseen tasks x 50 initial states = 1,500
rollouts; environment seed 7, 10 settling steps, replanning every 5 steps,
action horizon 10, rollout caps 400 (`libero_90`) / 520 (`libero_10`). The
unseen tasks use the benchmark's provided initial states 0..49. VFE is called
once per replan, with context demo index 0 from the fixed context pool and
query history offsets `[0]`. No test-time parameter updates occur.

The same launcher supports one GPU and a short smoke run:

```bash
python libero100/run.py evaluate --method victr --gpu-ids 0 --clients 1 \
  --trials-per-task 1 --output-dir libero100/local/outputs/victr_smoke --execute
```

That smoke run covers 30 tasks with one trial each, rather than the full
Table III protocol. Use a fresh `--output-dir` on each attempt; the Python
launcher refuses to overwrite an existing output directory. Interpreter
overrides: `--vfe-python`, `--openpi-python`, `--ricl-python` (corpus building),
and `--libero-python`. GPU selection: `--gpu-ids` and `--clients` (a positive
multiple of the number of GPUs).

The launcher checks exact repository revisions, corpus task/demo membership,
and required checkpoint files before running. It starts and cleans up the
services, merges shard results into `local/outputs/<method>/metrics.json`,
and rejects incomplete runs or rollout exceptions. Success is the benchmark's
binary terminal `done` signal. Per-task episode results and logs remain in
the output directory. Sampling and device execution can affect exact scores;
the table above identifies the saved original results, not a new measurement.

## Validation

### What a recipient needs

| Item | Availability |
| --- | --- |
| Evaluation launchers, VFE runtime, exact task/demo split and configurations | Included in this public GitHub branch |
| Three policy checkpoints and the matching LIBERO VFE checkpoint | Public Hugging Face downloads, with immutable revisions and checksums |
| Policy/retrieval implementations and benchmark assets/initial states | Public repositories pinned in `manifest.json`; fetched by `setup --execute` |
| LIBERO-100 demonstrations | Download from the official public dataset using the command above |
| Retrieval corpora and VFE preprocessing metadata | Build locally using `prepare-vfe` and `build-corpora`; no private cache is required |
| Gemma backbones used by VFE | Obtain access from Google and authenticate your own Hugging Face account |
| DINOv2 weights and PaliGemma tokenizer | Public upstream downloads on first use |
| CUDA/EGL runtime and GPU resources | Provide on the recipient's machine or cluster |

The release supplies the artifacts and instructions needed to evaluate the
saved checkpoints. It is not a prebuilt environment or a claim of a fresh
end-to-end GPU reproduction. The checks below cover CPU behavior; rerunning
the three full evaluations requires 4,500 rollouts in total.

```bash
python libero100/run.py check
bash -n libero100/evaluate.sh
python -m pytest -q tests/test_libero100_release.py
```

No validation command above loads a pretrained backbone, downloads weights,
or runs GPU rollouts. The synthetic HDF5/runtime test verifies that relocated
data references and raw context frames work without the old feature cache.
