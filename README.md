# Pipeline-MoMaSplat

Pipeline-MoMaSplat reconstructs manipulation sequences as independently
modeled static scene, moving object, and articulated robot layers. The layers
are registered into a shared coordinate system and composed at render time.
Keeping them separate prevents dynamic content from being baked into the scene
model and allows an object's motion to be changed without retraining the scene.

This repository contains pipeline orchestration and rendering code. It also
uses maintained forks of FastVGGT, gsplat, and WildGaussians whose changes are
part of the pipeline contract. The sections below describe the full data flow
and where those fork-specific behaviors enter it.

## Pipeline overview

```text
RGB sequence and frame metadata
              |
              v
   object and robot segmentation
              |
       +------+------+
       |             |
       v             v
static-scene masks  foreground-only object images
       |             |
       v             v
scene COLMAP/3DGS   object COLMAP/3DGS
       |             |
       +------+------+
              |
      paired camera registration
              |
              v
 per-frame object-to-scene Sim(3)
              |
              v
 scene + moving object + robot rendering
              |
              v
       depth-aware composition
```

The major stages are:

1. Segment the manipulated object and visible robot.
2. Exclude dynamic pixels from static-scene supervision.
3. Reconstruct and train a static scene model.
4. Reconstruct a canonical object model from foreground-focused images.
5. Localize sequence frames in both reconstructions and recover object motion.
6. Smooth or interpolate the resulting camera and object trajectories.
7. Render the scene, transformed object, and articulated robot layers.
8. Composite the layers using alpha and compatible depth values.

## Repository layout

- `run_segmentation_parallel.py` and segmentation helpers create foreground and
  static-scene masks.
- `run_scene_gsplat_with_gsam.py` drives scene reconstruction and training.
- `run_object_gsplat.py` drives object filtering, FastVGGT reconstruction,
  alignment, gsplat training, and pose interpolation.
- `processing_utils/` contains configuration, rendering, coordinate, and
  compositing utilities shared by entry points.
- `scripts/` contains focused dataset preparation, registration, trajectory,
  validation, and rendering commands.
- `Fastvggt/` is the object-reconstruction fork.
- `third_party/object-gsplat/` is the foreground-object gsplat trainer.
- `third_party/wild-gaussians/` is the mask-aware scene/object trainer.
- `third_party/gsplat-v1.3.0/`, `third_party/nerfview/`, and
  `third_party/pycolmap-legacy/` are pinned compatibility dependencies.

The nested repositories are independent Git worktrees. Check out the documented
feature branch or pinned revision in each one rather than assuming that the
parent repository controls their revisions.

## 1. Input and segmentation

The pipeline starts with an ordered RGB sequence and metadata defining the
frame intervals used for navigation and manipulation. Configuration files
select the object class, reconstruction options, and output roots.

Segmentation produces two complementary forms of supervision:

- foreground masks and foreground-focused RGB images for object
  reconstruction; and
- inverse masks that remove the object and robot from static-scene training.

Mask generation may combine prompted segmentation, temporal propagation, and
border-connected robot detection. Inspect masks before reconstruction: a false
foreground region can remove stable scene geometry, while a missed dynamic
region can create duplicated or smeared content in the scene model.

The helper scripts under `scripts/` can flatten propagated masks, build
scene-exclusion masks, filter sparse points by their masked observations, and
produce contact sheets for inspection.

## 2. Static-scene reconstruction

`run_scene_gsplat_with_gsam.py` prepares the scene COLMAP workspace and invokes
the configured Gaussian-splatting method. A typical configuration selects
WildGaussians and supplies the generated scene masks:

```yaml
params:
  method: wild-gaussians
```

The pipeline passes the scene mask directory as `sampling_masks_path`. The
modified WildGaussians COLMAP loader resolves that directory relative to the
dataset root, loads masks by image name, and carries them into training and
evaluation. Static pixels therefore define the primary loss and metrics, while
whole-image metrics remain available for diagnostics.

The trained scene and its COLMAP cameras establish the coordinate system used
for later object alignment and rendering. Camera interpolation can fill frames
that were not selected for reconstruction, but it cannot correct a globally
incorrect registration or calibration.

## 3. Object image preparation

`run_object_gsplat.py` selects object-relevant frames and prepares images for
FastVGGT. Foreground images may remain full-frame, use a fixed crop, or use a
tight square crop around each object mask.

A moving tight crop changes the effective principal point in every image. It is
appropriate for tracking but cannot be represented faithfully as one shared
crop-space camera. The modified FastVGGT fork therefore supports a two-stage
workflow that separates camera estimation from foreground tracking.

## 4. FastVGGT object reconstruction

The first stage reconstructs the selected full-frame images and supplies the
camera poses, shared intrinsics, and original image size. The second stage:

1. tracks the object in foreground crops;
2. maps valid crop observations back to original-image pixels;
3. rejects observations that land in crop padding or outside the source image;
4. triangulates a new object-specific sparse cloud using the full-frame
   cameras; and
5. bundle-adjusts the object reconstruction while preserving the initialized
   full-frame focal calibration.

The corresponding object-pipeline parameters are:

```yaml
params:
  bbox_crop: true
  use_ba: true
  triangulate_tracks: true
  use_shared_camera: true
  camera_init_colmap: /path/to/full_frame_model
  allow_empty_triangulated_images: true
```

`camera_init_colmap` is valid only with bbox cropping, track triangulation, and
bundle adjustment. Its model must contain all selected images by basename and
use one shared camera. `allow_empty_triangulated_images` retains initialized
cameras for frames in which no object track survives filtering; omit it when
every registered image must have triangulated support.

FastVGGT writes the feed-forward initialization, track database and diagnostic
model, final bundle-adjusted model, crop transforms, and triangulation
statistics as separate products. Downstream training should consume the final
model selected by the reconstruction configuration rather than an intermediate
diagnostic model.

For controlled localization experiments, the fork also supports explicit JSON
frame manifests, reference-frame ordering, shared-camera export, and a
pose-only mode. These options make the selected image set deterministic without
encoding dataset-specific frame selection in the reconstruction code.

See `Fastvggt/README.md` for the standalone commands and complete option
constraints.

## 5. Object Gaussian-splat training

The object COLMAP model and foreground images can be trained with either the
object-gsplat example trainer or the modified WildGaussians method.

### object-gsplat

The object-gsplat fork accepts both RGB and RGBA images. RGB samples omit alpha
instead of carrying a null tensor; RGBA samples expose the channel to the
trainer. The trainer uses fused SSIM when its optional CUDA extension is
available and otherwise falls back to the standard implementation.

This path is suitable when object masks have already been applied to RGB images
and the intended background is fixed. Image preparation and rendering must use
the same background convention because composited RGB images no longer encode
transparency.

See `third_party/object-gsplat/README.md` for standalone training details.

### WildGaussians

The WildGaussians fork accepts `sampling_masks/` beside a COLMAP dataset. It
uses masked loss and primary metrics while retaining `_full` metrics. This is
useful when the source images retain context but only the object region should
supervise the model.

The `background_color` option accepts named black or white backgrounds and
numeric RGB triplets. The same value is propagated through training, rendering,
prediction export, and evaluation. Final checkpoints are saved before
prediction export so completed optimization survives an evaluation failure.

See `third_party/wild-gaussians/README.md` for the mask layout, metric semantics,
and configuration details.

## 6. Registering object and scene coordinates

Scene and object reconstructions have independent origins, orientations, and
scales. They are related by a similarity transform:

```text
p_scene = scale * rotation * p_object + translation
```

The scripts under `scripts/` estimate this Sim(3) from shared or paired camera
registrations. Available tools cover direct camera alignment, orientation-aware
alignment, exact point-reprojection refinement, mask-projection refinement, and
multi-anchor registration.

For a moving object, localize each usable frame against the fixed object map and
associate it with the corresponding scene camera. Their relative transforms
yield a per-frame object pose in scene coordinates. Validate the result with
reprojection and registration-support diagnostics before smoothing it.

Temporal smoothing should operate on translation and rotation while treating
scale according to the chosen reconstruction model. Interpolation can bridge
short gaps, but long unsupported intervals should remain explicit rather than
being presented as observed motion.

## 7. Rendering the three layers

Rendering uses the static scene camera trajectory as the common view:

- render the scene model at the scene camera;
- transform and render the object model using its per-frame Sim(3); and
- render the articulated robot in the registered head-camera frame.

The renderers preserve color, alpha, and depth for each layer. Object and scene
depths share reconstruction units after Sim(3) alignment. Robot depth generally
originates in metric simulation or kinematics and must be calibrated into the
same comparison units before composition.

`processing_utils/robot_layer_utils.py` and the merged-sequence renderers apply
depth-aware ordering. This is necessary when the gripper alternates between
being in front of and behind the object; fixed alpha ordering cannot represent
both cases correctly.

Use diagnostic overlays, depth visualizations, mask reprojections, and
object/support contact checks before generating a final sequence. These reveal
coordinate-convention, scale, temporal, and occlusion errors that may be hard to
identify from a single composite.

## Modified third-party components

| Component | Pipeline-owned behavior |
| --- | --- |
| `Fastvggt` | Track triangulation, bbox-to-original geometry, full-frame camera initialization, empty-observation cameras, deterministic subset pose export |
| `object-gsplat` | Optional alpha for RGB/RGBA datasets and a standard SSIM fallback |
| `wild-gaussians` | COLMAP sampling masks, masked/full metrics, configurable backgrounds, early final-checkpoint persistence, CUDA build fixes |
| `gsplat-v1.3.0` | Unmodified pinned rasterization/training compatibility checkout |
| `nerfview` | Unmodified pinned viewer dependency |
| `pycolmap-legacy` | Unmodified pinned legacy COLMAP I/O dependency |

These behaviors are not interchangeable implementation details: pipeline
configuration relies on their input and output contracts. When updating a
fork, validate the corresponding stage before changing the revision used by the
full pipeline.

## Validation

Use verification proportional to the changed stage:

- inspect segmentation masks and their inverse scene masks;
- run FastVGGT crop and triangulation geometry tests;
- inspect COLMAP registration counts, shared-camera structure, and reprojection
  statistics;
- compare masked and full Gaussian-splat metrics;
- render shared scene/object cameras before constructing a trajectory;
- inspect trajectory continuity before and after smoothing; and
- verify layer depth ordering on frames with known occlusion changes.

Pure-Python syntax can be checked with `python -m py_compile`. Reconstruction,
training, and rendering tests require environments with their documented
PyTorch, PyCOLMAP, CUDA, and rasterization dependencies.

Run dependency-sensitive tests on the host rather than in a restricted
execution sandbox. In particular, FastVGGT imports PyTorch and PyCOLMAP during
test discovery, while both Gaussian-splat trainers load extensions compiled for
a specific PyTorch/CUDA ABI. Each nested README lists the lightweight checks for
that component. A complete pipeline validation additionally requires a small
user-provided sequence and should exercise segmentation, both reconstructions,
Sim(3) alignment, and depth-aware composition without relying on any published
private model or dataset.

## Additional documentation

`documentation.md` contains the broader command reference for pipeline entry
points and configuration fields. The READMEs in the modified nested repositories
are authoritative for fork-specific options and standalone usage.
