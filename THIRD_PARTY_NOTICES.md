# Third-party notices

The original Stash AI project source code is licensed under the
[GNU General Public License v3.0 only](LICENSE) (`GPL-3.0-only`).

**That license does not relicense third-party models, model weights,
upstream source code, or installed dependencies.** Users must comply
with the terms supplied by each respective upstream project.

## Models downloaded at runtime

Stash AI downloads model artifacts from Hugging Face at pinned revisions.
Model weights are not committed to this repository.

| Model | Upstream author/repository | License declared upstream | Revision used by Stash AI |
| --- | --- | --- | --- |
| JoyTag | [fancyfeast/joytag](https://huggingface.co/fancyfeast/joytag) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | `6b7f16331a6ccf0fdce37d5a9564715f6e772b22` |
| WD EVA02-Large Tagger v3 | [SmilingWolf/wd-eva02-large-tagger-v3](https://huggingface.co/SmilingWolf/wd-eva02-large-tagger-v3) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | `b25b82a03f7282e41aa2f257a52c7583b710bd1c` |
| DanbooruTagQuery L/16 | [realphongha/danbooru-tag-query](https://huggingface.co/realphongha/danbooru-tag-query) | [DINOv3 License](https://huggingface.co/facebook/dinov3-vitb16-pretrain-lvd1689m/blob/main/LICENSE.md) (`dinov3-license`, **not** GPL or Apache) | `d2f8da27a23db4adf95c3e663af183b92784ad3e` |
| OppaiOracle V1.1 | [Grio43/OppaiOracle](https://huggingface.co/Grio43/OppaiOracle) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) | `96992fa30568c386e9fe7c8a1a68f798a3202c09` |
| YuNet face detector | [opencv/face_detection_yunet](https://huggingface.co/opencv/face_detection_yunet) | MIT | `3cc26e7f1014a5ee5d74a42acee58bafc9d0a310` |
| RetinaFace ResNet-50 detector | [yakhyo/uniface-weights](https://huggingface.co/yakhyo/uniface-weights) (R50 exported from HivisionIDPhotos) | MIT as declared by the weight distributor | `cbe2dcc059a4a4e36b786c30b06975efcc28039b` |
| SFace face embeddings | [opencv/face_recognition_sface](https://huggingface.co/opencv/face_recognition_sface) | Apache-2.0 | `3d7082438a6e4551e840c9b2bb60b71e8da4b524` |
| AuraFace recognition (`glintr100.onnx` only) | [fal/AuraFace-v1](https://huggingface.co/fal/AuraFace-v1) | [Apache-2.0 repository notice](https://huggingface.co/fal/AuraFace-v1/blob/af6d057c9b0ec4071d4c49c80e3539258798b609/LICENSE.md) and model card | `af6d057c9b0ec4071d4c49c80e3539258798b609` |
| CIGPose-L COCO17 (384×288) | [53mins / CIGPose](https://github.com/53mins/CIGPose/tree/7086d7907e93fe15dce3ede7967aabe5af8c88ec) | Apache-2.0 upstream code, see model release for weights | `7086d7907e93fe15dce3ede7967aabe5af8c88ec` |
| D-FINE-L (Objects365 -> COCO, E25) | [USTC community / dfine-large-obj2coco-e25](https://huggingface.co/ustc-community/dfine-large-obj2coco-e25) | Apache-2.0 model card; see Objects365 note below | `c89de47153e338c07cddc81fc21a776b97cbf75e` |
| D-FINE-X (Objects365 -> COCO) | [USTC community / dfine-xlarge-obj2coco](https://huggingface.co/ustc-community/dfine-xlarge-obj2coco) | Apache-2.0 model card; see Objects365 note below | `15f18d917eaddcedf9e3ffb082adcfb97a0b2d4d` |
| PMPose B/L/H 1.0.0 | [VRG Prague / BBoxMaskPose](https://huggingface.co/vrg-prague/BBoxMaskPose) | GPL-3.0 upstream project | `cfc89052cf16655a52889f1f4e1b866e74a6c19c` |
| SAM-pose2seg Hiera-B+ | [VRG Prague / BBoxMaskPose](https://huggingface.co/vrg-prague/BBoxMaskPose) | GPL-3.0 upstream project; SAM components retain their upstream notices | `cfc89052cf16655a52889f1f4e1b866e74a6c19c` |
| Sapiens v1 Pose 0.3B (Goliath TorchScript) | [Meta / facebook/sapiens-pose-0.3b-torchscript](https://huggingface.co/facebook/sapiens-pose-0.3b-torchscript) | [CC BY-NC 4.0](https://github.com/facebookresearch/sapiens/blob/2cb07227a740cf09896309ea3a3b8fa44429865c/LICENSE) | `796d82b26775444bbeb38a8202f8f9783370603f` |
| Sapiens v1 Pose 0.6B (Goliath TorchScript) | [Meta / facebook/sapiens-pose-0.6b-torchscript](https://huggingface.co/facebook/sapiens-pose-0.6b-torchscript) | CC BY-NC 4.0 | `fe8cabd29460bea0c046c35f4df10bdc1814061e` |
| Sapiens v1 Pose 1B (Goliath TorchScript) | [Meta / facebook/sapiens-pose-1b-torchscript](https://huggingface.co/facebook/sapiens-pose-1b-torchscript) | CC BY-NC 4.0 | `9d36f8117f8ad25cb23ada28bf2f7a3b62aaed68` |

The upstream license information above describes the referenced model
repositories and should be rechecked before redistributing model assets.
In particular, the DINOv3 License imposes separate terms on the
DanbooruTagQuery model. Publishing this project's GPL-licensed code
does **not** grant permissions beyond those upstream terms.

D-FINE uses Transformers' converted safetensors checkpoints. The model cards
declare Apache-2.0; the [D-FINE upstream notice](https://github.com/Peterande/D-FINE)
also states that Objects365-pretrained weights may be subject to the dataset's
terms and should not be assumed commercially cleared by the code license.

## JoyTag architecture loader

Stash AI also downloads `Models.py` from the upstream
[fancyfeast/joytag Hugging Face Space](https://huggingface.co/spaces/fancyfeast/joytag)
at revision `bce35c9afc4dbe5eb71ee836939c84d4614eec96`.
The upstream Space declares Apache-2.0. That source file is not
vendored in this repository; its upstream license applies.

## Other third-party software

Optional SAM-pose2seg downloads an unmodified, SHA256-pinned inference source
subset and the GPL-3.0 license from BBoxMaskPose commit
`49a070a6f8396147323b1c4959474077dbe2ce8e`. The source manifest is `SOURCE_FILES`
in `stash_ai/recognition/sam_pose2seg_registry.py`; upstream headers retain
Copyright (c) Meta Platforms, Inc. and affiliates and BMPv2 authors' notices.
The loader uses only that verified subset, without executing upstream package
initializers. PMPose mask preprocessing follows upstream
`MaskBackground(alpha=0.25)` before affine cropping.


PMPose inference adapts the architecture and geometry of
[Miroslav Purkrabek's BBoxMaskPose / PMPose](https://github.com/MiraPurkrabek/BBoxMaskPose/tree/49a070a6f8396147323b1c4959474077dbe2ce8e),
including its `MultiHead`, PMPose B/L/H configurations and `OKSArgMaxHeatmap` decoder.
Copyright (c) Miroslav Purkrabek, ProbPose / BMPv2. All rights reserved.
The upstream project supplies [GPL-3.0](https://github.com/MiraPurkrabek/BBoxMaskPose/blob/49a070a6f8396147323b1c4959474077dbe2ce8e/LICENSE).
The inference-only adaptation omits training, mask conditioning and the unused
error-head forward pass, selects COCO17 and uses the project's verified loader.

CIGPose-L adapts the inference path from [CIGPose](https://github.com/53mins/CIGPose/tree/7086d7907e93fe15dce3ede7967aabe5af8c88ec)
and the CSPNeXt backbone from [MMDetection v3.3.0](https://github.com/open-mmlab/mmdetection/tree/v3.3.0).
The implementation uses PyTorch modules for the fixed COCO17 configuration,
batches both flip views and vectorizes group attention and SimCC decoding.
Training and runtime registry code are omitted. Copyright (c) OpenMMLab.
All rights reserved. See the [Apache-2.0 license](LICENSES/Apache-2.0.txt).

The ViT/FFN architecture and DARK/UDP geometry also follow OpenMMLab's
[MMPreTrain v1.2.0](https://github.com/open-mmlab/mmpretrain/tree/v1.2.0) and
[MMPose](https://github.com/open-mmlab/mmpose/tree/v1.3.2).
Copyright 2018-2020 Open-MMLab. All rights reserved.
These components are licensed under [Apache-2.0](LICENSES/Apache-2.0.txt).
The adapted PMPose modules are local inference implementations; the upstream
training packages are not downloaded or executed at runtime.

Sapiens Pose integration follows Meta's published [Goliath landmark mapping](https://github.com/facebookresearch/sapiens/blob/2cb07227a740cf09896309ea3a3b8fa44429865c/pose/configs/_base_/datasets/goliath.py)
and [training preprocessing configuration](https://github.com/facebookresearch/sapiens/blob/2cb07227a740cf09896309ea3a3b8fa44429865c/pose/configs/sapiens_pose/goliath/sapiens_0.3b-210e_goliath-1024x768.py).
The adapter implements the affine geometry and heatmap decoding in this project;
the upstream Python training/inference packages are not downloaded or imported.

Python packages listed in `requirements*.txt` and Stash itself are
separate projects with their own licenses. For example,
[Stash](https://github.com/stashapp/stash) is licensed under
[AGPL-3.0](https://github.com/stashapp/stash/blob/develop/LICENSE).
This repository's GPL license does not replace their licenses.

This notice provides attribution and identifies relevant external
licenses; it is not a substitute for reading the current license text
and notices provided by each upstream project.

## Dance contact benchmark photographs

The [benchmark credits](benchmarks/data/dance_contact/CREDITS.md) identify the source,
attribution, modifications and license for each of the 17 photographs. The derivatives
use CC BY 2.0 or CC BY-SA 2.0, 3.0 or 4.0. The manual annotations use CC BY-SA 4.0.

### Alternative pose mask backends

HQ-SAM 2 uses unmodified, hash-verified upstream bytes from
https://github.com/SysCV/sam-hq at the revision in
`stash_ai/recognition/hq_sam2_registry.py`. Its Apache-2.0 LICENSE is downloaded
with the source subset. Verified Python imports are renamed to a private
namespace in memory; upstream headers remain intact. The public checkpoint is
from `lkeab/hq-sam`, pinned by revision and SHA256.

SAM 3 uses Hugging Face Transformers' implementation and Meta's gated
`facebook/sam3` weights under the SAM license. Users must obtain access and
accept the model terms at https://huggingface.co/facebook/sam3. The application
uses only the visual segmentation tracker on still images.

The optional CUDA mesh backend downloads Meta's
[SAM 3D Body](https://github.com/facebookresearch/sam-3d-body) (SAM License)
and [DINOv3](https://github.com/facebookresearch/dinov3) (DINOv3 License)
source archives with their license files. Revisions and digests are pinned in
`stash_ai/recognition/sam_3d_body_assets.py`. The loader adapts imports in
memory to use a private namespace, the local DINOv3 backbone and the verified
MHR file. The gated [SAM 3D Body DINOv3 weights](https://huggingface.co/facebook/sam-3d-body-dinov3)
require separate approval from Meta.

The optional camera estimator downloads the [MoGe source](https://github.com/microsoft/MoGe)
(MIT, including DINOv2 components with Apache-2.0 headers) and
[MoGe-2 ViT-S Normal weights](https://huggingface.co/microsoft/moge-2-vits-normal)
(CC BY-NC-SA 4.0). The loader imports a verified subset in memory and omits the
optional 3D rendering dependencies. Only the point and mask outputs are needed
for focal length estimation. Pins are in `stash_ai/recognition/sam_3d_body_fov.py`.

RF-DETR-Seg Large, XL and 2XL use Roboflow's `rf-detr-seg-l-ft.pth`,
`rf-detr-seg-xl-ft.pth` and `rf-detr-seg-2xl-ft.pth` respectively. The optional
RF-DETR Keypoint Preview verifier uses `rf-detr-keypoint-preview-xlarge.pth`.
All four checkpoints use the existing RF-DETR runtime. Each download is verified
against a pinned SHA256 before loading. These assets are separate from the
RF-DETR-XL box detector and are downloaded only for the selected features.

### Kim blur detector

Beomseok Kim, Hyeongseok Son, Seong-Jin Park, Sunghyun Cho and Seungyong Lee
published *Defocus and Motion Blur Detection with Deep Contextual Features* (2018).
The native PyTorch inference port in `stash_ai/recognition/kim_network.py` adapts
their TensorFlow network at [upstream revision 0c21f4e](https://github.com/HyeongseokSon1/deep_blur_detection_and_classification/tree/0c21f4ec96cf0d26d5e803a2ed23eb732327da05).
The upstream [AGPL-3.0 license](docs/licenses/Kim-blur-AGPL-3.0.txt) accompanies the port.
The [authors' checkpoint](https://drive.google.com/file/d/11FBVmAIfeHDHpOjLXewzpA2lgcOOqo2_/view)
is downloaded separately and verified against SHA-256
`7953be685623993b3325c3a78a43ea3e27e87ffc8f41c5957432462008f24689`.
