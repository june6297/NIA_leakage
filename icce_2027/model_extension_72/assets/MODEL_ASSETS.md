# RGB model assets and architecture contract

The new models are replications of within-model A/E1000/X contrasts. They are not
intended to estimate an architecture-only causal effect or establish a model ranking.
No project-trained or ADE20K-finetuned checkpoint initializes either model.

## SegFormer-MiT-B0

- Source: https://huggingface.co/nvidia/mit-b0
- Frozen revision: `80983a413c30d36a39c20203974ae7807835e2b4`.
- Official model description: ImageNet-1K pretrained encoder, without segmentation
  fine-tuning. The source ImageNet classifier is discarded.
- Full encoder loaded strictly from the pinned local asset; all segmentation
  decoder and three-class head parameters are freshly initialized for each seed.
- Hierarchical channels 32/64/160/256, depths 2/2/2/2; default 256-channel
  Hugging Face SegFormer decoder, dropout/drop-path from the pinned config.
- Native logits have stride 4; bilinear interpolation with `align_corners=False`
  produces full-resolution logits before the shared loss and evaluation.
- Implementation: installed Hugging Face `transformers` (currently 5.1.0).
- Paper: https://arxiv.org/abs/2105.15203
- Model card saved as `MIT_B0_MODEL_CARD.md`. It links NVIDIA's model license:
  https://github.com/NVlabs/SegFormer/blob/master/LICENSE . Weights retain their
  upstream terms and must not be relicensed as project-authored assets.

## U-Net–ResNet50

- Encoder: torchvision ResNet-50, ImageNet-1K V1, using the exact source checkpoint
  already pinned for the ICCE DeepLabV3-R50 reference. The classification head is
  discarded; all encoder parameters and buffers are loaded strictly.
  The legacy V1 checkpoint predates 53 `num_batches_tracked` bookkeeping buffers:
  these alone are explicitly initialized to zero, as in torchvision's normal
  compatibility loading. Every other encoder state key must match the source.
- Standard classification encoder output stride 32. Existing DeepLabV3-R50 uses
  dilation and output stride 8: this replication changes the full segmentation
  architecture, not only the decoder.
- Locally implemented five-stage U-Net decoder follows the default topology in
  segmentation-models-pytorch v0.5.0: channels 256/128/64/32/16, nearest-neighbor
  resize to each skip tensor size, concatenation, two 3x3 Conv–BatchNorm–ReLU
  operations per block, no attention or center block, final 3x3 three-class head.
  The last stage reaches input resolution and has no raw RGB skip connection.
- Decoder convolutions use Kaiming uniform initialization, normalization has
  unit scale/zero bias, and the segmentation head uses Xavier uniform/zero bias.
- This is **U-Net–ResNet50, SMP-style**, not the original paper's exact U-Net.
  No auxiliary classification task or multimodal modification is included.
- Reference implementation:
  https://github.com/qubvel-org/segmentation_models.pytorch/tree/v0.5.0/segmentation_models_pytorch/decoders/unet
- Reference initialization:
  https://github.com/qubvel-org/segmentation_models.pytorch/blob/v0.5.0/segmentation_models_pytorch/base/initialization.py
- MIT license/attribution retained in `SMP_LICENSE.txt`.
- U-Net paper: https://arxiv.org/abs/1505.04597

## Scientific and operational boundaries

Both encoders were pretrained on ImageNet-1K, but different classification
training recipes and architecture capacities remain. Matching the source dataset
does not make model initialization strength equal. Compare A/E1000/X within each
model; cross-model absolute differences are descriptive.

The builder makes no network requests and rejects missing, symlinked, or
hash-mismatched assets. Complete state hashes identify each seeded initialization.
Only `pretrained=False` permits random encoder initialization for synthetic tests;
production configs must use the verified pretrained path.
