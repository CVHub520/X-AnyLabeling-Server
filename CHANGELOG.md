## `v0.0.16` (Dec 19, 2026)

### 🚀 New Features

- Add MiniCPM-OCR 1.0 support for text recognition and document parsing

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520

## `v0.0.15` (Nov 05, 2026)

### 🚀 New Features

- Add SAM 3.1 multiplex video segmentation support
- Add RelateAnything open-vocabulary relation recognition support

### 🐛 Bug Fixes

- Refresh the OpenAPI schema for document prediction

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520

## `v0.0.14` (Oct 30, 2026)

### 🚀 New Features

- Add Unlimited-OCR-2 document parsing with Transformers and SGLang backends

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520

## `v0.0.13` (Oct 28, 2026)

### 🚀 New Features

- Add WeVisOne-VL support for detection, referring localization, pointing, counting, OCR, text grounding, segmentation, text and box matting, visual prompting, and freeform instructions
- Add Xiaomi-Lens-0 support for grounding, segmentation, and visual reasoning
- Add GroundingPI support for detection, referring and category-based pointing, OCR, document layout, GUI grounding, and visual prompting
- Add native GroundAnything and GroundAnything-VLM grounding support

### 🐛 Bug Fixes

- Bundle the SAM3 BPE vocabulary and load it by default
- Refresh the OpenAPI schema and check package version changes in CI
- Fix website content synchronization authentication

### 🛠️ Improvements

- Add model dependency extras, bilingual setup instructions, and task demos
- Standardize model configuration hints

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520

## `v0.0.12` (Aug 06, 2026)

### 🐛 Bug Fixes

- Fix remote YOLO class filtering across detection, segmentation, pose, OBB, and tracking
- Fix Segment Anything 2 device handling and concurrent prompt inference (#39)
- Declare the packaging dependency required by the update checker

### 🛠️ Improvements

- Organize bilingual documentation and automate API reference generation
- Validate OpenAPI dependencies in CI
- Update the recommended project citation

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520

## `v0.0.11` (Jun 06, 2026)

### 🚀 New Features

- Add LocateAnything support for remote grounding, pointing, and text detection

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520

## `v0.0.10` (Apr 25, 2026)

### 🚀 New Features

- Add reviewed YOLOE 26s segmentation configs

### 🐛 Bug Fixes

- Use configured CUDA device string for SAM3 inference

### 🌟 Contributors

A total of 2 developers contributed to this release.

Thank @93054182, @CVHub520

## `v0.0.9` (Apr 25, 2026)

### 🚀 New Features

- Add GECO2 support for object counting

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520

## `v0.0.8` (Apr 18, 2026)

### 🚀 New Features

- Add local PaddleOCR pipeline support
- Add configurable image size for SAM3 inference (thanks @fystero) (#24)
- Enhance Rex-Omni to support quadrilateral shapes and OCR task handling

### 🐛 Bug Fixes

- Add fallback for PyTorch 2.6+ weights-only checkpoint loading (#23)
- Exclude unsupported parameters in Rex-Omni backends
- Apply padding side only when flash attention is used

### 🌟 Contributors

A total of 3 developers contributed to this release.

Thank @CVHub520, @fystero, @LiberiFatali

## `v0.0.7` (Feb 01, 2026)

### 🚀 New Features

- Add PP-DocLayoutV3, supporting multi-point localization (quadrilaterals/polygons) and logical reading order prediction
- Add PaddleOCR-vl-1.5, supporting OCR, table recognition, formula recognition, chart recognition, text spotting, and seal recognition
- Update license from Apache-2.0 to AGPL-3.0

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520

## `v0.0.6` (Jan 22, 2026)

### 🚀 New Features

- Add Rex-Omni, supporting text grounding, keypoints, ocr, refer pointing and visual prompts

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520

## `v0.0.5` (Dec 31, 2025)

### 🚀 New Features

- Add Segment Anything 3 Video, supporting text and visual prompts

### 🛠️ Improvements

- Implement memory pruning for non-conditioning frames to optimize memory usage
- Enhance SAM3SemanticVideoPredictor speed by removing unmatched objects

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520

## `v0.0.4` (Dec 13, 2025)

### 🚀 New Features

- Add GLM-4.6V grounding model with ZaiClient API integration and configuration support
- Implement asynchronous update checker for version updates

### 🛠️ Improvements

- Add logo image for X-AnyLabeling-Server

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520

## `v0.0.3` (Dec 06, 2025)

### 🚀 New Features

- Add Segment Anything 2 support
- Add support for custom configuration files via command-line arguments and environment variables

### 🐛 Bug Fixes

- Fixed sam3 train data module missing issue (#5)

### 🛠️ Improvements

- Refactor model registration using decorator pattern

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520

## `v0.0.2` (Dec 01, 2025)

### 🚀 New Features

- Add Segment Anything 3 support
- Add batch_processing_mode to model configurations and documentation updates

### 🐛 Bug Fixes

- Ensure masks are resized to original image dimensions and close polygon points (#3)

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520

## `v0.0.1` (Nov 04, 2025)

### 🚀 New Features

- Release initial public version of X-AnyLabeling-Server

### 🌟 Contributors

A total of 1 developer contributed to this release.

Thank @CVHub520
