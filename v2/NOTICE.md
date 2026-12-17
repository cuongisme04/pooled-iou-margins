# Licence and attribution

Copyright © 2026 Trong Cuong Tran and Binh Minh Tran.

- The [MIT licence](LICENSE) covers the authors' original software, including Python, C++ and supporting program code.
- The authors' original documentation, synthetic examples and the authors' rights in their own reported measurements and numerical results are offered under [Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/). Credit both authors, cite the release, link to the licence and state any changes.
- Neither grant extends to third-party material or grants access to the underlying benchmarks, model files, third-party implementations or protected systems. No provider assets or external packages are bundled. Obtain the inputs and relevant permissions from their respective providers. Existing restrictions on third-party material and its derivatives continue to apply. An author licence cannot confer commercial rights to restricted data or derivatives.

## Benchmark sources

- [Cityscapes](https://www.cityscapes-dataset.com/) by Cordts and colleagues, CVPR 2016. Observe its [terms](https://www.cityscapes-dataset.com/license/) including non-commercial research use and restrictions on redistributing recoverable content.
- [MUSES](https://muses.vision.ee.ethz.ch/) by Brödermann and colleagues, ECCV 2024. [ETH licence](https://github.com/timbroed/MUSES/blob/master/License.pdf) for non-commercial research and civil use.
- [Foggy Driving](https://people.ee.ethz.ch/~csakarid/SFSU_synthetic/) by Sakaridis, Dai and Van Gool, IJCV 2018, [publication](https://doi.org/10.1007/s11263-018-1072-8). Follow the provider's LICENSE.txt. Non-commercial research only. Do not redistribute the dataset.
- [BDD100K](https://github.com/bdd100k/bdd100k/blob/master/doc/source/license.rst) by Yu and colleagues, CVPR 2020. The legacy data licence is distinct from the toolkit licence.
- [PASCAL VOC 2012](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/) by Everingham and colleagues. The original photographs and annotations are not included.
- [COCO](https://cocodataset.org/dataset/termsofuse.htm) by Lin and colleagues, with the panoptic scheme of Kirillov and colleagues. The COCO Consortium licences annotations under CC BY 4.0. Image rights are separate. The computations pool semantic predictions over labels, including 80 thing and 53 stuff categories.

The study used public model families as documented in the accompanying paper. See [Torchvision](https://docs.pytorch.org/vision/stable/models.html), [SegFormer](https://github.com/NVlabs/SegFormer), [MaskFormer](https://github.com/facebookresearch/MaskFormer), [Mask2Former](https://github.com/facebookresearch/Mask2Former), [OneFormer](https://github.com/SHI-Labs/OneFormer) and [EoMT](https://github.com/tue-mps/eomt). Check each checkpoint's own terms before use. The decoder study uses a Lovász-style loss following Berman and colleagues, CVPR 2018.

The authors used resources of the National Computational Infrastructure (NCI Australia), an NCRIS capability supported by the Australian Government. Claude and GPT via Codex assisted with analysis, software and documentation.
