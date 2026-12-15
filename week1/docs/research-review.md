# Research review

## Kermany et al. · Medical image transfer learning

Kermany and colleagues used transfer learning for medical imaging and applied it to pediatric chest radiographs. In their Normal versus Pneumonia comparison, they reported 92.8% accuracy, 93.2% sensitivity, and 90.1% specificity on their study evaluation. Those results motivate a pretrained baseline. MedScan will report its own results on the supplied partitions and record the pediatric single-site cohort as a generalization limit. [Cell, 2018](https://www.sciencedirect.com/science/article/pii/S0092867418301545)

## He et al. · Deep residual learning

ResNet blocks add a shortcut connection to a learned residual. The paper showed that this formulation made deeper networks easier to optimize on natural-image benchmarks. MedScan will use an ImageNet-initialized ResNet-18 as a compact starting point and compare a frozen backbone with fine-tuning. The image-domain difference makes the transfer setting an experimental choice. [CVPR, 2016](https://arxiv.org/abs/1512.03385)

## Selvaraju et al. · Grad-CAM

Grad-CAM weights the final convolutional activations using gradients from a selected class score and produces a coarse heatmap. MedScan will compute maps from `layer4[-1]` for each of the two class logits and examine examples from correct predictions and errors, including maps focused on borders or text markers. The maps show coarse model attribution. The project has image-level labels, so their spatial accuracy remains unverified. [ICCV, 2017](https://arxiv.org/abs/1610.02391)
