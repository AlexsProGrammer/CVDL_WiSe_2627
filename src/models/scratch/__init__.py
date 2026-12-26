# Models
#   mlp.py      -> MLP          (fully connected baseline, from scratch)
#   lenet.py    -> LeNet5       (LeCun 1998, from scratch)
#   alexnet.py  -> AlexNet      (Krizhevsky, Sutskever, Hinton 2012, original version, from scratch)
#   resnet.py   -> resnet18, resnet34  (He 2015, from scratch)
#   resnet_v2.py -> preact_resnet18, preact_resnet34  (He 2016, pre-activation "ResNet v2", from scratch)
#   efficientnet.py -> efficientnet_b0  (Tan & Le 2019, MBConv + squeeze-and-excitation, from scratch)
#   convnext.py -> convnext_atto, convnext_tiny  (Liu et al. 2022, "modernized" ResNet, from scratch)
# See the docstring at the top of each file for usage.

from .mlp import MLP
from .lenet import LeNet5
from .alexnet import AlexNet
from .resnet import resnet18, resnet34
from .resnet_v2 import preact_resnet18, preact_resnet34
from .efficientnet import efficientnet_b0
from .convnext import convnext_atto, convnext_tiny
