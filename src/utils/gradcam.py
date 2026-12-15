"""Grad-CAM：用梯度加权特征图，标出模型判断时关注的位置。

参考 Selvaraju et al., Grad-CAM: Visual Explanations from Deep Networks via
Gradient-based Localization, ICCV 2017.

步骤：
1. 取最后一个卷积层输出的特征图 A（形状 C×H×W）
2. 对目标类别的得分反向传播，得到每个通道的梯度
3. 对梯度做全局平均池化，得到每个通道的权重
4. 用权重对特征图加权求和，ReLU 去掉负贡献
5. 上采样回输入尺寸并归一化到 [0, 1]
"""

import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.activations: torch.Tensor | None = None
        self._handle = model.layer4.register_forward_hook(self._forward_hook)

    def _forward_hook(self, module, inputs, output):
        # retain_grad 让中间激活保留 .grad；比注册 backward hook 少踩 inplace 的坑。
        # 在 torch.no_grad() 下前向时 hook 同样会触发，但那时没有梯度可留，跳过即可。
        if output.requires_grad:
            output.retain_grad()
            self.activations = output

    def generate(self, x: torch.Tensor, class_idx: int | None = None):
        """返回 (cam, class_idx)。cam 是 [0, 1] 的二维 numpy 数组，尺寸与输入相同。"""
        self.model.eval()
        self.model.zero_grad()
        logits = self.model(x)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        logits[0, class_idx].backward()

        acts = self.activations
        grads = acts.grad

        # 通道权重 = 梯度在空间维度上的平均，表示该通道对当前类别有多重要
        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * acts).sum(dim=1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[2:], mode="bilinear", align_corners=False)

        cam = cam[0, 0].detach().cpu()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam.numpy(), class_idx
