# MNIST CNN 图像分类

用 PyTorch 实现的简单卷积神经网络，在 MNIST 手写数字数据集上做分类训练。

## 模型结构

两层卷积（32、64 通道）+ 最大池化 + 两层全连接，Dropout 防止过拟合。

## 运行

```
python3 -m venv venv
source venv/bin/activate
pip install torch torchvision
python3 train.py
```

## 结果

5 个 epoch 后测试集准确率约 99.1%。

朱纯雨
