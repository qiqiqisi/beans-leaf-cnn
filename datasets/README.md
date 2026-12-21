# Beans 数据准备

使用老师发的三个目录即可，无须移动或重分。没有本地副本时可查看 [Makerere AI Lab 的 Beans 数据文件](https://huggingface.co/datasets/AI-Lab-Makerere/beans/tree/main/data)，分别解压训练、验证、测试集。下载副本请先核对图片数量及划分。

```text
datasets/
  train/
    angular_leaf_spot/
    bean_rust/
    healthy/
  validation/   # 或 val/
    angular_leaf_spot/
    bean_rust/
    healthy/
  test/
    angular_leaf_spot/
    bean_rust/
    healthy/
```

也支持在 datasets 下多套一层 beans。若两套同时存在，显式传入 `--data datasets/beans`。不要合并、重新随机划分或复制样本。验证集在程序中统一记为 val。
