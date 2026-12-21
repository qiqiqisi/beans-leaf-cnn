"""作业默认值。批量实验通过 dataclasses.replace 生成独立配置。"""
from dataclasses import dataclass
from typing import Optional


@dataclass
class Config:
    data_dir: str = "datasets"
    output_dir: str = "outputs"
    image_size: int = 128
    batch_size: int = 32
    num_classes: int = 3
    model_name: str = "simple"
    augmentation: bool = False
    epochs: int = 10
    learning_rate: float = 0.001
    optimizer_name: str = "Adam"
    seed: int = 42
    device: Optional[str] = None
    augmentation_strategy: str = "reference"
    use_batchnorm: Optional[bool] = None
    dropout: Optional[float] = None
    scheduler_name: Optional[str] = None
    early_stopping_patience: Optional[int] = None
    weight_decay: float = 0.0
    use_class_weights: bool = False
    focus_class: Optional[int] = None
    focus_weight: float = 1.3
    sampler_strategy: Optional[str] = None
    local_share: float = 0.0
    name: str = "baseline"

    def validate(self):
        if self.image_size != 128 or self.num_classes != 3:
            raise ValueError("Beans 实验固定为 128×128、3 类")
        if not 5 <= self.epochs <= 10 or self.learning_rate <= 0 or self.batch_size <= 0:
            raise ValueError("训练 5~10 轮，学习率和批大小必须为正")
        if self.use_class_weights and self.sampler_strategy:
            raise ValueError("加权损失与重采样分开比较")
        if self.optimizer_name != "Adam" or self.scheduler_name not in (None, "cosine"):
            raise ValueError("当前实验使用 Adam，可选 cosine 调度")
        if self.focus_class not in (0, 1, None) or self.focus_weight <= 0:
            raise ValueError("只对两种病害设置正的关注权重")
        if self.early_stopping_patience is not None and self.early_stopping_patience < 1:
            raise ValueError("早停耐心值应为正整数")
