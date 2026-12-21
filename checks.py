"""不读真实测试集的接口检查。运行 python -m unittest -v checks。"""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
from PIL import Image
from torch.utils.data import SequentialSampler, TensorDataset, DataLoader, WeightedRandomSampler

from config import Config
from data import build_dataloaders, CLASSES, split_paths
from experiments import first_stage, custom_experiments, target_from_validation
from main import setup_device_and_seed
from models import build_model
from models.optimized_cnn import OptimizedCNN
from test import compute_metrics, prediction_records
from train import build_criterion, evaluate
from transforms import build_transforms
from visualize import plot_prediction_examples


class Checks(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Config(data_dir=self.temp.name, device="cpu", batch_size=2)
        setup_device_and_seed(self.base)

    def create_images(self, validation="validation"):
        for split in ("train", validation):
            for i, label in enumerate(CLASSES):
                path = Path(self.temp.name) / split / label
                path.mkdir(parents=True)
                Image.new("RGB", (160, 160), color=(i * 70, 22, 77)).save(path / "1.jpg")

    def test_no_test_folder_needed(self):
        self.create_images()
        data = build_dataloaders(self.base, False)
        self.assertNotIn("test_loader", data)
        self.assertIsInstance(data["val_loader"].sampler, SequentialSampler)
        self.assertEqual(data["batch_shapes"]["train"], [[2, 3, 128, 128], [2]])
        self.assertEqual(data["train_class_counts"], [1, 1, 1])
        (Path(self.temp.name) / "val").mkdir()
        with self.assertRaises(ValueError):
            split_paths(self.temp.name)

    def test_checked_classes(self):
        self.create_images("val")
        wrong = Path(self.temp.name) / "val" / "wrong"
        wrong.mkdir()
        Image.new("RGB", (2, 2)).save(wrong / "extra.jpg")
        with self.assertRaises(ValueError):
            build_dataloaders(self.base, False)

    def test_sampling_and_loss(self):
        self.create_images("val")
        cfg = replace(self.base, focus_class=1, sampler_strategy="focus")
        data = build_dataloaders(cfg, False)
        self.assertIsInstance(data["train_loader"].sampler, WeightedRandomSampler)
        self.assertEqual(data["train_loader"].sampler.weights.tolist(), [1, 1.3, 1])
        weights = build_criterion(replace(cfg, sampler_strategy=None, use_class_weights=True),
                                  [1, 1, 1], "cpu").weight
        torch.testing.assert_close(weights, torch.tensor([1., 1.3, 1.]))
        with self.assertRaises(ValueError):
            replace(cfg, use_class_weights=True).validate()

    def test_all_models(self):
        x = torch.randn(2, 3, 128, 128)
        configs = first_stage(self.base) + custom_experiments(replace(self.base, focus_class=1))
        self.assertEqual(len({c.name for c in configs}), 15)
        for c in configs:
            c.validate()
            model = build_model(c)
            self.assertEqual(tuple(model(x).shape), (2, 3))
            loss = model(x).sum()
            loss.backward()
            self.assertTrue(all(p.grad is not None for p in model.parameters()))

    def test_dimensions(self):
        model = build_model(self.base)
        x = torch.zeros(1, 3, 128, 128)
        sizes = []
        for layer in list(model.features) + list(model.classifier):
            x = layer(x)
            sizes.append(tuple(x.shape[1:]))
        self.assertEqual(sizes, [(16, 128, 128)] * 2 + [(16, 64, 64)] +
                         [(32, 64, 64)] * 2 + [(32, 32, 32)] +
                         [(64, 32, 32)] * 2 + [(64, 16, 16), (16384,), (128,), (128,), (3,)])
        self.assertEqual(sum(p.numel() for p in model.parameters()), 2121251)

    def test_pool(self):
        x = torch.arange(256.).view(1, 1, 16, 16)
        self.assertEqual(OptimizedCNN(local_share=0).pool(x).item(), 127.5)
        self.assertEqual(OptimizedCNN().pool(x).item(), 157.5)
        self.assertEqual(OptimizedCNN(local_share=1).pool(x).item(), 247.5)

    def test_fixed_transforms(self):
        img = Image.effect_noise((180, 180), 80).convert("RGB")
        reference = build_transforms(self.base)[1](img)
        for strategy in ("whole", "reference"):
            train, val = build_transforms(replace(
                self.base, augmentation=True, augmentation_strategy=strategy))
            self.assertFalse(torch.equal(train(img), train(img)))
            self.assertTrue(torch.equal(reference, val(img)))

    def test_eval_loss_and_mode(self):
        x, y = torch.randn(5, 3), torch.tensor([0, 1, 2, 2, 1])
        model = torch.nn.Dropout(.9)
        criterion = torch.nn.CrossEntropyLoss(weight=torch.tensor([1., 1., 2.]))
        ds = TensorDataset(x, y)
        res = evaluate(model, DataLoader(ds, 2), criterion, "cpu")
        self.assertFalse(model.training)
        self.assertAlmostEqual(res["loss"], criterion(x, y).item(), places=5)
        self.assertEqual(res["y_true"], y.tolist())
        with self.assertRaises(ValueError):
            prediction_records(res, DataLoader(ds, 2, shuffle=True))

    def test_scores(self):
        m = compute_metrics([0, 0, 1, 2], [0, 1, 1, 1], CLASSES)
        self.assertEqual(m["confusion_matrix"], [[1, 1, 0], [0, 1, 0], [0, 1, 0]])
        self.assertAlmostEqual(m["accuracy"], .5)
        self.assertAlmostEqual(m["precision"], 4 / 9)
        self.assertAlmostEqual(m["recall"], .5)
        self.assertAlmostEqual(m["macro_f1"], 7 / 18)

    def test_focus(self):
        rows = [{"validation": {"confusion_matrix": [[8, 0, 2], [2, 14, 3], [0, 0, 3]]}}]
        self.assertEqual(target_from_validation(rows)["focus_class"], 0)

    def test_empty_examples(self):
        output = Path(self.temp.name) / "empty.png"
        plot_prediction_examples([], CLASSES, output)
        self.assertTrue(output.is_file())

    def test_paired_changes(self):
        from compare import paired
        before = {"a": (0, 2), "b": (1, 1), "c": (2, 2)}
        after = {"a": (0, 0), "b": (1, 2), "c": (2, 2)}
        diff = paired(before, after)
        self.assertEqual((diff["fixed"], diff["lost"], diff["net"]), (1, 1, 0))
        self.assertEqual((diff["net_spot"], diff["net_rust"]), (1, -1))
        with self.assertRaises(ValueError):
            paired(before, {"different": (0, 1)})

    def test_validation_selection(self):
        from unittest.mock import patch
        from train import fit
        net = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(net.parameters())
        sequence = iter([(0.5, 1.0), (0.8, 0.6), (0.8, 0.3), (0.6, 0.2), (0.8, 0.5)])

        def update(*args):
            with torch.no_grad():
                net.weight.add_(1.0)
            return dict(accuracy=.9, loss=.2)

        def validate(*args):
            acc, loss = next(sequence)
            return dict(accuracy=acc, loss=loss)

        initial = net.weight.item()
        with patch("train.train_one_epoch", side_effect=update), patch(
                "train.evaluate", side_effect=validate), patch("builtins.print"):
            result = fit(net, None, None, None, optimizer, None, replace(self.base, epochs=5),
                         torch.device("cpu"))
        self.assertEqual(result["best_epoch"], 3)
        self.assertAlmostEqual(result["model"].weight.item(), initial + 3, places=5)
