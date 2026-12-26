"""Run the whole pipeline, from the settings to the test score."""
from pathlib import Path

from torch.utils.data import DataLoader

from data.dataset import DummyDataset, MUSDBDataset
from models.features import STFTExtractor, WaveformExtractor
from models.network import ProposedModel
from models.separator import Separator
from training.evaluator import Evaluator
from training.trainer import Trainer
from utils.config import Config, load_config


def build_loader(cfg: Config, split: str) -> DataLoader:
    """Create the data loader of one split."""
    if cfg.dataset == "dummy":
        dataset = DummyDataset(cfg, split)
    elif cfg.dataset == "musdb":
        dataset = MUSDBDataset(cfg, split)
    else:
        raise ValueError(f"Unknown dataset: {cfg.dataset}")
    return DataLoader(dataset, batch_size=cfg.batch_size, shuffle=split == "train")


def build_separator(cfg: Config) -> Separator:
    """Create the separator described in the settings."""
    if cfg.representation == "waveform":
        extractor = WaveformExtractor()
    elif cfg.representation == "stft":
        extractor = STFTExtractor(cfg.n_fft, cfg.hop_length)
    else:
        raise ValueError(f"Unknown representation: {cfg.representation}")
    model = ProposedModel(n_sources=len(cfg.targets))
    return Separator(extractor, model, estimation=cfg.estimation)


def main() -> None:
    """Train, validate and test on dummy data."""
    cfg = load_config(Path(__file__).with_name("config.yaml"))
    separator = build_separator(cfg)
    evaluator = Evaluator(separator)

    trainer = Trainer(separator, build_loader(cfg, "train"), build_loader(cfg, "valid"), evaluator)
    trainer.fit(cfg.epochs)

    test_loader = build_loader(cfg, "test")
    mix, _ = next(iter(test_loader))
    print("Shapes:", tuple(mix.shape), "->", tuple(separator(mix).shape))
    print("Test:", evaluator.evaluate(test_loader))


if __name__ == "__main__":
    main()
