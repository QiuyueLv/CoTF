import argparse
import gc
import itertools
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config
from model.model_cotf import Model_CoTF as Model
from utils import (
    DataLoader_multi,
    DataSampler_multi_diffusion,
    EarlyStopping,
    create_dir,
    default_device,
    mean_absolute_percentage_error,
    root_mean_square_error,
)


def parse_args():
    parser = argparse.ArgumentParser(description="Train and evaluate CoTF.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "cotf_example.yaml",
        help="Path to a YAML configuration file.",
    )
    return parser.parse_args()


def load_config(path):
    path = path if path.is_absolute() else PROJECT_ROOT / path
    with path.open("r", encoding="utf-8") as file:
        settings = yaml.safe_load(file)
    if not isinstance(settings, dict):
        raise ValueError("The YAML root must be a mapping.")
    return settings


def as_list(value):
    return value if isinstance(value, list) else [value]


def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def limited_batches(tensor, maximum):
    count = len(tensor) if maximum is None else min(len(tensor), maximum)
    return range(count)


def evaluate(model, x_batches, y_batches, loss_fn, device, maximum):
    model.eval()
    total = 0.0
    count = 0
    with torch.no_grad():
        for index in limited_batches(x_batches, maximum):
            inputs = x_batches[index].to(device)
            targets = y_batches[index].squeeze(-1).to(device)
            predictions, _, _ = model(inputs, None, "test")
            total += loss_fn(predictions, targets).item()
            count += 1
    if count == 0:
        raise ValueError("No validation windows were generated; reduce look_back/horizon.")
    return total / count


def predict(model, x_batches, device, maximum):
    model.eval()
    forecasts = []
    with torch.no_grad():
        for index in limited_batches(x_batches, maximum):
            inputs = x_batches[index].to(device)
            prediction, _, _ = model(inputs, None, "test")
            forecasts.append(prediction.detach().cpu())
    if not forecasts:
        raise ValueError("No test windows were generated; reduce look_back/horizon.")
    return torch.stack(forecasts)


def run_experiment(settings, data_name, seed, parameters, device):
    training = settings["training"]
    evaluation = settings["evaluation"]
    output_root = Path(settings.get("output_dir", "outputs/cotf"))
    if not output_root.is_absolute():
        output_root = PROJECT_ROOT / output_root

    setup_seed(seed)
    horizon = parameters["horizon"]
    look_back = training["look_back"]
    window_batch = training.get("window_batch", 1)

    loader = DataLoader_multi(data_name)
    train_data, val_data, test_data, scaler = loader.split_data(training["train_ratio"])
    train_data = train_data.detach().cpu()
    val_data = val_data.detach().cpu()
    test_data = test_data.detach().cpu()
    scaler.data_min = scaler.data_min.detach().cpu()
    scaler.data_max = scaler.data_max.detach().cpu()

    train_sampler = DataSampler_multi_diffusion(
        train_data, look_back, horizon, training["batch_size"], window_batch
    )
    val_sampler = DataSampler_multi_diffusion(
        val_data, look_back, horizon, training["batch_size"], window_batch
    )
    test_sampler = DataSampler_multi_diffusion(
        test_data, look_back, horizon, training["batch_size"], window_batch
    )
    train_iterator = iter(train_sampler)
    val_x, val_y = val_sampler.get_val_window_batch()
    test_x, test_y = test_sampler.get_test_window_batch()

    model = Model(
        look_back,
        horizon,
        parameters["decompose_units"],
        parameters["block_number"],
        parameters["fusion_units"],
        parameters["embed_dim"],
        parameters["head_number"],
        device,
        training["dropout"],
        training.get("temperature", 1.0),
    ).to(device)
    loss_fn = torch.nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=training["learning_rate"])
    early_stopping = EarlyStopping(
        patience=training["early_stopping_patience"],
        delta=training.get("early_stopping_delta", 1e-4),
        verbose=False,
    )

    last_train_loss = None
    for epoch in tqdm(range(1, training["epochs"] + 1), desc=data_name, leave=False):
        model.train()
        inputs, targets = next(train_iterator)
        inputs = inputs.to(device)
        targets = targets.to(device)
        historical, future, contrast_loss = model(inputs, targets)
        train_loss = (
            loss_fn(historical, future)
            + loss_fn(historical, targets.squeeze(-1))
            + loss_fn(future, targets.squeeze(-1))
            + contrast_loss
        )
        if torch.isnan(train_loss):
            raise RuntimeError("Training loss became NaN.")
        optimizer.zero_grad(set_to_none=True)
        train_loss.backward()
        optimizer.step()
        last_train_loss = train_loss.item()

        if epoch % training["validate_every"] == 0:
            val_loss = evaluate(
                model,
                val_x,
                val_y,
                loss_fn,
                device,
                evaluation.get("max_validation_batches"),
            )
            early_stopping(val_loss)
            print(
                "epoch={0} train_loss={1:.6f} val_loss={2:.6f}".format(
                    epoch, last_train_loss, val_loss
                )
            )
            if early_stopping.early_stop:
                break

    forecasts = predict(
        model, test_x, device, evaluation.get("max_test_batches")
    )
    target_batches = test_y[: len(forecasts)].squeeze(-1)
    forecasts = scaler.inverse_transform(forecasts)
    target_batches = scaler.inverse_transform(target_batches)
    mape = mean_absolute_percentage_error(target_batches, forecasts).item()
    rmse = root_mean_square_error(target_batches, forecasts).item()

    run_name = (
        "h{horizon}_d{decompose_units}_b{block_number}_f{fusion_units}"
        "_e{embed_dim}_heads{head_number}_seed{seed}"
    ).format(seed=seed, **parameters)
    output_path = output_root / data_name / run_name
    create_dir(str(output_path))
    np.save(str(output_path / "MAPE.npy"), np.asarray([mape]))
    np.save(str(output_path / "RMSE.npy"), np.asarray([rmse]))
    torch.save(model.state_dict(), str(output_path / "model.pt"))
    print("dataset={0} MAPE={1:.6f} RMSE={2:.6f}".format(data_name, mape, rmse))

    del model, optimizer, train_data, val_data, test_data, val_x, val_y, test_x, test_y
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main():
    settings = load_config(parse_args().config)
    device = default_device()
    print("device={0}".format(device))

    datasets = as_list(settings["datasets"])
    unknown = [name for name in datasets if name not in config.data_config]
    if unknown:
        raise ValueError("Unknown datasets: {0}".format(", ".join(unknown)))

    search = settings["search"]
    keys = [
        "horizon",
        "decompose_units",
        "block_number",
        "fusion_units",
        "embed_dim",
        "head_number",
    ]
    combinations = itertools.product(*(as_list(search[key]) for key in keys))
    parameter_sets = [dict(zip(keys, values)) for values in combinations]
    seeds = as_list(settings.get("seeds", [0]))

    total = len(datasets) * len(seeds) * len(parameter_sets)
    current = 0
    for data_name in datasets:
        for seed in seeds:
            for parameters in parameter_sets:
                current += 1
                print("\n[{0}/{1}] {2} seed={3} {4}".format(
                    current, total, data_name, seed, parameters
                ))
                run_experiment(settings, data_name, seed, parameters, device)


if __name__ == "__main__":
    main()
