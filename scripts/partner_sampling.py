"""Historical Solver partners, with one frozen adapter per Judge group."""
from contextlib import contextmanager
from pathlib import Path

PARTNER_POLICY = "historical_solver_v1"


def historical_partners(output, cycle):
    """Exclude cycle_(cycle-1), which is the current Solver at phase start.

    cycle_00 is the saved initial adapter. Cycle 1 has no distinct history.
    Only this run's completed checkpoints can enter the archive.
    """
    paths = []
    for previous in range(cycle - 1):
        path = Path(output) / f"cycle_{previous:02d}" / "solver"
        if not (path / "adapter_config.json").is_file() or not any(
            (path / name).is_file()
            for name in ("adapter_model.safetensors", "adapter_model.bin")
        ):
            raise FileNotFoundError(f"Missing historical Solver adapter: {path}")
        paths.append(path)
    return paths


def choose_partner(mode, archive, rng, probability=0.25):
    if mode == "partner" and archive and rng.random() < probability:
        return rng.choice(archive)
    return None


@contextmanager
def solver_partner(model, checkpoint):
    """Swap only adapter values, preserving Parameter/optimizer identities.

    No second base model is allocated. Restore current weights and trainability
    even when generation or checkpoint loading raises an exception.
    """
    if checkpoint is None:
        yield
        return
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from peft.utils.save_and_load import load_peft_weights

    adapter = model.active_adapter
    if not isinstance(adapter, str):
        raise ValueError("Historical sampling requires one active Solver adapter")
    current = {
        name: tensor.detach().cpu().clone()
        for name, tensor in get_peft_model_state_dict(model, adapter_name=adapter).items()
    }
    historical = load_peft_weights(str(checkpoint), device="cpu")
    if current.keys() != historical.keys() or any(
        current[name].shape != historical[name].shape for name in current
    ):
        raise ValueError(f"Historical adapter does not match current Solver: {checkpoint}")
    flags = [(parameter, parameter.requires_grad) for parameter in model.parameters()]
    try:
        set_peft_model_state_dict(model, historical, adapter_name=adapter)
        for parameter, _ in flags:
            parameter.requires_grad_(False)
        yield
    finally:
        try:
            set_peft_model_state_dict(model, current, adapter_name=adapter)
        finally:
            for parameter, requires_grad in flags:
                parameter.requires_grad_(requires_grad)
