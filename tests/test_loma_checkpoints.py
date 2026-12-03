import logging
from pathlib import Path
import pickle
import runpy
import socket
from unittest.mock import Mock
from zipfile import ZipFile

import pytest


@pytest.fixture
def checkpoint_loader(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    hub_dir = tmp_path / "torch hub"
    cache_dir = hub_dir / "checkpoints"
    cache_dir.mkdir(parents=True)
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(hub_dir))

    def unexpected_network(*args, **kwargs):
        pytest.fail("Loading LoMa weights unexpectedly tried to access the network")

    monkeypatch.setattr(socket.socket, "connect", unexpected_network)
    monkeypatch.setattr(torch.hub, "download_url_to_file", unexpected_network)
    checkpoint_module = (
        Path(__file__).resolve().parents[1]
        / "third_party/LoMa/src/loma/checkpoints.py"
    )
    load_checkpoint = runpy.run_path(str(checkpoint_module))["load_checkpoint"]
    return torch, cache_dir, load_checkpoint


@pytest.mark.parametrize("filename", ["dad.pth", "dinov2_vitl14_pretrain.pth", "loma_B.pt"])
def test_cached_loma_checkpoint_uses_local_uri(checkpoint_loader, monkeypatch, caplog, filename):
    torch, cache_dir, load_checkpoint = checkpoint_loader
    cached_file = cache_dir / filename
    torch.save({"weight": torch.tensor([1, 2])}, cached_file)
    hub_load = Mock(wraps=torch.hub.load_state_dict_from_url)
    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", hub_load)

    with caplog.at_level(logging.INFO):
        state = load_checkpoint(f"https://weights.example.invalid/models/{filename}", map_location="cpu")

    assert state["weight"].tolist() == [1, 2]
    assert hub_load.call_args.args[0] == cached_file.as_uri()
    assert hub_load.call_args.kwargs["map_location"] == "cpu"
    assert str(cached_file) in caplog.text


def test_missing_loma_checkpoint_downloads_once(checkpoint_loader, monkeypatch):
    torch, cache_dir, load_checkpoint = checkpoint_loader
    url = "https://weights.example.invalid/models/loma_B.pt"

    def mock_download(source, destination, *args, **kwargs):
        assert source == url
        assert Path(destination) == cache_dir / "loma_B.pt"
        torch.save({"weight": torch.tensor([3])}, destination)

    download = Mock(side_effect=mock_download)
    monkeypatch.setattr(torch.hub, "download_url_to_file", download)
    for _ in range(2):
        assert load_checkpoint(url, map_location="cpu")["weight"].tolist() == [3]
    download.assert_called_once()


def test_cached_loma_checkpoint_accepts_legacy_zip(checkpoint_loader, tmp_path):
    torch, cache_dir, load_checkpoint = checkpoint_loader
    saved = tmp_path / "weights.pth"
    torch.save({"weight": torch.tensor([4])}, saved)
    with ZipFile(cache_dir / "dad.pth", "w") as archive:
        archive.write(saved, arcname="weights.pth")

    state = load_checkpoint("https://weights.example.invalid/models/dad.pth", map_location="cpu")
    assert state["weight"].tolist() == [4]


def test_corrupt_cached_loma_checkpoint_fails_without_download(checkpoint_loader):
    _torch, cache_dir, load_checkpoint = checkpoint_loader
    (cache_dir / "dad.pth").write_bytes(b"not a checkpoint")

    with pytest.raises(pickle.UnpicklingError):
        load_checkpoint("https://weights.example.invalid/models/dad.pth", map_location="cpu")
