import logging
from pathlib import Path
from urllib.parse import urlparse

import torch


logger = logging.getLogger(__name__)


def load_checkpoint(url: str, *, map_location: str | torch.device) -> dict:
    """Load cached weights locally and download only when the cache is missing."""
    cache_dir = Path(torch.hub.get_dir()).absolute() / "checkpoints"
    filename = Path(urlparse(url).path).name
    checkpoint = cache_dir / filename
    if checkpoint.is_file():
        logger.info("Loading LoMa checkpoint from local cache: %s", checkpoint)
        # Retain Hub's checkpoint handling with a source that cannot use the network.
        url = checkpoint.as_uri()

    return torch.hub.load_state_dict_from_url(
        url, model_dir=str(cache_dir), file_name=filename, map_location=map_location,
    )
