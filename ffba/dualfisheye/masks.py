"""All-person detection and BiRefNet-Portrait refinement on perspective views."""

from pathlib import Path

import cv2
import numpy as np

PORTRAIT_REVISION = "b6561965a70070d9143fd9e558f6ca3c481510db"


class PortraitMasker:
    def __init__(
        self,
        device="cuda",
        detector="yolov8n.pt",
        threshold=0.25,
        dilation=10,
        model="ZhengPeng7/BiRefNet-portrait",
    ):
        import torch
        from transformers import AutoModelForImageSegmentation
        from transformers.utils import logging
        from ultralytics import YOLO

        self.device = device
        self.threshold = float(threshold)
        self.dilation = int(dilation)
        detector_path = Path(detector).expanduser()
        if detector_path.parent == Path(".") and not detector_path.is_file():
            detector_path = Path.home() / ".cache" / "ffba" / detector_path.name
            detector_path.parent.mkdir(parents=True, exist_ok=True)
        self.detector = YOLO(str(detector_path))
        kwargs = {"trust_remote_code": True}
        if model == "ZhengPeng7/BiRefNet-portrait":
            kwargs["revision"] = PORTRAIT_REVISION
        logging.disable_progress_bar()
        self.model = (
            AutoModelForImageSegmentation.from_pretrained(model, **kwargs)
            .eval()
            .to(device)
        )
        self.dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        self.model.to(dtype=self.dtype)

    def _refine(self, image, box):
        import torch

        h, w = image.shape[:2]
        x1, y1, x2, y2 = np.asarray(box, dtype=float)
        dx, dy = (x2 - x1) * 0.08, (y2 - y1) * 0.08
        x1, y1 = np.floor([x1 - dx, y1 - dy]).astype(int)
        x2, y2 = np.ceil([x2 + dx, y2 + dy]).astype(int)
        x1, x2 = np.clip([x1, x2], 0, w)
        y1, y2 = np.clip([y1, y2], 0, h)
        mask = np.zeros((h, w), np.uint8)
        if x2 <= x1 or y2 <= y1:
            return mask
        # A conservative bbox is adequate for distant people with very few pixels.
        if min(x2 - x1, y2 - y1) < 32:
            mask[y1:y2, x1:x2] = 255
            return mask
        rgb = cv2.cvtColor(image[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        rgb = cv2.resize(rgb, (1024, 1024), interpolation=cv2.INTER_LINEAR)
        tensor = torch.from_numpy(rgb.copy()).permute(2, 0, 1).float() / 255
        tensor = (
            tensor - torch.tensor([0.485, 0.456, 0.406])[:, None, None]
        ) / torch.tensor([0.229, 0.224, 0.225])[:, None, None]
        with torch.inference_mode():
            probability = (
                self.model(tensor[None].to(self.device, dtype=self.dtype))[-1]
                .sigmoid()[0, 0]
                .float()
                .cpu()
                .numpy()
            )
        probability = cv2.resize(
            probability, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR
        )
        mask[y1:y2, x1:x2] = (probability >= 0.5).astype(np.uint8) * 255
        return mask

    def mask_views(self, images):
        results = self.detector.predict(
            images,
            classes=[0],
            conf=self.threshold,
            imgsz=640,
            device=self.device,
            verbose=False,
        )
        output = []
        for image, result in zip(images, results, strict=True):
            mask = np.zeros(image.shape[:2], np.uint8)
            for box in result.boxes.xyxy.cpu().numpy():
                mask |= self._refine(image, box)
            if self.dilation > 0:
                kernel = cv2.getStructuringElement(
                    cv2.MORPH_ELLIPSE, (2 * self.dilation + 1, 2 * self.dilation + 1)
                )
                mask = cv2.dilate(mask, kernel)
            output.append(mask)
        return output
