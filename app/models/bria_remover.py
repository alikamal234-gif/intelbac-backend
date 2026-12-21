import logging
from typing import Optional, Any
from pathlib import Path
import numpy as np
from PIL import Image
import torch

logger = logging.getLogger(__name__)


class BRIARemover:
    """
    BRIA RMBG 2.0 Alpha Matting and Background Refinement Wrapper.
    
    Responsibilities:
    - Generates high-fidelity foreground alpha mattes (fine edges, hair, fur).
    - Operates strictly under the user's object selection constraints.
    - Never reintroduces unselected objects into the final output.
    """

    def __init__(
        self,
        model_id: str = "briaai/RMBG-2.0",
        checkpoint_path: Optional[str] = None,
        device: str = "cpu",
    ):
        self.model_id = model_id
        self.checkpoint_path = checkpoint_path
        self.device = device
        self.model: Optional[Any] = None
        self._load()

    def _load(self) -> None:
        """Loads BRIA RMBG 2.0 model from Hugging Face Hub or local path."""
        try:
            import os
            from transformers import AutoModelForImageSegmentation
            from app.core.config import settings
            
            token = os.environ.get("HF_TOKEN") or getattr(settings, "HF_TOKEN", None)
            if not token or not str(token).strip():
                token = None
            else:
                token = str(token).strip()
            logger.info(f"Loading BRIA RMBG 2.0 model from '{self.model_id}' on device '{self.device}'...")
            
            # Load pretrained weights using official trust_remote_code and auth token if provided
            self.model = AutoModelForImageSegmentation.from_pretrained(
                self.model_id,
                trust_remote_code=True,
                token=token,
            )
            self.model.to(self.device)
            self.model.eval()
            logger.info("BRIA RMBG 2.0 model loaded and ready.")
        except Exception as e:
            err_msg = str(e)
            if "gated repo" in err_msg.lower() or "401" in err_msg:
                logger.warning(
                    "BRIA RMBG 2.0 is a gated model. To enable BRIA alpha refinement, "
                    "accept the model terms at https://huggingface.co/briaai/RMBG-2.0 "
                    "and provide your token in .env as HF_TOKEN. "
                    "The pipeline continues with the selected segmentation masks."
                )
            else:
                logger.error(f"Error initializing BRIA RMBG 2.0: {e}")
            self.model = None

    def is_ready(self) -> bool:
        """Checks if the BRIA RMBG 2.0 model is loaded."""
        return self.model is not None

    def health_check(self) -> bool:
        """Basic readiness check: loaded model is callable in eval mode."""
        return self.is_ready() and callable(self.model)

    def generate_alpha_matte(self, image: Image.Image) -> np.ndarray:
        """
        Generates a continuous foreground alpha matte in [0.0, 1.0].
        
        Args:
            image: PIL Image in RGB mode.
            
        Returns:
            2D float32 numpy array with values between 0.0 and 1.0, matching the original image dimensions.
        """
        if not self.is_ready():
            raise RuntimeError("BRIA RMBG 2.0 model is not loaded.")

        from torchvision import transforms
        orig_w, orig_h = image.size

        # Preprocessing standard for RMBG 2.0 (1024x1024 with ImageNet normalization)
        transform_pipeline = transforms.Compose([
            transforms.Resize((1024, 1024)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

        input_tensor = transform_pipeline(image if image.mode == "RGB" else image.convert("RGB")).unsqueeze(0).to(self.device)

        with torch.inference_mode():
            preds = self.model(input_tensor)[-1].sigmoid().cpu()

        pred = preds[0].squeeze()
        pred_pil = transforms.ToPILImage()(pred)
        # Resize alpha back to original image dimensions preserving fine details
        pred_resized = pred_pil.resize((orig_w, orig_h), Image.Resampling.BILINEAR)
        alpha_np = np.array(pred_resized, dtype=np.float32) / 255.0
        return alpha_np
