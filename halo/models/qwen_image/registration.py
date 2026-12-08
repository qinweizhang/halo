"""Register ``QwenImage21Config`` and ``QwenImage21Transformer2DModel`` with HuggingFace ``Auto*`` factories."""

from transformers import AutoConfig, AutoModel

from halo.models.qwen_image.autoencoder_qwen_image import AutoencoderKLQwenImage21
from halo.models.qwen_image.configuration_qwen_image import QwenImage21Config, QwenImage21VAEConfig
from halo.models.qwen_image.modeling_qwen_image import QwenImage21Transformer2DModel

AutoConfig.register("qwen_image_21", QwenImage21Config)
AutoModel.register(QwenImage21Config, QwenImage21Transformer2DModel)
AutoConfig.register("qwen_image_21_vae", QwenImage21VAEConfig)
AutoModel.register(QwenImage21VAEConfig, AutoencoderKLQwenImage21)
