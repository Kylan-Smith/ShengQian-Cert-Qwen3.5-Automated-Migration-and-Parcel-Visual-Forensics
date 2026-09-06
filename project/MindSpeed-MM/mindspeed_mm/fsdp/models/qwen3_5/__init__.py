"""Register Qwen3.5 with the FSDP2 model hub."""

try:
    from transformers import Qwen3_5ForConditionalGeneration
except ImportError:
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForConditionalGeneration

from mindspeed_mm.fsdp.utils.register import model_register


model_register.register("qwen3_5")(Qwen3_5ForConditionalGeneration)
