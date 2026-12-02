from trackit.miscellanies.torch.dtype import set_default_dtype
from trackit.models import ModelBuildContext, ModelImplementationSuggestions
from trackit.models.backbone.builder import build_backbone
from trackit.miscellanies.printing import pretty_format


def get_LoRATv2_build_context(config: dict):
    print('LoRATv2 model config:\n' + pretty_format(config['model'], indent_level=1))
    return ModelBuildContext(lambda impl_advice: build_LoRATv2_model(config, impl_advice),
                             lambda impl_advice: get_LoRATv2_build_string(config, impl_advice))


_flash_attn_fallback_printed = False


def build_LoRATv2_model(config: dict, model_impl_suggestions: ModelImplementationSuggestions):
    global _flash_attn_fallback_printed
    model_config = config['model']
    common_config = config['common']
    enable_flash_attn = model_config['enable_flash_attn'] and not model_impl_suggestions.torch_jit_trace_compatible
    if enable_flash_attn and model_impl_suggestions.device.type != 'cuda':
        if not _flash_attn_fallback_printed:
            print('enable_flash_attn needs a CUDA device, the model is built with the PyTorch attention instead.')
            _flash_attn_fallback_printed = True
        enable_flash_attn = False
    backbone = build_backbone(model_config['backbone'], model_impl_suggestions.load_pretrained,
                              device=model_impl_suggestions.device, dtype=model_impl_suggestions.dtype)

    template_size = common_config['templates'][0]['size']
    search_region_sizes = tuple(search_region['size'] for search_region in common_config['search_regions'])

    with model_impl_suggestions.device, set_default_dtype(model_impl_suggestions.dtype):
        from .model import LoRATv2
        trainable_bits = model_config['stream_specific_LoRA']['trainable_bits']
        if model_impl_suggestions.optimize_for_inference:
            trainable_bits = tuple(False for _ in trainable_bits)
        return LoRATv2(backbone, common_config['model_stride'],
                       template_size,
                       search_region_sizes,
                       model_config['with_cls_token'],
                       model_config['with_reg_token'],
                       trainable_bits,
                       model_config['stream_specific_LoRA']['lora']['r'],
                       model_config['stream_specific_LoRA']['lora']['alpha'],
                       model_config['stream_specific_LoRA']['lora']['dropout'],
                       enable_flash_attn)


def get_LoRATv2_build_string(config: dict, model_impl_suggestions: ModelImplementationSuggestions):
    build_string = 'LoRATv2'
    if model_impl_suggestions.optimize_for_inference:
        build_string += '_inference'
    if config['model']['enable_flash_attn'] and not model_impl_suggestions.torch_jit_trace_compatible:
        build_string += '_flashattn'
    build_string += '_' + str(model_impl_suggestions.dtype)
    build_string += '_' + str(model_impl_suggestions.device)
    if model_impl_suggestions.load_pretrained:
        build_string += '_pretrained'
    return build_string
