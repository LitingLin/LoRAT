from trackit.miscellanies.torch.dtype import set_default_dtype
from trackit.models import ModelBuildContext, ModelImplementationSuggestions
from trackit.models.backbone.builder import build_backbone
from trackit.miscellanies.printing import pretty_format


def create_DTPTrack_build_context(config: dict):
    print('DTPTrack model config:\n' + pretty_format(config['model'], indent_level=1))
    return ModelBuildContext(lambda impl_advice: build_DTPTrack_model(config, impl_advice),
                             lambda impl_advice: get_DTPTrack_build_string(config, impl_advice))


def build_DTPTrack_model(config: dict, model_impl_suggestions: ModelImplementationSuggestions):
    model_config = config['model']
    common_config = config['common']
    backbone = build_backbone(model_config['backbone'], model_impl_suggestions.load_pretrained,
                              device=model_impl_suggestions.device, dtype=model_impl_suggestions.dtype)
    model_type = model_config['type']
    with model_impl_suggestions.device, set_default_dtype(model_impl_suggestions.dtype):
        if model_type == 'DTPTrack':
            from .DTPTrack import DTPTrack
            model = DTPTrack(backbone, common_config['template_feat_size'],
                             common_config['search_region_feat_size'],
                             model_config['with_cls_token'], model_config['with_reg_token'],
                             model_config.get('enable_aux_output', True), model_impl_suggestions.optimize_for_inference,
                             model_config.get('aux_output_multi_head', True),
                             **_get_mlora_config(config))
        else:
            raise NotImplementedError(f"Model type '{model_type}' is not supported.")
    return model


def get_DTPTrack_build_string(config: dict, model_impl_suggestions: ModelImplementationSuggestions):
    build_string = config['model']['type'] + '_temporal_mlora'
    if model_impl_suggestions.optimize_for_inference:
        build_string += '_inference'
    build_string += '_' + str(model_impl_suggestions.dtype)
    build_string += '_' + str(model_impl_suggestions.device)
    if model_impl_suggestions.load_pretrained:
        build_string += '_pretrained'
    return build_string


def _get_mlora_config(config: dict):
    mlora_config = config['model']['mlora']
    return {
        'lambda_num': mlora_config['lambda_num'],
        'r': mlora_config['r'],
        'lora_alpha': mlora_config['alpha'],
        'lora_dropout': mlora_config['dropout'],
        'logging': mlora_config.get('logging', False),
        'init_method': mlora_config.get('init_method', 'default'),
    }
