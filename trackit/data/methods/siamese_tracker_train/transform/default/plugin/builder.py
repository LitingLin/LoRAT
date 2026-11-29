from dataclasses import dataclass, field
from typing import Optional
import torch
from trackit.core.runtime.build_context import BuildContext
from trackit.data import MainProcessDataPipeline
from . import ExtraTransform, ExtraTransform_DataCollector


def build_plugins(transform_config: dict, config: dict, build_context: BuildContext, dtype: torch.dtype):
    register = PluginRegistrationHelper()
    if 'plugin' in transform_config:
        for plugin_config in transform_config['plugin']:
            if plugin_config['type'] == 'box_with_score_map_label_generation':
                from .box_with_score_map_label_gen.builder import build_box_with_score_map_label_generator
                register.register(*build_box_with_score_map_label_generator(config))
            elif plugin_config['type'] == 'template_foreground_indicating_mask_generation':
                from .template_foreground_indicating_mask_gen.builder import (
                    build_template_feat_foreground_mask_generator)
                register.register(*build_template_feat_foreground_mask_generator(config))
    return register.extra_transforms, register.extra_data_collators, register.extra_data_pipelines_on_main_process


@dataclass(frozen=True)
class PluginRegistrationHelper:
    # per instance: as unannotated class attributes these lists were shared by every build (train and val), so each
    # data pipeline ran every plugin once per build
    extra_transforms: list = field(default_factory=list)
    extra_data_collators: list = field(default_factory=list)
    extra_data_pipelines_on_main_process: list = field(default_factory=list)

    def register(self, transform: Optional[ExtraTransform] = None,
                 data_collator: Optional[ExtraTransform_DataCollector] = None,
                 data_pipeline_on_main_process: Optional[MainProcessDataPipeline] = None):
        if transform is not None:
            self.extra_transforms.append(transform)
        if data_collator is not None:
            self.extra_data_collators.append(data_collator)
        if data_pipeline_on_main_process is not None:
            self.extra_data_pipelines_on_main_process.append(data_pipeline_on_main_process)
