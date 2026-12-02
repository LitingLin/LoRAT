import os.path
import random
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass
from functools import partial
from typing import Protocol, Optional, Callable, Mapping, Any, Sequence, List, Union, Iterable, BinaryIO
from weakref import WeakValueDictionary
import safetensors.torch

from trackit.core.runtime.global_constant import get_global_constant
from trackit.miscellanies.torch.check_version import is_torch_version_greater_or_equal
from trackit.miscellanies.torch.distributed import is_rank_0_process


@dataclass(frozen=True)
class ModelImplementationSuggestions:
    device: torch.device
    dtype: torch.dtype = torch.float32
    torch_jit_trace_compatible: bool = False
    optimize_for_inference: bool = False
    load_pretrained: bool = True


class ModelFactory(Protocol):
    def __call__(self, optim_advice: ModelImplementationSuggestions) -> nn.Module:
        ...


class ModelBuildFingerprintFn(Protocol):
    """Return a deterministic string that uniquely identifies
    a model build given a set of options (used for caching, logging, etc.)."""
    def __call__(self, optim_advice: ModelImplementationSuggestions) -> str:
        ...


@dataclass(frozen=True)
class ModelBuildContext:
    create_fn: ModelFactory
    fingerprint_fn: ModelBuildFingerprintFn


class ModelInstance:
    def __init__(self, model: nn.Module,
                 device: torch.device, dtype: torch.dtype,
                 version: int,
                 fingerprint_string: str, parent: 'ModelManager'):
        self._model = model
        self._device = device
        self._dtype = dtype
        self._version = version
        self._fingerprint_string = fingerprint_string
        self._parent = parent

    def notify_update(self):
        assert self._parent._version == self._version, "only the latest model can be updated"
        self._version += 1
        self._parent._latest_model_state.update_state(self._model)
        self._parent._version = self._version

    @property
    def fingerprint_string(self) -> str:
        return self._fingerprint_string

    @property
    def model(self) -> nn.Module:
        return self._model

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype


class _custom_state_dict_fn(Protocol):
    def __call__(self, exclude_frozen_parameters: bool, exclude_buffers: bool) -> dict[str, Any]:
        ...


class _custom_model_state_save_fn(Protocol):
    def __call__(self, folder_path: str, exclude_frozen_parameters: bool, exclude_buffers: bool) -> str:
        ...


@dataclass
class ModelState:
    _model: Optional[nn.Module] = None
    _state_dict_fn: Optional[_custom_state_dict_fn] = None
    _model_state_save_fn: Optional[_custom_model_state_save_fn] = None
    _prefer_safetensors: bool = True
    _safetensors_file_name: str = 'model.safetensors'
    _model_state_file_name: str = 'model.pth'

    def update_state(self, model: nn.Module):
        self._model = model
        self._state_dict_fn = None
        self._model_state_save_fn = None

    def update_state_with_custom_state_dict_fn(self,
                                               state_dict_fn: _custom_state_dict_fn,
                                               model_state_save_fn: Optional[_custom_model_state_save_fn] = None):
        self._model = None
        self._state_dict_fn = state_dict_fn
        self._model_state_save_fn = model_state_save_fn

    def state_dict(self, exclude_frozen_parameters: bool = False, exclude_buffers: bool = True) -> Optional[dict[str, Any]]:
        if self._model is not None:
            if exclude_frozen_parameters or exclude_buffers:
                return _state_dict_exclude(self._model, self._model.state_dict(keep_vars=True), exclude_frozen_parameters, exclude_buffers)
            else:
                return self._model.state_dict()
        elif self._state_dict_fn is not None:
            return self._state_dict_fn(exclude_frozen_parameters, exclude_buffers)
        else:
            raise RuntimeError('ModelState: state_dict() called without available context')

    def clear(self):
        self._model = None
        self._state_dict_fn = None
        self._model_state_save_fn = None

    def updated(self):
        return self._model is not None or self._state_dict_fn is not None

    def offload(self):
        if self._model is not None:
            offloaded_model_state = _OffloadedModelState(self._model, self._prefer_safetensors, self._model_state_file_name)
            self._state_dict_fn = offloaded_model_state.state_dict
            self._model_state_save_fn = offloaded_model_state.save

    def save(self, folder_path: str, exclude_frozen_parameters: bool = False, exclude_buffers: bool = True):
        # called on every rank by the checkpoint dumpers: a custom save function runs on every rank (the DeepSpeed
        # runner's is a collective); the model or state dict is written by rank 0, the other ranks return its path
        if self._model is None and self._model_state_save_fn is not None:
            return self._model_state_save_fn(folder_path, exclude_frozen_parameters, exclude_buffers)
        if not is_rank_0_process() and (self._model is not None or self._state_dict_fn is not None):
            return os.path.join(folder_path, self._safetensors_file_name if self._prefer_safetensors else self._model_state_file_name)
        if self._model is not None:
            if self._prefer_safetensors:
                file_path = os.path.join(folder_path, self._safetensors_file_name)
                if exclude_frozen_parameters or exclude_buffers:
                    original_state_dict_fn = self._model.state_dict
                    self._model.state_dict = partial(_state_dict_fn_exclude, self._model, original_state_dict_fn, exclude_frozen_parameters, exclude_buffers)
                    safetensors.torch.save_model(self._model, file_path)
                    self._model.state_dict = original_state_dict_fn
                else:
                    safetensors.torch.save_model(self._model, file_path)
            else:
                file_path = os.path.join(folder_path, self._model_state_file_name)
                if exclude_frozen_parameters or exclude_buffers:
                    state_dict = _state_dict_exclude(self._model, self._model.state_dict(keep_vars=True), exclude_frozen_parameters, exclude_buffers)
                else:
                    state_dict = self._model.state_dict()
                torch.save(state_dict, file_path)
            return file_path
        elif self._state_dict_fn is not None:
            state_dict = self._state_dict_fn(exclude_frozen_parameters, exclude_buffers)
            if self._prefer_safetensors:
                file_path = os.path.join(folder_path, self._safetensors_file_name)
            else:
                file_path = os.path.join(folder_path, self._model_state_file_name)
            _default_save_dict_fn(state_dict, file_path, self._prefer_safetensors)
            return file_path
        else:
            raise RuntimeError('ModelState: save() called without available context')


def _default_save_dict_fn(state_dict: dict[str, Any], file_path: str, use_safetensors: bool = True):
    if use_safetensors:
        safetensors.torch.save_file(state_dict, file_path)
    else:
        torch.save(state_dict, file_path)


class _OffloadedModelState:
    def __init__(self, model: nn.Module, use_safetensors: bool, model_state_file_name: str):
        state_dict = model.state_dict(keep_vars=True)
        frozen_parameters, buffers = _get_frozen_parameters_and_buffers(model, state_dict)
        state_dict = {k: v.detach().cpu() if isinstance(v, torch.Tensor) else v for k, v in state_dict.items()}
        self._state_dict = state_dict
        self._frozen_parameters = frozen_parameters
        self._buffers = buffers
        self._use_safetensors = use_safetensors
        self._model_state_file_name = model_state_file_name

    def save(self, folder_path: str, exclude_frozen_parameters: bool, exclude_buffers: bool = True):
        state_dict = self.state_dict(exclude_frozen_parameters, exclude_buffers)
        file_path = os.path.join(folder_path, self._model_state_file_name)
        _default_save_dict_fn(state_dict, file_path, self._use_safetensors)
        return file_path

    def state_dict(self, exclude_frozen_parameters: bool, exclude_buffers: bool = True):
        if exclude_frozen_parameters or exclude_buffers:
            state_dict = {k: v for k, v in self._state_dict.items()
                          if not (exclude_frozen_parameters and k in self._frozen_parameters or exclude_buffers and k in self._buffers)}
        else:
            state_dict = self._state_dict
        return state_dict


class ExternalModelUpdater:
    def __init__(self, model_state_dict_fn: _custom_state_dict_fn,
                 model_state_save_fn: Optional[_custom_model_state_save_fn],
                 parent: 'ModelManager'):
        self._model_state_dict_fn = model_state_dict_fn
        self._model_state_save_fn = model_state_save_fn
        self._parent = parent

    def notify_update(self):
        self._parent._latest_model_state.update_state_with_custom_state_dict_fn(self._model_state_dict_fn, self._model_state_save_fn)
        self._parent._version += 1


class _ReproducibleHelper:
    def __init__(self, seed: Optional[int], device: torch.device):
        self.seed = seed
        self.device = device
        self.original_states = {}

    def __enter__(self):
        if self.seed is None:
            return self
        # --- 1. Save the original RNG states ---
        self.original_states['random'] = random.getstate()
        self.original_states['numpy'] = np.random.get_state()
        self.original_states['torch'] = torch.default_generator.get_state()
        if self.device.type == 'cuda':
            self.original_states['torch.cuda'] = torch.cuda.get_rng_state(self.device)
        if self.device.type == 'mps':
            self.original_states['torch.mps'] = torch.mps.get_rng_state(self.device)

        # --- 2. Set the new seed for all libraries ---
        random.seed(self.seed)
        np.random.seed(self.seed)
        torch.default_generator.manual_seed(self.seed)
        if self.device.type == 'cuda':
            torch.cuda.manual_seed(self.seed)
        if self.device.type == 'mps':
            torch.mps.manual_seed(self.seed)

        return self

    def __exit__(self, exc_type, exc_value, traceback):
        if self.seed is None:
            return False
        # --- 3. Restore the original RNG states ---
        random.setstate(self.original_states['random'])
        np.random.set_state(self.original_states['numpy'])
        torch.default_generator.set_state(self.original_states['torch'])
        if self.device.type == 'cuda':
            torch.cuda.set_rng_state(self.original_states['torch.cuda'], self.device)
        if self.device.type == 'mps':
            torch.mps.set_rng_state(self.original_states['torch.mps'], self.device)

        self.original_states.clear()
        return False


class ModelManager:
    def __init__(self, model_building_context: ModelBuildContext, rng_fixed_seed: Optional[int] = None):
        self._create_fn = model_building_context.create_fn
        self._rng_fixed_seed = rng_fixed_seed
        self._fingerprint_generator = model_building_context.fingerprint_fn
        self._model_instance_cache = WeakValueDictionary()
        self._version: int = 0
        self._states_to_be_load: List[Callable[[nn.Module, torch.device], None]] = []
        self._latest_model_state = ModelState(_prefer_safetensors=get_global_constant('use_safetensors', default=True))

    def get_fingerprint_string(self, device: torch.device, dtype: torch.dtype = torch.float32,
                               torch_jit_trace_compatible: bool = False,
                               optimize_for_inference: bool = False,
                               load_pretrained: bool = True) -> str:
        return self._fingerprint_generator(ModelImplementationSuggestions(device, dtype,
                                                                          torch_jit_trace_compatible, optimize_for_inference,
                                                                          load_pretrained))

    def create(self, device: torch.device, dtype: torch.dtype = torch.float32,
               torch_jit_trace_compatible: bool = False,
               optimize_for_inference: bool = False,
               load_pretrained: bool = True) -> ModelInstance:
        impl_suggestions = ModelImplementationSuggestions(device, dtype, torch_jit_trace_compatible, optimize_for_inference,
                                                          load_pretrained)
        fingerprint_string = self._fingerprint_generator(impl_suggestions)
        model_instance = self._model_instance_cache.get(fingerprint_string)
        if model_instance is not None:
            if model_instance._version != self._version:
                for load_fn in self._states_to_be_load:
                    load_fn(model_instance._model, device)
                _load_state_dict(model_instance._model, self._latest_model_state.state_dict(exclude_buffers=False), strict=False, print_missing=True)
                model_instance._version = self._version
        else:
            with _ReproducibleHelper(self._rng_fixed_seed, device):
                model = self._create_fn(impl_suggestions)
            for load_fn in self._states_to_be_load:
                load_fn(model, device)
            if self._version > 0:
                _load_state_dict(model, self._latest_model_state.state_dict(exclude_buffers=False), strict=False, print_missing=True)
            model_instance = ModelInstance(model, device, dtype, self._version, fingerprint_string, self)
            self._model_instance_cache[fingerprint_string] = model_instance

        return model_instance

    def create_unmanaged(self, device: torch.device, dtype: torch.dtype = torch.float32,
                         torch_jit_trace_compatible: bool = False,
                         optimize_for_inference: bool = False,
                         load_pretrained: bool = True) -> nn.Module:
        impl_suggestions = ModelImplementationSuggestions(device, dtype, torch_jit_trace_compatible, optimize_for_inference,
                                                          load_pretrained)
        with _ReproducibleHelper(self._rng_fixed_seed, device):
            model = self._create_fn(impl_suggestions)
        for load_fn in self._states_to_be_load:
            load_fn(model, device)
        if self._version > 0:
            _load_state_dict(model, self._latest_model_state.state_dict(exclude_buffers=False), strict=False, print_missing=True)
        return model

    def create_external_updater(self, model_state_dict_fn: _custom_state_dict_fn,
                                model_state_save_fn: Optional[_custom_model_state_save_fn] = None) -> ExternalModelUpdater:
        return ExternalModelUpdater(model_state_dict_fn, model_state_save_fn, self)

    def load_state_dict(self, state_dict: dict, strict: bool = False, print_missing: bool = True):
        assert self._version == 0
        self._states_to_be_load.append(lambda model, _: _load_state_dict(model, state_dict, strict, print_missing))
        for model in self._model_instance_cache.values():
            _load_state_dict(model._model, state_dict, strict, print_missing)

    def load_state_dict_from_file(self, state_file: str, strict: bool = False, print_missing: bool = True):
        assert self._version == 0
        # the loader registered here holds the file open, and the model instances created or refreshed later read it
        # through this handle: a checkpoint dumper of the run may rename or remove the folder that holds it in the
        # meantime. The file is closed when the loader is released.
        state_file_handle = open(state_file, 'rb')
        self._states_to_be_load.append(lambda model, device: _load_state_dict_from_file(model, state_file_handle, device, strict, print_missing))
        for model in self._model_instance_cache.values():
            _load_state_dict_from_file(model._model, state_file_handle, model._device, strict, print_missing)

    def state_dict(self, exclude_frozen_parameters: bool = False, exclude_buffers: bool = True) -> Optional[dict[str, Any]]:
        return self._latest_model_state.state_dict(exclude_frozen_parameters, exclude_buffers)

    def save(self, folder_path: str, exclude_frozen_parameters: bool = False, exclude_buffers: bool = True):
        return self._latest_model_state.save(folder_path, exclude_frozen_parameters, exclude_buffers)

    @property
    def version(self) -> int:
        return self._version

    def release(self):
        self._model_instance_cache.clear()
        self._latest_model_state.offload()


def _get_frozen_parameters_and_buffers(model: nn.Module, state_dict: dict, prefix: str = ''):
    """The keys of state_dict (model.state_dict(prefix=prefix, keep_vars=True)) that exclude_frozen_parameters and
    exclude_buffers remove: the tensors that are not buffers and do not require grad (the frozen parameters), and the
    persistent buffers apart from the statistics of the BatchNorm modules, which training updates."""
    buffers = {prefix + name for name, _ in model.named_buffers(remove_duplicate=False)}
    batch_norm_statistics = {prefix + name for module_name, module in model.named_modules(remove_duplicate=False)
                             if isinstance(module, nn.modules.batchnorm._BatchNorm)
                             for name, _ in module.named_buffers(module_name, recurse=False)}
    frozen_parameters = {k for k, v in state_dict.items()
                         if isinstance(v, torch.Tensor) and not v.requires_grad and k not in buffers}
    return frozen_parameters, buffers - batch_norm_statistics


def _state_dict_exclude(model: nn.Module, state_dict: dict, exclude_frozen_parameters: bool, exclude_buffers: bool, prefix: str = ''):
    frozen_parameters, buffers = _get_frozen_parameters_and_buffers(model, state_dict, prefix)
    return {k: v.detach() if isinstance(v, torch.Tensor) else v for k, v in state_dict.items()
            if not (exclude_frozen_parameters and k in frozen_parameters or exclude_buffers and k in buffers)}


def _state_dict_fn_exclude(self: nn.Module, state_dict_fn, exclude_frozen_parameters: bool, exclude_buffers: bool, **kwargs):
    kwargs['keep_vars'] = True
    state_dict = state_dict_fn(**kwargs)
    state_dict = _state_dict_exclude(self, state_dict, exclude_frozen_parameters, exclude_buffers, kwargs.get('prefix', ''))
    return state_dict


def _default_model_state_save_fn(model: nn.Module, folder_path: str, exclude_frozen_parameters: bool, use_safetensors: bool = True,
                                 exclude_buffers: bool = True):
    if use_safetensors:
        file_path = os.path.join(folder_path, 'model.safetensors')
        if exclude_frozen_parameters or exclude_buffers:
            original_state_dict_fn = model.state_dict
            model.state_dict = partial(_state_dict_fn_exclude, model, original_state_dict_fn, exclude_frozen_parameters, exclude_buffers)
            safetensors.torch.save_model(model, file_path)
            model.state_dict = original_state_dict_fn
        else:
            safetensors.torch.save_model(model, file_path)
    else:
        file_path = os.path.join(folder_path, 'model.pth')
        if exclude_frozen_parameters or exclude_buffers:
            state_dict = _state_dict_exclude(model, model.state_dict(keep_vars=True), exclude_frozen_parameters, exclude_buffers)
        else:
            state_dict = model.state_dict()
        torch.save(state_dict, file_path)
    return file_path


def _get_state_dict(model: nn.Module, exclude_frozen_parameters: bool, exclude_buffers: bool = True):
    if exclude_frozen_parameters or exclude_buffers:
        state_dict = _state_dict_exclude(model, model.state_dict(keep_vars=True), exclude_frozen_parameters, exclude_buffers)
    else:
        state_dict = model.state_dict()
    return state_dict


def _load_state_dict(model: nn.Module, state_dict: dict[str, Any],
                     strict: bool = False, print_missing: bool = True):
    missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    if len(missing) > 0 and print_missing:
        print(f'missing keys in state_dict: {missing}')
    if len(unexpected) > 0:
        raise RuntimeError(f'unexpected keys in state_dict: {unexpected}')


def _load_state_dict_from_file(model: nn.Module, state_file: BinaryIO, device: torch.device,
                               strict: bool = False, print_missing: bool = True):
    state_file.seek(0)
    if state_file.name.endswith(('.safetensors', '.bin')):
        # on the model's device, as safetensors.torch.load_file(path, device) gave them: the LoRA merge in
        # load_state_dict computes where the loaded tensors are
        state_dict = {name: tensor.to(device) for name, tensor in safetensors.torch.load(state_file.read()).items()}
        missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    else:
        if is_torch_version_greater_or_equal((1, 13)):
            state_dict = torch.load(state_file, map_location=device, weights_only=True)
        else:
            state_dict = torch.load(state_file, map_location=device)
        missing, unexpected = model.load_state_dict(state_dict, strict=strict)
    if len(missing) > 0 and print_missing:
        print(f'missing keys in state_dict: {missing}')
    if len(unexpected) > 0:
        raise RuntimeError(f'unexpected keys in state_dict: {unexpected}')


class ModelAuxiliaryBranchStateSavingMixin:
    def aux_state_dict(self):
        raise NotImplementedError()


class ModelInputDataSelfDescriptionMixin:
    def get_sample_data(self, batch_size: int,
                        device: torch.device,
                        dtype: torch.dtype, auto_mixed_precision_dtype: Optional[torch.dtype]) -> Union[torch.Tensor, Iterable, Mapping]:
        raise NotImplementedError()


class ModelInputDataSelfDescriptionMixin_MultiPath:
    def get_sample_data(self, name: str, batch_size: int,
                        device: torch.device,
                        dtype: torch.dtype, auto_mixed_precision_dtype: Optional[torch.dtype]) -> Union[torch.Tensor, Iterable, Mapping]:
        raise NotImplementedError()

    def get_data_path_names(self, with_train: bool = True, with_eval: bool = True) -> Sequence[str]:
        raise NotImplementedError()


class ModelCacheSelfContainedMixin:
    """This mixin indicates that the model contains its own cache, which is used for inference.
    The cache is not shared with the inference engine, and the model is responsible for managing it."""

    def allocate_cache(self,
                       max_batch_size: int, # maximum batch size
                       max_num_concurrent: int,  # maximum number of concurrent inference requests, usually max_batch_size * num_eval_workers
                       total_num_tasks: int,  # total number of evaluation tasks, e.g. number of videos in evaluation
                       dtype: torch.dtype,  # dtype of the data pipeline
                       auto_mixed_precision_dtype: Optional[torch.dtype]):  # dtype for auto mixed precision, if applicable
        """Allocate the cache for the model.
        This method should be called before inference to allocate the cache."""
        raise NotImplementedError()

    def destroy_cache(self):
        """Destroy the cache for the model.
        This method should be called after inference to free the cache."""
        raise NotImplementedError()


class ModelKVCacheSelfDescriptionMixin:
    def get_kv_cache_shapes(self, batch_size: int) -> Sequence[Sequence[int]]:
        raise NotImplementedError()
