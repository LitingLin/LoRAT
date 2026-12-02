from dataclasses import dataclass, field
import os
import shutil
import torch
from typing import Callable, Dict, Optional, List, Sequence

from trackit.miscellanies.slugify import slugify
from trackit.miscellanies.torch.distributed import is_rank_0_process
from .scheduling import EpochOrStepSelector
from .. import model_state_save_fn, application_state_save_fn
from ..recovery import write_recovery_file

@dataclass
class _DumpedFilePaths:
    model_state_path: Optional[str] = None
    model_state_output_folder_paths: List[str] = field(default_factory=list)
    app_state_file_paths: List[str] = field(default_factory=list)


def _create_folder(folder_path: str):
    if is_rank_0_process():
        os.makedirs(folder_path, exist_ok=True)


def _write_into_folder(folder_path: str, write_fn: Callable[[str], str]) -> str:
    # A model or state file that several folders get is hard-linked into them (_copy_to_folder), and writing into an
    # existing file (torch.save and shutil.copyfile truncate it and write in place) would change it in all of them. So
    # nothing is written at its final path: write_fn writes into a new temporary folder inside folder_path and returns
    # the path it wrote, then each entry of the temporary folder replaces the one of the same name in folder_path with
    # os.replace (an existing directory is removed first). Returns the final path of what write_fn returned.
    # The temporary folder has a fixed name, so that the model state saver, which is called on every rank
    # (_save_model_weight), gets the same path on every rank. Only rank 0 touches the files here: it removes a folder
    # of that name left by an interrupted run, makes the new one, then moves its entries and removes it; a saver that
    # writes on the other ranks waits for rank 0 first (DeepSpeed's save_checkpoint does, with a barrier).
    temporary_folder_path = os.path.join(folder_path, '.tmp')
    if is_rank_0_process():
        shutil.rmtree(temporary_folder_path, ignore_errors=True)
        os.mkdir(temporary_folder_path)
    try:
        written_path = write_fn(temporary_folder_path)
        if is_rank_0_process():
            for name in os.listdir(temporary_folder_path):
                target_path = os.path.join(folder_path, name)
                if os.path.isdir(target_path) and not os.path.islink(target_path):
                    shutil.rmtree(target_path)
                os.replace(os.path.join(temporary_folder_path, name), target_path)
    finally:
        if is_rank_0_process():
            shutil.rmtree(temporary_folder_path, ignore_errors=True)
    return os.path.join(folder_path, os.path.relpath(written_path, temporary_folder_path))


def _copy_to_folder(src_file_path: str, dst_folder_path: str, try_link_first: bool = True):
    is_directory = os.path.isdir(src_file_path)
    basename = os.path.basename(src_file_path)

    def link_or_copy(folder_path: str):
        target_path = os.path.join(folder_path, basename)
        if try_link_first:
            if not is_directory:
                try:
                    os.link(src_file_path, target_path)
                    return target_path
                except OSError:
                    pass

        if is_directory:
            shutil.copytree(src_file_path, target_path)
        else:
            shutil.copyfile(src_file_path, target_path)
        return target_path

    return _write_into_folder(dst_folder_path, link_or_copy)

_app_state_file_name = 'state.tar'


class _CheckpointDumper:
    def __call__(self, epoch_or_step: int, is_last_epoch_or_step: bool,
                 model_state_saver: Optional[model_state_save_fn],
                 application_state_getter: Optional[application_state_save_fn],
                 dumped_file_paths: _DumpedFilePaths):
        raise NotImplementedError()


class _CheckpointDumper_MetricAware:
    def update_ranking(self, epoch_or_step: int, is_last_epoch_or_step: bool, metrics: Dict[str, float],
                       dumped_file_paths: _DumpedFilePaths):
        raise NotImplementedError()

    def __call__(self, epoch_or_step: int, is_last_epoch_or_step: bool,
                 metrics: Dict[str, float],
                 model_state_saver: Optional[model_state_save_fn],
                 application_state_getter: Optional[application_state_save_fn],
                 dumped_file_paths: _DumpedFilePaths):
        raise NotImplementedError()

    def state_dict(self) -> dict:
        raise NotImplementedError()

    def load_state_dict(self, state_dict: dict):
        raise NotImplementedError()


def _save_model_weight(model_state_saver: model_state_save_fn,
                       output_folder_path: str,
                       dumped_file_paths :_DumpedFilePaths,
                       exclude_frozen_parameters: bool,
                       exclude_buffers: bool = True):
    if output_folder_path in dumped_file_paths.model_state_output_folder_paths:
        return
    if dumped_file_paths.model_state_path is not None:
        if is_rank_0_process():
            output_path = _copy_to_folder(dumped_file_paths.model_state_path, output_folder_path)
            print(f'checkpoint: model weight copied from {dumped_file_paths.model_state_path} to {output_path}', flush=True)
    else:
        # every rank calls the saver: ModelState.save writes on rank 0 only, a runner's save function may be a
        # collective in which every rank writes its part (DeepSpeed's save_checkpoint); every rank gets the same path
        output_path = _write_into_folder(output_folder_path, lambda folder_path: model_state_saver(folder_path, exclude_frozen_parameters, exclude_buffers))
        if is_rank_0_process():
            print(f'checkpoint: model weight --> {output_path}', flush=True)
        dumped_file_paths.model_state_path = output_path
    dumped_file_paths.model_state_output_folder_paths.append(output_folder_path)


def _save_application_state(application_state_getter: application_state_save_fn, output_folder_path: str,
                            dumped_file_paths: _DumpedFilePaths):
    state_file_path = os.path.join(output_folder_path, _app_state_file_name)
    if state_file_path in dumped_file_paths.app_state_file_paths:
        return
    if len(dumped_file_paths.app_state_file_paths) > 0:
        if is_rank_0_process():
            _copy_to_folder(dumped_file_paths.app_state_file_paths[0], output_folder_path)
            print(f'checkpoint: app state copied from {dumped_file_paths.app_state_file_paths[0]} to {state_file_path}', flush=True)
    else:
        application_state = application_state_getter(output_folder_path)
        if is_rank_0_process():
            def save_state(folder_path: str):
                file_path = os.path.join(folder_path, _app_state_file_name)
                torch.save(application_state, file_path)
                return file_path
            _write_into_folder(output_folder_path, save_state)
            print(f'checkpoint: app state --> {state_file_path}', flush=True)
    dumped_file_paths.app_state_file_paths.append(state_file_path)


def _on_folder_moved(dumped_file_paths: _DumpedFilePaths, folder_path: str, new_folder_path: Optional[str]):
    # The folders listed as holding this dump's model version, and the file the next folders get it from, follow a
    # folder renamed to new_folder_path or removed (None). When the folder of that file is removed, the next folders get
    # the copy of another listed folder, or a new save when none is left.
    folder_paths = dumped_file_paths.model_state_output_folder_paths
    if folder_path in folder_paths:
        if new_folder_path is None:
            folder_paths.remove(folder_path)
        else:
            folder_paths[folder_paths.index(folder_path)] = new_folder_path
    model_state_path = dumped_file_paths.model_state_path
    if model_state_path is not None and model_state_path.startswith(os.path.join(folder_path, '')):
        if new_folder_path is not None:
            dumped_file_paths.model_state_path = os.path.join(new_folder_path, os.path.relpath(model_state_path, folder_path))
        elif len(folder_paths) > 0:
            dumped_file_paths.model_state_path = os.path.join(folder_paths[0], os.path.basename(model_state_path))
        else:
            dumped_file_paths.model_state_path = None


def _remove_tree(folder_path: str) -> bool:
    # A folder may hold a file that is still open, such as the model file a model manager loaded and holds. Where an
    # open file cannot be removed (Windows) or keeps its folder (NFS), the removal fails: the folder is left and the
    # dumper goes on with a warning.
    try:
        shutil.rmtree(folder_path)
        return True
    except OSError as e:
        print(f'checkpoint: warning: failed to remove folder {folder_path}: {e}', flush=True)
        return False


def _remove_folder(folder_path: str, dumped_file_paths: _DumpedFilePaths):
    if is_rank_0_process() and os.path.isdir(folder_path):
        _remove_tree(folder_path)
    _on_folder_moved(dumped_file_paths, folder_path, None)


def _rename_folder(folder_path: str, new_folder_path: str, dumped_file_paths: _DumpedFilePaths):
    _remove_folder(new_folder_path, dumped_file_paths)  # a folder left there by an earlier run
    if is_rank_0_process() and os.path.isdir(folder_path):
        os.rename(folder_path, new_folder_path)
    _on_folder_moved(dumped_file_paths, folder_path, new_folder_path)


class RegularCheckpointDumper(_CheckpointDumper):
    def __init__(self, output_path: str, epoch_or_step_selector: EpochOrStepSelector, dump_last: bool,
                 max_epoch_or_step: Optional[int], resumable: bool, max_to_keep: int, is_epoch_based: bool,
                 exclude_frozen_parameters: bool, exclude_buffers: bool = True
                 ):
        self._output_path = output_path
        self._epoch_or_step_selector = epoch_or_step_selector
        self._file_name_digit_max_length = len(str(max_epoch_or_step)) if max_epoch_or_step is not None else 0
        self._resumable = resumable
        self._dump_last = dump_last
        self._max_to_keep = max_to_keep
        self._saved_epochs_or_steps = set()
        self._is_epoch_based = is_epoch_based
        self._exclude_frozen_parameters = exclude_frozen_parameters
        self._exclude_buffers = exclude_buffers

    def __call__(self, epoch_or_step: int, is_last: bool,
                 model_state_saver: Optional[model_state_save_fn],
                 application_state_getter: Optional[application_state_save_fn],
                 dumped_file_paths: _DumpedFilePaths):
        need_to_run = (is_last and self._dump_last) or self._epoch_or_step_selector(epoch_or_step)
        if not need_to_run:
            return

        if self._max_to_keep > 0:
            self._saved_epochs_or_steps.add(epoch_or_step)
            remove_old = False
            this_epoch_has_model_state = model_state_saver is not None or dumped_file_paths.model_state_path is not None
            this_epoch_has_app_state = application_state_getter is not None or len(dumped_file_paths.app_state_file_paths) > 0
            this_epoch_state_has_saved = this_epoch_has_model_state and (not self._resumable or this_epoch_has_app_state)
            if this_epoch_state_has_saved:
                if len(self._saved_epochs_or_steps) > self._max_to_keep:
                    remove_old = True
            if remove_old:
                epoch_to_remove = min(self._saved_epochs_or_steps)
                folder_to_remove = os.path.join(self._output_path, self._get_folder_name(epoch_to_remove))
                if is_rank_0_process() and _remove_tree(folder_to_remove):
                    print('checkpoint: max_to_keep activated, removed folder', folder_to_remove, flush=True)
                _on_folder_moved(dumped_file_paths, folder_to_remove, None)
                self._saved_epochs_or_steps.remove(epoch_to_remove)

        folder_path = os.path.join(self._output_path, self._get_folder_name(epoch_or_step))
        _create_folder(folder_path)

        # dump model state
        if model_state_saver is not None:
            _save_model_weight(model_state_saver, folder_path, dumped_file_paths, self._exclude_frozen_parameters, self._exclude_buffers)

        if self._resumable and application_state_getter is not None:
            # dump application state
            _save_application_state(application_state_getter, folder_path, dumped_file_paths)

    def _get_folder_name(self, epoch_or_step: int):
        if self._is_epoch_based:
            return f"epoch_{epoch_or_step:0{self._file_name_digit_max_length}}"
        else:
            return f"step_{epoch_or_step:0{self._file_name_digit_max_length}}"


class BestCheckpointDumper(_CheckpointDumper_MetricAware):
    def __init__(self, output_path: str, metric_name: str, top_k: int,
                 epoch_or_step_selector: EpochOrStepSelector, dump_last: bool,
                 resumable: bool, exclude_frozen_parameters: bool, exclude_buffers: bool = True):
        self._output_path = output_path
        self._metric_name = metric_name
        self._metric_name_slugified = slugify(metric_name, allow_unicode=True)
        self._top_k = top_k
        self._top_k_metric_values = [None for _ in range(top_k)]
        self._top_k_epochs_or_steps = [None for _ in range(top_k)]
        self._epoch_or_step_selector = epoch_or_step_selector
        self._dump_last = dump_last
        self._resumable = resumable
        self._exclude_frozen_parameters = exclude_frozen_parameters
        self._exclude_buffers = exclude_buffers

    def update_ranking(self, epoch_or_step: int, is_last: bool, metrics: Dict[str, float],
                       dumped_file_paths: _DumpedFilePaths):
        need_to_run = (is_last and self._dump_last) or self._epoch_or_step_selector(epoch_or_step)
        if not need_to_run:
            return
        if self._metric_name not in metrics:
            return

        metric_value = metrics[self._metric_name]
        rank = self._get_rank(metric_value)
        if rank is None:
            return

        if self._top_k_metric_values[self._top_k - 1] is not None:
            _remove_folder(self._get_folder_path(self._top_k - 1), dumped_file_paths)
        for i in range(self._top_k - 1, rank, -1):
            if self._top_k_metric_values[i - 1] is not None:
                _rename_folder(self._get_folder_path(i - 1), self._get_folder_path(i), dumped_file_paths)
                self._top_k_metric_values[i] = self._top_k_metric_values[i - 1]
                self._top_k_epochs_or_steps[i] = self._top_k_epochs_or_steps[i - 1]
        _remove_folder(self._get_folder_path(rank), dumped_file_paths)  # a folder left there by an earlier run

        self._top_k_metric_values[rank] = metric_value
        self._top_k_epochs_or_steps[rank] = epoch_or_step

    def __call__(self, epoch_or_step: int, is_last: bool,
                 metrics: Dict[str, float],
                 model_state_saver: Optional[model_state_save_fn],
                 application_state_getter: Optional[application_state_save_fn],
                 dumped_file_paths: _DumpedFilePaths):
        if epoch_or_step not in self._top_k_epochs_or_steps:
            return

        folder_path = self._get_folder_path(self._top_k_epochs_or_steps.index(epoch_or_step))
        _create_folder(folder_path)

        if model_state_saver is not None:
            _save_model_weight(model_state_saver, folder_path, dumped_file_paths, self._exclude_frozen_parameters, self._exclude_buffers)

        if self._resumable and application_state_getter is not None:
            _save_application_state(application_state_getter, folder_path, dumped_file_paths)

    def _get_rank(self, metric_value):
        for i in range(self._top_k):
            if self._top_k_metric_values[i] is None:
                return i
            if metric_value > self._top_k_metric_values[i]:
                return i
        return None

    def _get_top_n_folder_name(self, rank: int):
        folder_name = f"best@{self._metric_name_slugified}"
        if rank > 0:
            folder_name += f"_top_{rank + 1:0{len(str(self._top_k))}}"
        return folder_name

    def _get_folder_path(self, rank: int):
        return os.path.join(self._output_path, self._get_top_n_folder_name(rank))

    def state_dict(self) -> dict:
        # the ranking, slot by slot: (metric value, epoch or step), or None for an empty slot
        return {self._get_top_n_folder_name(0): [None if value is None else (value, epoch_or_step) for value, epoch_or_step
                                                 in zip(self._top_k_metric_values, self._top_k_epochs_or_steps)]}

    def load_state_dict(self, state_dict: dict):
        ranking = state_dict.get(self._get_top_n_folder_name(0))
        if ranking is None:
            return
        if len(ranking) != self._top_k:
            print(f'checkpoint: the saved ranking of {self._get_top_n_folder_name(0)} has {len(ranking)} slots, '
                  f'top_k is {self._top_k}: not loaded', flush=True)
            return
        self._top_k_metric_values = [None if slot is None else slot[0] for slot in ranking]
        self._top_k_epochs_or_steps = [None if slot is None else slot[1] for slot in ranking]


class LatestCheckpointDumper(_CheckpointDumper):
    def __init__(self, output_path: str, resumable: bool, exclude_frozen_parameters: bool, exclude_buffers: bool = True):
        self._output_path = output_path
        self._resumable = resumable
        self._exclude_frozen_parameters = exclude_frozen_parameters
        self._exclude_buffers = exclude_buffers

    def __call__(self, epoch: int, is_last: bool,
                 model_state_saver: Optional[model_state_save_fn],
                 application_state_getter: Optional[application_state_save_fn],
                 dumped_file_paths: _DumpedFilePaths):
        folder_path = os.path.join(self._output_path, 'latest')
        _create_folder(folder_path)

        if model_state_saver is not None:
            _save_model_weight(model_state_saver, folder_path, dumped_file_paths, self._exclude_frozen_parameters, self._exclude_buffers)

        if self._resumable and application_state_getter is not None:
            _save_application_state(application_state_getter, folder_path, dumped_file_paths)


class CheckpointDumper:
    def __init__(self, output_path: str,
                 epoch_based_checkpoint_dumpers: Sequence[_CheckpointDumper],
                 step_based_checkpoint_dumpers: Sequence[_CheckpointDumper],
                 metric_based_checkpoint_dumpers: Sequence[_CheckpointDumper_MetricAware]):
        self._output_path = output_path
        self._epoch_based_checkpoint_dumpers = epoch_based_checkpoint_dumpers
        self._step_based_checkpoint_dumpers = step_based_checkpoint_dumpers
        self._metric_based_checkpoint_dumpers = metric_based_checkpoint_dumpers
        self._model_weight_file_path_cache: Dict[int, Optional[str]] = {}  # model version -> model weight file path
        self._model_weight_output_paths_dedup_cache: Dict[int, List[str]] = {}  # model version -> output paths
        self._app_state_dedup_cache: Dict[int, List[str]] = {}  # epoch -> file path

    def has_dumpers(self):
        return len(self._epoch_based_checkpoint_dumpers) > 0 or len(self._step_based_checkpoint_dumpers) > 0 or len(self._metric_based_checkpoint_dumpers) > 0

    def state_dict(self) -> dict:
        # the rankings of the best checkpoint dumpers (empty without one), saved with the application state
        state_dict = {}
        for dumper in self._metric_based_checkpoint_dumpers:
            state_dict.update(dumper.state_dict())
        return state_dict

    def load_state_dict(self, state_dict: dict):
        for dumper in self._metric_based_checkpoint_dumpers:
            dumper.load_state_dict(state_dict)

    def dump(self, epoch: int, is_last: bool, metrics: Optional[Dict[str, float]], model_weight_version: int,
             model_state_saver: Optional[model_state_save_fn],
             application_state_getter: Optional[application_state_save_fn]):
        if model_weight_version == 0:
            model_state_saver = None
        if model_state_saver is None and application_state_getter is None:
            return
        saved_file_paths = _DumpedFilePaths(self._model_weight_file_path_cache.get(model_weight_version, None),
                                            self._model_weight_output_paths_dedup_cache.get(model_weight_version, []),
                                            self._app_state_dedup_cache.get(epoch, []))
        if metrics is not None:
            # the rankings first, so that the application state saved by any dumper of this dump holds them
            for dumper in self._metric_based_checkpoint_dumpers:
                dumper.update_ranking(epoch, is_last, metrics, saved_file_paths)
        for dumper in self._epoch_based_checkpoint_dumpers:
            dumper(epoch, is_last, model_state_saver, application_state_getter, saved_file_paths)
        if metrics is not None:
            for dumper in self._metric_based_checkpoint_dumpers:
                dumper(epoch, is_last, metrics, model_state_saver, application_state_getter, saved_file_paths)
        if len(saved_file_paths.model_state_output_folder_paths) > 0:
            self._model_weight_file_path_cache[model_weight_version] = saved_file_paths.model_state_path
            self._model_weight_output_paths_dedup_cache[model_weight_version] = saved_file_paths.model_state_output_folder_paths
        if len(saved_file_paths.app_state_file_paths) > 0:
            self._app_state_dedup_cache[epoch] = saved_file_paths.app_state_file_paths
        if self._model_weight_file_path_cache.get(model_weight_version) is not None and self._app_state_dedup_cache.get(epoch) is not None:
            if is_rank_0_process():
                recovery_file_path = write_recovery_file(self._output_path,
                                                         self._model_weight_file_path_cache[model_weight_version],
                                                         self._app_state_dedup_cache[epoch][-1])
                print(f'checkpoint: recovery -> {recovery_file_path}', flush=True)

    def dump_step_based(self, step: int, is_last: bool, model_weight_version: int,
                        model_state_saver: Optional[model_state_save_fn]):
        if model_state_saver is None or model_weight_version == 0:
            return
        saved_file_paths = _DumpedFilePaths(self._model_weight_file_path_cache.get(model_weight_version, None),
                                            self._model_weight_output_paths_dedup_cache.get(model_weight_version, []))
        for dumper in self._step_based_checkpoint_dumpers:
            dumper(step, is_last, model_state_saver, None, saved_file_paths)
        if saved_file_paths.model_state_path is not None:
            self._model_weight_file_path_cache[model_weight_version] = saved_file_paths.model_state_path
            self._model_weight_output_paths_dedup_cache[model_weight_version] = saved_file_paths.model_state_output_folder_paths
