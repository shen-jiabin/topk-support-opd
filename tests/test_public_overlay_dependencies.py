from swift.dataset.preprocessor.core import RowPreprocessor
from swift.loss_scale import get_loss_scale
from swift.rlhf_trainers.utils import flush_step_profiling, step_profiling_context


def test_teacher_tag_survives_standard_dataset_preprocessing():
    assert 'teacher_tag' in RowPreprocessor.standard_keys


def test_last_response_loss_scale_is_registered():
    loss_scale = get_loss_scale('last_response+ignore_empty_think')
    assert loss_scale.base_strategy == 'last_response'


def test_megatron_gkd_step_profiling_dependencies_are_available():
    assert callable(step_profiling_context)
    assert callable(flush_step_profiling)

