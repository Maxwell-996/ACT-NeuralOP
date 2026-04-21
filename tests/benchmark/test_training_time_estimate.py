import pytest

from the_well.benchmark.utils.training_time_estimate import (
    count_scheduled_phases,
    format_duration,
    linear_eta_seconds,
    training_run_step_summary_message,
)


def test_format_duration():
    assert "s" in format_duration(3.3)
    assert "m" in format_duration(125)
    assert "h" in format_duration(5000)


def test_count_scheduled_phases():
    n_val, n_roll = count_scheduled_phases(1, 10, val_frequency=2, rollout_val_frequency=3)
    assert n_val == 5  # epochs 2,4,6,8,10
    assert n_roll == 4  # epochs 3,6,9,10 (final always)


def test_linear_eta_seconds():
    assert linear_eta_seconds(
        elapsed_seconds=100.0,
        epochs_completed=2,
        epochs_remaining_after_current=8,
    ) == pytest.approx(400.0)


def test_training_run_step_summary_message_smoke():
    s = training_run_step_summary_message(
        start_epoch=1,
        max_epoch=3,
        train_batches_per_epoch=10,
        val_frequency=1,
        rollout_val_frequency=1,
        val_len=5,
        rollout_val_len=5,
        test_len=2,
        rollout_test_len=2,
        short_validation_length=20,
    )
    assert "epochs=3" in s
    assert "total=" in s
