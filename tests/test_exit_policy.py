from anima_foxhound.exit_policy import ExitPolicySettings, select_exit_layer


def test_select_exit_layer_triggers_after_threshold() -> None:
    settings = ExitPolicySettings(epsilon=0.05, nenf=1, lambda_weight=1.0)
    decision = select_exit_layer([0.1, 0.5, 0.5], settings)
    assert decision.triggered is True
    assert decision.exit_layer == 3


def test_select_exit_layer_falls_back_to_last_layer() -> None:
    settings = ExitPolicySettings(epsilon=0.05, nenf=2, lambda_weight=1.0)
    decision = select_exit_layer([0.1, 0.2, 0.1], settings)
    assert decision.triggered is False
    assert decision.exit_layer == 3
