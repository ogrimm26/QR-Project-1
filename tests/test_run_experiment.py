from qr_project.run_experiment import run


def test_command_line_experiment_runs_and_writes_outputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    results, summary = run()

    assert not results.empty
    assert results.index.is_monotonic_increasing
    assert {"Momentum (net)", "Equal Weight"}.issubset(results.columns)
    assert ("Momentum (net)", "Full") in summary.index
    assert (tmp_path / "outputs" / "monthly_returns.csv").exists()
    assert (tmp_path / "outputs" / "performance_summary.csv").exists()
    # The first formation row has no prior holdings; deployment cost is
    # charged with the next row's holding-period return.
    assert results["Momentum (net)"].iloc[0] == 0.0
